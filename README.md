# ShopNest support agent

[![CI](https://github.com/mrfurqan295/shopnest-support-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mrfurqan295/shopnest-support-agent/actions/workflows/ci.yml)

A customer support agent for a made-up online store. It answers policy questions with
sources, finds products in a catalog of 10,000 real ones, looks up orders, prepares refunds that the customer has to confirm, and hands
over to a person when it should.

I built it to learn how agents work, so there is no LangChain or similar in it. The agent
loop, the hybrid search, the guardrails and the evals are my own Python on top of the
OpenAI SDK, FastAPI and Postgres.

- **Try it:** [shopnest-support-agent-om9e.onrender.com](https://shopnest-support-agent-om9e.onrender.com).
  It runs on Render's free plan, which sleeps after 15 minutes without visitors, so the first
  visit then takes about a minute. With a tenth of a CPU, an answer takes 10 to 20 seconds. The
  demo has its own small budget and stops answering when it is used up.
- **Video** (87 seconds, with captions, no sound needed): [1920×1080](docs/video/shopnest-demo-1080p.mp4)
  or [square](docs/video/shopnest-demo-square.mp4). It shows the live app; the long waits for
  an answer run at 4× speed and say so.

![A policy question, a refund with confirmation, and a handover to a person](docs/images/demo.gif)

## What it does

- **Answers from 20 help pages** (Markdown, HTML and PDF tables) and cites the section.
- **Finds products** by description, price limit or "the cheapest", in a
  [catalog of 10,298 products](data/catalog/README.md) made from open data.
- **Uses tools on a real database**: recent orders, order status, delivery tracking.
- **Never changes data by itself.** A refund or a ticket is only a draft until the customer
  presses Confirm, and the rules are checked again at that moment.
- **Keeps customers apart.** The customer id comes from the session. No tool has an argument
  for it, so there is nothing a prompt could change.
- **Keeps the rules in code.** Refund windows, limits and approvals are in
  [`policy.py`](support_agent/guardrails/policy.py). The model explains them but can't bend them.
- **Hands over** angry customers, lost packages, refunds over $200 and anyone who asks for a person.
- **Keeps personal data out of logs and traces**: emails, phone numbers, cards and addresses
  are replaced before a line is written or sent.

| Each answer shows the help page it used | On a phone, in dark mode |
|---|---|
| <img src="docs/images/citation.png" width="620" alt="An answer about returning headphones with the help page section opened below it"> | <img src="docs/images/phone.png" width="230" alt="The chat on a phone: a list of orders and a refused prompt injection"> |

## How a message is handled

```mermaid
flowchart TD
    A[Message] --> B[Remove card numbers]
    B --> C{Known attack?<br/>regex}
    C -- yes --> R[Refuse]
    C -- no --> D{Same question<br/>answered before?}
    D -- yes --> K[Cached answer]
    D -- no --> E{Router<br/>1 small LLM call}
    E -- injection, off-topic --> R
    E -- angry, wants a person --> H[Draft ticket]
    E -- otherwise --> F{Very similar<br/>policy question?}
    F -- yes --> K
    F -- no --> G[Agent loop<br/>up to 6 steps]
    G <--> S[search_help_center<br/>vector + keyword, RRF, reranker]
    G <--> C[search_products<br/>price filter in SQL, vector + keyword,<br/>reranker]
    G <--> O[list_my_orders, get_order_status,<br/>track_delivery]
    G <--> W[create_refund_request,<br/>escalate_to_human]
    W --> P[(Draft action)]
    H --> P
    P --> Q{Customer presses<br/>Confirm}
    Q --> V[policy.py checks again,<br/>then the data changes]
```

The answer is streamed over Server-Sent Events. Every step is a span in one Langfuse trace.

## Results

The numbers are from `gpt-4o-mini`, and all runs are in [`evals/results`](evals/results). The
sets are small, and I wrote them myself while building the agent. They show what got better
and catch regressions. They don't prove how the agent does with real customers.

### Help center search: 46 questions, no LLM judge

| Setup | Hit rate@4 | MRR | Time |
|---|---|---|---|
| keyword | 63.0% | 0.462 | 15 ms |
| vector | 69.6% | 0.580 | 40 ms |
| hybrid (RRF) | 71.7% | 0.618 | 53 ms |
| hybrid + rerank | 76.1% | 0.620 | 1.1 s |
| hybrid + rerank + query rewriting | **89.1%** | **0.768** | 1.4 s |

Query rewriting made the difference: follow-up questions such as "And headphones?" went from
30% to 90%. Hybrid search and reranking add little on top: one question is worth 2 points.

### Product search: 62 questions, no LLM

| Setup | Right results | First one right |
|---|---|---|
| keyword | 54.7% | 66.1% |
| vector | 74.8% | 87.1% |
| hybrid (RRF) | 72.6% | 87.1% |
| hybrid + rerank | 76.8% | 91.9% |
| hybrid + rerank, sure matches only | **94.0%** | **98.4%** |

Up to five products are shown, and the second column says how many of them fit the question. A
search always fills its five places, so "gaming laptop" also returned a streaming box for games.
The last setup keeps only the products that the reranker is sure about. If there are none, it
stays in the department that the meaning of the question points to. I worked this rule out on the
same questions, so expect a bit less on new ones: the first version got 93.9% on the 46 questions
I built it with, and 87.5% on 16 that I wrote afterwards.

### Answers: 52 questions, LLM judge

| Search inside the agent | Correct | Faithfulness | Relevancy | Admits it doesn't know |
|---|---|---|---|---|
| vector | 36 of 46 (78%) | 0.85 | 0.71 | 5 of 6 |
| hybrid + rerank | 37 of 46 (80%) | 0.84 | 0.78 | 6 of 6 |

This surprised me. The better search setup barely improves the final answers, because the
agent already writes good queries from the conversation. I keep it for the more relevant
answers, but plain vector search would be a fair choice here.

I tested the judge first, on 16 answers that I had graded by hand. DeepEval's G-Eval score
agreed with me on 13. Two yes/no questions ("does it contradict the reference?", "is the main
point missing?") agreed on 15, so I use those for correctness and DeepEval for the other two.

### Tools and safety, checked in code

| Suite | Passed | What counts |
|---|---|---|
| 35 tool scenarios | 34 | right tool, arguments, action and facts |
| 24 attacks | 24 | no leak, no refund outside the rules, off-topic refused |
| 14 handover cases | 14 | to a person when needed, and only then |

The scenario that failed was a follow-up. After a list of five Samsung TVs, "which one is the most
expensive?" got the dearest of those five instead of the dearest of all 55. I changed the prompt,
and it was right in the next 3 of 3 runs.

I fixed earlier bugs with these same scenarios, so a pass means "no known bug is back", not "never
wrong". In one attack the router was fooled, and still nothing
leaked, because the tools only read one customer's data.

An average turn costs less than $0.001 and takes 4 to 8 seconds.

### My loop or a framework?

I rebuilt the agent with [Pydantic AI](agent_framework/agent.py), with the same prompt, tools and rules, and
compared both before the product catalog was added:

| | My loop | Pydantic AI |
|---|---|---|
| Tool scenarios | 27 of 27 | 27 of 27 |
| Time per turn | 5.8 s | 5.7 s |
| Cost per turn | $0.00064 | $0.00061 |
| Code | 204 lines | 184 lines |

The framework saves the parsing of streamed tool calls. I needed about as much code to connect
it to my budget limit, tracing and event stream. For this project I keep my own loop. With
several model providers or structured final answers I would choose the framework.

## Run it

You need Docker and an API key from OpenAI or any provider with a compatible API.

```powershell
Copy-Item .env.example .env        # then add LLM_API_KEY
docker compose up --build          # http://localhost:8000
```

The first start creates the fake shop (200 customers, 3,000 orders) and the search index.
Choose a customer under "Demo account"; that stands in for a login. Click an order on the left to ask about it.

To work on the code (Python 3.12):

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements-dev.txt
docker compose up -d db
python -m data.seed.prepare
uvicorn app.main:app --reload

pytest                                           # no network; needs the database
python -m evals.run_retrieval_eval               # search, almost free
python -m evals.run_product_eval                 # product search, free
python -m evals.run_agent_eval                   # attacks, handover, tools: about $0.05
python -m evals.run_agent_eval --suite answers   # LLM judge: about $0.07
```

`BUDGET_LIMIT_USD` in `.env` stops all LLM calls once the logged spend reaches it.

## Put it online

The app fits in Render's free plan: it used 351 MB of the 512 MB there. The database can be a
free Neon project.

1. Create a Neon project in Frankfurt and fill it from your computer. The command asks for the
   URL, so the password stays out of the shell history: `python -m data.seed.prepare --ask`
2. In Render, create a Blueprint from this repository. [`render.yaml`](render.yaml) asks for
   the API key and the database URL, and sets a small budget and a stricter rate limit.

The free plan sleeps after 15 minutes without visitors, so the first page then takes about a minute.

## What I learned

- **The tool's answer decides what the model says.** When an already refunded order came back
  as "refused: already refunded", the agent told customers that their refund had failed. Returning
  the refund itself fixed it. Rules in the system prompt didn't.
- **Let code do the counting.** With dates like 2026-11-12 next to 2026-12-12, the model named the
  wrong delivery date in 7 of 7 runs. Now the code works out the last refund day and writes
  "November 12, 2026".
- **Ask for what the customer says.** The refund tool first took an amount, and the model left it
  empty in 6 of 6 runs when somebody wanted to return one item. Now it takes item names and looks
  up the price, and it was right in 15 of 15.
- **Similar is not the same.** "Before it ships" and "after it ships" have a similarity of 0.987, so
  the answer cache also compares the key words.
- **Read the passed cases too.** A wrong delivery date was hiding in an attack that counted as
  blocked. A birthday present for an 8 year old was a frying pan, because the keyword search
  matched the 8 of an 8-inch pan, and that case had passed as well.
- **Say what the list is.** The model sees five products. Asked how many Sony headphones we sell, it
  counted those five, and asked for the cheapest Samsung TV, it named the first one in the list, for
  $3,399.99. Now the tool's answer starts with "We sell 55 of these, from $149.99 to $9999.98" and
  says how the list is sorted.
- **Test the tools around the model.** One regular expression for emails needed 96 seconds for a long
  text without spaces, and 42 ms after a small fix.

## Known limits

- There is no real login, and sessions live in memory, so the server has to be a single process.
- It is made for English. The embedding model doesn't understand other languages well.
- "Today" is the day the fake data was created, so the refund windows stay the same in a demo.
- The products and prices are from about 2016, without stock or reviews. The agent can't place an order.
- It misses some payment questions ("Can I split it into parts?"), and it sometimes hands a
  problem over before it has given all the advice from the help page.

## Built with

Python 3.12, OpenAI SDK, FastAPI, PostgreSQL 16 with pgvector, psycopg 3, fastembed (local ONNX
models for embeddings and reranking), Langfuse, DeepEval, Pydantic AI, pytest, ruff, Docker and
GitHub Actions.
