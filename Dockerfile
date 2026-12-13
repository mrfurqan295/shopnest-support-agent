FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home shop && mkdir data && chown shop data
USER shop

# Both models go into the image, so a start needs no download.
COPY support_agent/ support_agent/
RUN python -c "from support_agent import embeddings; from support_agent.retrieval import rerank; embeddings.get_model(); rerank.get_model()"

COPY app/ app/
COPY data/ data/

EXPOSE 8000
# One worker: sessions and rate limits live in its memory, and each worker loads both models.
# The proxy headers carry the visitor's address and whether the page was opened over https.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'"]
