"""Does the LLM judge agree with me? Run this before trusting its scores.

python -m evals.check_judge          # 16 answers graded by hand, about $0.002
"""

from __future__ import annotations

from evals.dataset import load_judged_answers, load_rag_cases
from evals.judge import grade


def main() -> None:
    questions = {case.id: case for case in load_rag_cases()}
    answers = load_judged_answers()
    agreed = 0
    for item in answers:
        case = questions[item.case]
        # Without sources only the correctness is checked.
        grades = grade(case.question, item.answer, expected=case.expected_answer, sources=[])
        same = grades.correct == item.correct
        agreed += same
        print(f"{'ok' if same else 'NO'} {item.case} {item.correct=}: {grades.reason}")
    print(f"The judge agrees on {agreed} of {len(answers)} answers.")


if __name__ == "__main__":
    main()
