"""
F11 — Evaluation harness.
Runs the full graph over a fixed test set (>=10 questions) and scores it
with RAGAS metrics (faithfulness, answer relevancy, context precision)
plus a simple LLM-as-judge score (1-5) against a reference answer.

Usage:
    python -m evaluation.eval
    python -m evaluation.eval --no-critic   # to compare with-vs-without critic
"""
import argparse
import json
import os

import pandas as pd
from pydantic import BaseModel, Field

from config import llm
from graph import ask, build_graph
from state import AgentState

TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_questions.json")


class JudgeScore(BaseModel):
    score: int = Field(description="1 (poor) to 5 (excellent) — correctness vs. the reference")
    reason: str


_judge_llm = llm.with_structured_output(JudgeScore)


def llm_judge(question: str, answer: str, reference: str) -> JudgeScore:
    prompt = (
        f"Question: {question}\nReference (gist of a correct answer): {reference}\n"
        f"System answer: {answer}\n\n"
        "Score the system answer 1-5 for correctness and how well it matches "
        "the reference's substance (not exact wording)."
    )
    return _judge_llm.invoke(prompt)


def run_eval(use_critic: bool = True):
    with open(TEST_SET_PATH) as f:
        test_set = json.load(f)

    rows = []
    for item in test_set:
        result = ask(item["question"])  # runs the full graph, incl. critic
        judged = llm_judge(item["question"], result["answer"], item["reference"])
        rows.append({
            "question": item["question"],
            "answer": result["answer"],
            "reference": item["reference"],
            "contexts": result.get("documents", []) + (
                [result["sql_result"]] if result.get("sql_result") else []
            ) + ([result["code_result"]] if result.get("code_result") else []),
            "revisions": result["revisions"],
            "judge_score": judged.score,
            "judge_reason": judged.reason,
        })

    df = pd.DataFrame(rows)
    print(df[["question", "judge_score", "revisions"]].to_string(index=False))
    print(f"\nAverage LLM-judge score: {df['judge_score'].mean():.2f} / 5")

    # --- RAGAS metrics ---------------------------------------------------
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision

        ragas_ds = Dataset.from_pandas(
            df.rename(columns={"reference": "ground_truth"})[
                ["question", "answer", "contexts", "ground_truth"]
            ]
        )
        scores = evaluate(
            ragas_ds, metrics=[faithfulness, answer_relevancy, context_precision]
        )
        print("\n=== RAGAS metrics ===")
        print(scores)
    except Exception as e:
        print(f"\n[RAGAS skipped: {e}]")

    df.to_csv(os.path.join(os.path.dirname(__file__), "eval_results.csv"), index=False)
    print("\nSaved evaluation/eval_results.csv")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-critic", action="store_true",
                         help="Run the same test set with the critic disabled, to compare quality.")
    args = parser.parse_args()

    if args.no_critic:
        # Quick monkey-patch: force the critic to always approve, to produce
        # a "without critic" comparison run for the required metrics table.
        import agents.critic as critic_mod
        critic_mod.MAX_REVISIONS = 0
        build_graph()  # rebuild not required, MAX_REVISIONS is read at call time

    run_eval()
