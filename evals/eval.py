"""
eval.py
========
Evaluates and compares the three detection approaches (rule_based, ml, llm)
for both tasks (profanity, compliance) against a hand-labeled ground truth set.

WHAT IT PRODUCES
-----------------
1. report.md          -> human-readable comparison matrix (accuracy/precision/
                          recall/F1 + confusion matrices) for every
                          task x approach combination.
2. report_raw.csv      -> every prediction vs. ground truth, row per call,
                          for manual auditing / error analysis.


GROUND TRUTH FORMAT (ground_truth.json)
----------------------------------------
{
  "profanity": {
    "CALL_001": {"agent_profanity": false, "customer_profanity": true},
    "CALL_002": {"agent_profanity": true,  "customer_profanity": false}
  },
  "compliance": {
    "CALL_001": {"violation_present": true,  "disclosure_line": 5, "verification_line": null},
    "CALL_002": {"violation_present": false, "disclosure_line": null, "verification_line": 3}
  }
}



USAGE
-----
python eval.py \
    --calls_dir ./calls \
    --ground_truth ./ground_truth.json \
    --tasks profanity compliance \
    --approaches rule_based ml llm \
    --groq_api_key $GROQ_API_KEY \
    --with_ragas            # optional, only scores the llm approach
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Backend.data_loader import load_call_json, build_transcript          # noqa: E402
from Backend.detectors import run_detector                                  # noqa: E402


# ----------------------------------------------------------------------
# 1. Load ground truth + calls
# ----------------------------------------------------------------------
def load_ground_truth(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_calls(calls_dir: str, call_ids: List[str]) -> Dict[str, List[Dict]]:
    calls = {}
    for cid in call_ids:
        fpath = Path(calls_dir) / f"{cid}.json"
        if not fpath.exists():
            print(f"⚠️  Skipping {cid}: file not found at {fpath}")
            continue
        calls[cid] = load_call_json(str(fpath))
    return calls


# ----------------------------------------------------------------------
# 2. Run every (task, approach) combo and collect predictions
# ----------------------------------------------------------------------
def run_all(
    ground_truth: Dict,
    calls_dir: str,
    tasks: List[str],
    approaches: List[str],
    groq_api_key: str = None,
) -> pd.DataFrame:
    rows = []

    for task in tasks:
        task_gt = ground_truth.get(task, {})
        call_ids = list(task_gt.keys())
        calls = load_calls(calls_dir, call_ids)

        for approach in approaches:
            for cid, utterances in calls.items():
                gt = task_gt[cid]
                try:
                    result = run_detector(task, approach, utterances, api_key=groq_api_key)
                except Exception as e:
                    print(f"❌ {task}/{approach}/{cid} failed: {e}")
                    continue

                row = {"task": task, "approach": approach, "call_id": cid}

                if task == "profanity":
                    row["gt_agent"] = gt["agent_profanity"]
                    row["pred_agent"] = result["agent_profanity"]
                    row["gt_customer"] = gt["customer_profanity"]
                    row["pred_customer"] = result["customer_profanity"]
                else:  # compliance
                    row["gt_violation"] = gt["violation_present"]
                    row["pred_violation"] = result["violation_present"]
                    row["gt_disclosure_line"] = gt.get("disclosure_line")
                    row["pred_disclosure_line"] = result.get("disclosure_line")
                    row["reasoning"] = result.get("reasoning", "")
                    row["evidence"] = result.get("evidence", [])
                    row["transcript"] = build_transcript(utterances)

                row["confidence"] = result.get("confidence")
                row["error"] = result.get("error")
                rows.append(row)

    return pd.DataFrame(rows)



def score_binary(y_true, y_pred) -> Dict:
    print("\n========== SCORE_BINARY DEBUG ==========")
    print("y_true:", list(y_true))
    print("y_pred:", list(y_pred))

    print("y_true types:", [type(x) for x in y_true])
    print("y_pred types:", [type(x) for x in y_pred])

    print("y_true unique:", set(y_true))
    print("y_pred unique:", set(y_pred))

    y_true = list(y_true)
    y_pred = list(y_pred)

    valid_values = {True, False}

    bad_true = [x for x in y_true if x not in valid_values]
    bad_pred = [x for x in y_pred if x not in valid_values]

    if bad_true:
        raise ValueError(
            f"Invalid ground-truth values: {bad_true}"
        )

    if bad_pred:
        raise ValueError(
            f"Invalid prediction values: {bad_pred}"
        )

    acc = accuracy_score(y_true, y_pred)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[True, False]
    )

    tp, fn, fp, tn = (
        cm[0][0],
        cm[0][1],
        cm[1][0],
        cm[1][1]
    )

    return {
        "accuracy": round(acc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def build_comparison_matrix(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (task, approach), group in df.groupby(["task", "approach"]):
        if task == "profanity":
            for who in ["agent", "customer"]:
                m = score_binary(group[f"gt_{who}"], group[f"pred_{who}"])
                records.append({"task": f"profanity_{who}", "approach": approach, "n": len(group), **m})
        else:
            m = score_binary(group["gt_violation"], group["pred_violation"])
            line_matches = (
                group["gt_disclosure_line"] == group["pred_disclosure_line"]
            ).sum()
            m["line_match_rate"] = round(line_matches / len(group), 3)
            records.append({"task": "compliance", "approach": approach, "n": len(group), **m})
    return pd.DataFrame(records)


# ----------------------------------------------------------------------
# 4. Optional: RAGAS faithfulness check for the LLM approach's reasoning
# ----------------------------------------------------------------------
def run_ragas_faithfulness(df: pd.DataFrame, groq_api_key: str = None) -> pd.DataFrame:
    """
    Scores whether each LLM `reasoning` string is actually grounded in the
    transcript it was generated from (vs. hallucinated). Only meaningful
    for task == compliance, approach == llm, since that's the only detector
    producing free-text reasoning + retrievable context (transcript).
    """
    from ragas import evaluate, SingleTurnSample, EvaluationDataset
    from ragas.metrics import Faithfulness
    from ragas.llms import LangchainLLMWrapper
    from langchain_groq import ChatGroq
    import os

    subset = df[(df["task"] == "compliance") & (df["approach"] == "llm")].copy()
    subset = subset[subset["reasoning"].str.len() > 0]
    if subset.empty:
        print("No LLM compliance rows with reasoning to score with RAGAS.")
        return pd.DataFrame()

    # Reuse Groq as the RAGAS judge LLM (avoids needing a separate OpenAI key)
    judge_llm = LangchainLLMWrapper(
        ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=groq_api_key or os.environ.get("GROQ_API_KEY"),
        )
    )

    samples = []
    for _, row in subset.iterrows():
        samples.append(
            SingleTurnSample(
                user_input="Was there a compliance violation, and why?",
                response=row["reasoning"],
                retrieved_contexts=[row["transcript"]],
            )
        )

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(dataset, metrics=[Faithfulness()], llm=judge_llm)
    scored = result.to_pandas()
    scored["call_id"] = subset["call_id"].values
    return scored[["call_id", "faithfulness"]]


# ----------------------------------------------------------------------
# 5. Report generation
# ----------------------------------------------------------------------
def write_markdown_report(matrix_df: pd.DataFrame, ragas_df: pd.DataFrame, out_path: str):
    lines = ["# Detection Approach Comparison Report\n"]
    lines.append("## Classification metrics (accuracy / precision / recall / F1)\n")
    lines.append(matrix_df.to_markdown(index=False))
    lines.append("\n\n**Confusion matrix legend:** tp = correctly flagged, "
                  "fp = false alarm, tn = correctly cleared, fn = missed violation.\n")

    if not ragas_df.empty:
        lines.append("\n## RAGAS Faithfulness (LLM compliance reasoning only)\n")
        lines.append("Score 0-1: how well the LLM's stated reasoning is "
                      "actually supported by the transcript (1 = fully grounded, "
                      "0 = hallucinated).\n")
        lines.append(ragas_df.to_markdown(index=False))
        lines.append(f"\n**Average faithfulness:** {ragas_df['faithfulness'].mean():.3f}\n")

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"✅ Report written to {out_path}")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls_dir", required=True)
    parser.add_argument("--ground_truth", required=True)
    parser.add_argument("--tasks", nargs="+", default=["profanity", "compliance"])
    parser.add_argument("--approaches", nargs="+", default=["rule_based", "ml", "llm"])
    parser.add_argument("--groq_api_key", default=None)
    parser.add_argument("--with_ragas", action="store_true")
    parser.add_argument("--out_dir", default="./eval_output")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    gt = load_ground_truth(args.ground_truth)
    df = run_all(gt, args.calls_dir, args.tasks, args.approaches, args.groq_api_key)

    if df.empty:
        print("No results generated — check your ground truth / calls_dir paths.")
        return

    df.to_csv(f"{args.out_dir}/report_raw.csv", index=False)
    matrix_df = build_comparison_matrix(df)


    print("\n===== DEBUG =====")
    print(df.dtypes)
    print("\nCompliance predictions:")
    print(df[df["task"] == "compliance"][
        ["approach", "call_id", "gt_violation", "pred_violation"]
    ].to_string(index=False))


    matrix_df.to_csv(f"{args.out_dir}/comparison_matrix.csv", index=False)

    ragas_df = pd.DataFrame()
    if args.with_ragas and "llm" in args.approaches and "compliance" in args.tasks:
        try:
            ragas_df = run_ragas_faithfulness(df, args.groq_api_key)
            if not ragas_df.empty:
                ragas_df.to_csv(f"{args.out_dir}/ragas_faithfulness.csv", index=False)
        except Exception as e:
            print(f"⚠️ RAGAS scoring failed, continuing without it: {e}")

    write_markdown_report(matrix_df, ragas_df, f"{args.out_dir}/report.md")


if __name__ == "__main__":
    main()
