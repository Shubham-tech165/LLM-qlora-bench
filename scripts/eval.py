import argparse
import json
import re
from pathlib import Path
from statistics import median


def load_eval_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip_sql_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def normalize_sql(sql: str) -> str:
    cleaned = strip_sql_fences(sql).lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.rstrip(";").strip()


def score_prediction(prediction: str, target: str) -> dict:
    cleaned_pred = strip_sql_fences(prediction)
    non_empty = len(cleaned_pred) > 0
    exact_match = normalize_sql(prediction) == normalize_sql(target)
    return {
        "non_empty": non_empty,
        "exact_match": exact_match,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int((len(ordered) - 1) * pct)
    return round(ordered[idx], 4)


def summarize_results(
    run_name: str,
    scores: list[dict],
    latencies_s: list[float] | None = None,
) -> dict:
    total = len(scores)
    non_empty_rate = sum(1 for s in scores if s["non_empty"]) / total if total else 0.0
    exact_match_rate = sum(1 for s in scores if s["exact_match"]) / total if total else 0.0
    latencies = latencies_s or []

    return {
        "run_name": run_name,
        "num_examples": total,
        "non_empty_rate": round(non_empty_rate, 4),
        "exact_match_rate": round(exact_match_rate, 4),
        "latency_p50_s": round(median(latencies), 4) if latencies else 0.0,
        "latency_p95_s": percentile(latencies, 0.95),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="data/eval.jsonl")
    parser.add_argument("--run-name", default="dry_run_oracle")
    parser.add_argument("--out-file", default="results/dry_run_oracle.json")
    args = parser.parse_args()

    rows = load_eval_rows(Path(args.eval_file))
    scores = []
    for row in rows:
        messages = row.get("messages", [])
        target = messages[-1]["content"] if messages else ""
        # Dry run uses target as a placeholder prediction until model inference is wired up
        scores.append(score_prediction(target, target))

    summary = summarize_results(args.run_name, scores)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
