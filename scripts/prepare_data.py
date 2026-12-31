import argparse
import json
import random
from pathlib import Path
from datasets import load_dataset


def normalize_row(row: dict) -> dict | None:
    prompt = row.get("sentence") or row.get("question") or row.get("input") or row.get("text")
    target = row.get("sql") or row.get("query") or row.get("output") or row.get("answer")
    if not prompt or not target:
        return None

    return {
        "messages": [
            {
                "role": "system",
                "content": "Translate the natural-language request into a valid SQL query. Return SQL only.",
            },
            {"role": "user", "content": str(prompt).strip()},
            {"role": "assistant", "content": str(target).strip()},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-rows", type=int, default=1000)
    parser.add_argument("--eval-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    ds = load_dataset(args.dataset, split=args.split)
    rows = []
    for item in ds:
        normalized = normalize_row(item)
        if normalized is not None:
            rows.append(normalized)
        if len(rows) >= args.max_rows:
            break

    if len(rows) <= args.eval_size:
        raise ValueError(f"Only {len(rows)} valid rows; reduce --eval-size or check dataset columns.")

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    eval_rows = rows[: args.eval_size]
    train_rows = rows[args.eval_size :]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename, subset in [("train.jsonl", train_rows), ("eval.jsonl", eval_rows)]:
        with (out_dir / filename).open("w", encoding="utf-8") as f:
            for record in subset:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (out_dir / "sample_eval.jsonl").open("w", encoding="utf-8") as f:
        for record in eval_rows[:5]:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(train_rows)} train and {len(eval_rows)} eval rows to {out_dir}")


if __name__ == "__main__":
    main()
