"""Build the ordered R2E-Gym Lite dev_100pr_v1 index used by the waterlevel example."""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing the original parquet shards")
    parser.add_argument("output", type=Path, help="New task index (.jsonl)")
    args = parser.parse_args()
    columns = ["repo_name", "commit_hash", "prompt", "problem_statement", "expected_output_json", "modified_files"]
    tasks = {}
    for path in sorted(args.data_dir.glob("dev_100pr_v1-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for row in batch.to_pylist():
                key = row["repo_name"], row["commit_hash"]
                if key in tasks:
                    parser.error(f"duplicate task {key}")
                if not all(key) or not row["prompt"] or not row["problem_statement"]:
                    parser.error(f"missing task identity, prompt or target for {key}")
                row["task_text"] = row.pop("problem_statement")
                if isinstance(row["modified_files"], str):
                    row["modified_files"] = json.loads(row["modified_files"])
                tasks[key] = row
    by_repo = Counter(repo for repo, _ in tasks)
    if len(by_repo) != 10 or set(by_repo.values()) != {100}:
        parser.error(f"expected 100 distinct tasks from each of ten repositories, found {dict(by_repo)}")
    with args.output.open("x", encoding="utf-8") as stream:
        for key in sorted(tasks):
            stream.write(json.dumps(tasks[key], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
