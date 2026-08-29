"""Offline groundedness eval: lexical faithfulness and context precision (RAGAS analogues)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from eval.scoring import (  # noqa: E402
    answer_relevancy_score,
    context_precision_score,
    faithfulness_score,
    judge_row,
)
from app.rag.chain import RAGPipeline  # noqa: E402
from app.rag.corpus import CORPORA  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8, help="Max golden rows to generate answers for")
    parser.add_argument("--corpus", choices=sorted(CORPORA), default=None)
    args = parser.parse_args()

    golden = Path(__file__).with_name("golden.jsonl")
    rows = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.corpus:
        rows = [row for row in rows if row["corpus"] == args.corpus]
    rows = rows[: max(args.limit, 0)]

    pipelines: dict[str, RAGPipeline] = {}
    faith: list[float] = []
    precision: list[float] = []
    relevancy: list[float] = []
    coverage_hits = 0
    judged = 0
    for row in rows:
        corpus_id = row["corpus"]
        if corpus_id not in pipelines:
            pipelines[corpus_id] = RAGPipeline(CORPORA[corpus_id])
        pipeline = pipelines[corpus_id]
        answer, sources = pipeline.ask(row["question"])
        docs, _plan = pipeline.retrieve(row["question"])
        row_judged, ok, _detail = judge_row(row, docs)
        f_score = faithfulness_score(answer, sources)
        p_score = context_precision_score(row["question"], sources)
        r_score = answer_relevancy_score(row["question"], answer)
        faith.append(f_score)
        precision.append(p_score)
        relevancy.append(r_score)
        if row_judged:
            judged += 1
            coverage_hits += int(ok)
        print(
            f"{row['id']}\tfaith={f_score:.3f}\tctx_p={p_score:.3f}\trelev={r_score:.3f}\t"
            f"cover={'HIT' if ok else 'MISS'}\tchars={sum(len(s) for s in sources)}"
        )
    if faith:
        n = len(faith)
        print(f"faithfulness_mean\t{sum(faith) / n:.3f}")
        print(f"context_precision_mean\t{sum(precision) / n:.3f}")
        print(f"answer_relevancy_mean\t{sum(relevancy) / n:.3f}")
    if judged:
        print(f"coverage_hit_rate\t{coverage_hits}/{judged}\t{coverage_hits / judged:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
