"""Offline retrieval eval: episode/chapter coverage on golden.jsonl (no answer generation)."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from eval.scoring import judge_row  # noqa: E402
from app.rag.chain import RAGPipeline  # noqa: E402
from app.rag.corpus import CORPORA  # noqa: E402


def main() -> int:
    golden = Path(__file__).with_name("golden.jsonl")
    rows = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    pipelines: dict[str, RAGPipeline] = {}
    hits = 0
    judged = 0
    by_slice: dict[str, list[bool]] = defaultdict(list)
    fetch_seconds: list[float] = []
    for row in rows:
        corpus_id = row["corpus"]
        if corpus_id not in pipelines:
            pipelines[corpus_id] = RAGPipeline(CORPORA[corpus_id])
        started = time.perf_counter()
        docs, plan = pipelines[corpus_id].retrieve(row["question"])
        fetch_seconds.append(time.perf_counter() - started)
        row_judged, ok, detail = judge_row(row, docs)
        if row_judged:
            judged += 1
            hits += int(ok)
            by_slice[str(row.get("slice") or "other")].append(ok)
        queries = ",".join(plan.queries)
        print(
            f"{row['id']}\t{'HIT' if ok else 'MISS'}\t"
            f"queries={queries}\t"
            f"plan_ep={plan.episode_hints}\tplan_ch={getattr(plan, 'chapter_hints', [])}\t"
            f"got_ep={detail['got_episodes']}\tgot_ch={detail['got_chapters']}\t"
            f"need_ep={row.get('expected_episodes') or []}\tneed_ch={row.get('expected_chapters') or []}"
        )
    if judged:
        print(f"coverage_hit_rate\t{hits}/{judged}\t{hits / judged:.3f}")
    for slice_name, outcomes in sorted(by_slice.items()):
        print(f"slice_{slice_name}\t{sum(outcomes)}/{len(outcomes)}\t{sum(outcomes) / len(outcomes):.3f}")
    if fetch_seconds:
        ordered = sorted(fetch_seconds)
        p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
        print(f"plan_fetch_p95_s\t{p95:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
