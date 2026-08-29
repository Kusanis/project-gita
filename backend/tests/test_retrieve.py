from langchain_core.documents import Document

from app.rag.bm25 import BM25Index, tokenize
from app.rag.retrieve import (
    FetchPlan,
    cap_per_parent,
    expand_to_parent,
    hint_boost_order,
    merge_unique,
    rrf_merge,
    reserve_per_query,
    rewrite_question,
    _parse_plan,
)
from app.schemas import ChatTurn


def test_tokenize_is_lowercase_alnum():
    assert tokenize("Sanjeevini, Tara!") == ["sanjeevini", "tara"]


def test_parse_plan_reads_hints_and_skips_long_user_question():
    raw = (
        '{"standalone_question":"dice game Draupadi",'
        '"queries":["dice game Draupadi","Yudhishthira"],'
        '"max_passages":10,"episode_hints":[31],"chapter_hints":[],"must_terms":["dice"]}'
    )
    long_q = "x" * 300
    plan = _parse_plan(raw, long_q)
    assert plan.queries == ["dice game Draupadi", "Yudhishthira"]
    assert plan.max_passages == 10
    assert plan.episode_hints == [31]
    assert plan.must_terms == ["dice"]
    assert plan.standalone_question == "dice game Draupadi"


def test_parse_plan_reads_chapter_hints():
    plan = _parse_plan(
        '{"queries":["karma yoga"],"chapter_hints":[2,3],"must_terms":["karma yoga"]}',
        "What is karma yoga?",
    )
    assert plan.chapter_hints == [2, 3]


def test_parse_plan_keeps_short_question():
    plan = _parse_plan('{"queries":["Karna"]}', "Who is Karna?")
    assert plan.queries[0] == "Who is Karna?"
    assert "Karna" in plan.queries


def test_rewrite_question_adds_last_user_context():
    history = [ChatTurn(role="user", content="Tell me about Bhishma's vow.")]
    rewritten = rewrite_question("What does that say about duty?", history)
    assert "Bhishma" in rewritten
    assert "duty" in rewritten.lower()


def test_rewrite_question_leaves_standalone_alone():
    history = [ChatTurn(role="user", content="Tell me about Bhishma.")]
    assert rewrite_question("Why did Ganga drown Shantanu's sons?", history).startswith("Why did Ganga")


def test_rrf_merge_prefers_overlap():
    a = Document(page_content="alpha", metadata={"parent_id": "p1", "chunk_index": 0})
    b = Document(page_content="beta", metadata={"parent_id": "p2", "chunk_index": 0})
    merged = rrf_merge([[a, b], [a]], limit=2)
    assert merged[0].page_content == "alpha"


def test_reserve_per_query_keeps_one_from_each_list():
    a = Document(page_content="vow", metadata={"parent_id": "ep-7", "chunk_index": 0})
    b = Document(page_content="yaksha", metadata={"parent_id": "ep-39", "chunk_index": 0})
    extra = Document(page_content="more vow", metadata={"parent_id": "ep-7", "chunk_index": 1})
    reserved = reserve_per_query([[a, extra], [b]], min_per=1)
    parents = {doc.metadata["parent_id"] for doc in reserved}
    assert parents == {"ep-7", "ep-39"}


def test_hint_boost_lifts_matching_episode():
    other = Document(page_content="Karna in passing", metadata={"episode": 44, "parent_id": "ep-44"})
    hinted = Document(page_content="the game of dice", metadata={"episode": 31, "parent_id": "ep-31"})
    plan = FetchPlan(queries=["dice"], max_passages=4, episode_hints=[31], must_terms=["dice"])
    ordered = hint_boost_order([other, hinted], plan)
    assert ordered[0].metadata["episode"] == 31


def test_merge_unique_keeps_head_order():
    a = Document(page_content="a", metadata={"parent_id": "p1", "chunk_index": 0})
    b = Document(page_content="b", metadata={"parent_id": "p2", "chunk_index": 0})
    merged = merge_unique([b], [a, b])
    assert [doc.page_content for doc in merged] == ["b", "a"]


def test_bm25_must_terms_promote_phrase_match():
    weak = Document(page_content="Arjuna spoke to Krishna about war", metadata={"parent_id": "a"})
    strong = Document(page_content="Krishna teaches karma yoga and non-attachment", metadata={"parent_id": "b"})
    index = BM25Index([weak, strong])
    hits = index.search("Krishna", k=2, must_terms=["karma yoga"])
    assert hits[0].metadata["parent_id"] == "b"


def test_cap_per_parent_then_fills():
    docs = [
        Document(page_content="a1", metadata={"parent_id": "p1"}),
        Document(page_content="a2", metadata={"parent_id": "p1"}),
        Document(page_content="a3", metadata={"parent_id": "p1"}),
        Document(page_content="b1", metadata={"parent_id": "p2"}),
    ]
    capped = cap_per_parent(docs, limit=3, max_per=2)
    parents = [d.metadata["parent_id"] for d in capped]
    assert parents.count("p1") == 2
    assert "p2" in parents


def test_expand_uses_full_parent_when_short():
    child = Document(
        page_content="Episode 1\n\nTara eloped",
        metadata={"parent_id": "ep-1", "article": "Episode 1"},
    )
    parents = {"ep-1": {"text": "Full article about Tara and Chandra.", "title": "Episode 1"}}
    expanded = expand_to_parent(child, parents)
    assert expanded.page_content.startswith("Full article")


def test_compress_text_keeps_query_sentences():
    from app.rag.compress import compress_text

    filler = "The printers added notes about paper stock and binding. " * 8
    text = (
        f"{filler}"
        "Bhishma took the terrible vow of celibacy before the court. "
        f"{filler}"
        "The closing colophon lists the printer."
    )
    out = compress_text(text, "Bhishma vow", max_chars=280)
    assert "vow" in out.lower()
    assert len(out) < len(text)
    assert len(out) <= 280



def test_rerank_query_lists_uses_each_query(monkeypatch):
    from app.rag import rerank as rerank_mod

    seen: list[str] = []

    def fake_rerank(query, documents, keep):
        seen.append(query)
        return documents[:keep]

    monkeypatch.setattr(rerank_mod, "rerank_documents", fake_rerank)
    a = Document(page_content="vow", metadata={"parent_id": "ep-7", "chunk_index": 0})
    b = Document(page_content="yaksha", metadata={"parent_id": "ep-39", "chunk_index": 0})
    lists = rerank_mod.rerank_query_lists(["Bhishma vow", "Yaksha questions"], [[a], [b]], keep=1)
    assert seen == ["Bhishma vow", "Yaksha questions"]
    assert lists[0][0].page_content == "vow"


def test_bge_query_prompt_only_for_bge_models():
    from app.rag.embeddings import encode_options

    _docs, query_kwargs = encode_options("BAAI/bge-small-en-v1.5")
    assert "prompt" in query_kwargs
    _docs, mini = encode_options("sentence-transformers/all-MiniLM-L6-v2")
    assert "prompt" not in mini

