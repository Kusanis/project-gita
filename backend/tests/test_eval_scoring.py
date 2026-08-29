from types import SimpleNamespace

from eval.scoring import axis_hit, judge_row, metadata_ints


def test_axis_hit_any_versus_all():
    assert axis_hit([7, 39], [7], require_all=False) is True
    assert axis_hit([7, 39], [7], require_all=True) is False
    assert axis_hit([7, 39], [7, 39, 1], require_all=True) is True
    assert axis_hit([], [1], require_all=False) is None


def test_judge_row_multipart_needs_every_episode():
    docs = [
        SimpleNamespace(metadata={"episode": 7, "chapter": -1}),
        SimpleNamespace(metadata={"episode": 39, "chapter": -1}),
    ]
    row = {"slice": "multi-part", "expected_episodes": [7, 39], "expected_chapters": []}
    judged, ok, detail = judge_row(row, docs)
    assert judged and ok
    assert detail["got_episodes"] == [7, 39]

    judged, ok, _detail = judge_row(row, docs[:1])
    assert judged and not ok


def test_judge_row_gita_chapters_count():
    docs = [SimpleNamespace(metadata={"episode": -1, "chapter": 1})]
    row = {"slice": "factual", "expected_episodes": [], "expected_chapters": [1]}
    judged, ok, detail = judge_row(row, docs)
    assert judged and ok
    assert detail["got_chapters"] == [1]


def test_metadata_ints_skips_missing():
    docs = [
        SimpleNamespace(metadata={"episode": -1, "chapter": 0}),
        SimpleNamespace(metadata={"episode": 31, "chapter": -1}),
    ]
    assert metadata_ints(docs, "episode") == [31]
    assert metadata_ints(docs, "chapter") == []


def test_faithfulness_high_when_answer_echoes_context():
    from eval.scoring import context_precision_score, faithfulness_score

    context = "Bhishma took a terrible vow of celibacy so that Satyavati's sons could inherit."
    answer = "Bhishma took a terrible vow of celibacy for Satyavati's sons."
    assert faithfulness_score(answer, [context]) >= 0.7
    assert context_precision_score("Why did Bhishma take his vow?", [context]) >= 0.12


def test_faithfulness_low_when_answer_is_unsupported():
    from eval.scoring import faithfulness_score

    score = faithfulness_score(
        "The capital of France is Paris and the moon is made of cheese.",
        ["Bhishma took a vow of celibacy on the banks of the Ganga."],
    )
    assert score < 0.4

