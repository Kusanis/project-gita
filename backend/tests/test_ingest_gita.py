from app.rag.ingest import (
    gita_articles_from_pages,
    normalize_gita_verse_headers,
    parse_gita_chapter_header,
    split_discourse_blocks,
    split_gita_verse_blocks,
)


def test_parse_gita_chapter_header_from_running_title():
    assert parse_gita_chapter_header("Chapter\tII\nSankhya Yoga") == 2
    assert parse_gita_chapter_header("Chapter XVIII:76–78 is a quote") == 18
    assert parse_gita_chapter_header("In Chapter I of the Gita") is None


def test_normalize_and_split_pdf_verse_headers():
    raw = "V ERSE 2 The Blessed Lord said: In such a critical moment, whence comes this despondency?"
    assert "VERSE 2" in normalize_gita_verse_headers(raw)
    blocks = split_gita_verse_blocks(
        "Chapter opening. V ERSE 2 The Blessed Lord said: despondency. V ERSE 3 Do not yield to unmanliness."
    )
    numbers = [verse for verse, _body in blocks if verse is not None]
    assert numbers == [2, 3]
    two = next(body for verse, body in blocks if verse == 2)
    assert "despondency" in two
    assert "unmanliness" not in two


def test_repeated_verse_running_header_merges():
    blocks = split_gita_verse_blocks(
        "V ERSE 8 First translation. V ERSE 8 Same verse more commentary. V ERSE 9 Next verse."
    )
    numbers = [verse for verse, _body in blocks if verse is not None]
    assert numbers == [8, 9]
    eight = next(body for verse, body in blocks if verse == 8)
    assert "First translation" in eight
    assert "more commentary" in eight
    assert "Next verse" not in eight


def test_gita_articles_split_verses_when_headers_present():
    pages = [
        "Chapter II\nSankhya Yoga\nV\nERSE\t2\nThe Blessed Lord said:\nWhence comes this despondency?",
        "Chapter II\nV\nERSE\t3\nDo not yield to unmanliness, O Arjuna.",
    ]
    articles = gita_articles_from_pages(pages)
    verses = {item["verse"]: item for item in articles if item.get("verse")}
    assert 2 in verses and 3 in verses
    assert verses[2]["title"] == "Bhagavad Gita 2:2"
    assert "despondency" in str(verses[2]["text"])
    assert verses[2]["chapter"] == 2


def test_gita_articles_group_pages_by_running_header():
    pages = [
        "Preface material about the author.",
        "Chapter I\nTHE DESPONDENCY OF ARJUNA\nArjuna will not fight.",
        "Chapter I\nHe drops his bow on the battlefield.",
        "Chapter II\nSankhya-Yoga\nAction without attachment.",
    ]
    articles = gita_articles_from_pages(pages)
    by_title = {item["title"]: item for item in articles}
    assert "Preface" in by_title
    assert by_title["Chapter 1"]["chapter"] == 1
    assert "will not fight" in str(by_title["Chapter 1"]["text"])
    assert "drops his bow" in str(by_title["Chapter 1"]["text"])
    assert by_title["Chapter 2"]["chapter"] == 2
    assert "attachment" in str(by_title["Chapter 2"]["text"])


def test_split_discourse_blocks_keeps_yaksha_questions():
    text = (
        "Yudhishthira stood before the lake.\n"
        "Question: What must be controlled?\nThe mind.\n"
        "Question: What is the highest dharma?\nCompassion."
    )
    blocks = split_discourse_blocks(text)
    assert any("What must be controlled" in block for block in blocks)
    assert any("highest dharma" in block for block in blocks)
    joined = "\n".join(blocks)
    assert joined.index("must be controlled") < joined.index("highest dharma")


def test_split_discourse_blocks_no_markers_stays_one():
    text = "Bhishma took the terrible vow of celibacy and became Devavrata."
    assert split_discourse_blocks(text) == [text]
