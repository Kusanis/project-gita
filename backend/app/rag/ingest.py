"""Load each corpus and split it into overlapping chunks."""

from __future__ import annotations

import hashlib
import logging
import re
import warnings
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SADHGURU_PRINTABLE_PDF = "sadhguru_mahabharat_article_collection_printable.pdf"
GITA_PDF = "god-talks-with-arjuna_-the-bhagavad-gita-pdfdrive.com-.pdf"

_ROMAN_CHAPTER = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
    "XVI": 16,
    "XVII": 17,
    "XVIII": 18,
}
_CHAPTER_HEADER = re.compile(
    r"^Chapter\s+(XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b",
    flags=re.IGNORECASE,
)
_VERSE_FLAT = re.compile(r"\bV\s+ERSE\s+", flags=re.IGNORECASE)
_VERSE_SPLIT = re.compile(r"(?=VERSE\s+\d+\b)", flags=re.IGNORECASE)
_VERSE_HEAD = re.compile(r"^VERSE\s+(\d+)\b", flags=re.IGNORECASE)

_PAGE_NUMBER_LINE = re.compile(r"^\d{1,3}$")
_TOC_DOT_LINE = re.compile(r"\.{4,}|…{3,}|(?:\.\s){6,}")
_DECORATIVE_LINE = re.compile(r"^[\W_]+$", re.UNICODE)
_SOFT_HYPHEN_LINE = re.compile(r"^(.*?)(\S+)\s*-\s*$")
_SPACED_ASCII_HYPHEN = re.compile(r"([A-Za-z]+)\s+-\s*([a-z]{2,})")
_HEADING_WRAP = re.compile(
    r"\b(the|a|an|of|and|to|for|with|from|in|on|or|but)$",
    flags=re.IGNORECASE,
)
_EPISODE_SPLIT = re.compile(
    r"(?=Mahabhar\s*at\s+Episode\s+\d+\s*:)",
    flags=re.IGNORECASE,
)
_EPISODE_HEADER = re.compile(
    r"^Mahabhar\s*at\s+Episode\s+(\d+)\s*:\s*(.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_EPISODE_LINE = re.compile(
    r"^Mahabhar\s*at\s+Episode\s+(\d+)\s*:?\s*(.*)$",
    flags=re.IGNORECASE,
)
_QA_SPLIT = re.compile(
    r"(?=(?:^|\n)(?:Questioner|Question|Sadhguru)\s*:)",
    flags=re.IGNORECASE,
)


class CorpusReadError(RuntimeError):
    """Raised when the source text cannot be loaded."""


def _extract_text_from_pdf(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            parts.append(cleaned)
    return "\n\n".join(parts)


def _extract_text_from_epub(epub_path: Path) -> str:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(str(epub_path))
    parts: list[str] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_body_content(), "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _is_toc_page(text: str) -> bool:
    lowered = text.lower()
    if "table of contents" in lowered:
        return True
    dotted = sum(1 for line in text.splitlines() if _TOC_DOT_LINE.search(line))
    return dotted >= 8


def _is_skippable_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _PAGE_NUMBER_LINE.fullmatch(stripped):
        return True
    if _TOC_DOT_LINE.search(stripped):
        return True
    if _DECORATIVE_LINE.fullmatch(stripped) and len(stripped) < 24:
        return True
    return False


def _merge_hyphen_break(previous: str, nxt: str) -> str:
    match = _SOFT_HYPHEN_LINE.match(previous.rstrip())
    if not match:
        return f"{previous} {nxt}".strip()

    prefix, last_token = match.group(1), match.group(2)
    remainder = nxt.lstrip()
    if not remainder:
        return f"{prefix}{last_token}"

    first, _, rest = remainder.partition(" ")
    # Word often splits "asceticism" as "ascet i-" / "cism". Only glue a
    # single leftover letter; two-letter tails are normal hyphenation.
    if len(last_token) == 1:
        head, _, word = prefix.rstrip().rpartition(" ")
        glued = f"{word}{last_token}{first}"
        joined = f"{head} {glued}".strip() if head else glued
    else:
        joined = f"{prefix}{last_token}{first}"

    if rest:
        return f"{joined} {rest}".strip()
    return joined.strip()


def _looks_like_heading(line: str) -> bool:
    text = line.strip()
    if not text or len(text) > 92:
        return False
    if _EPISODE_LINE.match(text) or text.lower().startswith(("preface:", "question:", "questioner:")):
        return True
    if text.endswith((",", ";", ".", "?", "!")):
        return False
    if not text[0].isalpha() or text[0].islower():
        return False
    words = re.findall(r"[A-Za-z']+", text)
    if not words or len(words) > 14:
        return False
    small = {"of", "and", "the", "a", "an", "to", "or", "vs", "vs."}
    titled = sum(1 for word in words if word[0].isupper() or word.lower() in small)
    return titled >= max(1, len(words) - 1)


def _physical_lines(lines: list[str]) -> list[str]:
    """Merge hyphenated wraps, keep other line breaks for heading detection."""
    merged: list[str] = []
    for raw in lines:
        line = raw.strip()
        if _is_skippable_line(line):
            continue
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue
        if merged and merged[-1] and _SOFT_HYPHEN_LINE.match(merged[-1]):
            merged[-1] = _merge_hyphen_break(merged[-1], line)
        else:
            merged.append(line)
    return merged


def _join_wrapped_lines(lines: list[str]) -> str:
    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        paragraphs.append(" ".join(buffer))
        buffer.clear()

    def buffer_is_heading() -> bool:
        return bool(buffer) and _looks_like_heading(" ".join(buffer))

    for line in _physical_lines(lines):
        if not line:
            flush()
            continue
        if _looks_like_heading(line):
            if buffer and (buffer[-1].endswith(":") or _HEADING_WRAP.search(buffer[-1])):
                buffer.append(line)
            else:
                flush()
                buffer.append(line)
            continue
        if buffer_is_heading() and not (
            buffer[-1].endswith(":") or _HEADING_WRAP.search(buffer[-1])
        ):
            flush()
        buffer.append(line)
    flush()

    text = "\n\n".join(paragraphs)
    text = re.sub(r"\bM\s+AHABHARAT\b", "MAHABHARAT", text)
    text = _SPACED_ASCII_HYPHEN.sub(r"\1-\2", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_sadhguru_printable_pdf(pdf_path: Path) -> str:
    """Rebuild the Word-print PDF as article prose, not a flattened page dump.

    Printable layout traits:
    - 91 pages from Acrobat PDFMaker for Word
    - line-end hyphenation ("writ- / ten") and occasional intra-word spaces
    - episode articles with Title-Case subheads and Q&A blocks
    - a dotted Table of Contents on the last two pages
    """
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        if _is_toc_page(raw):
            continue
        rebuilt = _join_wrapped_lines(raw.splitlines())
        if rebuilt:
            pages.append(rebuilt)
    return "\n\n".join(pages)


def _normalize_episode_header(text: str) -> str:
    return re.sub(r"Mahabhar\s+at", "Mahabharat", text, flags=re.IGNORECASE)


def _article_title(block: str) -> tuple[int | None, str]:
    first = block.strip().split("\n\n", 1)[0].strip()
    match = _EPISODE_HEADER.match(first)
    if match:
        number = int(match.group(1))
        rest = " ".join(match.group(2).split())
        title = f"Mahabharat Episode {number}"
        if rest:
            title = f"{title}: {rest[:160]}"
        return number, title
    if first.lower().startswith("preface"):
        return None, first.split("\n", 1)[0][:120]
    return None, first[:80] or "Preface"


def _split_sadhguru_articles(raw_text: str) -> list[dict[str, str | int | None]]:
    text = _normalize_episode_header(raw_text)
    parts = [part.strip() for part in _EPISODE_SPLIT.split(text) if part.strip()]
    articles: list[dict[str, str | int | None]] = []
    for part in parts:
        number, title = _article_title(part)
        articles.append({"title": title, "episode": number, "text": part})
    return articles


def load_raw_text(source_path: Path | None = None) -> str:
    path = Path(source_path or settings.source_file)
    if not path.exists():
        raise CorpusReadError(
            f"Source file not found at '{path}'. Place the corpus file in the project root."
        )

    try:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            if path.name.lower() == SADHGURU_PRINTABLE_PDF:
                raw_text = _extract_sadhguru_printable_pdf(path)
            else:
                raw_text = _extract_text_from_pdf(path)
        elif suffix == ".epub":
            raw_text = _extract_text_from_epub(path)
        else:
            raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusReadError(f"Could not read source file '{path}': {exc}") from exc

    if not raw_text.strip():
        raise CorpusReadError(f"Source file '{path}' is empty.")

    return raw_text


def _child_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.child_chunk_size,
        chunk_overlap=settings.child_chunk_overlap,
        separators=[
            "\n\nQuestion:",
            "\n\nQuestioner:",
            "\n\nSadhguru:",
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )


def _parent_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.parent_chunk_size,
        chunk_overlap=settings.parent_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def source_fingerprint(source_path: Path) -> str:
    """Cheap identity for the indexed snapshot: size, mtime, and chunker version."""
    path = Path(source_path)
    stat = path.stat()
    payload = "|".join(
        [
            settings.index_version,
            path.name,
            str(stat.st_size),
            str(stat.st_mtime_ns),
            str(settings.child_chunk_size),
            str(settings.child_chunk_overlap),
            str(settings.parent_chunk_size),
            str(settings.parent_chunk_overlap),
            settings.embedding_model,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _episode_value(episode: int | None) -> int:
    return int(episode) if episode is not None else -1


def _chapter_value(chapter: int | None) -> int:
    return int(chapter) if chapter is not None and chapter > 0 else -1


def _verse_value(verse: int | None) -> int:
    return int(verse) if verse is not None and verse > 0 else -1


def normalize_gita_verse_headers(text: str) -> str:
    """PDFMaker splits VERSE as V / ERSE; flatten that back to VERSE N."""
    return _VERSE_FLAT.sub("VERSE ", text)


def split_gita_verse_blocks(text: str) -> list[tuple[int | None, str]]:
    """Split a chapter into verse blocks. Repeated running headers stay in the same verse."""
    normalized = normalize_gita_verse_headers(text).strip()
    if not normalized:
        return []
    if not _VERSE_SPLIT.search(normalized):
        return [(None, normalized)]
    raw_blocks: list[tuple[int | None, str]] = []
    for part in _VERSE_SPLIT.split(normalized):
        piece = part.strip()
        if not piece:
            continue
        match = _VERSE_HEAD.match(piece)
        raw_blocks.append((int(match.group(1)) if match else None, piece))
    merged: list[tuple[int | None, str]] = []
    last_verse: int | None = None
    for verse, body in raw_blocks:
        if verse is None:
            if merged and merged[-1][0] is None:
                merged[-1] = (None, f"{merged[-1][1]}\n\n{body}")
            else:
                merged.append((None, body))
            continue
        if last_verse is None or verse == last_verse:
            if merged and merged[-1][0] == verse:
                merged[-1] = (verse, f"{merged[-1][1]}\n\n{body}")
            else:
                merged.append((verse, body))
            last_verse = verse
            continue
        if verse > last_verse:
            merged.append((verse, body))
            last_verse = verse
            continue
        # Backward number (running header or a cross-reference): keep with the current verse.
        prev_verse, prev_body = merged[-1]
        merged[-1] = (prev_verse, f"{prev_body}\n\n{body}")
    return merged


def parse_gita_chapter_header(text: str) -> int | None:
    """Return 1–18 if the page starts with a Gita running header like 'Chapter II'."""
    if not text or not text.strip():
        return None
    first = text.strip().splitlines()[0].replace("\t", " ").strip()
    match = _CHAPTER_HEADER.match(first)
    if not match:
        return None
    return _ROMAN_CHAPTER.get(match.group(1).upper())


def gita_articles_from_pages(pages: list[str]) -> list[dict[str, str | int | None]]:
    """Group flattened page text by the running Chapter I–XVIII header."""
    buckets: dict[int, list[str]] = {}
    order: list[int] = []
    current = 0
    for raw in pages:
        cleaned = " ".join((raw or "").split())
        if not cleaned:
            continue
        header = parse_gita_chapter_header(raw) or parse_gita_chapter_header(cleaned)
        if header is not None:
            current = header
        if current not in buckets:
            buckets[current] = []
            order.append(current)
        buckets[current].append(cleaned)
    articles: list[dict[str, str | int | None]] = []
    for number in order:
        text = "\n\n".join(buckets[number]).strip()
        if not text:
            continue
        if number == 0:
            articles.append({"title": "Preface", "episode": None, "chapter": None, "verse": None, "text": text})
            continue
        verse_blocks = split_gita_verse_blocks(text)
        if len(verse_blocks) == 1 and verse_blocks[0][0] is None:
            articles.append(
                {
                    "title": f"Chapter {number}",
                    "episode": None,
                    "chapter": number,
                    "verse": None,
                    "text": verse_blocks[0][1],
                }
            )
            continue
        for verse, body in verse_blocks:
            if verse is None:
                title = f"Chapter {number} introduction"
            else:
                title = f"Bhagavad Gita {number}:{verse}"
            articles.append(
                {"title": title, "episode": None, "chapter": number, "verse": verse, "text": body}
            )
    return articles


def _split_gita_articles(pdf_path: Path) -> list[dict[str, str | int | None]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    articles = gita_articles_from_pages(pages)
    logger.info("Split Gita PDF into %s section(s).", len(articles))
    return articles


def _pack_blocks(blocks: list[str], max_size: int) -> list[str]:
    packed: list[str] = []
    buffer = ""
    for block in blocks:
        piece = block.strip()
        if not piece:
            continue
        if not buffer:
            buffer = piece
        elif len(buffer) + 2 + len(piece) <= max_size:
            buffer = f"{buffer}\n\n{piece}"
        else:
            packed.append(buffer)
            buffer = piece
    if buffer:
        packed.append(buffer)
    return packed


def split_discourse_blocks(text: str) -> list[str]:
    """Keep Question/Sadhguru turns together, then pack up to the child chunk size."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = [part.strip() for part in _QA_SPLIT.split(stripped) if part.strip()]
    if len(parts) <= 1:
        return [stripped]
    return _pack_blocks(parts, settings.child_chunk_size)


def _children_from_parent(
    parent_id: str,
    parent_text: str,
    article: str,
    episode: int | None,
    source: str,
    chapter: int | None = None,
    verse: int | None = None,
) -> list[Document]:
    base = {
        "source": source,
        "article": article,
        "episode": _episode_value(episode),
        "chapter": _chapter_value(chapter),
        "verse": _verse_value(verse),
        "parent_id": parent_id,
        "doc_kind": "child",
    }
    docs: list[Document] = []
    splitter = _child_splitter()
    for block in split_discourse_blocks(parent_text):
        if len(block) <= settings.child_chunk_size:
            docs.append(Document(page_content=block, metadata=dict(base)))
        else:
            docs.extend(splitter.create_documents(texts=[block], metadatas=[dict(base)]))
    for index, doc in enumerate(docs):
        doc.metadata["chunk_index"] = index
    return docs


def _parent_windows(text: str, prefix: str) -> list[tuple[str, str]]:
    if len(text) <= settings.parent_chunk_size:
        return [(prefix, text)]
    windows = _parent_splitter().split_text(text)
    return [(f"{prefix}-w{index}", window) for index, window in enumerate(windows)]


def _build_parent_child(
    articles: list[dict[str, str | int | None]],
    source_path: Path,
) -> tuple[list[Document], dict[str, dict]]:
    parents: dict[str, dict] = {}
    children: list[Document] = []
    source = str(source_path)
    for article in articles:
        title = str(article["title"] or "Untitled")
        episode = article["episode"] if isinstance(article["episode"], int) else None
        chapter = article["chapter"] if isinstance(article.get("chapter"), int) else None
        verse = article["verse"] if isinstance(article.get("verse"), int) else None
        text = str(article["text"])
        if episode is not None:
            slug = f"ep-{episode}"
        elif chapter is not None and verse is not None:
            slug = f"ch-{chapter}-v-{verse}"
        elif chapter is not None:
            slug = f"ch-{chapter}"
        else:
            slug = "ep-preface"
        n = 2
        base_slug = slug
        while slug in parents or any(key.startswith(f"{slug}-w") for key in parents):
            slug = f"{base_slug}-b{n}"
            n += 1
        for parent_id, window in _parent_windows(text, slug):
            parents[parent_id] = {
                "title": title,
                "episode": _episode_value(episode),
                "chapter": _chapter_value(chapter),
                "verse": _verse_value(verse),
                "text": window,
            }
            children.extend(
                _children_from_parent(
                    parent_id,
                    window,
                    title,
                    episode,
                    source,
                    chapter=chapter,
                    verse=verse,
                )
            )
    return children, parents


def chunk_corpus(raw_text: str, source_path: Path | None = None) -> list[Document]:
    path = Path(source_path or settings.source_file)
    children, _parents = _build_parent_child(
        [{"title": path.stem, "episode": None, "text": raw_text}],
        path,
    )
    return children


def load_corpus_bundle(source_path: Path | None = None) -> tuple[list[Document], dict[str, dict]]:
    """Return child chunks for embedding plus parent texts for expansion."""
    path = Path(source_path or settings.source_file)
    if path.name.lower() == SADHGURU_PRINTABLE_PDF:
        articles = _split_sadhguru_articles(load_raw_text(path))
    elif path.name.lower() == GITA_PDF:
        articles = _split_gita_articles(path)
    else:
        articles = [{"title": path.stem, "episode": None, "chapter": None, "text": load_raw_text(path)}]
    children, parents = _build_parent_child(articles, path)
    logger.info(
        "Split %s into %s parent(s) and %s child chunk(s).",
        path.name,
        len(parents),
        len(children),
    )
    return children, parents


def load_corpus_documents(source_path: Path | None = None) -> list[Document]:
    children, _parents = load_corpus_bundle(source_path)
    return children
