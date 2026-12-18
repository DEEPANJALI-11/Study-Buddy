"""Study helper for data science and tech topics, with RAG, live sources and three agents.

Knowledge sources, tried in this order:
    1. Your OpenStax textbooks (optional; loaded once with the ingest command)
    2. Wikipedia (live, any topic)
    3. arXiv paper abstracts (live; used for "go deeper" and when Wikipedia has nothing)
If nothing is found, the lesson says so and uses the model's general knowledge.

Your own file (Word .docx, PDF, PowerPoint .pptx, .txt or .md) is a source too: pick "Study from my
own file" in the menu. The agent lists its important topics, teaches them, answers your questions from it, quizzes
you on it, saves notes, and when you go deeper it adds Wikipedia and arXiv.

Study (works even with no textbooks loaded):
    MODEL=llama3.2:3b python agent/study_rag.py
Load a textbook once (optional):
    python agent/study_rag.py ingest "path/to/book.pdf" 1 150
Load a file ahead of time (optional, the menu can also do it):
    python agent/study_rag.py doc "path/to/notes.docx"   (or .pdf, .pptx, .txt, .md)

Three agents, each with its own job (your code decides who runs next):
    Researcher  - finds sources and pulls out the facts
    Teacher     - explains those facts in very simple words
    Quizmaster  - asks a question, checks your answer, shows the correct answer
"""

import datetime
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

try:
    from langchain_chroma import Chroma
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as exc:
    raise SystemExit(
        f"Missing package: {exc}\n"
        "Run: pip install langchain-ollama langchain-chroma langchain-text-splitters pypdf"
    )

from tools import WORKSPACE  # reuse the same workspace folder as the other files

CHAT_MODEL = os.environ.get("MODEL", "llama3.2:3b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
DB_DIR = str(WORKSPACE / "chroma_db")
PROGRESS_FILE = WORKSPACE / "progress.json"
REVIEW_DAYS = [1, 2, 4, 8, 16]  # how many days until a topic is due again, by how well you know it
ROUND_SIZE = 5
WIKI_API = "https://en.wikipedia.org/w/api.php"
ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "study-helper/0.2 (personal learning project; Python urllib)"
RANDOM_TECH = "<random-tech>"
RANDOM_BOOK = "<random-book>"
DOCUMENT = "<document>"
REVISE = "<revise>"

TECH_TOPICS = [
    "Linear regression", "Logistic regression", "Gradient descent", "Overfitting and underfitting",
    "Bias-variance tradeoff", "Cross-validation", "Decision trees", "Random forests", "Gradient boosting",
    "K-means clustering", "Principal component analysis", "Neural networks", "Backpropagation",
    "Convolutional neural networks", "Transformers", "Attention mechanism", "Large language models",
    "Embeddings", "Vector databases", "Retrieval-augmented generation", "Prompt engineering",
    "Fine-tuning", "LoRA", "AI agents", "Agentic AI", "Reinforcement learning", "Tokenization",
    "Hallucination in AI", "Mean, median and mode", "Standard deviation", "Normal distribution",
    "Hypothesis testing", "P-value", "Confidence intervals", "Bayes' theorem",
    "Correlation vs causation", "A/B testing", "Central limit theorem", "Data cleaning",
    "Feature engineering", "Normalization and standardization", "Missing data", "Outlier detection",
    "SQL joins", "Pandas DataFrames", "NumPy arrays", "Data pipelines", "ETL", "Data warehouse",
    "Big O notation", "Recursion", "Hash tables", "APIs and REST", "Git version control",
    "Docker containers", "Precision and recall", "ROC curve and AUC", "Confusion matrix",
    "Time series forecasting", "Dimensionality reduction", "Anomaly detection",
    "Recommendation systems", "Natural language processing", "Computer vision", "MLOps",
]

_cache = {}
_recent = []  # random topics shown lately, to avoid repeats


# ---------------------------------------------------------------- LangChain parts

def get_store(name="textbooks"):
    """A vector database (Chroma) saved on disk. 'textbooks' holds books, 'documents' your Word files."""
    key = "store-" + name
    if key not in _cache:
        _cache[key] = Chroma(
            collection_name=name,
            embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
            persist_directory=DB_DIR,
        )
    return _cache[key]


def get_llm(temperature=0.3):
    key = f"llm-{temperature}"
    if key not in _cache:
        # num_ctx: a bigger reading window, so long excerpts from documents are not cut off
        _cache[key] = ChatOllama(model=CHAT_MODEL, temperature=temperature, num_ctx=8192)
    return _cache[key]


def plain(system, task, temperature=0.3):
    """Ask the model one thing and return clean text. Higher temperature = more varied answers."""
    reply = get_llm(temperature).invoke([("system", system), ("human", task)])
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def ingest(pdf_path, first=1, last=None):
    """Read a textbook PDF, cut it into pieces, and store them in the database."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("Missing pypdf. Run: pip install pypdf")
        return
    path = Path(os.path.expanduser(pdf_path))
    if not path.is_file():
        print(f"Cannot find the file: {path}")
        return
    reader = PdfReader(str(path))
    total = len(reader.pages)
    first = max(first, 1)
    last = min(last or total, total)
    print(f"Reading {path.name}: pages {first}-{last} of {total}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    store = get_store()
    texts, metas, ids = [], [], []
    stored = 0
    page_no = first

    def flush():
        nonlocal stored
        if texts:
            store.add_texts(texts=list(texts), metadatas=list(metas), ids=list(ids))
            stored += len(texts)
            del texts[:], metas[:], ids[:]
            print(f"  stored {stored} pieces (up to page {page_no})", flush=True)

    for page_no in range(first, last + 1):
        text = (reader.pages[page_no - 1].extract_text() or "").strip()
        if len(text) < 200:  # skip blank or picture-only pages
            continue
        for i, chunk in enumerate(splitter.split_text(text)):
            texts.append(chunk)
            metas.append({"book": path.stem, "page": page_no})
            ids.append(f"{path.stem}-p{page_no}-{i}")
        if len(texts) >= 32:
            flush()
    flush()
    _cache.pop("books", None)
    print(f"Done. {stored} pieces processed. Running the same pages again will not create duplicates.")


def has_books():
    if "books" not in _cache:
        _cache["books"] = len(get_store().get(limit=1)["ids"]) > 0
    return _cache["books"]


def search(query, k=4):
    return get_store().similarity_search(query, k=k)


def excerpts_text(docs):
    parts = []
    for d in docs:
        m = d.metadata
        label = m.get("book", "source")
        if m.get("page") is not None:
            label += f", PDF page {m['page']}"
        parts.append(f"[{label}]\n{d.page_content}")
    return "\n\n".join(parts)


def sources_line(docs):
    pages, urls = {}, {}
    for d in docs:
        m = d.metadata
        name = m.get("book", "source")
        pages.setdefault(name, set()).add(m.get("page"))
        if m.get("url"):
            urls[name] = m["url"]
    parts = []
    for name, nums in pages.items():
        shown = ", ".join(str(n) for n in sorted(n for n in nums if n is not None))
        if name in urls:
            parts.append(f"{name} - {urls[name]}")
        elif shown:
            parts.append(f"{name} (PDF page {shown})")
        else:
            parts.append(name)
    return ("Sources: " + "; ".join(parts)) if parts else ""


# ---------------------------------------------------------------- your own Word documents

DOC_COLLECTION = "documents"


def get_doc_store():
    return get_store(DOC_COLLECTION)


def clean_path(text):
    """Turn what Terminal pastes when you drag a file in ('/Users/me/My\\ Notes.docx') into a real path."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    else:
        text = re.sub(r"\\(.)", r"\1", text)
    return os.path.expanduser(text)


def read_docx_sections(path):
    """Read a Word file in order (paragraphs and tables). Returns (sections, auto).

    sections = [(title, text), ...]. Titles come from Heading styles or short bold lines.
    auto is True when the file has no headings, so it was cut into parts that still need names.
    """
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        raise RuntimeError("Missing python-docx. Run: pip install python-docx")
    document = docx.Document(str(path))

    def is_heading(par, text):
        if len(text) > 100:
            return False
        try:
            style = par.style.name or ""
        except Exception:
            style = ""
        if style.startswith("Heading") or style == "Title":
            return True
        runs = [r for r in par.runs if r.text.strip()]
        return bool(runs) and all(r.bold for r in runs) and len(text) <= 80 and not text.endswith((".", ",", ";", ":"))

    raw = []
    current = {"title": "Introduction", "lines": []}
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            par = Paragraph(child, document)
            text = par.text.strip()
            if not text:
                continue
            if is_heading(par, text):
                raw.append(current)
                current = {"title": text, "lines": []}
            else:
                current["lines"].append(text)
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells = []
                for cell in row.cells:
                    value = cell.text.strip().replace("\n", " ")
                    if value and value not in cells:
                        cells.append(value)
                if cells:
                    current["lines"].append(" | ".join(cells))
    raw.append(current)
    return finish_sections(raw)


def finish_sections(raw):
    """Tidy raw sections [{'title', 'lines'}] into (sections, auto), the same way for every file type."""
    # Very short sections (a heading with almost nothing under it) are joined to the next one.
    sections, carry = [], ""
    for sec in raw:
        body = "\n".join(sec["lines"]).strip()
        if not body and sec["title"] == "Introduction" and not sections and not carry:
            continue
        if len(body) + len(carry) < 200:
            carry = "\n".join(x for x in (carry, sec["title"], body) if x)
            continue
        sections.append((sec["title"], "\n".join(x for x in (carry, body) if x)))
        carry = ""
    if carry:
        if sections:
            sections[-1] = (sections[-1][0], sections[-1][1] + "\n" + carry)
        else:
            sections.append(("Document", carry))

    # No headings at all: cut a long text into parts of about 3500 characters.
    if len(sections) < 2:
        whole = "\n".join(text for _, text in sections)
        if len(whole) > 4000:
            parts, part = [], ""
            for line in whole.split("\n"):
                if len(part) + len(line) > 3500 and part:
                    parts.append(part)
                    part = ""
                part += line + "\n"
            if part.strip():
                parts.append(part)
            return [(f"Part {n}", text.strip()) for n, text in enumerate(parts, 1)], True
    return sections, False


SUPPORTED = (".docx", ".pdf", ".pptx", ".txt", ".md", ".markdown")


def read_pdf_sections(path):
    """A PDF: sections follow its bookmarks (table of contents) when it has them, else it is cut into parts."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("Missing pypdf. Run: pip install pypdf")
    reader = PdfReader(str(path))
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception:
            pass
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    if not any(pages):  # pictures only, for example a scanned book
        return [], False
    if len(pages) > 150:
        print(f"This PDF has {len(pages)} pages, so loading may take several minutes.")

    marks = []  # (start page index, title) from the bookmarks, two levels deep at most

    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                if depth < 2:
                    walk(item, depth + 1)
                continue
            try:
                marks.append((reader.get_destination_page_number(item), str(item.title).strip()))
            except Exception:
                pass

    try:
        walk(reader.outline, 1)
    except Exception:
        marks = []
    marks = sorted({(p, t) for p, t in marks if t and 0 <= p < len(pages)})
    if len(marks) < 2:
        return finish_sections([{"title": "Document", "lines": [t for t in pages if t]}])
    raw = []
    if marks[0][0] > 0:
        raw.append({"title": "Introduction", "lines": [t for t in pages[:marks[0][0]] if t]})
    for number, (start, title) in enumerate(marks):
        end = marks[number + 1][0] if number + 1 < len(marks) else len(pages)
        end = max(end, start + 1)
        raw.append({"title": title, "lines": [t for t in pages[start:end] if t]})
    return finish_sections(raw)


def read_pptx_sections(path):
    """A PowerPoint file: slides are read in order, and short slides are grouped into one section."""
    try:
        from pptx import Presentation
    except ImportError:
        raise RuntimeError("Missing python-pptx. Run: pip install python-pptx")
    deck = Presentation(str(path))
    sections, group = [], None
    for number, slide in enumerate(deck.slides, 1):
        title, lines = "", []
        try:
            if slide.shapes.title is not None:
                title = slide.shapes.title.text_frame.text.strip()
        except Exception:
            pass
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                for par in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in par.runs).strip()
                    if text and text != title:
                        lines.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        lines.append(" | ".join(cells))
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
                lines.append("Speaker notes: " + slide.notes_slide.notes_text_frame.text.strip())
        except Exception:
            pass
        if not title and not lines:
            continue
        if group is None:
            group = {"title": title or f"Slide {number}", "titles": [], "first": number, "last": number, "lines": []}
        group["last"] = number
        if title and title not in group["titles"]:
            group["titles"].append(title)
        if title and group["lines"] and title != group["title"]:
            group["lines"].append(title)
        group["lines"].extend(lines)
        if sum(len(x) for x in group["lines"]) >= 500:
            sections.append(group)
            group = None
    if group:
        if sections and sum(len(x) for x in group["lines"]) < 200:
            sections[-1]["lines"].extend(([group["title"]] if group["title"] not in sections[-1]["lines"] else []) + group["lines"])
            sections[-1]["last"] = group["last"]
            sections[-1]["titles"] += [t for t in group["titles"] if t not in sections[-1]["titles"]]
        else:
            sections.append(group)
    out = []
    for sec in sections:
        label = " + ".join(sec["titles"][:3]) or sec["title"]
        if sec["last"] > sec["first"]:
            label += f" (slides {sec['first']}-{sec['last']})"
        out.append((label[:80], "\n".join(sec["lines"])))
    return out, False


def read_text_sections(path):
    """A .txt or .md file. Markdown headings (#) become sections; plain text is cut into parts."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if Path(path).suffix.lower() == ".txt":
        return finish_sections([{"title": "Document", "lines": [l.strip() for l in text.splitlines() if l.strip()]}])
    raw = [{"title": "Introduction", "lines": []}]
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"^\s{0,3}#{1,4}\s+(.*?)\s*#*\s*$", line)
        if heading:
            raw.append({"title": heading.group(1), "lines": []})
        elif line.strip():
            raw[-1]["lines"].append(line.strip())
    if not raw[0]["lines"] and len(raw) > 1:
        raw = raw[1:]
    return finish_sections(raw)


def read_source(path):
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx_sections(path)
    if suffix == ".pdf":
        return read_pdf_sections(path)
    if suffix == ".pptx":
        return read_pptx_sections(path)
    return read_text_sections(path)


def name_part(text, number):
    """Give an unnamed part of a document a short title (used only when a file has no headings)."""
    try:
        title = plain("You name topics.", "Give a short topic title (2 to 5 words) for this passage. "
                      "Reply with ONLY the title.\n\n" + text[:700])
        title = title.strip().strip('"\'*').rstrip(".").split("\n")[0][:60]
    except Exception:
        title = ""
    return title or f"Part {number}"


def ingest_docx(path_text):
    """Read a Word, PDF, PowerPoint, text or Markdown file, cut it into pieces and store them.
    Returns the document's name, or None. (The old name is kept so older commands still work.)"""
    path = Path(clean_path(path_text))
    if not path.is_file():
        print(f"Cannot find the file: {path}")
        return None
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        hint = {".doc": "open it in Word and use Save As > .docx", ".ppt": "open it in PowerPoint and use Save As > .pptx"}
        print("I can read .docx, .pdf, .pptx, .txt and .md files."
              + (f" For a {suffix} file, {hint[suffix]}." if suffix in hint else ""))
        return None
    try:
        sections, auto = read_source(path)
    except PermissionError:
        print("macOS is blocking that folder. Move the file to your Desktop or Documents folder and try again.")
        return None
    except RuntimeError as exc:
        print(exc)
        return None
    except Exception as exc:
        print(f"Could not open that file ({exc}). Is it a real {suffix} file that is not password protected?")
        return None
    if not sections or not any(text.strip() for _, text in sections):
        print("I could not find any readable text in that file."
              + (" If it is a scanned PDF (pictures of pages), it needs text recognition first." if suffix == ".pdf" else ""))
        return None

    name = path.stem
    kind = suffix.lstrip(".")
    store = get_doc_store()
    clash = store.get(where={"doc": name}, include=["metadatas"])["metadatas"] or []
    if clash and clash[0].get("kind", "docx") != kind:  # same name, different file type: keep both
        name = f"{path.stem} ({kind})"
    print(f"Reading {path.name}: {len(sections)} sections")
    old = store.get(where={"doc": name})["ids"]
    if old:  # same file loaded again: replace it instead of duplicating
        store.delete(ids=old)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    texts, metas, ids = [], [], []
    for number, (title, body) in enumerate(sections):
        if auto:
            title = name_part(body, number + 1)
        for i, chunk in enumerate(splitter.split_text(body)):
            texts.append(chunk)
            metas.append({"book": f"{name} - {title}", "doc": name, "section": title, "sec": number, "chunk": i, "kind": kind})
            ids.append(f"{name}-s{number}-c{i}")
    for start in range(0, len(texts), 32):
        store.add_texts(texts=texts[start:start + 32], metadatas=metas[start:start + 32], ids=ids[start:start + 32])
        print(f"  stored {min(start + 32, len(texts))} of {len(texts)} pieces", flush=True)
    print(f'Done. "{name}" is ready to study.')
    return name


def list_documents():
    metas = get_doc_store().get(include=["metadatas"])["metadatas"] or []
    return sorted({m["doc"] for m in metas if m and m.get("doc")})


def doc_outline(doc):
    """The important topics of a document, in reading order: [{'sec': 0, 'title': '...'}, ...]."""
    metas = get_doc_store().get(where={"doc": doc}, include=["metadatas"])["metadatas"] or []
    titles = {m["sec"]: m["section"] for m in metas}
    return [{"sec": number, "title": titles[number]} for number in sorted(titles)]


def doc_chunks(doc, sec, start=0, limit=4):
    """Pieces of one section, in reading order. start/limit let 'go deeper' read the next pieces."""
    got = get_doc_store().get(where={"$and": [{"doc": doc}, {"sec": sec}]}, include=["metadatas", "documents"])
    rows = sorted(zip(got["metadatas"] or [], got["documents"] or []), key=lambda r: r[0].get("chunk", 0))
    return [SimpleNamespace(page_content=text, metadata=meta) for meta, text in rows[start:start + limit]]


def doc_search(query, k, doc):
    return get_doc_store().similarity_search(query, k=k, filter={"doc": doc})


def fit(docs, limit):
    """Keep the pieces within about `limit` characters, so a small model can read them all."""
    kept, used = [], 0
    for d in docs:
        room = limit - used
        if room < 200:
            break
        text = d.page_content[:room]
        kept.append(SimpleNamespace(page_content=text, metadata=d.metadata))
        used += len(text)
    return kept


# ---------------------------------------------------------------- live sources (Wikipedia, arXiv)

def http_get(url, params):
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", "replace")


EXPANDER_SYSTEM = (
    "You help find Wikipedia articles for a learner who studies data science, machine learning, "
    "statistics, programming and computer science. Given a topic, reply with the most likely "
    "Wikipedia article title. When a term is ambiguous, choose its meaning in that field, and "
    "spell out acronyms (for example RAG -> Retrieval-augmented generation; "
    "SVM -> Support vector machine). If the topic is clearly outside tech, keep it as it is. "
    "Reply with ONLY the title."
)


def expand_topic(topic):
    """Researcher step: turn 'RAG' into 'Retrieval-augmented generation' so the search works."""
    try:
        title = plain(EXPANDER_SYSTEM, f"Topic: {topic}")
    except Exception:
        return topic
    title = title.strip().split("\n")[0].strip().strip("\"'*").rstrip(".")
    return title if 0 < len(title) <= 80 else topic


def wiki_titles(query, n):
    data = json.loads(
        http_get(WIKI_API, {"action": "query", "list": "search", "srsearch": query,
                            "srlimit": n, "format": "json"})
    )
    return [hit["title"] for hit in data.get("query", {}).get("search", [])]


def wiki_page(title, full=False):
    """One Wikipedia page as a document, or None (missing, too short, or a disambiguation page)."""
    params = {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
              "titles": title, "format": "json", "formatversion": 2}
    if not full:
        params["exintro"] = 1
    data = json.loads(http_get(WIKI_API, params))
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    name = pages[0].get("title", title)
    text = (pages[0].get("extract") or "").strip()
    if len(text) < 80 or "may refer to" in text[:300]:
        return None
    url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(name.replace(" ", "_"))
    limit = 3500 if full else 1800
    return SimpleNamespace(page_content=text[:limit],
                           metadata={"book": f"Wikipedia: {name}", "page": None, "url": url})


def wiki_docs(queries, deeper=False):
    wanted = 2
    titles = []
    for query in queries:
        for title in wiki_titles(query, wanted):
            if title not in titles:
                titles.append(title)
    docs = []
    for title in titles:
        page = wiki_page(title, full=deeper)
        if page and all(page.metadata["book"] != d.metadata["book"] for d in docs):
            docs.append(page)
        if len(docs) >= wanted:
            break
    return docs


def arxiv_docs(query, n=2):
    """Paper abstracts from arXiv. Its rules: at most one request every 3 seconds."""
    wait = 3 - (time.time() - _cache.get("arxiv_time", 0))
    if wait > 0:
        time.sleep(wait)
    _cache["arxiv_time"] = time.time()
    text = http_get(ARXIV_API, {"search_query": 'all:"%s"' % query.replace('"', ""),
                                "max_results": n, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    docs = []
    for entry in ET.fromstring(text).findall("a:entry", ns):
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
        link = (entry.findtext("a:id", "", ns) or "").strip()
        if title and summary:
            docs.append(SimpleNamespace(page_content=summary[:800],
                                        metadata={"book": f"arXiv paper: {title[:80]}", "page": None, "url": link}))
    return docs


def web_sources(topic, deeper=False, expand=True):
    """Wikipedia (and arXiv for deeper dives). Never raises; prints a note if a site cannot be reached."""
    query = expand_topic(topic) if expand else topic
    docs = []
    try:
        docs = wiki_docs([query, topic] if query != topic else [topic], deeper)
    except Exception as exc:
        print(f"researcher> (could not reach Wikipedia: {exc})")
    if expand and (deeper or not docs):
        try:
            docs += arxiv_docs(query)
        except Exception as exc:
            print(f"researcher> (could not reach arXiv: {exc})")
    return docs


# ---------------------------------------------------------------- the three agents

class Agent:
    """A named specialist: a fixed role (system prompt) plus a run() method."""

    def __init__(self, name, system):
        self.name = name
        self.system = system

    def run(self, task, temperature=0.3):
        return plain(self.system, task, temperature)


RESEARCHER = Agent(
    "researcher",
    "You are a careful research assistant for a learner of data science, machine learning, "
    "statistics, programming and computer science. You get a topic and excerpts from the learner's "
    "own document, textbooks, Wikipedia or arXiv abstracts. Write 5 to 8 short bullet points of facts about the topic using "
    "ONLY the excerpts. Do not add outside facts. If the excerpts do not cover the topic, reply "
    "with exactly: NOT_IN_BOOK",
)

TEACHER = Agent(
    "teacher",
    "You are a friendly teacher of data science and technology for complete beginners. Explain in "
    "very simple everyday words, as if to a curious 12-year-old. Never use jargon; if a technical "
    "word is needed, explain it right away. When a term is ambiguous, use its meaning in data "
    "science, statistics, machine learning or computer science. Use ONLY the notes you are given. "
    "If the notes say NO NOTES, begin with: 'I could not find this in your textbooks, Wikipedia or "
    "arXiv, so this is from general knowledge.' and then teach briefly. Do not invent facts. Do not "
    "ask questions and do not offer menus.\n"
    "When teaching a topic, keep it under about 170 words in this shape:\n"
    "1. In short: one simple sentence.\n"
    "2. Think of it like: one everyday comparison.\n"
    "3. Key points: 3 very short bullets.\n"
    "4. Try it: ONLY for programming, statistics or data topics, one tiny code line or formula "
    "(at most 4 lines). Skip this part otherwise.",
)

QUIZMASTER = Agent(
    "quizmaster",
    "You are a quiz master for complete beginners learning data science and technology. Use ONLY "
    "the notes you are given (if they say NO NOTES, use simple general knowledge). Keep everything "
    "short and in simple words. Follow the exact instruction in each task.",
)


def usable(notes):
    return bool(notes) and not notes.upper().startswith("NOT_IN_BOOK")


def research_document(topic, k, deeper, expand, doc, sec):
    """Researcher for a Word document. First lesson: the document only (Wikipedia if it is not covered).
    Go deeper: the next part of the document, plus textbooks, Wikipedia and arXiv."""
    mine = []
    if sec is not None:
        mine = doc_chunks(doc, sec, 4 if deeper else 0, 4)
    if not mine:
        mine = doc_search(topic, min(k, 5), doc)
    mine = fit(mine, 3600)
    notes = ""
    if mine and not deeper:
        notes = RESEARCHER.run(f"Topic: {topic}\n\nExcerpts from the learner's own document:\n{excerpts_text(mine)}")
        if usable(notes):
            return notes, mine
        print("researcher> That is not in your document, so I will check Wikipedia and arXiv.")
        extra = web_sources(topic, False, expand)
    elif deeper:
        extra = search(topic, 3) if has_books() else []
        extra += web_sources(topic, True, expand)
    else:
        extra = web_sources(topic, False, expand)
    docs = mine + fit(extra, 3400) if deeper else extra
    if not docs:
        return "", []
    notes = RESEARCHER.run(
        f"Topic: {topic}\n\nThe first excerpts come from the learner's own document. Build on them and use "
        f"the later ones for extra depth.\n\nExcerpts:\n{excerpts_text(docs)}"
    )
    if not usable(notes):
        return "", []
    return notes, docs


def research(topic, k=4, deeper=False, expand=True, doc=None, sec=None):
    """Researcher: textbooks first, then Wikipedia and arXiv. Returns (notes, docs).
    With doc set, the learner's own Word document comes first instead."""
    if doc:
        return research_document(topic, k, deeper, expand, doc, sec)
    local_docs, local_notes = [], ""
    if has_books():
        local_docs = search(topic, k)
        if local_docs:
            local_notes = RESEARCHER.run(f"Topic: {topic}\n\nExcerpts:\n{excerpts_text(local_docs)}")
            if usable(local_notes) and not deeper:
                return local_notes, local_docs
    web_docs = web_sources(topic, deeper, expand)
    if usable(local_notes) and not web_docs:
        return local_notes, local_docs
    docs = (local_docs if usable(local_notes) else []) + web_docs
    if not docs:
        return "", []
    notes = RESEARCHER.run(f"Topic: {topic}\n\nExcerpts:\n{excerpts_text(docs)}")
    if not usable(notes):
        return "", []
    return notes, docs


def teach_lesson(topic, notes, deeper=False, previous=""):
    task = f"Topic: {topic}\n\nNotes:\n{notes or 'NO NOTES'}\n\n"
    if deeper:
        task += (
            "The learner already read this lesson:\n" + previous + "\n\n"
            "Now go deeper: add NEW details that were not in that lesson. Same simple style, same shape."
        )
    else:
        task += "Teach this topic."
    return TEACHER.run(task)


def teach_answer(topic, lesson, question, notes):
    task = (
        f"Topic being studied: {topic}\n\n"
        + (f"The lesson the learner just read:\n{lesson}\n\n" if lesson else "")
        + f"Notes about the question:\n{notes or 'NO NOTES'}\n\n"
        f"The learner asks: {question}\n"
        "Answer in simple words, in under 100 words. Use the lesson to understand what the "
        "question refers to (for example 'it' or 'this')."
    )
    return TEACHER.run(task)


QUESTION_STYLES = [
    "a simple 'what is' or definition question",
    "a 'why does it matter' question",
    "a real-world example question (where would you see or use this?)",
    "a 'how does it work' question about one step or part",
    "a true-or-false question (start with 'True or false:')",
    "a 'what would happen if' question",
    "a 'what is the difference between' question, comparing it with something similar",
    "a 'spot the mistake' question about a common misunderstanding",
]


STOP_WORDS = {"the", "and", "for", "are", "was", "were", "that", "this", "with", "from", "into", "has",
              "have", "had", "its", "their", "they", "them", "than", "then", "also", "can", "will",
              "which", "what", "when", "where", "who", "how", "why", "not", "but", "you", "your", "does",
              "did", "used", "use", "uses", "using", "true", "false", "answer", "correct"}


def words(text):
    """The meaningful words of a text, lowercase, with a plural 's' removed."""
    found = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) > 2 and w not in STOP_WORDS:
            found.add(w[:-1] if w.endswith("s") and len(w) > 3 else w)
    return found


def too_similar(question, asked):
    """True if the question is nearly the same as one already asked."""
    new = words(question)
    for old in asked:
        prev = words(old)
        if new and prev and len(new & prev) / len(new | prev) >= 0.6:
            return True
    return False


def gives_away_answer(question, key, topic):
    """True if the question already contains the answer (most of the answer's own words)."""
    answer_words = words(key) - words(topic)
    if len(answer_words) < 2:
        return False
    return len(answer_words & words(question)) / len(answer_words) >= 0.6


def answer_match(answer, key, question):
    """0 to 1: how much of the key's new words (not already in the question) the learner's answer has."""
    wanted = (words(key) - words(question)) or words(key)
    if not wanted:
        return 0.0
    return len(wanted & words(answer)) / len(wanted)


def new_question(state):
    """Quizmaster: a fresh question every time. The program, not the model, rules out repeats
    and questions that give away their own answer. Also stores the answer key in state['key']."""
    asked = "\n".join(f"- {q}" for q in state["asked"]) or "none"
    question = ""
    for attempt in range(3):
        # A different kind of question each time, based on the latest lesson (so 'go deeper' gets new ones).
        style = QUESTION_STYLES[(len(state["asked"]) + attempt) % len(QUESTION_STYLES)]
        task = (
            f"Topic: {state['topic']}\n\n"
            f"The latest lesson the learner read:\n{state['lesson']}\n\n"
            f"Notes:\n{state['notes'] or 'NO NOTES'}\n\n"
            f"Questions already asked (never repeat or reword these):\n{asked}\n\n"
            f"Ask exactly ONE simple question: {style}. It must be about a different point than the "
            "questions already asked. Do not give the answer, and do not list or hint at the answer "
            "inside the question."
        )
        question = QUIZMASTER.run(task, temperature=0.9)
        if not question:
            continue
        # The answer key is written separately, so it can be checked and used for fair grading.
        key = QUIZMASTER.run(
            f"Notes:\n{state['notes'] or 'NO NOTES'}\n\nQuestion: {question}\n\n"
            "Write the correct answer. Use as few words as possible (under 15 words), only the answer, "
            "without repeating the question. Write the correct answer now.",
            temperature=0.2,
        )
        state["key"] = key
        if not too_similar(question, state["asked"]) and not gives_away_answer(question, key, state["topic"]):
            return question
    return question


def grade(state, answer):
    """The verdict comes from the program (word match) and a one-word model judgement,
    so a correct answer is not marked wrong. The model only explains."""
    key = state.get("key", "")
    if not key:  # no answer key (should not happen): let the model do everything
        return QUIZMASTER.run(
            f"Topic: {state['topic']}\nNotes:\n{state['notes'] or 'NO NOTES'}\n\n"
            f"Question: {state['question']}\nLearner's answer: {answer}\n\n"
            "Start with exactly one of: 'Correct!', 'Partly right.' or 'Not quite.' "
            "Then on a new line write 'Correct answer:' and give the right answer in one simple sentence. "
            "Then explain briefly in simple words."
        )
    score = answer_match(answer, key, state["question"])
    if score >= 0.7:
        verdict = "Correct!"
    else:
        judged = QUIZMASTER.run(
            f"Question: {state['question']}\nReference answer: {key}\nLearner's answer: {answer}\n\n"
            "Does the learner's answer contain the main idea of the reference answer? Different wording "
            "is fine. Reply with exactly one word: YES, PARTLY or NO."
        ).upper()
        if "PARTLY" in judged:
            verdict = "Partly right."
        elif "YES" in judged:
            verdict = "Correct!"
        elif "NO" in judged:
            verdict = "Not quite."
        else:
            verdict = "Partly right." if score >= 0.4 else "Not quite."
    why = QUIZMASTER.run(
        f"Topic: {state['topic']}\nQuestion: {state['question']}\nCorrect answer: {key}\n"
        f"Learner's answer: {answer}\nThe verdict is: {verdict}\n\n"
        "In one or two very simple sentences, explain the idea behind the correct answer. Do not change "
        "the verdict and do not say the learner is wrong if the verdict is Correct!."
    )
    return f"{verdict}\nCorrect answer: {key}\n{why}"


def reveal(state):
    key = state.get("key", "")
    task = (
        f"Topic: {state['topic']}\nNotes:\n{state['notes'] or 'NO NOTES'}\n\n"
        f"Question: {state['question']}\n\n"
        + (f"The correct answer is: {key}\n" if key else "")
        + "Start with 'Correct answer:' and give it in one simple sentence. Then explain briefly."
    )
    return QUIZMASTER.run(task)


def random_tech_topic():
    pool = [t for t in TECH_TOPICS if t not in _recent] or TECH_TOPICS
    topic = random.choice(pool)
    _recent.append(topic)
    del _recent[:-15]
    return topic


def random_topic():
    """Pick a random passage from your textbooks and ask the model to name its topic."""
    store = get_store()
    ids = store.get()["ids"]
    if not ids:
        return None
    passage = ""
    for pick in random.sample(ids, min(5, len(ids))):
        passage = store.get(ids=[pick])["documents"][0]
        if len(passage) >= 400:  # skip tiny scraps like page headers
            break
    title = plain(
        "You name topics.",
        "Give a short topic title (2 to 5 words) for this textbook passage. "
        "Reply with ONLY the title.\n\n" + passage[:700],
    )
    title = title.strip().strip('"\'*').rstrip(".").split("\n")[0][:60]
    return title or None


# ---------------------------------------------------------------- progress memory

def load_progress():
    try:
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_progress(data):
    try:
        PROGRESS_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except OSError:
        pass  # keeping progress must never stop the lesson


def verdict_score(text):
    """1 for 'Correct!', 0.5 for 'Partly right.', 0 for anything else."""
    first = (text or "").strip().lower()
    if first.startswith("correct"):
        return 1.0
    if first.startswith("partly"):
        return 0.5
    return 0.0


def record_result(state, score):
    """Remember one graded answer. A right answer moves the topic to a longer review gap,
    a wrong one sends it back to tomorrow, 'partly' leaves it where it is."""
    if not state.get("topic"):
        return
    data = load_progress()
    key = f"{state.get('doc') or ''}::{state['topic'].strip().lower()}"
    item = data.setdefault(key, {"topic": state["topic"], "doc": state.get("doc"), "sec": state.get("sec"),
                                 "asked": 0, "points": 0.0, "box": 0})
    item["asked"] += 1
    item["points"] += score
    item["sec"] = state.get("sec")
    if score >= 1:
        item["box"] = min(item["box"] + 1, len(REVIEW_DAYS) - 1)
    elif score <= 0:
        item["box"] = 0
    today = datetime.date.today()
    item["last"] = today.isoformat()
    item["due"] = (today + datetime.timedelta(days=REVIEW_DAYS[item["box"]])).isoformat()
    save_progress(data)


def accuracy(item):
    return item["points"] / item["asked"] if item.get("asked") else 0.0


def count_due(data=None):
    data = load_progress() if data is None else data
    today = datetime.date.today().isoformat()
    return sum(1 for item in data.values() if item.get("due", "") <= today)


def due_text(item):
    days = (datetime.date.fromisoformat(item["due"]) - datetime.date.today()).days
    if days <= 0:
        return "due now"
    return "due tomorrow" if days == 1 else f"due in {days} days"


# ---------------------------------------------------------------- menus and flow

def explain_error(exc):
    text = str(exc).lower()
    if "connect" in text or "refused" in text:
        return "Cannot reach Ollama. Is it running? (open the Ollama app)"
    if "not found" in text and EMBED_MODEL.lower() in text:
        return f"Embedding model missing. Run: ollama pull {EMBED_MODEL}"
    if "not found" in text:
        return f"Model not found. Run: ollama pull {CHAT_MODEL}  (or set MODEL to a name from 'ollama list')"
    return f"Something went wrong: {exc}"


def safe(fn, *args, **kwargs):
    """Call fn; on error print a friendly hint and return None."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        print("\n" + explain_error(exc) + "\n")
        return None


def ask(prompt):
    """input() that returns None when the learner wants to quit."""
    try:
        text = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return None if text.lower() in {"exit", "quit"} else text


def show(who, text, docs=None):
    print(f"\n{who}> {text}")
    line = sources_line(docs) if docs else ""
    if line:
        print(f"\n  {line}")
    print()


def run_lesson(topic, state, doc=None, sec=None):
    """Researcher then Teacher. Returns False if something failed."""
    where = "your document" if doc else "textbooks, Wikipedia, arXiv"
    print(f'\nresearcher> looking for "{topic}" ({where})...')
    found = safe(research, topic, 4, False, True, doc, sec)
    if found is None:
        return False
    notes, docs = found
    if not notes:
        print("researcher> I could not find this in your sources, so the lesson uses general knowledge.")
    text = safe(teach_lesson, topic, notes)
    if text is None:
        return False
    state.update(topic=topic, notes=notes, docs=docs, lesson=text, question="", asked=[], doc=doc, sec=sec)
    show("teacher", text, docs)
    return True


def answer_current(state, prompt):
    """Let the learner answer the current question; Quizmaster checks it. False = quit."""
    if not state["question"]:
        print("\nNo question yet. Choose 'Quiz me' first.\n")
        return True
    answer = ask(prompt)
    if answer is None:
        return False
    if answer:
        verdict = safe(grade, state, answer)
        if verdict:
            show("quizmaster", verdict)
            record_result(state, verdict_score(verdict))
            log_entry(state, f"### Quiz: {state['topic']}\n**Question:** {state['question']}\n\n"
                             f"**Your answer:** {answer}\n\n**Quizmaster:** {verdict}")
    return True


def quiz_and_answer(state):
    """Quizmaster asks a new question, then the learner answers it. False = quit."""
    question = safe(new_question, state)
    if not question:
        return True
    state["question"] = question
    state["asked"].append(question)
    show("quizmaster", question)
    return answer_current(state, "your answer (press Enter to skip)> ")


def quiz_round(state, count=ROUND_SIZE):
    """A round of questions on the current topic with a score at the end. False = quit."""
    if not state.get("topic"):
        return True
    print(f"\nQuiz round: {count} questions on \"{state['topic']}\". Press Enter to skip a question.")
    results = []
    for number in range(1, count + 1):
        question = safe(new_question, state)
        if not question:
            break
        state["question"] = question
        state["asked"].append(question)
        print(f"\nQuestion {number} of {count}")
        show("quizmaster", question)
        answer = ask("your answer (Enter to skip)> ")
        if answer is None:
            return False
        key = state.get("key", "")
        if not answer:
            score, feedback = 0.0, "Skipped."
        else:
            text = safe(grade, state, answer)
            if text is None:
                break
            score = verdict_score(text)
            record_result(state, score)
            feedback = "\n".join(text.splitlines()[:2])
        print(f"quizmaster> {feedback}")
        results.append({"question": question, "answer": answer, "score": score, "key": key})
    if not results:
        return True

    total = sum(r["score"] for r in results)
    percent = round(100 * total / len(results))
    lines = [f"Score: {total:g} / {len(results)} ({percent}%)"]
    for number, r in enumerate(results, 1):
        label = "Right" if r["score"] >= 1 else "Partly" if r["score"] > 0 else "Missed"
        lines.append(f"  {number}. {label}: {r['question']}")
        if r["score"] < 1 and r["key"]:
            lines.append(f"       Correct answer: {r['key']}")
    if percent >= 80:
        lines.append("Strong round. Try going deeper, or pick a new topic.")
    elif percent >= 50:
        lines.append("Getting there. It will come back for review soon.")
    else:
        lines.append("This topic needs another pass. It is in your revision list.")
    print("\n" + "\n".join(lines) + "\n")
    record = [f"### Quiz round: {state['topic']} ({datetime.date.today().isoformat()})", lines[0], ""]
    for number, r in enumerate(results, 1):
        label = "Right" if r["score"] >= 1 else "Partly" if r["score"] > 0 else "Missed"
        record.append(f"- {label}: {r['question']}")
        if r["answer"]:
            record.append(f"  - Your answer: {r['answer']}")
        if r["score"] < 1 and r["key"]:
            record.append(f"  - Correct answer: {r['key']}")
    log_entry(state, "\n".join(record))
    return True


def revise_session(state):
    """Show saved progress, let the learner pick a topic and run a refresher plus a quiz round.
    Returns False if the learner wants to quit."""
    data = load_progress()
    if not data:
        print("\nNo progress saved yet. Answer a few quiz questions first.\n")
        return True
    items = sorted(data.values(), key=lambda i: (i.get("due", ""), accuracy(i)))[:15]
    print("\nYour progress (the topics to revise first are at the top):")
    for number, item in enumerate(items, 1):
        place = f" [{item['doc']}]" if item.get("doc") else ""
        weak = ", weak" if accuracy(item) < 0.6 and item["asked"] >= 2 else ""
        print(f"  {number}) {item['topic']}{place}: {round(100 * accuracy(item))}% right "
              f"({item['asked']} answers), {due_text(item)}{weak}")
    while True:
        choice = ask("choose a number to revise it, or press Enter to go back> ")
        if choice is None:
            return False
        if choice == "":
            return True
        if choice.isdigit() and 1 <= int(choice) <= len(items):
            break
        print(f"Please choose a number from 1 to {len(items)}.")
    item = items[int(choice) - 1]
    doc, sec = item.get("doc"), item.get("sec")
    if doc and doc not in (safe(list_documents) or []):
        print(f'The document "{doc}" is no longer loaded, so I will use general sources.')
        doc, sec = None, None
    if not run_lesson(item["topic"], state, doc, sec):
        return True
    return quiz_round(state) is not False


def choose_start():
    """Ask what to learn. Returns a topic, RANDOM_TECH, RANDOM_BOOK, or None to quit."""
    options = [("A random data science / tech topic", RANDOM_TECH)]
    if safe(has_books):
        options.append(("A random topic from my textbooks", RANDOM_BOOK))
    options.append(("A topic of my choice", None))
    options.append(("Study from my own file (Word, PDF, PowerPoint, text)", DOCUMENT))
    progress = load_progress()
    if progress:
        due = count_due(progress)
        options.append((f"My progress and revision ({due} due now)" if due else "My progress and revision", REVISE))
    print("What would you like to learn?")
    for number, (label, _) in enumerate(options, 1):
        print(f"  {number}) {label}")
    while True:
        choice = ask(f"choose 1-{len(options)}, or just type a topic> ")
        if choice is None:
            return None
        if choice.lower() == "random":
            return RANDOM_TECH
        if choice.isdigit():
            number = int(choice)
            if not 1 <= number <= len(options):
                print(f"Please choose a number from 1 to {len(options)}, or type a topic.")
                continue
            kind = options[number - 1][1]
            if kind is not None:
                return kind
            topic = ask("topic> ")
            if topic is None:
                return None
            if topic:
                return topic
        elif choice:
            return choice  # typed a topic directly


def follow_up(state):
    """Options for continuing the same topic. Returns False if the learner wants to quit."""
    if state.get("doc"):
        print("  1) Go deeper (the next part of your document, plus Wikipedia and papers)")
    else:
        print("  1) Go deeper (more detail, adds research papers)")
    print("  2) Answer the question above")
    print("  3) Show me the correct answer")
    print("  4) Quiz me")
    print("  5) Save notes on this topic" if state.get("doc") else "  5) Save this lesson as a note")
    print(f"  6) Quiz round ({ROUND_SIZE} questions, with a score)")
    choice = ask("choose 1-6> ")
    if choice is None:
        return False
    if choice == "1":
        print("\nresearcher> digging deeper...")
        # more of the book, full Wikipedia text, arXiv (for a Word document: its next part first)
        found = safe(research, state["topic"], 8, True, True, state.get("doc"), state.get("sec"))
        if found is not None:
            notes, docs = found
            notes, docs = (notes, docs) if notes else (state["notes"], state["docs"])
            text = safe(teach_lesson, state["topic"], notes, True, state["lesson"])
            if text:
                state.update(notes=notes, docs=docs, lesson=text)
                show("teacher", text, docs)
                return quiz_and_answer(state)
    elif choice == "2":
        return answer_current(state, "your answer> ")
    elif choice == "3":
        if not state["question"]:
            print("\nNo question yet. Choose 'Quiz me' first.\n")
        else:
            text = safe(reveal, state)
            if text:
                show("quizmaster", text)
                log_entry(state, f"### Quiz: {state['topic']}\n**Question:** {state['question']}\n\n"
                                 f"**Quizmaster:** {text}")
    elif choice == "4":
        return quiz_and_answer(state)
    elif choice == "5":
        if state["lesson"]:
            print("\n" + save_note(state) + "\n")
        else:
            print("\nNothing to save yet.\n")
    elif choice == "6":
        return quiz_round(state)
    return True


def ask_about_topic(state):
    """Let the learner ask questions about the current topic. Blank line goes back. False = quit."""
    print("\nAsk anything about this topic. Press Enter on an empty line to go back.")
    while True:
        question = ask("your question> ")
        if question is None:
            return False
        if not question:
            return True
        # Search using the topic plus the question, so "why is it green?" still finds the right pages.
        found = safe(research, f"{state['topic']} {question}", 4, False, False, state.get("doc"), None)
        if found is None:
            continue
        notes, docs = found
        if not notes:
            print("researcher> I could not find this in your sources.")
        text = safe(teach_answer, state["topic"], state["lesson"], question, notes)
        if text:
            show("teacher", text, docs)
            line = sources_line(docs) if docs else ""
            log_entry(state, f"### Q&A: {state['topic']}\n**You asked:** {question}\n\n**Answer:** {text}"
                             + (f"\n\n{line}" if line else ""))


def next_step(state):
    """Ask what to do after every reply. Returns the next topic, a RANDOM marker, or None to quit."""
    while True:
        print("What next?")
        print("  1) Ask a question about this topic")
        print("  2) More on this topic (go deeper, quiz, answers, save)")
        print("  3) Choose another topic")
        print("  4) Exit")
        print("  (or just type a new topic, or 'random')")
        choice = ask("choose 1-4, or type a topic> ")
        if choice is None or choice == "4":
            return None
        if choice == "3":
            return choose_start()
        if choice == "1":
            if ask_about_topic(state) is False:
                return None
        elif choice == "2":
            if follow_up(state) is False:
                return None
        elif choice.lower() == "random":
            return RANDOM_TECH
        elif choice:
            return choice


def notes_file(doc):
    """One notes file per document: agent/workspace/notes/<name>.md"""
    folder = WORKSPACE / "notes"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / (re.sub(r"[^A-Za-z0-9_-]+", "_", doc).strip("_") + ".md")


def log_entry(state, text):
    """While studying a Word document, keep a running record (questions, answers, grading) in its notes file."""
    doc = state.get("doc")
    if not doc:
        return
    try:
        target = notes_file(doc)
        if not target.exists():
            target.write_text(f"# Study notes: {doc}\n\n", encoding="utf-8")
        with open(target, "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n\n")
    except OSError:
        pass  # keeping notes must never stop the lesson


def parse_selection(text, size):
    """'1,3' or '2-4' or 'all' -> sorted list of 0-based positions, or None if it cannot be understood."""
    text = text.lower().strip()
    if text in {"all", "*"}:
        return list(range(size))
    picked = set()
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            return None
        low = int(match.group(1))
        high = int(match.group(2) or low)
        if low < 1 or high < low or high > size:
            return None
        picked.update(range(low - 1, high))
    return sorted(picked) or None


def save_note(state):
    stamp = datetime.date.today().isoformat()
    sources = sources_line(state["docs"])
    doc = state.get("doc")
    if doc:  # for a document: key facts plus the simple lesson, in that document's notes file
        body = f"## Lesson: {state['topic']} ({stamp})\n"
        if state["notes"]:
            body += f"Key points:\n{state['notes'].strip()}\n\nIn simple words:\n"
        body += state["lesson"].strip() + (f"\n\n{sources}" if sources else "")
        log_entry(state, body)
        return f"Saved to {notes_file(doc)}"
    target = WORKSPACE / "study_notes.md"
    with open(target, "a", encoding="utf-8") as f:
        f.write(f"## {state['topic']} ({stamp})\n{state['lesson'].strip()}\n")
        if sources:
            f.write(f"\n{sources}\n")
        f.write("\n")
    return f"Saved to {target}"


def study_guide(doc, outline):
    """Ask which topics the learner wants notes on, write the key points to the document's notes file."""
    shown = outline[:40]
    print(f"\nFor which topics of \"{doc}\" do you want notes?")
    for number, item in enumerate(shown, 1):
        print(f"  {number}) {item['title']}")
    while True:
        text = ask("type numbers like 1,3 or a range like 2-4, or 'all' (Enter to cancel)> ")
        if text is None or text == "":
            return
        picks = parse_selection(text, len(shown))
        if picks is not None:
            break
        print(f"Please type numbers between 1 and {len(shown)}, like 1,3 or 2-4, or 'all'.")
    chosen = [shown[i] for i in picks]
    print(f"\nresearcher> writing notes for {len(chosen)} topic(s)...")
    written = 0
    for number, item in enumerate(chosen, 1):
        docs = fit(doc_chunks(doc, item["sec"], 0, 4), 3600)
        if not docs:
            continue
        points = safe(RESEARCHER.run, f"Topic: {item['title']}\n\nExcerpts:\n{excerpts_text(docs)}")
        if points is None:
            return
        if usable(points):
            log_entry({"doc": doc}, f"## Notes: {item['title']} ({datetime.date.today().isoformat()})\n"
                                    f"{points.strip()}\n\n{sources_line(docs)}")
            written += 1
        print(f"  {number}/{len(chosen)} {item['title']}", flush=True)
    print(f"\nSaved notes for {written} topic(s) to:\n  {notes_file(doc)}\n")


def pick_document():
    """Choose a loaded Word document or add a new one. Returns its name, '' to go back, None to quit."""
    while True:
        names = safe(list_documents) or []
        if names:
            print("\nYour files:")
            for number, name in enumerate(names, 1):
                print(f"  {number}) {name}")
            print(f"  {len(names) + 1}) Add a new file")
            choice = ask(f"choose 1-{len(names) + 1}, or press Enter to go back> ")
            if choice is None:
                return None
            if choice == "":
                return ""
            if choice.isdigit() and 1 <= int(choice) <= len(names):
                return names[int(choice) - 1]
            if choice != str(len(names) + 1):
                print("Please choose one of the numbers.")
                continue
        path = ask("path to your file: .docx .pdf .pptx .txt .md (drag it into this window), or Enter to go back> ")
        if path is None:
            return None
        if path == "":
            return ""
        name = safe(ingest_docx, path)
        if name:
            return name


def choose_doc_part(doc, outline):
    """Show the document's topics. Returns ('section', item), ('topic', text), ('ask',), ('notes',),
    ('leave',), or None to quit."""
    shown = outline[:40]
    print(f"\nDocument: {doc}")
    print("Important topics in it:")
    for number, item in enumerate(shown, 1):
        print(f"  {number}) {item['title']}")
    if len(outline) > len(shown):
        print(f"  ... and {len(outline) - len(shown)} more (type a word from a title to find it)")
    print("Or type:  ask = questions about the whole document | notes = make notes on topics you choose")
    print("          back = leave this document | any word or topic = look for it in the document")
    while True:
        choice = ask("choose a number, or type ask / notes / back / a topic> ")
        if choice is None:
            return None
        word = choice.lower()
        if word == "back":
            return ("leave",)
        if word == "ask":
            return ("ask",)
        if word == "notes":
            return ("notes",)
        if choice.isdigit():
            if 1 <= int(choice) <= len(shown):
                return ("section", shown[int(choice) - 1])
            print(f"Please choose a number from 1 to {len(shown)}.")
        elif choice:
            return ("topic", choice)


def doc_next_step(state):
    """What next while studying a document. Returns ('pick',), ('leave',), ('topic', text) or ('quit',)."""
    while True:
        print("What next?")
        print("  1) Ask a question about this topic")
        print("  2) More on this topic (go deeper, quiz, answers, save notes)")
        print("  3) Pick another topic from the document")
        print("  4) Leave this document (study something else)")
        print("  5) Exit")
        print("  (or just type a topic to look for it in the document)")
        choice = ask("choose 1-5, or type a topic> ")
        if choice is None or choice == "5":
            return ("quit",)
        if choice == "3":
            return ("pick",)
        if choice == "4":
            return ("leave",)
        if choice == "1":
            if ask_about_topic(state) is False:
                return ("quit",)
        elif choice == "2":
            if follow_up(state) is False:
                return ("quit",)
        elif choice:
            return ("topic", choice)


def document_session(state, doc):
    """Teach from one Word document. Returns True to go back to the main menu, False to quit."""
    outline = safe(doc_outline, doc)
    if not outline:
        print("I could not read any sections from that document.\n")
        return True
    pick = ("pick",)
    while True:
        if pick[0] == "pick":
            pick = choose_doc_part(doc, outline)
            if pick is None:
                return False
        kind = pick[0]
        if kind == "leave":
            return True
        if kind == "quit":
            return False
        if kind == "notes":
            safe(study_guide, doc, outline)
            pick = ("pick",)
            continue
        if kind == "ask":
            state.update(topic=doc, notes="", docs=[], lesson="", question="", asked=[], doc=doc, sec=None)
            if ask_about_topic(state) is False:
                return False
            pick = ("pick",)
            continue
        if kind == "section":
            topic, sec = pick[1]["title"], pick[1]["sec"]
        else:
            topic, sec = pick[1], None
        if not run_lesson(topic, state, doc, sec):
            pick = ("pick",)
            continue
        if quiz_and_answer(state) is False:
            return False
        pick = doc_next_step(state)


def main():
    args = sys.argv[1:]
    if args and args[0] == "ingest":
        if len(args) < 2:
            print('Usage: python agent/study_rag.py ingest "path/to/book.pdf" [first_page] [last_page]')
            return
        try:
            first = int(args[2]) if len(args) > 2 else 1
            last = int(args[3]) if len(args) > 3 else None
        except ValueError:
            print("Page numbers must be whole numbers, for example: ingest book.pdf 1 150")
            return
        safe(ingest, args[1], first, last)
        return
    if args and args[0] == "doc":
        if len(args) < 2:
            print('Usage: python agent/study_rag.py doc "path/to/notes.docx"')
            return
        safe(ingest_docx, args[1])
        return

    print(f"Study helper for data science and tech ready ({CHAT_MODEL}).")
    print("Type 'exit' at any prompt to quit.\n")
    ready = safe(has_books)
    if ready is None:
        return
    if not ready:
        print("No textbooks loaded, so I will use Wikipedia and arXiv (needs internet).")
        print('You can add a book any time: python agent/study_rag.py ingest "book.pdf" 1 150\n')

    state = {"topic": "", "notes": "", "docs": [], "lesson": "", "question": "", "asked": [],
             "doc": None, "sec": None}
    request = choose_start()
    while request is not None:
        if request == REVISE:
            if revise_session(state) is False:
                break
            request = choose_start()
            continue
        if request == DOCUMENT:
            doc = pick_document()
            if doc is None:
                break
            if doc == "":
                request = choose_start()
                continue
            if document_session(state, doc) is False:
                break
            request = choose_start()
            continue
        topic = request
        if request == RANDOM_TECH:
            topic = random_tech_topic()
            print(f"\nRandom topic: {topic}")
        elif request == RANDOM_BOOK:
            topic = safe(random_topic)
            if not topic:
                print("Could not pick a random topic from the textbooks. Try typing one instead.\n")
                request = choose_start()
                continue
            print(f"\nRandom topic: {topic}")
        if not run_lesson(topic, state):
            request = choose_start()
            continue
        if quiz_and_answer(state) is False:
            break
        request = next_step(state)


if __name__ == "__main__":
    main()
