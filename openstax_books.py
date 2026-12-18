"""Download free OpenStax textbooks (a few per subject) and load them into the study helper.

Run from your DAI folder with the venv active:

  python agent/openstax_books.py plan        # show what would be downloaded (downloads nothing)
  python agent/openstax_books.py download    # download 5 books per subject
  python agent/openstax_books.py ingest      # load the downloaded books into the study helper

Options:
  --per-subject 5            how many books per subject (default 5)
  --subjects "Science,Math"  only these subjects (part of the name is enough)
  --high                     use the bigger, high-resolution PDFs (default: smaller ones)
  --yes                      do not ask for confirmation
  --debug                    show the first raw entry from OpenStax (to help fix problems)
  --first 20 --last 400      (ingest) only load this page range of every book
  --only biology             (ingest) only books whose file name contains this text

Books are saved in agent/workspace/books/. Downloading again skips books you already have.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin

from tools import WORKSPACE

SITE = "https://openstax.org"
# Main address: one JSON file listing every book. Backup: the paged CMS address.
CATALOG_URL = os.environ.get("OPENSTAX_CATALOG", SITE + "/apps/cms/api/books/?format=json")
V2_URL = os.environ.get("OPENSTAX_V2", SITE + "/apps/cms/api/v2/pages/")
BOOKS_DIR = WORKSPACE / "books"
MARKER = BOOKS_DIR / "ingested.json"
HEADERS = {"User-Agent": "personal-study-helper/0.1 (free textbook downloader)"}
PAUSE_SECONDS = 2  # be polite to the server between downloads


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "book"


def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")[:200]
        except Exception:
            body = ""
        raise RuntimeError(f"HTTP {exc.code} from {url.split('?')[0]} {body}".strip())


def subject_names(raw):
    if isinstance(raw, str):
        raw = [raw]
    names = []
    for item in raw or []:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = item.get("name") or item.get("subject_name") or item.get("title") or ""
        else:
            name = ""
        if name.strip():
            names.append(name.strip())
    return names


def find_book_list(data):
    """Find the list of books inside whatever JSON shape OpenStax returned."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("books", "items", "results"):
            if isinstance(data.get(key), list):
                return data[key]
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return []


def pick_pdf(item, prefer_high):
    """Find a PDF link in a book entry, whatever the field is called."""
    low = high = other = None
    for key, value in item.items():
        name = key.lower()
        if "pdf" not in name or not isinstance(value, str):
            continue
        if not value.strip().lower().startswith(("http", "/")):
            continue
        if "high" in name:
            high = value.strip()
        elif "low" in name:
            low = value.strip()
        else:
            other = other or value.strip()
    first, second = (high, low) if prefer_high else (low, high)
    return first or second or other


def parse_books(raw_items, prefer_high):
    books, seen = [], set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        state = item.get("book_state") or item.get("state")
        if state and str(state).lower() != "live":  # skip retired or coming-soon books
            continue
        title = str(item.get("title") or item.get("name") or "").strip()
        pdf = pick_pdf(item, prefer_high)
        if not title or not pdf:
            continue
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        slug = slugify(item.get("slug") or meta.get("slug") or title)
        if slug in seen:
            continue
        seen.add(slug)
        subjects = subject_names(item.get("subjects") or item.get("subject") or item.get("categories"))
        books.append(
            {
                "title": title,
                "slug": slug,
                "subject": subjects[0] if subjects else "Other",
                "pdf_url": urljoin(SITE, pdf),
            }
        )
    return books


def fetch_catalog():
    """Try OpenStax's catalogue addresses in turn. Returns (raw entries, list of error texts)."""
    errors = []
    try:
        items = find_book_list(get_json(CATALOG_URL))
        if items:
            return items, errors
        errors.append("the main catalogue was empty")
    except Exception as exc:
        errors.append(str(exc))
    try:
        items, offset = [], 0
        while True:
            data = get_json(f"{V2_URL}?type=books.Book&fields=*&limit=20&offset={offset}")
            page = data.get("items", []) if isinstance(data, dict) else []
            items.extend(page)
            total = (data.get("meta") or {}).get("total_count", 0) if isinstance(data, dict) else 0
            offset += len(page)
            if not page or offset >= total:
                break
        if items:
            return items, errors
        errors.append("the backup catalogue was empty")
    except Exception as exc:
        errors.append(str(exc))
    return [], errors


def fetch_books(prefer_high=False, debug=False):
    """Ask OpenStax for its list of books. Returns a list of dicts."""
    items, errors = fetch_catalog()
    if not items:
        raise RuntimeError(" | ".join(errors))
    if debug:
        print("First entry from OpenStax (for debugging):")
        print(json.dumps(items[0], indent=2, default=str)[:1500])
    books = parse_books(items, prefer_high)
    if not books:
        keys = sorted(items[0].keys()) if isinstance(items[0], dict) else "?"
        raise RuntimeError(f"found {len(items)} entries but no PDF links. Field names seen: {keys}")
    return books


def choose(books, per_subject, subject_filter):
    """Pick up to per_subject books from each subject (each book counted once)."""
    wanted = [s.strip().lower() for s in subject_filter.split(",") if s.strip()] if subject_filter else []
    groups = {}
    for book in sorted(books, key=lambda b: b["title"].lower()):
        if wanted and not any(w in book["subject"].lower() for w in wanted):
            continue
        groups.setdefault(book["subject"], []).append(book)
    return {subject: items[:per_subject] for subject, items in sorted(groups.items())}


def print_plan(plan):
    total = 0
    for subject, items in plan.items():
        print(f"\n{subject} ({len(items)} {'book' if len(items) == 1 else 'books'})")
        for book in items:
            have = (BOOKS_DIR / f"{book['slug']}.pdf").exists()
            print(f"  - {book['title']}{'   [already downloaded]' if have else ''}")
            total += 1
    print(f"\nTotal: {total} books. Each PDF can be large, so check your free disk space.")
    return total


def download_pdf(book):
    """Download one PDF. Returns the saved path. Raises if the file is not a real PDF."""
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    dest = BOOKS_DIR / f"{book['slug']}.pdf"
    if dest.exists():
        print(f"  already have {dest.name}, skipping")
        return dest
    part = dest.with_suffix(".part")
    req = urllib.request.Request(book["pdf_url"], headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            size = int(resp.headers.get("Content-Length") or 0)
            got, first = 0, True
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                if first:
                    if not chunk.startswith(b"%PDF"):
                        raise ValueError("the link did not return a PDF file")
                    first = False
                out.write(chunk)
                got += len(chunk)
                shown = f"{got / 1e6:.1f}" + (f" / {size / 1e6:.1f}" if size else "")
                print(f"\r  {shown} MB", end="", flush=True)
        print()
        part.rename(dest)
    except BaseException:
        if part.exists():
            part.unlink()
        print()
        raise
    return dest


def confirm(question, args):
    if args.yes:
        return True
    try:
        return input(question + " [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def load_plan(args):
    try:
        books = fetch_books(prefer_high=args.high, debug=args.debug)
    except Exception as exc:
        print(f"Could not read the OpenStax book list: {exc}")
        print("OpenStax may have changed its website. Send me the message above and I will fix the script.")
        print("Meanwhile you can download PDFs by hand from openstax.org (Subjects page, the book, then PDF),")
        print(f"put them in {BOOKS_DIR} using Finder, and run: python agent/openstax_books.py ingest")
        return None
    if len(books) > 1 and {b["subject"] for b in books} == {"Other"}:
        print("Note: I could not read subject names, so 'per subject' cannot work.")
        print("Run again with --debug and send me the output. Using the first books alphabetically.\n")
    plan = choose(books, args.per_subject, args.subjects)
    if not plan:
        print("No books matched. Run 'plan' without --subjects to see all subjects.")
        return None
    return plan


def cmd_plan(args):
    plan = load_plan(args)
    if plan:
        print_plan(plan)


def cmd_download(args):
    plan = load_plan(args)
    if not plan:
        return
    total = print_plan(plan)
    if not confirm(f"\nDownload these {total} books?", args):
        print("Cancelled.")
        return
    done, failed = 0, []
    for subject, items in plan.items():
        for book in items:
            print(f"\n[{subject}] {book['title']}")
            try:
                download_pdf(book)
                done += 1
                time.sleep(PAUSE_SECONDS)
            except KeyboardInterrupt:
                print("\nStopped. Run 'download' again to continue; finished books are kept.")
                return
            except Exception as exc:
                print(f"  failed: {exc}")
                failed.append(book["title"])
    print(f"\nFinished: {done} downloaded or already present, {len(failed)} failed.")
    for title in failed:
        print(f"  failed: {title}")
    print("Next: python agent/openstax_books.py ingest")


def cmd_ingest(args):
    try:
        import study_rag
    except SystemExit as exc:  # study_rag exits with a message if packages are missing
        print(exc)
        return
    pdfs = sorted(BOOKS_DIR.glob("*.pdf"))
    if args.only:
        pdfs = [p for p in pdfs if args.only.lower() in p.stem.lower()]
    if not pdfs:
        print(f"No PDFs found in {BOOKS_DIR}. Run 'download' first.")
        return
    try:
        done = json.loads(MARKER.read_text()) if MARKER.exists() else {}
    except ValueError:
        done = {}
    key = f"{args.first}-{args.last or 'end'}"
    todo = [p for p in pdfs if done.get(p.name) != key]
    print(f"{len(pdfs)} books found, {len(todo)} still to load (pages {key}).")
    print("Loading a whole book can take a long time on a laptop. Tip: start with --only <name>.")
    if todo and not confirm("Start loading?", args):
        print("Cancelled.")
        return
    for pdf in todo:
        print(f"\n=== {pdf.name}")
        try:
            study_rag.ingest(str(pdf), args.first, args.last)
        except KeyboardInterrupt:
            print("\nStopped. Run 'ingest' again to continue; finished books are skipped.")
            return
        except Exception as exc:
            print(study_rag.explain_error(exc))
            print("Stopped. Fix that, then run 'ingest' again; finished books are skipped.")
            return
        done[pdf.name] = key
        MARKER.write_text(json.dumps(done, indent=2))
    print("\nAll done. Study with: python agent/study_rag.py")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download OpenStax textbooks and load them for studying.")
    parser.add_argument("command", choices=["plan", "download", "ingest"])
    parser.add_argument("--per-subject", type=int, default=5)
    parser.add_argument("--subjects", default="")
    parser.add_argument("--high", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=None)
    parser.add_argument("--only", default="")
    args = parser.parse_args(argv)
    {"plan": cmd_plan, "download": cmd_download, "ingest": cmd_ingest}[args.command](args)


if __name__ == "__main__":
    main()
