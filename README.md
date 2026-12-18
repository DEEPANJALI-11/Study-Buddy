# Study Buddy

A free AI study helper that runs fully on your own laptop. It teaches data science and tech topics in very simple language, answers questions from your own notes, and quizzes you so the ideas stick. It needs no API key and no paid service.

## What it does

- **Teaches any topic** in short, plain-language lessons, or picks a random one for you.
- **Studies from your files** (Word, PDF, PowerPoint, text, Markdown): it splits the file into sections, teaches them, answers your questions from that file only, and saves notes for the topics you choose.
- **Uses live sources** when your file does not cover something: Wikipedia first, then arXiv paper abstracts. Every lesson shows where it came from, and says so when it falls back on general knowledge.
- **Quizzes you** in scored rounds of 5 questions. Answers are checked by code, so the model cannot leak or mis-grade them.
- **Remembers your progress** and brings back weak topics after 1, 2, 4, 8 and 16 days (spaced repetition).
- **Web screen** with a dark and a light theme, plus a panel that shows what each agent is doing.

## How it works

Three LangChain agents, each with one job. Plain Python decides who runs next, because a small 3B model picks the wrong step too often and each extra model call slows a laptop down.

| Agent | Job |
| --- | --- |
| Researcher | Finds facts in your file, Wikipedia or arXiv |
| Teacher | Explains those facts in very simple words |
| Quizmaster | Asks questions, checks answers, explains the result |

Retrieval uses RAG (retrieval-augmented generation): files are cut into 900-character chunks with 120 overlap, embedded with `nomic-embed-text`, stored in ChromaDB, and the closest chunks are given to the model. No model is fine-tuned.

## Tech stack

Python 3.9+, Ollama (`llama3.2:3b`, `nomic-embed-text`), LangChain, ChromaDB, Flask, python-docx, pypdf, python-pptx.

## Setup

1. Install [Ollama](https://ollama.com) and pull the models:
   ```bash
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
2. Install the Python packages:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Run it

Web app (open http://127.0.0.1:8765):

```bash
cd agent
python web_app.py
```

Terminal version:

```bash
cd agent
python study_rag.py
```

Use another model by setting `MODEL`, for example `MODEL=qwen3:8b python web_app.py`.

Load a file ahead of time (the web app and menu can also upload it):

```bash
python study_rag.py doc "path/to/notes.pdf"
```

## Optional: textbooks

Textbooks are not needed. Wikipedia and arXiv cover most topics. If you want OpenStax books anyway, see `agent/openstax_books.py`.

## Notes and limits

- A 3B model is small. It can write a vague or wrong lesson, so check the sources shown.
- Scanned PDFs have no text layer and are rejected.
- Tests used stand-in models and a real browser, but there is no formal evaluation set yet.
- Your notes, progress and vector database are saved in `agent/workspace/` and are not uploaded to GitHub.

## Ideas for next

An evaluation set to measure retrieval and grading, hybrid keyword and meaning search, OCR for scanned PDFs, flashcard export.
