# UM-Dearborn AI Assistant

[![tests](https://github.com/omshivbhosale/UM-Dearborn-RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/omshivbhosale/UM-Dearborn-RAG/actions/workflows/tests.yml)

A chatbot that answers questions about the University of Michigan-Dearborn from the university's own website. It scrapes the site, builds a local search index, and answers with a Groq-hosted LLM, using only the pages it found and listing them as sources.

## Results

20 test questions about admissions, tuition, housing, programs, faculty and campus services, scored with [RAGAS](https://docs.ragas.io):

| Metric | Questions scored | Score |
|---|---|---|
| **Answer relevancy** (does the answer address the question?) | 20 of 20 | **86.4%** |
| Context precision, context recall | 1 of 20 | too few to report |
| Faithfulness (is the answer supported by the pages?) | 0 of 20 | not scored |

![Answer relevancy per question](doc_assets/ragas_chart.png)

**Relevancy is not accuracy.** Comparing the saved answers with the reference answers shows problems the score hides:

| Question | Relevancy | What went wrong |
|---|---|---|
| Winter deadline for graduate programs | 1.00 | Answered December 1; the reference says November 1. The pages it found contain both dates, and the answer does not say so |
| GPA needed for undergraduate applicants | 0.72 | Answered with graduate program requirements |
| Professor Abouelenien's NSF grant | 0.00 | Said it could not find it. A miss, but it did not invent an answer |

**Why it matters:** a score without a correct/incorrect check can hide wrong answers. My other RAG project, [Financial Filings RAG](https://github.com/omshivbhosale/Financial-Filings-Rag), grades every answer against a reference and reports accuracy.

The other RAGAS metrics are missing because the judge model (`llama-3.1-8b-instant` on Groq) hit its limits on most questions. Questions and raw results: [`data/test_questions.json`](data/test_questions.json), [`data/eval_report.json`](data/eval_report.json).

## How search works

- **Two searches combined.** Embedding search misses names, so words that look like names ("Kattan") are also looked up directly, and those pages go first. It works for names typed in lowercase too.
- **Question rewriting.** The LLM rewrites the question for embedding search; the keyword search keeps the original words, because rewriting can drop a name.
- **Tables kept readable.** The scraper turns each table row into `header: value` text, so a deadline stays next to its semester.
- **Separate memory per visitor**, limited to the last 20 exchanges.

## Architecture

```
frontend/index.html   ←  single-page chat UI
backend/server.py     ←  FastAPI REST API
backend/rag_engine.py ←  chunker · ChromaDB vector store · Groq LLM
backend/scraper_selenium.py  ←  curl_cffi concurrent scraper
```

**Stack:** Python · FastAPI · ChromaDB · sentence-transformers (`all-MiniLM-L6-v2`) · Groq (Llama 3) · vanilla HTML/CSS/JS

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/omshivbhosale/UM-Dearborn-RAG.git
cd UM-Dearborn-RAG
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your free Groq API key (https://console.groq.com)
```

### 3. Run the backend

```bash
cd backend
uvicorn server:app --reload --port 8000
```

### 4. Open the frontend

Open `frontend/index.html` in your browser (no build step needed).

### 5. Scrape & index

In the UI (or via curl):

```bash
# Scrape the UM-Dearborn website
curl -X POST http://localhost:8000/scrape -H "Content-Type: application/json" \
     -d '{"max_pages": 200}'

# Wait for scraping to finish, then index
curl -X POST http://localhost:8000/index
```

Once indexing is done, the chat is ready.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health / version |
| GET | `/health` | Status + chunk count |
| POST | `/chat` | Ask a question |
| POST | `/scrape` | Scrape website (background) |
| GET | `/scrape-status` | Scrape progress |
| POST | `/index` | Embed & index pages (background) |
| GET | `/index-status` | Index progress |
| GET | `/search` | Raw vector search |
| POST | `/clear-memory` | Reset conversation history |

## Run the evaluation and the tests

```bash
python scripts/run_pipeline.py   # end-to-end scrape -> index -> sample queries
pip install ragas langchain-groq langchain-huggingface
python scripts/evaluate.py       # RAGAS metrics -> data/eval_report.json (needs a Groq key)

pip install pytest httpx
pytest                           # 16 tests: chunking, search, chat memory, API errors (no key or download needed)
```

## Project Structure

```
├── backend/
│   ├── server.py           # FastAPI app
│   ├── rag_engine.py       # Core RAG logic
│   └── scraper_selenium.py # Web scraper
├── frontend/
│   └── index.html          # Chat UI
├── scripts/
│   ├── run_pipeline.py     # End-to-end pipeline runner
│   └── evaluate.py         # RAGAS evaluation
├── data/
│   ├── test_questions.json # evaluation questions (tracked)
│   ├── eval_report.json    # RAGAS results (tracked)
│   ├── scraped_pages.json  # gitignored, created at runtime
│   └── chroma_db/          # gitignored, created at runtime
├── tests/                  # run on every push (GitHub Actions)
├── doc_assets/             # Charts & diagrams
├── .env.example            # Template — copy to .env
└── requirements.txt
```

## License

The code is under the [MIT License](LICENSE).
