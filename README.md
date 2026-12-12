# PDF Question Answering System using Hybrid RAG (Docker)

Upload a PDF, ask a question, and get an answer taken from that PDF with the page number.
The system searches by **meaning** (BGE) and by **exact words** (BM25), merges both with
Reciprocal Rank Fusion, and lets Gemini answer from the best 4 chunks only.

**Everything runs in Linux containers.** Windows only runs Docker Desktop and VS Code. Gemini credentials are supplied at container runtime, not through a `.env` file. You do not
install Python, pip or any model on Windows, so Windows Smart App Control cannot block files such
as `_regex.pyd`.

## Architecture
```
Windows: VS Code + Docker Desktop + browser
            |
 Docker (Linux containers)
   +-- app    (Python 3.12, Streamlit :8501, BGE + BM25 models baked into the image)
   |             |  http://qdrant:6333  (Docker network, service name)
   +-- qdrant (vector database :6333, data in the volume qdrant_storage)
```

Stage A, once per PDF: PDF -> pypdf page by page -> LangChain splitter (1000 characters, 150 overlap,
page number kept) -> BGE vector (384 numbers) + BM25 vector -> both stored in Qdrant as named vectors.

Stage B, every question: question -> similarity search (top 20) + BM25 search (top 20) -> RRF in
Qdrant -> best 4 chunks -> Gemini -> answer with page numbers, or `Not found in this PDF.`

### How RRF works
`score(chunk) = sum of 1 / (60 + rank)` over the lists that contain the chunk (rank starts at 1).

| Chunk | Similarity rank | BM25 rank | Score | Position |
|---|---|---|---|---|
| A | 2 | 2 | 1/62 + 1/62 = 0.0323 | 1 |
| B | 1 | not found | 1/61 = 0.0164 | 2 |
| C | not found | 3 | 1/63 = 0.0159 | 3 |

Qdrant counts ranks from 0, so the code passes `k = 61`, which gives exactly `1 / (60 + rank)`.
`src/rrf.py` computes the same numbers in Python, and the tests check that both agree.

## Technology stack
Python 3.12, Streamlit, pypdf, LangChain text splitters, `BAAI/bge-small-en-v1.5` (Hugging Face,
384 dimensions), FastEmbed `Qdrant/bm25`, Qdrant (Docker), Google Gemini API, Docker Compose.

## Folder structure
```
hybrid-rag-docker/
├── Dockerfile                  Linux image: packages and both models
├── docker-compose.yml          qdrant + app, health checks, volumes
├── .dockerignore               keeps .env out of the image
├── docker/download_models.py   build-time model download and check
├── .gitignore, pytest.ini, requirements.txt, requirements-dev.txt
├── .streamlit/config.toml
├── app.py                      Streamlit interface
├── src/                        config, exceptions, models, logging_config, utils, pdf_extractor,
│                               chunker, embeddings, qdrant_db, indexer, dense_search,
│                               sparse_search, rrf, hybrid_search, answer_generator, services
├── scripts/cli.py              checks for each phase
├── evaluation/                 make_sample_pdf.py, sample_handbook.pdf, test_questions.json,
│                               metrics.py, evaluate.py
└── tests/                      ingestion, retrieval, answers, docker files
```

## 1. Required software (Windows)
Only these: **Docker Desktop** (Linux containers, WSL 2 backend), **VS Code** and a browser.
Docker Desktop installs and manages its own WSL 2 backend. You never open Ubuntu.
8 GB RAM is recommended.

## 2. Docker Desktop settings
Start Docker Desktop and wait for "Engine running". In **Settings > General**, "Use the WSL 2 based
engine" must be ticked. Check in PowerShell:
```powershell
docker --version
docker compose version
```

## 3. Open the project
Extract the zip to a folder such as `C:\Projects` (not OneDrive). In VS Code use **File > Open Folder**
and choose the folder that directly contains `Dockerfile` and `app.py`. Click **Trust**.
Open a terminal with **Ctrl + `**.

## 4. Supply Gemini key securely at runtime (PowerShell)
Open a PowerShell terminal in the project folder. Run these two lines; PowerShell prompts for the key without displaying it. The key exists only in this terminal session and is passed to the app container when it starts. It is not saved in a project file or Docker image.
```powershell
$secureKey = Read-Host "Enter Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
```
Do not paste the key into chat, source code, Dockerfile, or screenshots. If you close PowerShell, enter it again in the new session.

## 5. Build the application image
```powershell
docker compose build
```
The first build is long (about 10 to 20 minutes, a few GB of download). It installs the packages and
downloads both models inside Linux. It prints `OK dense model, 384 dimensions` and
`OK BM25 model` near the end. Later builds are fast because layers are cached.

## 6. Start (Run)
```powershell
docker compose up -d
docker compose ps
```
`hybrid-rag-qdrant` and `hybrid-rag-app` should both show `healthy` after a minute.
The app waits for Qdrant to be healthy before it starts.

- App: http://localhost:8501
- Qdrant dashboard: http://localhost:6333/dashboard

## 7. Verify the setup
```powershell
docker compose run --rm app python -m scripts.cli check --gemini
```
You should see `[OK]` for Qdrant, the 384-length BGE vector, the BM25 encoder, the key and Gemini.
Without `--gemini` the Gemini call is skipped.

## 8. Use the app
Upload a PDF (text-based, up to 20 MB). The app shows pages, chunks and the Qdrant storage status.
Type a question and press **Ask Question**. You get the answer with its source pages. The table
and the three tabs compare Similarity (20), BM25 (up to 20) and Hybrid RRF (best 4).
Uploading the same PDF again reuses the stored vectors, with no duplicates.

## 9. Daily commands
```powershell
docker compose logs -f app        # follow the application logs (Ctrl+C to leave)
docker compose logs qdrant
docker compose down               # stop and remove containers; your data is kept
docker compose up -d              # start again
docker compose restart app
docker compose up -d --force-recreate app   # after changing runtime environment variables
docker compose up -d --build      # after changing code or requirements
```
Do not use `docker compose down -v` as a routine command. It deletes the volume with all indexed PDFs.

## 10. Persistent data and model caching
- **Qdrant data** is in the named volume `qdrant_storage`. It survives restart, `down` and rebuilds.
- **Models** are downloaded once, inside the image, in `/opt/models` (Hugging Face and FastEmbed
  caches). No volume covers that folder, so models are never downloaded again at start-up, and
  nothing is downloaded on Windows. A rebuild after a code change reuses the cached model layer.
  They are downloaded again only if you change `requirements*.txt` or the model values at the top of
  the `Dockerfile`.
- To use another model, change the three `ARG` lines in the `Dockerfile` and the matching values in
  runtime environment variable, then recreate the app.

## 11. Tests and evaluation (inside Docker)
```powershell
docker compose run --rm app pytest
docker compose run --rm app python -m evaluation.evaluate --skip-answers
docker compose run --rm app python -m evaluation.evaluate
```
Results appear in your folder at `evaluation\results\` (the `evaluation` folder is shared with the
container). For your own PDF, put it and a questions file in `evaluation\` and add
`--pdf evaluation/my.pdf --questions evaluation/my_questions.json`.

`pytest` uses small stand-in encoders and an in-memory Qdrant, so it proves the code paths work, not
the search quality. Only `evaluation.evaluate` measures quality with the real models.

| Metric | Meaning |
|---|---|
| Hit@4 | Share of the 15 answerable questions with a correct page in the top 4 |
| MRR@4 | Average of 1 / rank of the first correct page (higher is better) |
| Correct answers | Required keywords present; unanswerable questions need the exact refusal text |
| Correct page cited | Gemini itself cited a correct page |

The 20 questions are 8 exact-term, 7 reworded and 5 unanswerable. Keyword matching can misjudge an
answer, so read `evaluation_results.json` before reporting numbers.

### Recorded results
Not yet run. Paste the table from `evaluation\results\evaluation_summary.md` here after running.

## 12. Troubleshooting
| Problem | Fix |
|---|---|
| `docker` not recognised, or cannot connect to the Docker API | Start Docker Desktop, wait for "Engine running", reopen the terminal |
| Build fails while downloading | Check internet, VPN or proxy and run `docker compose build` again |
| Build fails with "no space left on device" | Docker Desktop > Settings > Resources, or `docker builder prune` |
| `app` stays `starting` or `unhealthy` | `docker compose logs app` |
| Port 8501 or 6333 already in use | Stop the other program, or change the left-hand port number in `docker-compose.yml` |
| App says `GEMINI_API_KEY is missing` | Set `$env:GEMINI_API_KEY` in the same PowerShell session, then run `docker compose up -d --force-recreate app` |
| Gemini 429 quota error | Wait and retry; for evaluation use `--delay 15` |
| Gemini 404 model error | Set `$env:GEMINI_MODEL` in PowerShell, recreate the app |
| Cannot connect to Qdrant | `docker compose ps`; start with `docker compose up -d` |
| "No text could be extracted" | The PDF is scanned; OCR is not supported |
| Changed runtime environment variable has no effect | Set it in the current PowerShell session and use `--force-recreate` |

## 13. Upload to GitHub
```powershell
git init
git add .
git status          # .env must NOT be listed
git commit -m "Hybrid RAG PDF question answering with Docker"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/hybrid-rag-pdf-qa.git
git push -u origin main
```
If a key is ever pushed, delete it in Google AI Studio and create a new one.

## Limitations
Scanned PDFs and tables may not work well; English only; the model can still be wrong, so check the
source chunks; a chunk never crosses a page; your question and the 4 retrieved chunks are sent to Google.
