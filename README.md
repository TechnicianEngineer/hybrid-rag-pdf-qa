
# Hybrid RAG PDF Question Answering System

A Dockerized PDF question-answering application that lets users upload a PDF, ask questions in natural language, and receive concise answers grounded in the document with source-page references.

The retrieval pipeline combines **semantic search with BGE embeddings** and **keyword search with BM25**. The two ranked result lists are combined using **Reciprocal Rank Fusion (RRF)**, and only the best four chunks are passed to the answer-generation model.

The application runs in Linux containers through Docker Desktop. On Windows, you only need Docker Desktop, VS Code, and a browser—Python and the embedding models do not need to be installed on the host machine.

## Application Screenshots

### 1. Initial Upload Screen

This screenshot shows the application's landing page before a PDF is uploaded. It introduces the **Ask your PDF** workflow and highlights the main techniques used by the system: Hybrid Search, BGE embeddings, BM25, and Reciprocal Rank Fusion (RRF). The upload area allows the user to select a text-based PDF (up to 20 MB).

![Initial PDF Upload Screen](docs/screenshots/image1.png)

### 2. Uploaded PDF with Question and Generated Answer

This screenshot shows the application after a PDF has been uploaded and indexed successfully. The user enters a natural-language question and submits it using the **Ask** button. The generated answer is displayed along with its source page reference, making it easier to verify the response against the original document.

![Uploaded PDF, Question and Generated Answer](docs/screenshots/image2.png)

## Key Features

- **PDF ingestion:** Accepts one text-based PDF at a time, with a 20 MB upload limit and a configurable page limit.
- **Page-aware extraction:** Extracts text page by page and preserves the original page number.
- **Overlapping text chunks:** Splits each page into manageable chunks while retaining page metadata.
- **Hybrid retrieval:** Runs dense semantic retrieval and sparse keyword retrieval in parallel.
- **Rank fusion:** Combines the two ranked lists using Reciprocal Rank Fusion instead of comparing incompatible raw search scores.
- **Grounded answer generation:** Sends only the question and the top four retrieved chunks to the answer-generation model.
- **Source-page references:** Returns the page numbers associated with the supporting retrieved chunks.
- **Persistent vector storage:** Stores dense and sparse vectors in Qdrant, backed by a Docker named volume.
- **Duplicate upload handling:** Reuses an already indexed PDF when its content and indexing settings match.
- **Inspectable retrieval:** Displays the individual Similarity, BM25, and Hybrid RRF results.
- **Docker-based setup:** Runs the app, models, and vector database in Linux containers.

## How It Works

The system has two main stages.

### Stage A — PDF Ingestion and Indexing (Once per PDF)

1. **Validate the upload.** The application checks the file type, size, and page limit.
2. **Extract text page by page.** `pypdf` reads each page. Text is cleaned while the original 1-based page number is retained.
3. **Create chunks.** `RecursiveCharacterTextSplitter` from LangChain splits each page into chunks of 1,000 characters with 150 characters of overlap. A chunk never crosses a page boundary.
4. **Generate dense vectors.** `BAAI/bge-small-en-v1.5` creates a 384-dimensional embedding for each chunk. Embeddings are normalized and generated locally on CPU.
5. **Generate sparse vectors.** FastEmbed's `Qdrant/bm25` model creates keyword-oriented sparse vectors for the same chunks.
6. **Store both vector types.** Qdrant stores the dense vector and sparse BM25 vector as named vectors (`dense` and `bm25`) on the same point. The payload stores the chunk text, chunk index, page number, and filename.

A deterministic collection name is derived from the PDF content and relevant indexing settings. If a complete matching collection already exists, the application reuses it rather than indexing the same PDF again.

### Stage B — Question Retrieval and Answer Generation (For Every Question)

1. **Encode the question twice.** BGE creates a dense query vector (with its recommended search instruction), while BM25 creates a sparse query vector.
2. **Run semantic retrieval.** Qdrant performs cosine-similarity search over the dense vectors and returns up to 20 results.
3. **Run keyword retrieval.** Qdrant searches the sparse BM25 vectors and returns up to 20 matching results (or fewer when there are not enough keyword matches).
4. **Fuse the rankings.** Qdrant's hybrid query applies Reciprocal Rank Fusion to the two prefetch result lists.
5. **Select context.** The four highest-ranked chunks are selected for answer generation.
6. **Generate a grounded response.** The answer-generation model receives the question and those retrieved chunks—not the entire PDF—and is instructed to use only that context. If the context does not contain the answer, it must return `Not found in this PDF.`
7. **Validate the response and page references.** The structured response is parsed, and cited page numbers are restricted to pages represented by the retrieved chunks.

## Architecture

The architecture is unchanged: the Streamlit application and Qdrant run as separate Docker Compose services on the same Docker network.

```text
Windows host
  VS Code + Docker Desktop + browser
              |
              v
       Docker (Linux containers)
       +-------------------------------+
       | app                           |
       | Python 3.12                   |
       | Streamlit :8501               |
       | BGE + BM25 models             |
       |                               |
       |        http://qdrant:6333     |
       +---------------+---------------+
                       |
                       v
       +-------------------------------+
       | qdrant                        |
       | Vector database :6333         |
       | Persistent qdrant_storage     |
       +-------------------------------+

Browser:
  http://localhost:8501

Qdrant dashboard:
  http://localhost:6333/dashboard
```

Docker Compose waits for Qdrant's health check before starting the application. The Qdrant storage volume survives container restarts and image rebuilds.

## Techniques and Components Explained

### 1. Retrieval-Augmented Generation (RAG)

RAG separates information retrieval from answer generation. Rather than asking a language model to answer from its general knowledge, the application first retrieves relevant passages from the uploaded PDF. The answer-generation stage then uses those passages as its context.

This design makes answers document-focused and allows the application to show the source page. It does not guarantee that every generated answer is correct, so users should verify important answers against the source document.

### 2. Dense Semantic Search — BGE

**Model:** `BAAI/bge-small-en-v1.5`  
**Library:** Sentence Transformers  
**Vector size:** 384 dimensions  
**Similarity:** Cosine similarity

Dense embeddings represent text as numeric vectors. Semantically related passages can be retrieved even when the question uses different wording from the PDF. For example, a question asking about an "annual cost" may retrieve a passage that uses the word "fee."

The vectors are normalized, and the query encoder adds the BGE-recommended instruction to the question before encoding it. The model runs locally inside the application container on CPU.

### 3. Sparse Keyword Retrieval — BM25

**Model:** `Qdrant/bm25`  
**Library:** FastEmbed  
**Storage/search:** Qdrant sparse vectors

BM25 is a lexical retrieval technique. It is useful when the query contains specific words, names, phrases, or terminology that also appear in the PDF. The FastEmbed model converts document chunks and questions into sparse representations. Qdrant applies the IDF modifier during search.

Dense and sparse retrieval complement one another: semantic search captures meaning, while BM25 helps preserve exact-term matching.

### 4. Hybrid Search

The application runs both retrieval methods for each question:

| Retrieval Path | What It Is Good At | Configured Result Limit |
|---|---|---:|
| BGE semantic similarity | Meaning and paraphrases | 20 |
| BM25 keyword search | Exact words and terminology | Up to 20 |
| Hybrid RRF | Combining both rankings | Best 4 |

The application also displays the individual result lists so users can inspect what each retrieval method found.

### 5. Reciprocal Rank Fusion (RRF)

Cosine similarity and BM25 scores are on different scales. Directly adding their raw scores would therefore be inappropriate. RRF avoids this by using each result's rank rather than its raw score.

The configured formula is:

```text
RRF score(chunk) = Σ 1 / (k + rank)
```

where `k = 60`, and ranks start at 1. A chunk appearing in both lists receives a contribution from each list. Chunks are then ordered by their combined score, and the top four are selected.

Example:

| Chunk | Similarity Rank | BM25 Rank | RRF Score |
|---|---:|---:|---:|
| A | 2 | 2 | 1/62 + 1/62 = 0.0323 |
| B | 1 | — | 1/61 = 0.0164 |
| C | — | 3 | 1/63 = 0.0159 |

Qdrant counts positions from zero internally. The implementation passes `k = 61` to Qdrant so its calculation is equivalent to the 1-based formula above. `src/rrf.py` also implements the calculation independently for explanation and tests.

### 6. Chunking and Page Metadata

The LangChain recursive character splitter uses paragraph breaks, line breaks, sentence boundaries, spaces, and finally individual characters as splitting separators. The configured chunk size is 1,000 characters, with 150 characters of overlap.

Each PDF page is split separately. Every chunk therefore has one original page number, which is stored in Qdrant and can be used when displaying source references.

### 7. Qdrant Vector Database

Qdrant stores both named vectors for each chunk:

- `dense` — 384-dimensional BGE vector, using cosine distance.
- `bm25` — Sparse keyword vector, with IDF modification.

The point payload contains `chunk_index`, `page_number`, `text`, and `filename`. Qdrant's named-vector design allows the application to run dense search, sparse search, and hybrid fusion against the same indexed chunks.

### 8. Answer Generation and Grounding

The answer generator uses the Google Gemini API through the `google-genai` SDK. It receives only the user's question and the four chunks selected by Hybrid RRF.

The prompt instructs the model to:

- Use only the supplied chunk content.
- Avoid guessing or using outside knowledge.
- Return `Not found in this PDF.` when the retrieved context does not contain the answer.
- Provide supporting page numbers in a structured response.

The response is validated using a Pydantic schema. The application checks that returned page numbers belong to the retrieved context. If the model does not provide a usable page citation, the application marks the pages as inferred from the retrieved chunks.

### 9. Docker and Model Packaging

The `Dockerfile` uses Python 3.12 slim. It installs CPU-only PyTorch, installs the project dependencies, downloads and verifies the BGE and BM25 models during image build, and then copies the application into the image.

The models are stored in `/opt/models` inside the image. This avoids downloading them on every container start. The application runs as a non-root user.

The `.dockerignore` prevents local secrets such as `.env` from being copied into the image. Docker Compose passes environment variables to the app at runtime.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| User interface | Streamlit |
| PDF text extraction | pypdf |
| Text chunking | LangChain text splitters |
| Dense embeddings | Sentence Transformers, `BAAI/bge-small-en-v1.5` |
| Sparse retrieval | FastEmbed, `Qdrant/bm25` |
| Vector database | Qdrant |
| Hybrid ranking | Reciprocal Rank Fusion (RRF) |
| Answer generation | Google Gemini API (`google-genai`) |
| Data validation | Pydantic |
| Containerization | Docker, Docker Compose |
| Testing | pytest |
| Evaluation | Custom retrieval and answer evaluation scripts |

## Project Structure

```text
hybrid-rag-docker/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── app.py
├── docker/
│   └── download_models.py
├── docs/
│   └── screenshots/
│       ├── image1.png
│       └── image2.png
├── src/
│   ├── config.py
│   ├── exceptions.py
│   ├── models.py
│   ├── logging_config.py
│   ├── utils.py
│   ├── pdf_extractor.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── qdrant_db.py
│   ├── indexer.py
│   ├── dense_search.py
│   ├── sparse_search.py
│   ├── rrf.py
│   ├── hybrid_search.py
│   ├── answer_generator.py
│   └── services.py
├── scripts/
│   └── cli.py
├── evaluation/
│   ├── make_sample_pdf.py
│   ├── sample_handbook.pdf
│   ├── test_questions.json
│   ├── metrics.py
│   └── evaluate.py
└── tests/
    ├── conftest.py
    ├── test_ingestion.py
    ├── test_retrieval.py
    ├── test_answers.py
    └── test_docker_files.py
```

## Setup and Run (Windows)

### Prerequisites

Install and start:

- Docker Desktop, configured to use the WSL 2 based engine and Linux containers.
- Visual Studio Code.
- A web browser.

8 GB RAM is recommended. Python, pip, and the embedding models do not need to be installed directly on Windows.

### 1. Extract and Open the Project

Extract the ZIP to a local folder such as `C:\Projects` (preferably not inside OneDrive). In VS Code, select **File → Open Folder** and open the folder that directly contains `Dockerfile` and `app.py`. Trust the folder and open the integrated terminal using **Ctrl + `**.

Check that Docker is available:

```powershell
docker --version
docker compose version
```

### 2. Configure the Gemini API Key

Create the local environment file:

```powershell
copy .env.example .env
code .env
```

Add your API key to the `GEMINI_API_KEY` setting in `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

Keep the key private. Do not commit `.env`, paste the key into source code, or share screenshots containing it. The `.env` file is read at container runtime and is not copied into the Docker image.

### 3. Build the Docker Images

```powershell
docker compose build
```

The first build can take around 10–20 minutes and requires an internet connection. It installs the dependencies and downloads both embedding models into the Linux image. The model-download step verifies the dense model and BM25 model. Later builds can reuse cached Docker layers.

### 4. Start the Application

```powershell
docker compose up -d
docker compose ps
```

Wait until both `hybrid-rag-qdrant` and `hybrid-rag-app` are healthy.

Open the application:

- **Streamlit app:** http://localhost:8501
- **Qdrant dashboard:** http://localhost:6333/dashboard

### 5. Verify the Environment

```powershell
docker compose run --rm app python -m scripts.cli check --gemini
```

The check should report successful connectivity to Qdrant, the expected 384-dimensional BGE model, the BM25 encoder, the configured API key, and Gemini. Omitting `--gemini` skips the Gemini API check.

### 6. Use the Application

1. Open http://localhost:8501.
2. Upload a text-based PDF (up to 20 MB).
3. Wait until the PDF is indexed and the ready status is displayed.
4. Enter a question in the **Your question** field.
5. Select **Ask Question**.
6. Read the answer and its source page.
7. Inspect the Similarity, BM25, and Hybrid RRF tabs to compare retrieved chunks.

Uploading the same PDF again with the same indexing settings reuses its existing collection when the stored index is complete.

## Configuration

Settings are loaded from `.env`. The defaults in the project include:

| Setting | Default | Purpose |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Answer-generation model |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant URL default; Compose overrides this to `http://qdrant:6333` inside the app container |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embedding model |
| `EMBEDDING_DIM` | `384` | Dense vector dimensions |
| `BM25_MODEL` | `Qdrant/bm25` | Sparse embedding model |
| `BM25_AVG_LEN` | `130` | BM25 average document length setting |
| `CHUNK_SIZE` | `1000` | Chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap in characters |
| `TOP_K` | `20` | Candidate count per retrieval method |
| `FINAL_K` | `4` | Number of fused chunks sent to answer generation |
| `RRF_K` | `60` | RRF rank constant |
| `MAX_PDF_MB` | `20` | Maximum PDF upload size |
| `MAX_PDF_PAGES` | `500` | Maximum PDF page count |
| `LOG_LEVEL` | `INFO` | Application log level |

Do not change the model name or embedding dimension independently: the Qdrant collection schema must match the dense embedding model's output dimension.

## Useful Docker Commands

Run these commands from the project folder:

```powershell
# Follow application logs (Ctrl+C exits log view)
docker compose logs -f app

# View Qdrant logs
docker compose logs qdrant

# Stop and remove containers (the Qdrant volume is retained)
docker compose down

# Start existing containers again
docker compose up -d

# Restart only the app container
docker compose restart app

# Recreate the app after editing .env
docker compose up -d --force-recreate app

# Rebuild and start after code or dependency changes
docker compose up -d --build
```

**Important:** Do not use `docker compose down -v` unless you intentionally want to delete the `qdrant_storage` volume and all indexed PDF data.

## Persistent Storage and Model Cache

- **Indexed PDF data:** Stored in the Docker named volume `qdrant_storage`. It survives ordinary container stops, `docker compose down`, and image rebuilds.
- **Embedding models:** Stored in `/opt/models` inside the app image. They are downloaded at build time and are not stored in the Qdrant volume.
- **Evaluation files:** The local `evaluation` folder is mounted into `/app/evaluation` in the container, so evaluation output is available on the host.
- **API key:** Supplied at runtime through `.env`; it is not baked into the image.

If you change dependencies or model build arguments, rebuild the image. A code-only rebuild can reuse cached model layers.

## Tests and Evaluation

Run the test suite inside Docker:

```powershell
docker compose run --rm app pytest
```

Run retrieval evaluation without answer-generation API calls:

```powershell
docker compose run --rm app python -m evaluation.evaluate --skip-answers
```

Run the full evaluation:

```powershell
docker compose run --rm app python -m evaluation.evaluate
```

Results are written under `evaluation/results/`. To evaluate a different PDF, place it and a matching questions JSON file in `evaluation/`, then pass the corresponding `--pdf` and `--questions` arguments.

The pytest suite uses stand-in encoders and an in-memory Qdrant where appropriate. It verifies application code paths; it does not measure real-world retrieval quality. The evaluation script uses the actual models.

| Metric | Meaning |
|---|---|
| Hit@4 | Share of answerable questions with a correct page in the top four retrieved chunks |
| MRR@4 | Mean reciprocal rank of the first correct page in the top four |
| Correct answers | Whether required keywords appear; unanswerable questions require the configured refusal text |
| Correct page cited | Whether the generated answer cites a correct page |

The included question set contains exact-term, reworded, and unanswerable questions. Keyword-based answer checks can misjudge valid wording, so inspect the detailed evaluation results before reporting metrics.

### Recorded Results

Evaluation results have not yet been recorded in this README. Run the evaluation commands and add the measured results from `evaluation/results/evaluation_summary.md` here.

## Troubleshooting

| Problem | Suggested Fix |
|---|---|
| `docker` is not recognised or Docker API cannot be reached | Start Docker Desktop, wait for **Engine running**, and reopen the terminal. |
| Image build fails while downloading packages or models | Check the internet connection, VPN, or proxy, then retry `docker compose build`. |
| Build reports `no space left on device` | Check Docker Desktop resource/storage settings; remove unused build cache only if safe. |
| App remains `starting` or `unhealthy` | Inspect `docker compose logs app` and `docker compose ps`. |
| Port 8501 or 6333 is already in use | Stop the conflicting process or change the host-side port mapping in `docker-compose.yml`. |
| `GEMINI_API_KEY is missing` | Check the `.env` file and recreate the app with `docker compose up -d --force-recreate app`. |
| Gemini returns a 429 quota/rate-limit error | Wait and retry; evaluation supports a delay option. |
| Gemini returns a 404 model error | Check `GEMINI_MODEL` in `.env`, then recreate the app container. |
| Qdrant connection fails | Check `docker compose ps`, then run `docker compose up -d`. |
| No text can be extracted | The PDF may be scanned or image-only. OCR is not included. |
| Changes to `.env` do not take effect | Recreate the app container; a simple restart may not reload changed environment values. |

## Push the Project to GitHub

Before pushing, confirm that `.env` is ignored and does not appear in `git status`.

```powershell
git init
git add .
git status
git commit -m "Hybrid RAG PDF question answering with Docker"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/hybrid-rag-pdf-qa.git
git push -u origin main
```

If an API key is accidentally pushed, revoke it in the provider dashboard and create a replacement key.

## Limitations and Security Notes

- Scanned/image-only PDFs are not supported because OCR is not implemented.
- PDF tables and complex layouts may not extract into a useful reading order.
- The current configuration is intended for English-language documents.
- Answers depend on the quality of extracted text and retrieved chunks; verify important answers against the original PDF.
- The model can produce incorrect statements even when instructed to use only retrieved context.
- Only the question and the four retrieved chunks are sent to the Gemini API.
- Keep API keys in `.env`; never commit or share them.

## License

Add a license file and license details here if you intend to distribute the project publicly.
