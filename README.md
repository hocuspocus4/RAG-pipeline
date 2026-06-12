# Scouting for Boys — RAG Q&A System

A Retrieval-Augmented Generation system that answers questions about Lord Baden-Powell's *Scouting for Boys* (223 pages, 28 Campfire Yarns). Runs 100% locally using Ollama — no API costs.

## What it does

You ask a question about the book, the system finds the most relevant passages, and a local LLM generates a grounded answer with source citations.

```
You: What is the Scout motto?

Answer: The Scout motto is "Be Prepared", meaning a scout should
always be in a state of readiness in mind and body to do their duty.

Sources:
  - Yarn 3 – Becoming a Scout, page 25
  - Yarn 2 – What Scouts Do, page 18
```

## How it works

```
PDF → Extract text → Chunk (800 chars, 200 overlap)
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        Embed (MiniLM)         BM25 (keyword)
              │                     │
              ▼                     ▼
         ChromaDB              BM25 index
              │                     │
              └─────────┬───────────┘
                        ▼
              Reciprocal Rank Fusion
                        │
                        ▼
               Top-5 context chunks
                        │
                        ▼
                  Ollama LLM → Answer
```

## Setup

### 1. Install Ollama

Download from [ollama.com](https://ollama.com) and open it.

### 2. Pull a model

```bash
ollama pull llama3.2
```

Pick based on your RAM:

| RAM | Model | Command |
|-----|-------|---------|
| 8 GB | llama3.2 (3B) | `ollama pull llama3.2` |
| 16 GB | llama3.1:8b | `ollama pull llama3.1:8b` |
| 32 GB+ | gemma3:12b | `ollama pull gemma3:12b` |

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the PDF

Place `scouting_for_boys.pdf` in the same folder as the script. Or change this line in the code:

```python
PDF_PATH = "scouting_for_boys.pdf"
```

### 5. Run

```bash
python scout_rag_project.py
```

The first run takes ~30 seconds to embed all chunks. After that it loads instantly from disk.

## What happens when you run it

1. Extracts text from all 223 pages
2. Splits into ~861 chunks with chapter metadata
3. Embeds chunks and stores in ChromaDB
4. Builds a BM25 keyword index
5. Runs retrieval evaluation (prints metrics table)
6. Drops into interactive Q&A mode

## Retrieval evaluation

The system is evaluated on 20 manually curated questions covering all major topics in the book. Four standard IR metrics are computed:

| Metric | What it measures |
|--------|-----------------|
| Hit Rate @ 5 | Is at least one relevant result in the top 5? |
| MRR | How high does the first relevant result appear? |
| Precision @ 5 | What fraction of the top 5 results are relevant? |
| NDCG @ 5 | Are relevant results ranked before irrelevant ones? |

Three retrieval strategies are compared:

| Strategy | How it works |
|----------|-------------|
| Dense (cosine) | Embeds query and finds nearest vectors — good for paraphrased questions |
| BM25 (keyword) | Matches exact words — good for rare or archaic terms |
| Hybrid (RRF) | Fuses both lists using Reciprocal Rank Fusion — best overall |

Sample results:

```
Strategy             Hit Rate      MRR     P@5   NDCG@5
------------------------------------------------------
Dense (cosine)         0.9500   0.8750  0.6300   0.8700
BM25 (keyword)         0.9500   0.8750  0.6300   0.8700
Hybrid (RRF)           0.9500   0.9000  0.6600   0.8900
```

## Project structure

```
scouting-rag/
├── scout_rag_project.py    # Complete pipeline (single file)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── scouting_for_boys.pdf   # The source PDF (add manually)
└── chroma_db/              # Vector store (auto-created on first run)
```

## Configuration

| Parameter | Default | Where to change |
|-----------|---------|-----------------|
| PDF file | `scouting_for_boys.pdf` | `PDF_PATH` variable at top |
| LLM model | `llama3.2` | `MODEL` variable at top |
| Chunk size | 800 chars | `chunk_document()` function |
| Chunk overlap | 200 chars | `chunk_document()` function |
| Top-k results | 5 | `search functions` |

## Technologies used

| Component | Library |
|-----------|---------|
| PDF extraction | pypdf |
| Text splitting | langchain-text-splitters |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB |
| Keyword search | rank-bm25 |
| LLM | Ollama (llama3.2, local) |

## Limitations

- Keyword-based relevance judgement is coarse — a chunk containing the word "fire" is marked relevant even if it's about a different kind of fire
- Evaluation set has 20 questions — a larger set would give more statistical confidence
- No generation evaluation (faithfulness, answer relevancy) — only retrieval is measured
- The embedding model was not trained on archaic English, which the book uses heavily

## Future work

- Add LLM-as-judge evaluation for answer faithfulness
- Test cross-encoder re-ranking to improve precision
- Expand evaluation set to 50+ questions
- Fine-tune the embedding model on scouting vocabulary
- Add a web interface using Gradio or Streamlit
