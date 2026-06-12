"""
Setup:
    1. Install Ollama from https://ollama.com
    2. Run: ollama pull llama3.2
    3. Run: pip install pypdf langchain-text-splitters sentence-transformers chromadb requests rank-bm25
    4. Run: python file
"""

import re
import math
import requests
from collections import defaultdict
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

# ---- CONFIG ----

PDF_PATH = "scouting_for_boys.pdf"
MODEL = "llama3.2"


# PART 1: Extract text from PDF


def extract_text(pdf_path):
    """Extract text from each page of the PDF."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append({
            "page_num": i + 1,
            "text": page.extract_text() or "",
        })
    return pages


# PART 2: Detect chapters (so we can cite sources)


YARN_RE = re.compile(r"CAMP\s*FIRE\s+YARN\s*(?:NO\.?\s*)?(\d+)", re.IGNORECASE)

YARN_TITLES = {
    1: "Scouts' Work", 2: "What Scouts Do", 3: "Becoming a Scout",
    4: "Scout Patrols", 5: "Life in the Open", 6: "Sea and Air Scouting",
    7: "Signals and Commands", 8: "Pioneering", 9: "Camping",
    10: "Camp Cooking", 11: "Observation of Sign", 12: "Spooring",
    13: "Reading Sign", 14: "Stalking", 15: "Animals", 16: "Plants",
    17: "Endurance", 18: "Health-Giving Habits", 19: "Prevention of Disease",
    20: "Chivalry to Others", 21: "Self-Discipline", 22: "Self-Improvement",
    23: "Be Prepared for Accidents", 24: "Accidents", 25: "Helping Others",
    26: "Citizenship", 27: "Our Commonwealth", 28: "Our World-Wide Brotherhood",
}


def detect_chapter(page_text):
    """Find chapter header on a page. Returns 'Yarn 3 – Becoming a Scout' etc."""
    matches = list(YARN_RE.finditer(page_text))
    if matches:
        num = int(matches[-1].group(1))
        return f"Yarn {num} – {YARN_TITLES.get(num, '')}"
    return None


# PART 3: Chunk text with metadata

def chunk_document(pages, chunk_size=800, chunk_overlap=200):
    """Split pages into chunks, each tagged with chapter + page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    current_chapter = "Preface"

    for page in pages:
        detected = detect_chapter(page["text"])
        if detected:
            current_chapter = detected

        for i, text in enumerate(splitter.split_text(page["text"])):
            text = text.strip()
            if len(text) < 30:
                continue
            chunks.append({
                "text": text,
                "page": page["page_num"],
                "chapter": current_chapter,
            })

    return chunks

# PART 4: Build the vector store

def build_index(chunks, embedder):
    """Embed all chunks and store in ChromaDB."""
    db = chromadb.PersistentClient(path="chroma_db", settings=Settings(anonymized_telemetry=False))
    collection = db.get_or_create_collection("scout_rag", metadata={"hnsw:space": "cosine"})

    if collection.count() == 0:
        print("  Embedding chunks (first run takes ~30 seconds)...")
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            texts = [c["text"] for c in batch]
            metas = [{"page": c["page"], "chapter": c["chapter"]} for c in batch]
            embeddings = embedder.encode(texts).tolist()
            collection.add(
                ids=[f"c{i + j}" for j in range(len(batch))],
                documents=texts,
                metadatas=metas,
                embeddings=embeddings,
            )
        print(f"  Indexed {collection.count()} chunks")
    else:
        print(f"  Loaded existing index ({collection.count()} chunks)")

    return collection



# PART 5: Three retrieval strategies

def dense_search(collection, embedder, query, top_k=5):
    """Semantic search using embeddings."""
    q_emb = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=top_k,
                               include=["documents", "metadatas", "distances"])
    return [
        {"text": doc, "metadata": meta, "distance": round(dist, 4)}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def bm25_search(bm25_index, chunks, query, top_k=5):
    """Keyword search using BM25."""
    scores = bm25_index.get_scores(query.lower().split())
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {"text": chunks[idx]["text"], "metadata": {"page": chunks[idx]["page"],
         "chapter": chunks[idx]["chapter"]}, "score": round(float(s), 4)}
        for idx, s in ranked
    ]


def hybrid_search(collection, embedder, bm25_index, chunks, query, top_k=5):
    """Combine dense + BM25 using Reciprocal Rank Fusion."""
    dense = dense_search(collection, embedder, query, top_k=top_k * 2)
    sparse = bm25_search(bm25_index, chunks, query, top_k=top_k * 2)

    scores = defaultdict(float)
    doc_map = {}
    k = 60  # RRF constant

    for result_list in [dense, sparse]:
        for rank, doc in enumerate(result_list, start=1):
            key = doc["text"][:200]
            scores[key] += 1.0 / (k + rank)
            doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{**doc_map[key], "rrf_score": round(score, 6)} for key, score in ranked]


# PART 6: Evaluation metrics

EVAL_SET = [
    {"question": "What is the Scout motto?",
     "keywords": ["Be Prepared", "motto"]},
    {"question": "How many scouts form a patrol?",
     "keywords": ["patrol", "six", "eight", "Patrol Leader"]},
    {"question": "What are the key points of the Scout Law?",
     "keywords": ["Scout Law", "honour", "loyal", "obedience"]},
    {"question": "How should a scout make a fire?",
     "keywords": ["fire", "tinder", "kindling"]},
    {"question": "What is Kim's Game?",
     "keywords": ["Kim", "game", "observation", "memory"]},
    {"question": "What does the book say about first aid?",
     "keywords": ["first aid", "accident", "bleeding"]},
    {"question": "What does Baden-Powell say about tracking?",
     "keywords": ["tracking", "spooring", "footprint"]},
    {"question": "What is the Scout Promise?",
     "keywords": ["promise", "oath", "honour", "duty"]},
    {"question": "What does the book teach about knot tying?",
     "keywords": ["knot", "reef", "bowline", "hitch"]},
    {"question": "How does Baden-Powell describe a good citizen?",
     "keywords": ["citizen", "service", "community"]},
    {"question": "What does the book say about health and fitness?",
     "keywords": ["health", "exercise", "fitness", "smoking"]},
    {"question": "How should scouts practice stalking?",
     "keywords": ["stalking", "silent", "camouflage"]},
    {"question": "What does the book say about chivalry?",
     "keywords": ["chivalry", "knight", "honour"]},
    {"question": "What role does the patrol system play?",
     "keywords": ["patrol system", "leader", "teamwork"]},
    {"question": "What started the Scout movement?",
     "keywords": ["Brownsea", "1907", "camp", "movement"]},
    {"question": "What does the book say about map reading?",
     "keywords": ["map", "compass", "direction", "north"]},
    {"question": "What does the book say about saving life?",
     "keywords": ["saving life", "rescue", "drowning"]},
    {"question": "What did Baden-Powell learn from the Zulus?",
     "keywords": ["Zulu", "Africa", "tracking"]},
    {"question": "What does the book say about camp cooking?",
     "keywords": ["cooking", "camp", "food"]},
    {"question": "What does the book say about self-improvement?",
     "keywords": ["self-improvement", "thrift", "cheerful"]},
]


def is_relevant(text, keywords):
    """A chunk is relevant if it contains any of the expected keywords."""
    t = text.lower()
    return any(kw.lower() in t for kw in keywords)


def hit_rate(results, keywords, k):
    return 1.0 if any(is_relevant(r["text"], keywords) for r in results[:k]) else 0.0


def mrr(results, keywords):
    for rank, r in enumerate(results, 1):
        if is_relevant(r["text"], keywords):
            return 1.0 / rank
    return 0.0


def precision_at_k(results, keywords, k):
    top = results[:k]
    return sum(1 for r in top if is_relevant(r["text"], keywords)) / len(top) if top else 0.0


def ndcg_at_k(results, keywords, k):
    dcg = sum(
        (1.0 if is_relevant(r["text"], keywords) else 0.0) / math.log2(i + 2)
        for i, r in enumerate(results[:k])
    )
    n_rel = sum(1 for r in results[:k] if is_relevant(r["text"], keywords))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(max(n_rel, 1)))
    return dcg / idcg if idcg > 0 else 0.0


def run_evaluation(search_fn, eval_set, k=5):
    """Run all metrics over the evaluation set."""
    hr, m, p, n = [], [], [], []
    for sample in eval_set:
        results = search_fn(sample["question"])
        kw = sample["keywords"]
        hr.append(hit_rate(results, kw, k))
        m.append(mrr(results, kw))
        p.append(precision_at_k(results, kw, k))
        n.append(ndcg_at_k(results, kw, k))
    count = len(eval_set)
    return {
        "hit_rate": round(sum(hr) / count, 4),
        "mrr": round(sum(m) / count, 4),
        "precision": round(sum(p) / count, 4),
        "ndcg": round(sum(n) / count, 4),
    }


# PART 7: Ask questions using Ollama (local LLM)


def ask_llm(question, context, model=MODEL):
    """Send question + context to Ollama and get an answer."""
    prompt = f"""Answer the question using only this context from "Scouting for Boys".
Cite the chapter and page number in your answer.
If the context doesn't contain the answer, say so.

Context:
{context}

Question: {question}"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
    )

    if response.ok:
        return response.json()["response"]
    return "Error: Is Ollama running? Start it with: ollama serve"


# MAIN

if __name__ == "__main__":

    # ---- Step 1: Ingest ----
    print("📄 Step 1: Extracting PDF...")
    pages = extract_text(PDF_PATH)
    print(f"   {len(pages)} pages")

    # ---- Step 2: Chunk ----
    print("✂️  Step 2: Chunking...")
    chunks = chunk_document(pages)
    print(f"   {len(chunks)} chunks")

    # ---- Step 3: Index ----
    print("🔢 Step 3: Building index...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    collection = build_index(chunks, embedder)

    # ---- Step 4: BM25 index ----
    print("📝 Step 4: Building BM25 index...")
    bm25_index = BM25Okapi([c["text"].lower().split() for c in chunks])

    # ---- Step 5: Evaluation ----
    print("\n📊 Step 5: Running retrieval evaluation...\n")

    dense_eval = run_evaluation(
        lambda q: dense_search(collection, embedder, q), EVAL_SET
    )
    bm25_eval = run_evaluation(
        lambda q: bm25_search(bm25_index, chunks, q), EVAL_SET
    )
    hybrid_eval = run_evaluation(
        lambda q: hybrid_search(collection, embedder, bm25_index, chunks, q), EVAL_SET
    )

    print(f"   {'Strategy':<20} {'Hit Rate':>10} {'MRR':>8} {'P@5':>8} {'NDCG@5':>8}")
    print(f"   {'-' * 54}")
    for name, res in [("Dense (cosine)", dense_eval),
                      ("BM25 (keyword)", bm25_eval),
                      ("Hybrid (RRF)", hybrid_eval)]:
        print(f"   {name:<20} {res['hit_rate']:>10.4f} {res['mrr']:>8.4f}"
              f" {res['precision']:>8.4f} {res['ndcg']:>8.4f}")

    # ---- Step 6: Interactive Q&A ----
    print("\n" + "=" * 50)
    print("  Ask anything about Scouting for Boys!")
    print("  Running locally with Ollama — no API costs")
    print("  Type 'quit' to exit")
    print("=" * 50 + "\n")

    while True:
        question = input("You: ").strip()
        if not question or question.lower() in ("quit", "exit", "q"):
            break

        # Retrieve with hybrid
        hits = hybrid_search(collection, embedder, bm25_index, chunks, question)

        # Build context with source info
        context_parts = []
        for i, h in enumerate(hits, 1):
            meta = h["metadata"]
            context_parts.append(f"[{i}] ({meta['chapter']}, p.{meta['page']})\n{h['text']}")
        context = "\n\n".join(context_parts)

        # Generate answer
        answer = ask_llm(question, context)
        print(f"\nAnswer: {answer}")

        # Show sources
        print("\nSources:")
        for h in hits[:3]:
            meta = h["metadata"]
            print(f"  - {meta['chapter']}, page {meta['page']}")
        print()