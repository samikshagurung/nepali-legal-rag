
"""
step3_embed_store.py  –  Build FAISS Index + TF-IDF for Hybrid Retrieval
=========================================================================
Embedding model: syubraj/sentence_similarity_nepali_v2
  - Pure Nepali SBERT model
  - 50,000 token Devanagari vocabulary
  - 768-dimensional embeddings
  - Fine-tuned specifically for Nepali sentence similarity
  - Handles formal/archaic legal Nepali vocabulary correctly

Also saves TF-IDF matrix for hybrid retrieval in step5_rag_generate.py
"""

import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from step2_chunk import chunk_documents

# ─────────────────────────────────────────────────────────────────────
#  MODEL  –  Nepali SBERT, 768d, Devanagari vocabulary
# ─────────────────────────────────────────────────────────────────────
MODEL_NAME  = "syubraj/sentence_similarity_nepali_v2"
BASE_OUTPUT = "output"


# ─────────────────────────────────────────────────────────────────────
#  BUILD INDEX
# ─────────────────────────────────────────────────────────────────────

def build_index(domain: str):
    """
    Build and save:
      output/<domain>/faiss.index   – FAISS cosine similarity index
      output/<domain>/metadata.pkl  – chunk list
      output/<domain>/tfidf.pkl     – TF-IDF vectorizer + matrix
    """

    print("\n" + "=" * 70)
    print(f"🔍  Building index for: {domain.upper()}")
    print("=" * 70)

    # ── 1. Load chunks ────────────────────────────────────────────────
    print(" Loading chunks…")
    chunks = chunk_documents(domain, verbose=False)

    if not chunks:
        raise ValueError(f"No chunks found for domain '{domain}'")

    texts = [c["text"] for c in chunks]
    print(f"✅ {len(chunks)} chunks loaded")

    # Show 3 samples
    print("\n📊  Sample chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        sec     = chunk["metadata"].get("section_no", "?")
        sub     = chunk["metadata"].get("subsection") or ""
        preview = chunk["text"][:90].replace("\n", " ")
        print(f"   [{i}] दफा {sec} {sub}: {preview}…")

    # ── 2. Load Nepali SBERT model ────────────────────────────────────
    print(f"\n🤖  Loading Nepali embedding model: {MODEL_NAME}")
    print("    ✦ Pure Nepali SBERT — 50k Devanagari vocabulary")
    print("    ✦ First run downloads ~500 MB (cached after that)")
    model = SentenceTransformer(MODEL_NAME)

    # ── 3. Generate embeddings ────────────────────────────────────────
    print(f"\n⚙️   Encoding {len(texts)} chunks…")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True,
    ).astype("float32")

    # Normalize for cosine similarity via inner product
    faiss.normalize_L2(embeddings)
    print(f"✅  Embeddings shape: {embeddings.shape[0]} × {embeddings.shape[1]}")

    # ── 4. Build FAISS index ──────────────────────────────────────────
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner Product on normalized = cosine
    index.add(embeddings)
    print(f"✅  FAISS index built: {index.ntotal} vectors, dim={dim}")

    # ── 5. Build TF-IDF matrix (for hybrid retrieval) ─────────────────
    # char_wb ngrams on Devanagari are very effective for Nepali legal text
    # because morphological variants share character sequences
    print("\n⚙️   Building TF-IDF matrix (char n-grams for Devanagari)…")
    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(texts)
    print(f"✅  TF-IDF matrix: {tfidf_matrix.shape[0]} docs × {tfidf_matrix.shape[1]} features")

    # ── 6. Save all files ─────────────────────────────────────────────
    out_dir    = os.path.join(BASE_OUTPUT, domain)
    os.makedirs(out_dir, exist_ok=True)

    index_path = os.path.join(out_dir, "faiss.index")
    meta_path  = os.path.join(out_dir, "metadata.pkl")
    tfidf_path = os.path.join(out_dir, "tfidf.pkl")

    faiss.write_index(index, index_path)

    with open(meta_path, "wb") as f:
        pickle.dump(chunks, f)

    with open(tfidf_path, "wb") as f:
        pickle.dump({"tfidf": tfidf, "matrix": tfidf_matrix}, f)

    print(f"\n💾  Saved to output/{domain}/")
    print(f"    faiss.index  : {os.path.getsize(index_path) / 1024:.1f} KB")
    print(f"    metadata.pkl : {os.path.getsize(meta_path)  / 1024:.1f} KB")
    print(f"    tfidf.pkl    : {os.path.getsize(tfidf_path) / 1024:.1f} KB")

    return index, chunks, tfidf, tfidf_matrix


# ─────────────────────────────────────────────────────────────────────
#  VERIFY INDEX
# ─────────────────────────────────────────────────────────────────────

def verify_index(domain: str):
    """Load the saved index and run a test query to confirm it works."""

    print("\n" + "=" * 70)
    print(f"🧪  Verifying index for: {domain.upper()}")
    print("=" * 70)

    index_path = os.path.join(BASE_OUTPUT, domain, "faiss.index")
    meta_path  = os.path.join(BASE_OUTPUT, domain, "metadata.pkl")

    if not os.path.exists(index_path):
        print(f"❌  Index not found: {index_path}")
        return False

    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"✅  Index loaded   : {index.ntotal} vectors")
    print(f"✅  Metadata loaded: {len(chunks)} chunks")

    # Realistic test queries for each domain
    test_queries = {
        "citizenship": "बाबु नखुलेको अवस्थामा आमाबाट नागरिकता",
        "traffic":     "हेल्मेट नलगाई सवारी चलाएमा जरिवाना सजाय",
    }
    query = test_queries.get(domain, "कानूनी व्यवस्था")
    print(f"\n🔍  Test query: '{query}'")

    model = SentenceTransformer(MODEL_NAME)
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    scores, ids = index.search(q_emb, 3)

    print(f"\n📊  Top 3 results:")
    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
        chunk   = chunks[idx]
        sec     = chunk["metadata"].get("section_no", "?")
        sub     = chunk["metadata"].get("subsection") or ""
        title   = chunk["metadata"].get("section_title", "")[:40]
        preview = chunk["text"][:120].replace("\n", " ")
        print(f"\n  [{rank}] दफा {sec} {sub}  |  {title}")
        print(f"       Cosine score : {score:.4f}")
        print(f"       {preview}…")

    return True


# ─────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("🏗️   FAISS INDEX BUILDER  –  Nepali Legal Assistant")
    print(f"     Model : {MODEL_NAME}")
    print("=" * 70)

    for domain in ["citizenship", "traffic"]:
        try:
            build_index(domain)
            verify_index(domain)
            print(f"\n{'✅' * 35}")
            print(f"  SUCCESS: {domain.upper()} index ready!")
            print(f"{'✅' * 35}\n")

        except Exception as e:
            import traceback
            print(f"\n❌  ERROR on {domain}: {e}")
            traceback.print_exc()

    print("=" * 70)
    print("🎉  INDEX BUILDING COMPLETE!")
    print("=" * 70)
    print("""
📁  Output structure:
    output/
    ├── citizenship/
    │   ├── faiss.index
    │   ├── metadata.pkl
    │   └── tfidf.pkl
    └── traffic/
        ├── faiss.index
        ├── metadata.pkl
        └── tfidf.pkl

▶️   Next step: python step5_rag_generate.py
""")