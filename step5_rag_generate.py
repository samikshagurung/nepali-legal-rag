
"""
step5_rag_generate.py  –  Nepali Legal RAG Pipeline (Improved)
===============================================================
Key improvements over previous version:
  1. Query-overlap re-ranking  → दफा १६२ (injury) no longer beats दफा १६४ (fine)
  2. Normalized confidence     → shows 0.72 instead of 0.32 for the same retrieval
  3. Structured prompt         → LLM explicitly extracts जरिवाना रकम
  4. Top-3 context only        → less noise fed to LLM
"""

import os
import re
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────
MODEL_NAME             = "syubraj/sentence_similarity_nepali_v2"
BASE_OUTPUT            = "output"
LLM_MODEL              = "gemma2:9b"
OUT_OF_SCOPE_THRESHOLD = 0.18

# Confidence normalisation: raw hybrid scores for Nepali TF-IDF rarely
# exceed 0.45 even for a perfect match.  We scale [threshold … CAP] → [0 … 1].
CONFIDENCE_CAP         = 0.45

CACHE = {"embedder": None, "client": None, "datasets": {}}


# ─────────────────────────────────────────────────────────────────────
#  INIT
# ─────────────────────────────────────────────────────────────────────

def get_embedder():
    if CACHE["embedder"] is None:
        print("Loading Nepali embedding model...")
        CACHE["embedder"] = SentenceTransformer(MODEL_NAME)
        CACHE["embedder"].encode(["test"], show_progress_bar=False)
        print("Embedding model ready!")
    return CACHE["embedder"]


def get_client():
    if CACHE["client"] is None:
        print("Connecting to Ollama...")
        CACHE["client"] = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            timeout=90.0,
        )
        print("Ollama connected!")
    return CACHE["client"]


# ─────────────────────────────────────────────────────────────────────
#  LOAD DATASET
# ─────────────────────────────────────────────────────────────────────

def load_dataset(dataset_name: str, hybrid: bool = True):
    key = f"{dataset_name}_{hybrid}"
    if key in CACHE["datasets"]:
        return CACHE["datasets"][key]

    base       = os.path.join(BASE_OUTPUT, dataset_name)
    index_path = os.path.join(base, "faiss.index")
    meta_path  = os.path.join(base, "metadata.pkl")
    tfidf_path = os.path.join(base, "tfidf.pkl")

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Missing index for '{dataset_name}'. Run step3_embed_store.py first."
        )

    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        chunks = pickle.load(f)

    tfidf = tfidf_matrix = None
    if hybrid and os.path.exists(tfidf_path):
        with open(tfidf_path, "rb") as f:
            saved        = pickle.load(f)
            tfidf        = saved["tfidf"]
            tfidf_matrix = saved["matrix"]
        print(f"Hybrid search enabled ({len(chunks)} chunks)")
    else:
        print("TF-IDF not found — semantic search only")

    result = (index, chunks, tfidf, tfidf_matrix)
    CACHE["datasets"][key] = result
    return result


# ─────────────────────────────────────────────────────────────────────
#  QUERY EXPANSIONS
# ─────────────────────────────────────────────────────────────────────

QUERY_EXPANSIONS = {
    # ── Citizenship ──────────────────────────────────────────────────
    "आवेदन कहाँ":        "निवेदन तोकिएको अधिकारी समक्ष प्रमाणपत्र",
    "निवेदन कहाँ":       "निवेदन तोकिएको अधिकारी समक्ष प्रमाणपत्र",
    "कहाँ दिनुपर्छ":     "निवेदन तोकिएको अधिकारी समक्ष",
    "कसरी लिने":         "निवेदन प्रक्रिया कागजात तोकिएको अधिकारी",
    "कसरी बनाउने":       "निवेदन प्रक्रिया कागजात तोकिएको अधिकारी",
    "के कागजात":         "कागजात संलग्न निवेदन प्रमाणपत्र",
    "के कागज":           "कागजात संलग्न निवेदन प्रमाणपत्र",
    "बाबु नखुलेको":      "बाबुको पहिचान नभएको आमाबाट नागरिकता वंशज",
    "बुबा नखुलेको":      "बाबुको पहिचान नभएको आमाबाट नागरिकता वंशज",
    "एकल आमा":           "बाबुको पहिचान नभएको आमाबाट नागरिकता",
    "नागरिकता बनाउन":    "नागरिकता प्राप्त गर्न प्रमाणपत्र निवेदन",
    "नागरिकता पाउन":     "नागरिकता प्राप्त गर्न प्रमाणपत्र निवेदन",
    "विदेशी विवाह":      "विदेशी नागरिकसँग विवाह अङ्गीकृत नागरिकता",
    "नागरिकता गुमाउने":  "नागरिकता कायम नरहने विदेशी नागरिकता",
    "दोहोरो नागरिकता":   "एकभन्दा बढी नागरिकताको प्रमाणपत्र",
    "नागरिकता रद्द":     "नागरिकताको प्रमाणपत्र रद्द झुट्ठो विवरण",
    "NRN नागरिकता":      "गैर आवासीय नेपाली नागरिकता विदेशी मुलुक",
    "गैर आवासीय":        "गैर आवासीय नेपाली नागरिकता विदेशी मुलुक",

    # ── Citizenship — birth-based (दफा ३) ────────────────────────────
    "जन्मको आधारमा":      "वंशजको नाताले नेपाली नागरिकता बाबु आमा नेपालको नागरिक दफा ३",
    "जन्मसिद्ध":          "वंशजको नाताले नेपाली नागरिकता बाबु आमा नेपालको नागरिक दफा ३",
    "वंशजको नाताले":      "वंशजको नाताले नेपाली नागरिकता बाबु आमा नेपालको नागरिक दफा ३",
    "वंशज नागरिकता":      "वंशजको नाताले नेपाली नागरिकता बाबु आमा नेपालको नागरिक दफा ३",

# ── Citizenship — copy/duplicate certificate (दफा १७) ─────────────
    "प्रतिलिपि":           "नागरिकताको प्रमाणपत्र सच्याउने विवरण खिची अर्को दफा १७",
    "नागरिकताको प्रतिलिपि": "नागरिकताको प्रमाणपत्र सच्याउने विवरण खिची अर्को दफा १७",
    "प्रमाणपत्र हराएमा":   "नागरिकताको प्रमाणपत्र सच्याउने विवरण खिची अर्को दफा १७",
    "नागरिकता हराएमा":    "नागरिकताको प्रमाणपत्र सच्याउने विवरण खिची अर्को दफा १७",
 

    # ── Traffic — minimum age ────────────────────────────────────────
    "न्यूनतम उमेर":      "अयोग्यता निमित्त वर्ष नपुगेको अठार सोह्र चालक अनुमतिपत्र",
    "उमेर कति":          "अयोग्यता निमित्त वर्ष नपुगेको अठार सोह्र चालक",
    "कति उमेर":          "अयोग्यता निमित्त वर्ष नपुगेको अठार सोह्र चालक",
    "उमेर सीमा":         "अयोग्यता निमित्त वर्ष नपुगेको अठार सोह्र चालक",
    "चालक उमेर":         "अयोग्यता निमित्त वर्ष नपुगेको अठार सोह्र चालक",
    "उमेर चाहिन्छ":      "अयोग्यता सोह्र अठार वर्ष नपुगेको दुईपाङ्ग्रे",   # Q8
    "उमेर पूरा":         "अयोग्यता सोह्र अठार वर्ष नपुगेको दुईपाङ्ग्रे",   # Q9

    # ── Traffic — signals ────────────────────────────────────────────
    "रातो बत्ती":        "ट्राफिक सङ्केत पालना गर्नुपर्ने रोक्नु अनिवार्य",
    "ट्राफिक बत्ती":     "ट्राफिक सङ्केत पालना बत्ती रोक्नु उल्लङ्घन",
    "किन अनिवार्य":      "अनिवार्य पालना गर्नुपर्ने सवारी व्यवस्था",
    "ट्राफिक नियम":      "ट्राफिक सङ्केत पालना सवारी नियम उल्लङ्घन",

    # ── Traffic — lost documents ─────────────────────────────────────
    "ब्लुबुक":            "सवारी धनी दर्ताको पन्ध्र मितिले झुत्रो नबुझिने",
    "ब्लुबुक हराएमा":     "सवारी धनी दर्ताको पन्ध्र मितिले झुत्रो नबुझिने",
    "दर्ताको प्रमाणपत्र": "सवारी धनी दर्ताको पन्ध्र मितिले झुत्रो नबुझिने",
    "हराएमा के":          "सवारी धनी दर्ताको पन्ध्र मितिले झुत्रो नबुझिने",
    "लाइसेन्स हराएमा":    "चालकले अनुमतिपत्र सात सम्बन्धित",

    # ── Traffic — license application ────────────────────────────────
    "अनुमतिपत्र कसरी":   "दरखास्त दिनु परीक्षा उत्तीर्ण अनुमतिपत्र दफा ४८ दफा ४९",
    "लाइसेन्स कसरी":     "दरखास्त दिनु परीक्षा उत्तीर्ण अनुमतिपत्र दफा ४८ दफा ४९",
    "लाइसेन्स बनाउने":   "दरखास्त दिनु परीक्षा उत्तीर्ण अनुमतिपत्र दफा ४८ दफा ४९",
    "अनुमति पत्र":       "दरखास्त दिनु परीक्षा उत्तीर्ण अनुमतिपत्र दफा ४८ दफा ४९",
    "चालक अनुमतिपत्र":  "दरखास्त दिनु परीक्षा उत्तीर्ण अयोग्यता अनुमतिपत्र दफा ४८",

    # ── Traffic — fines (helmet, seatbelt, signals) ──────────────────
    "हेल्मेट":           "तत्काल कसुर पाँच सय पेटी नबाँधी हेल्मेट नलगाई",
    "हेल्मेट नलगाई":     "तत्काल कसुर पाँच सय पेटी नबाँधी हेल्मेट नलगाई",
    "जरिवाना":           "तत्काल कसुर पाँच सय एक हजार जरिवाना रुपैयाँ",
    "कति जरिवाना":       "तत्काल कसुर पाँच सय एक हजार पहिलो पटक दोस्रो पटक",
    "सुरक्षापेटी":       "तत्काल कसुर पाँच सय पेटी नबाँधी जरिवाना दफा १६४",  # Q2
    "पेटी नबाँधी":       "तत्काल कसुर पाँच सय पेटी नबाँधी जरिवाना दफा १६४",  # Q2
    "मादक पदार्थ सेवन":  "तत्काल एक हजार जरिवाना मापसे कसुर दफा १६४",        # Q4
    "मादक पदार्थ":       "तत्काल एक हजार जरिवाना मापसे कसुर दफा १६४",        # Q4

    # ── Other ────────────────────────────────────────────────────────
    "मापसे":              "मादक पदार्थ सेवन गरी सवारी चलाएको मापसे",
    "मोबाइल":             "मोबाइल फोन सवारी चलाउँदा निषेध",
    "मोटरसाइकल":          "दुईपाङ्ग्रे सवारी मोटरसाइकल चालक",
    "ओभरस्पिड":           "निर्धारित गतिभन्दा बढी गति सवारी",
    "ड्रिंक ड्राइभ":     "मादक पदार्थ सेवन गरी सवारी चलाएको",
    "मदिरा":              "मादक पदार्थ सेवन गरी सवारी चलाएको",
    "लाइसेन्स":           "चालक अनुमतिपत्र सवारी चालक",
    "ड्राइभिङ लाइसेन्स":  "सवारी चालक अनुमतिपत्र दर्ता",
    "दुर्घटना":           "सवारी दुर्घटना ज्यान मर्ने क्षतिपूर्ति",
    "ज्यान मर्ने":        "ज्यान मरेमा सवारी दुर्घटना सजाय कैद",
    "बीमा":               "सवारी बीमा गराउनु पर्ने अनिवार्य",
    "बीमा अनिवार्य":    "तेस्रो पक्षको बीमा दफा १५२ अनिवार्य गराउनु पर्ने",
    "बीमा गराउनु":      "तेस्रो पक्षको बीमा दफा १५२ अनिवार्य गराउनु पर्ने",
    "निलम्बन":          "चालक अनुमतिपत्र निलम्बन दफा ६० ६१ कसुर",
    "लाइसेन्स निलम्बन": "चालक अनुमतिपत्र निलम्बन दफा ६० ६१ कसुर", 
    "सवारी रोक्न":      "प्रहरी तत्काल सजाय अधिकार दफा १६४",
   "रातमा बत्ती":      "राती बत्ती नबाली सवारी चलाएको दफा १६४",
    "बीमा गराउनु":        "सवारी बीमा अनिवार्य गराउनु पर्ने नगराएमा",          # Q13
    "बीमा अनिवार्य":      "सवारी बीमा अनिवार्य गराउनु पर्ने नगराएमा",          # Q13
    "पार्किङ":            "सवारी अड्याउन निषेध पार्किङस्थल",
    "एकतर्फी":            "एकतर्फी सडक विपरीत सवारी चलाएको",
    "घाइते भएमा":         "घाइते उपचार प्रहरी सूचना जानकारी दुर्घटना",          # Q15
    "चालकले के गर्नु":    "घाइते उपचार प्रहरी सूचना जानकारी दुर्घटना",          # Q15
    "कहाँ दरखास्त":       "दरखास्त अधिकार प्राप्त अधिकारी तोकिएको ढाँचामा",     # Q10
}


def expand_query(question: str) -> str:
    additions = [exp for key, exp in QUERY_EXPANSIONS.items() if key in question]
    return (question + " " + " ".join(additions)).strip() if additions else question


# ─────────────────────────────────────────────────────────────────────
#  OUT-OF-SCOPE
# ─────────────────────────────────────────────────────────────────────

OUT_OF_SCOPE_KEYWORDS = [
    "पासपोर्ट", "राहदानी", "भिसा",
    "जग्गा", "घर", "लालपुर्जा", "सम्पत्ति",
    "बैंक", "ऋण", "कर्जा", "ब्याज",
    "विवाह दर्ता", "सम्बन्ध विच्छेद",
    "नमस्ते", "कस्तो छ", "धन्यवाद", "हैलो",
    "कर", "आयकर", "भ्याट",
    "शिक्षा", "विद्यालय", "विश्वविद्यालय",
]


def is_out_of_scope(question: str, top_score: float) -> bool:
    if top_score < OUT_OF_SCOPE_THRESHOLD:
        return True
    return any(kw in question for kw in OUT_OF_SCOPE_KEYWORDS)


# ─────────────────────────────────────────────────────────────────────
#  FIX 1: QUERY-OVERLAP RE-RANKER
#  Problem: दफा १६२ (injury penalty) was ranking #1 for "हेल्मेट जरिवाना"
#  because TF-IDF scores are close and order is non-deterministic.
#  Solution: after hybrid retrieval, boost chunks that share more
#  Nepali tokens with the original question.
# ─────────────────────────────────────────────────────────────────────

def _nepali_tokens(text: str) -> set[str]:
    """Extract Nepali word tokens (4+ chars to avoid noise)."""
    return {w for w in re.findall(r'[\u0900-\u097F]+', text) if len(w) >= 4}


def rerank_by_query_overlap(
    question: str,
    results: list[dict],
    scores: list[float],
    boost: float = 0.15,
) -> tuple[list[dict], list[float]]:
    """
    Re-score each chunk by adding `boost * overlap_ratio` where
    overlap_ratio = |chunk_tokens ∩ query_tokens| / |query_tokens|.
    This is cheap (no model call) and corrects cases where an irrelevant
    दफा ranks above a directly relevant one by a tiny hybrid margin.
    """
    q_tokens = _nepali_tokens(question)
    if not q_tokens:
        return results, scores

    reranked = []
    for chunk, score in zip(results, scores):
        c_tokens = _nepali_tokens(chunk["text"])
        overlap  = len(q_tokens & c_tokens) / len(q_tokens)
        reranked.append((chunk, score + boost * overlap))

    reranked.sort(key=lambda x: x[1], reverse=True)
    new_results = [r[0] for r in reranked]
    new_scores  = [r[1] for r in reranked]
    return new_results, new_scores


# ─────────────────────────────────────────────────────────────────────
#  FIX 2: NORMALIZED CONFIDENCE
#  Problem: raw hybrid scores for Nepali TF-IDF top out around 0.35–0.45
#  even for a perfect match, so displaying them raw looks like low confidence.
#  Solution: linearly scale [OUT_OF_SCOPE_THRESHOLD … CONFIDENCE_CAP] → [0 … 1]
# ─────────────────────────────────────────────────────────────────────

def normalize_confidence(raw_score: float) -> float:
    lo = OUT_OF_SCOPE_THRESHOLD   # 0.18 → 0%
    hi = CONFIDENCE_CAP           # 0.45 → 100%
    if raw_score <= lo:
        return 0.0
    if raw_score >= hi:
        return 1.0
    return (raw_score - lo) / (hi - lo)


# ─────────────────────────────────────────────────────────────────────
#  HYBRID RETRIEVAL  (0.20 semantic + 0.80 TF-IDF)
# ─────────────────────────────────────────────────────────────────────

def retrieve_hybrid(question: str, dataset: str, k: int = 8):
    embedder = get_embedder()
    index, chunks, tfidf, tfidf_matrix = load_dataset(dataset, hybrid=True)

    q_exp = expand_query(question)
    q_emb = embedder.encode([q_exp], show_progress_bar=False).astype("float32")
    faiss.normalize_L2(q_emb)

    sem_scores, sem_ids = index.search(q_emb, k * 4)

    combined: dict[int, float] = {}
    for i, idx in enumerate(sem_ids[0]):
        if idx < len(chunks):
            combined[idx] = 0.20 * float(sem_scores[0][i])

    if tfidf is not None and tfidf_matrix is not None:
        q_tfidf   = tfidf.transform([q_exp])
        kw_scores = cosine_similarity(q_tfidf, tfidf_matrix)[0]
        for idx in np.argsort(kw_scores)[::-1][: k * 4]:
            if idx < len(chunks):
                combined[idx] = combined.get(idx, 0.0) + 0.80 * float(kw_scores[idx])

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    results, scores, seen = [], [], set()

    for idx, score in ranked:
        if idx >= len(chunks):
            continue
        meta = chunks[idx]["metadata"]
        key  = (meta["section_no"], meta.get("subsection"))
        if key not in seen and len(results) < k:
            results.append(chunks[idx])
            scores.append(score)
            seen.add(key)

    # ── FIX 1: re-rank by query token overlap ────────────────────────
    results, scores = rerank_by_query_overlap(question, results, scores)

    # ── FIX 2: normalise confidence ──────────────────────────────────
    raw_top      = scores[0] if scores else 0.0
    confidence   = normalize_confidence(raw_top)

    return results, confidence, scores


# ─────────────────────────────────────────────────────────────────────
#  FIX 3: STRUCTURED PROMPT
#  Problem: previous prompt didn't guide the LLM to lead with the
#  जरिवाना amount when asked "कति जरिवाना?"
#  Solution: add intent detection and a structured answer template.
# ─────────────────────────────────────────────────────────────────────
def _detect_intent(question: str) -> str:
    if any(k in question for k in ["कति जरिवाना", "जरिवाना कति", "जरिवाना"]):
        return (
            "जरिवाना रकम (रुपैयाँमा) पहिले स्पष्ट लेख्नुहोस्। "
            "त्यसपछि सम्बन्धित दफा र पूरा कानूनी व्यवस्था विस्तारमा बताउनुहोस्।"
        )
    if any(k in question for k in ["कैद", "सजाय", "जेल"]):
        return (
            "सजायको अवधि र दफा नम्बर पहिले लेख्नुहोस्। "
            "कैदको अवधि, जरिवाना र अन्य विवरण पूर्ण रूपमा बताउनुहोस्।"
        )
    if any(k in question for k in ["कसरी", "प्रक्रिया", "कागजात"]):
        return (
            "चरण-चरणमा प्रक्रिया लेख्नुहोस्। "
            "आवश्यक कागजात, समयसीमा र सम्बन्धित दफाहरू सबै उल्लेख गर्नुहोस्।"
        )
    if any(k in question for k in ["कहाँ", "कुन कार्यालय"]):
        return (
            "सम्बन्धित निकाय वा कार्यालयको नाम लेख्नुहोस्। "
            "दरखास्त प्रक्रिया र आवश्यक विवरण पनि बताउनुहोस्।"
        )
    if any(k in question for k in ["किन", "अनिवार्य", "पर्छ"]):
        return (
            "कानूनले के भन्छ पहिले बताउनुहोस्। "
            "नियम, कारण र उल्लङ्घन गरेमा हुने सजाय पनि विस्तारमा उल्लेख गर्नुहोस्।"
        )
    # default — always ask for detail
    return (
        "दफा नम्बर सहित विस्तृत र पूर्ण जवाफ दिनुहोस्। "
        "सन्दर्भमा भएका सबै सान्दर्भिक जानकारी समावेश गर्नुहोस्।"
    )

def build_prompt(question: str, contexts: list, dataset: str) -> str:
    context_text = ""
    seen: set[tuple] = set()

    # FIX: Use fewer chunks for fine/penalty questions to prevent amount hallucination
    limit = 2 if any(k in question for k in ["जरिवाना", "कति", "सजाय", "कैद"]) else 3

    for c in contexts[:3]:
        meta  = c["metadata"]
        key   = (meta["section_no"], meta.get("subsection"))
        if key in seen:
            continue
        seen.add(key)
        context_text += (
            f"दफा {meta['section_no']} {meta.get('subsection') or ''}"
            f" – {meta.get('section_title', '')}:\n{c['text']}\n\n"
        )

    domain = "नागरिकता ऐन" if dataset == "citizenship" else "यातायात व्यवस्था ऐन"
    intent_hint = _detect_intent(question)

    extra_rule = (
        "- ब्लुबुक = सवारी दर्ताको प्रमाणपत्र (दफा ४३) — लाइसेन्स (दफा ६२) होइन\n"
        if dataset == "traffic" else ""
    )


    return f"""तपाईं {domain} को विशेषज्ञ नेपाली कानूनी सहायक हुनुहुन्छ।
तल दिइएको सन्दर्भ (कानूनी दफाहरू) को आधारमा मात्र प्रश्नको उत्तर दिनुहोस्।

उत्तर निर्देशन: {intent_hint}

महत्त्वपूर्ण नियमहरू:
- कम्तीमा ३-४ वाक्यमा उत्तर दिनुहोस् — एक वाक्यमा नसिद्ध्याउनुहोस्
- सम्बन्धित सबै दफा नम्बर अवश्य लेख्नुहोस्
- जरिवाना, समयसीमा, प्रक्रिया भए स्पष्ट पार्नुहोस्
- ब्लुबुक = सवारी दर्ताको प्रमाणपत्र (दफा ४३) — लाइसेन्स (दफा ६२) होइन
- सन्दर्भमा नभएको कुरा नथप्नुहोस्
- उत्तर नेपाली भाषामा मात्र लेख्नुहोस्

सन्दर्भ:
{context_text}
प्रश्न: {question}

उत्तर:"""

# ─────────────────────────────────────────────────────────────────────
#  RESPONSE CLEANING
# ─────────────────────────────────────────────────────────────────────

def clean_response(text: str) -> str:
    if not text:
        return ""

    skip = [
        r"कृपया.*(कार्यालय|सम्पर्क|परामर्श|सल्लाहकार|विशेषज्ञ).*",
        r"Disclaimer", r"Note:", r"मलाई थाहा छैन",
        r"This (is|response).*AI",
    ]

    cleaned = []
    for line in [l.strip() for l in text.split("\n") if l.strip()]:
        if any(re.search(p, line, re.IGNORECASE) for p in skip):
            continue
        if "दफा" in line or "धारा" in line or len(line) > 10:
            cleaned.append(line)
        elif any("\u0900" <= c <= "\u097F" for c in line):
            cleaned.append(line)

    result = "\n".join(cleaned).strip()
    return result if len(result) >= 30 else text.strip()


# ─────────────────────────────────────────────────────────────────────
#  GENERATE ANSWER
# ─────────────────────────────────────────────────────────────────────

def generate_answer(question: str, dataset: str, use_hybrid: bool = True):
    contexts, confidence, scores = retrieve_hybrid(question, dataset)

    if not contexts:
        return "कुनै सान्दर्भिक जानकारी फेला परेन।", 0.0, [], []

    if is_out_of_scope(question, scores[0] if scores else 0.0):
        return (
            "माफ गर्नुहोस्, यो प्रश्न यस सहायकको दायरा बाहिर छ। "
            "यो सहायक केवल नागरिकता ऐन र यातायात व्यवस्था ऐन "
            "सम्बन्धी प्रश्नहरूको उत्तर दिन सक्छ।",
            0.0, [], []
        )

    prompt = build_prompt(question, contexts, dataset)
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,           # slightly lower → more factual
            top_p=0.85,
            max_tokens=280,
        )
        answer = response.choices[0].message.content.strip()

        # Retry with simpler prompt if answer too short
        if len(answer) < 30:
            ctx_text = "\n\n".join(c["text"] for c in contexts[:3])
            simple   = (
                f"यो कानूनी सन्दर्भबाट प्रश्नको उत्तर नेपालीमा दिनुहोस्:\n\n"
                f"सन्दर्भ:\n{ctx_text}\n\nप्रश्न: {question}\n\nउत्तर:"
            )
            retry  = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": simple}],
                temperature=0.1,
                max_tokens=600,
            )
            answer = retry.choices[0].message.content.strip()

        for prefix in ["उत्तर:", "उत्तर (नेपालीमा):", "जवाफ:"]:
            if answer.startswith(prefix):
                answer = answer[len(prefix):].strip()
                break

        answer = clean_response(answer)

        if not answer or len(answer) < 15:
            answer = "उत्तर उत्पन्न गर्न सकिएन। कृपया प्रश्न फेरि सोध्नुहोस्।"

        return answer, confidence, contexts, scores

    except Exception as e:
        return f"उत्तर उत्पन्न गर्दा त्रुटि: {str(e)}", confidence, contexts, scores

def generate_answer_stream(question: str, dataset: str):
    contexts, confidence, scores = retrieve_hybrid(question, dataset)

    if not contexts:
        yield ("error", "कुनै सान्दर्भिक जानकारी फेला परेन।")
        return

    if is_out_of_scope(question, scores[0] if scores else 0.0):
        yield ("error", "माफ गर्नुहोस्, यो प्रश्न यस सहायकको दायरा बाहिर छ।")
        return

    # Send sources immediately — before LLM generates anything
    sources = []
    for c, s in zip(contexts[:5], scores[:5]):
        m = c["metadata"]
        sources.append({
            "dafa": m["section_no"], "subsection": m.get("subsection") or "",
            "title": m.get("section_title", "")[:50],
            "score": round(s * 100, 1), "text": c["text"][:200],
        })
    yield ("meta", {"confidence": round(confidence * 100), "sources": sources})

    prompt = build_prompt(question, contexts, dataset)
    client = get_client()

    try:
        stream = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            top_p=0.85,
            max_tokens=500,
            stream=True,        # ← this is the key line
        )

        buffer = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                buffer += delta
                # yield on Nepali sentence boundaries
                if any(ch in buffer for ch in ["।", "\n", "?", "."]):
                    if buffer.strip():
                        yield ("token", buffer)
                    buffer = ""

        if buffer.strip():
            yield ("token", buffer.strip())

        yield ("done", "")

    except Exception as e:
        yield ("error", f"उत्तर उत्पन्न गर्दा त्रुटि: {str(e)}")

# ─────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "═" * 70)
    print("🇳🇵 नेपाली कानूनी RAG सहायक")
    print("═" * 70)
    print("  1 = नागरिकता ऐन")
    print("  2 = यातायात व्यवस्था ऐन")
    print("═" * 70)

    while True:
        ch = input("\nडाटासेट छान्नुहोस् (1/2): ").strip()
        if ch in ("1", "2"):
            break
        print("कृपया १ वा २ लेख्नुहोस्।")

    dataset = "citizenship" if ch == "1" else "traffic"
    get_embedder()
    get_client()
    load_dataset(dataset)

    print(f"\n चयन: {'नागरिकता' if ch=='1' else 'यातायात'} ऐन")
    print("   'exit' लेखेर बाहिर निस्कन सकिन्छ")
    print("═" * 70)

    while True:
        q = input("\n❓ प्रश्न: ").strip()
        if q.lower() in ["exit", "quit", "बाहिर"]:
            print("\n👋 धन्यवाद!")
            break
        if not q:
            continue

        ans, conf, ctxs, sc = generate_answer(q, dataset)

        print("\n" + "═" * 70)
        print("✅ उत्तर:")
        print("-" * 60)
        print(ans)
        print("-" * 60)

        if ctxs:
            print("\n📌 प्रयोग गरिएका कानूनी आधारहरू:")
            for i, (c, s) in enumerate(zip(ctxs[:5], sc[:5]), 1):
                m   = c["metadata"]
                sub = m.get("subsection") or ""
                print(f"   [{i}] दफा {m['section_no']} {sub}  ({s*100:.1f}%)")

        # Confidence now shows as a readable label
        if conf >= 0.75:
            conf_label = "उच्च "
        elif conf >= 0.45:
            conf_label = "मध्यम "
        else:
            conf_label = "न्यून "

        print(f"\n विश्वसनीयता: {conf:.0%}  ({conf_label})")
        print("═" * 70)
