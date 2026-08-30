

"""
step6_evaluate.py  –  Evaluation Suite for Nepali Legal RAG
============================================================
Metrics included:

  RETRIEVAL QUALITY
    • Hit Rate@K       : did the correct दफा appear in top-K?
    • MRR              : Mean Reciprocal Rank
    • Precision@K      : how many of top-K were relevant?
    • NDCG@K           : Normalised Discounted Cumulative Gain

  ANSWER QUALITY
    • Fact Match       : expected legal facts present in answer?
    • BLEU-1           : unigram overlap with expected facts
    • Faithfulness     : answer claims supported by context?
    • Hallucination Rate: percentage of answers with unsupported claims
    • Answer Length    : avg tokens (too short = incomplete, too long = noise)

  SYSTEM-LEVEL
    • Latency          : retrieval + generation time per question
    • Confidence Calibration: does high confidence = high fact accuracy?
    • Domain Breakdown : traffic vs citizenship performance

  VISUALISATIONS (saved as PNG)
    1. Overall metrics radar chart
    2. Hit Rate vs Fact Accuracy per question (scatter)
    3. Retrieval rank distribution (histogram)
    4. Confidence calibration curve
    5. Domain comparison bar chart
    6. Latency distribution
    7. NDCG@K curve (K=1..8)
    8. Failure heatmap by category

Run:
    python step6_evaluate.py
    python step6_evaluate.py --domain traffic
    python step6_evaluate.py --domain citizenship
    python step6_evaluate.py --report
    python step6_evaluate.py --no-plots
"""

import re
import sys
import time
import math
import argparse
import os
from datetime import datetime
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — works without display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from step5_rag_generate import retrieve_hybrid, generate_answer


# ══════════════════════════════════════════════════════════════════════
#  SYNONYM / NUMERAL MAP
# ══════════════════════════════════════════════════════════════════════

FACT_SYNONYMS = {
    "पन्ध्र":    ["पन्ध्र", "१५"],
    "सात":       ["सात", "७"],
    "सोह्र":     ["सोह्र", "१६"],
    "अठार":      ["अठार", "१८"],
    "पाँच सय":   ["पाँच सय", "५००"],
    "एक हजार":   ["एक हजार", "१०००"],
    "विवाह":     ["विवाह", "वैवाहिक"],
    "अनिवार्य":  ["अनिवार्य", "पर्छ", "पर्ने"],
    "प्रहरी":    ["प्रहरी", "सूचना", "जानकारी"],
    "उपचार":     ["उपचार", "अस्पताल", "चिकित्सा"],
    "परीक्षा":   ["परीक्षा", "परीक्षण", "उत्तीर्ण"],
}


# ══════════════════════════════════════════════════════════════════════
#  GOLDEN TEST SET
# ══════════════════════════════════════════════════════════════════════

GOLDEN_SET = [
    # ── TRAFFIC — Fines & Penalties ───────────────────────────────────
    {
        "question":       "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना?",
        "expected_dafa":  ["१६४"],
        "expected_facts": ["पाँच सय"],
        "domain":         "traffic",
        "category":       "fine",
        "note":           "दफा १६४(ढ) — helmet fine = रु ५००",
    },
    {
        "question":       "सुरक्षापेटी नबाँधी गाडी चलाएमा के हुन्छ?",
        "expected_dafa":  ["१६४", "१३०"],
        "expected_facts": ["जरिवाना"],
        "domain":         "traffic",
        "category":       "fine",
        "note":           "दफा १६४(ढ) — seatbelt fine = रु ५००",
    },
    {
        "question":       "रातो बत्ती तोडेमा कति जरिवाना हुन्छ?",
        "expected_dafa":  ["१६४"],
        "expected_facts": ["पाँच सय"],
        "domain":         "traffic",
        "category":       "fine",
        "note":           "दफा १६४ — signal violation fine",
    },
    {
        "question":       "मादक पदार्थ सेवन गरी सवारी चलाएमा सजाय के छ?",
        "expected_dafa":  ["१६४", "१४२"],
        "expected_facts": ["मादक"],
        "domain":         "traffic",
        "category":       "fine",
        "note":           "दफा १६४ — drink driving fine = रु १०००",
    },
    # ── TRAFFIC — Documents ───────────────────────────────────────────
    {
        "question":       "ब्लुबुक हराएमा के गर्ने?",
        "expected_dafa":  ["४३"],
        "expected_facts": ["पन्ध्र", "दरखास्त"],
        "domain":         "traffic",
        "category":       "document",
        "note":           "दफा ४३(१) — report within 15 days",
    },
    {
        "question":       "सवारी दर्ताको प्रमाणपत्र च्यातिएमा कति दिनमा निवेदन दिनुपर्छ?",
        "expected_dafa":  ["४३"],
        "expected_facts": ["पन्ध्र"],
        "domain":         "traffic",
        "category":       "document",
        "note":           "दफा ४३ — 15 days deadline",
    },
    {
        "question":       "लाइसेन्स हराएमा के गर्ने?",
        "expected_dafa":  ["६२"],
        "expected_facts": ["सात", "दरखास्त"],
        "domain":         "traffic",
        "category":       "document",
        "note":           "दफा ६२ — report within 7 days",
    },
    # ── TRAFFIC — License ─────────────────────────────────────────────
    {
        "question":       "चालक अनुमतिपत्र पाउन कति उमेर चाहिन्छ?",
        "expected_dafa":  ["४७"],
        "expected_facts": ["सोह्र", "अठार"],
        "domain":         "traffic",
        "category":       "license",
        "note":           "दफा ४७ — min age 16 (two-wheeler), 18 (others)",
    },
    {
        "question":       "मोटरसाइकल चलाउन कति उमेर पूरा हुनुपर्छ?",
        "expected_dafa":  ["४७"],
        "expected_facts": ["सोह्र"],
        "domain":         "traffic",
        "category":       "license",
        "note":           "दफा ४७ — 16 years for two-wheeler",
    },
    {
        "question":       "लाइसेन्स बनाउन कहाँ दरखास्त दिनुपर्छ?",
        "expected_dafa":  ["४८", "४९"],
        "expected_facts": ["अधिकार प्राप्त", "दरखास्त"],
        "domain":         "traffic",
        "category":       "license",
        "note":           "दफा ४८/४९ — application at अधिकार प्राप्त अधिकारी",
    },
    # ── TRAFFIC — Safety ──────────────────────────────────────────────
    {
        "question":       "सवारी चलाउँदा हेल्मेट लगाउनु किन अनिवार्य छ?",
        "expected_dafa":  ["१३०"],
        "expected_facts": ["हेल्मेट", "अनिवार्य"],
        "domain":         "traffic",
        "category":       "safety",
        "note":           "दफा १३० — helmet mandatory",
    },
    {
        "question":       "एकतर्फी सडकमा विपरीत दिशामा गाडी चलाएमा के हुन्छ?",
        "expected_dafa":  ["१६४"],
        "expected_facts": ["जरिवाना"],
        "domain":         "traffic",
        "category":       "safety",
        "note":           "दफा १६४ — wrong way fine",
    },
    {
        "question":       "सवारी बीमा गराउनु अनिवार्य छ?",
        "expected_dafa":  ["८६"],
        "expected_facts": ["बीमा", "अनिवार्य"],
        "domain":         "traffic",
        "category":       "safety",
        "note":           "दफा ८६ — mandatory insurance",
    },
    # ── TRAFFIC — Accidents ───────────────────────────────────────────
    {
        "question":       "सवारी दुर्घटनामा ज्यान गएमा के सजाय हुन्छ?",
        "expected_dafa":  ["१६१"],
        "expected_facts": ["कैद"],
        "domain":         "traffic",
        "category":       "accident",
        "note":           "दफा १६१ — death by vehicle = imprisonment",
    },
    {
        "question":       "दुर्घटनामा मानिस घाइते भएमा चालकले के गर्नुपर्छ?",
        "expected_dafa":  ["१५४", "१५५", "१३३"],
        "expected_facts": ["प्रहरी"],
        "domain":         "traffic",
        "category":       "accident",
        "note":           "दफा १३३/१५४/१५५ — duty to inform police",
    },
    # ── CITIZENSHIP — Descent ─────────────────────────────────────────
    {
        "question":       "वंशजको नाताले नागरिकता कसले पाउँछ?",
        "expected_dafa":  ["३"],
        "expected_facts": ["बाबु", "आमा"],
        "domain":         "citizenship",
        "category":       "descent",
        "note":           "दफा ३ — citizenship by descent",
    },
    {
        "question":       "बाबुको पहिचान नखुलेको अवस्थामा आमाबाट नागरिकता पाइन्छ?",
        "expected_dafa":  ["४", "३"],
        "expected_facts": ["आमा", "नागरिकता"],
        "domain":         "citizenship",
        "category":       "descent",
        "note":           "दफा ३/४ — mother-only citizenship",
    },
    {
        "question":       "एकल आमाको बच्चाले नागरिकता पाउन के गर्ने?",
        "expected_dafa":  ["४", "३"],
        "expected_facts": ["आमा"],
        "domain":         "citizenship",
        "category":       "descent",
        "note":           "दफा ३/४ — single mother scenario",
    },
    # ── CITIZENSHIP — Naturalisation ──────────────────────────────────
    {
        "question":       "विदेशी नागरिकसँग विवाह गरेमा नागरिकता पाइन्छ?",
        "expected_dafa":  ["५", "७"],
        "expected_facts": ["विवाह", "नागरिकता"],
        "domain":         "citizenship",
        "category":       "naturalisation",
        "note":           "दफा ५/७ — marriage-based citizenship",
    },
    {
        "question":       "अङ्गीकृत नागरिकता कसलाई पाउँछ?",
        "expected_dafa":  ["५"],
        "expected_facts": ["अङ्गीकृत"],
        "domain":         "citizenship",
        "category":       "naturalisation",
        "note":           "दफा ५ — naturalisation",
    },
    {
        "question":       "गैर आवासीय नेपाली नागरिकता के हो?",
        "expected_dafa":  ["७क"],
        "expected_facts": ["गैर आवासीय"],
        "domain":         "citizenship",
        "category":       "naturalisation",
        "note":           "दफा ७क — NRN citizenship",
    },
    # ── CITIZENSHIP — Loss ────────────────────────────────────────────
    {
        "question":       "नागरिकता कहिले गुम्छ?",
        "expected_dafa":  ["१०", "११"],
        "expected_facts": ["नागरिकता"],
        "domain":         "citizenship",
        "category":       "loss",
        "note":           "दफा १०/११ — loss of citizenship",
    },
    {
        "question":       "झुट्ठो विवरण दिएर नागरिकता लिएमा के हुन्छ?",
        "expected_dafa":  ["१३", "१२", "२१"],
        "expected_facts": ["रद्द"],
        "domain":         "citizenship",
        "category":       "loss",
        "note":           "दफा १२/१३/२१ — cancellation for fraud",
    },
    {
        "question":       "दोहोरो नागरिकता राख्न पाइन्छ?",
        "expected_dafa":  ["१०", "१३", "१५"],
        "expected_facts": ["नागरिकता"],
        "domain":         "citizenship",
        "category":       "loss",
        "note":           "दफा १०/१३/१५ — dual citizenship not allowed",
    },
]


# ══════════════════════════════════════════════════════════════════════
#  METRIC HELPERS
# ══════════════════════════════════════════════════════════════════════

def _normalize(text: str) -> str:
    return re.sub(r'[।,;:\-–—\s]+', ' ', text).strip().lower()


def _tokenize(text: str) -> list[str]:
    """Simple Devanagari word tokenizer."""
    return re.findall(r'[\u0900-\u097F]+', text)


def _bleu1(hypothesis: str, references: list[str]) -> float:
    """
    BLEU-1: unigram precision of hypothesis against reference facts.
    Adapted for Nepali — measures how many fact-words appear in the answer.
    """
    hyp_tokens = set(_tokenize(_normalize(hypothesis)))
    if not hyp_tokens:
        return 0.0
    ref_tokens = set()
    for ref in references:
        ref_tokens.update(_tokenize(_normalize(ref)))
    if not ref_tokens:
        return 0.0
    matches = hyp_tokens & ref_tokens
    return len(matches) / len(ref_tokens)


def _ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """
    NDCG@K — rewards finding relevant दफा at higher ranks.
    Binary relevance: 1 if दफा in relevant set, else 0.
    """
    dcg = 0.0
    for i, d in enumerate(retrieved[:k], 1):
        if d in relevant:
            dcg += 1.0 / math.log2(i + 1)

    # Ideal DCG: all relevant at top
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def _faithfulness(answer: str, contexts: list[dict]) -> float:
    """
    Faithfulness score: fraction of answer sentences that contain
    at least one word from the retrieved context chunks.
    A simple but effective proxy for hallucination detection.
    """
    context_words = set()
    for c in contexts:
        context_words.update(_tokenize(_normalize(c["text"])))

    sentences = [s.strip() for s in re.split(r'[।\n]', answer) if s.strip()]
    if not sentences:
        return 1.0

    supported = 0
    for sent in sentences:
        sent_words = set(_tokenize(_normalize(sent)))
        # A sentence is "supported" if ≥30% of its content words appear in context
        if not sent_words:
            supported += 1
            continue
        overlap = len(sent_words & context_words) / len(sent_words)
        if overlap >= 0.3:
            supported += 1

    return supported / len(sentences)


# ══════════════════════════════════════════════════════════════════════
#  PER-ITEM EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate_item(item: dict, k: int = 5) -> dict:
    """Run full evaluation for one golden item. Returns a rich result dict."""

    # ── Retrieval (timed) ────────────────────────────────────────────
    t0 = time.perf_counter()
    contexts, conf, scores = retrieve_hybrid(item["question"], item["domain"], k=k)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    retrieved_dafas = [c["metadata"]["section_no"] for c in contexts]
    relevant        = item["expected_dafa"]

    hit  = any(d in retrieved_dafas for d in relevant)
    rank = next((i + 1 for i, d in enumerate(retrieved_dafas) if d in relevant), None)
    prec = sum(1 for d in retrieved_dafas if d in relevant) / k
    ndcg = _ndcg_at_k(retrieved_dafas, relevant, k)

    # ── Answer generation (timed) ────────────────────────────────────
    t1 = time.perf_counter()
    answer, conf2, ctxs, _ = generate_answer(item["question"], item["domain"])
    generation_ms = (time.perf_counter() - t1) * 1000
    total_ms      = retrieval_ms + generation_ms

    # ── Answer quality ───────────────────────────────────────────────
    normalized_answer = _normalize(answer)
    missing = []
    for fact in item["expected_facts"]:
        variants = FACT_SYNONYMS.get(fact, [fact])
        if not any(_normalize(v) in normalized_answer for v in variants):
            missing.append(fact)
    fact_match = len(missing) == 0

    # BLEU-1 against all expected facts
    bleu1 = _bleu1(answer, item["expected_facts"])

    # Faithfulness
    faith = _faithfulness(answer, ctxs if ctxs else contexts)

    # Answer length (Devanagari tokens)
    ans_len = len(_tokenize(answer))

    return {
        # identifiers
        "question":      item["question"],
        "domain":        item["domain"],
        "category":      item.get("category", ""),
        "note":          item["note"],
        # retrieval
        "hit":           hit,
        "rank":          rank,
        "reciprocal":    1.0 / rank if rank else 0.0,
        "precision_k":   prec,
        "ndcg_k":        ndcg,
        "retrieved":     retrieved_dafas,
        "confidence":    conf2,
        # answer
        "fact_match":    fact_match,
        "missing":       missing,
        "bleu1":         bleu1,
        "faithfulness":  faith,
        "answer_len":    ans_len,
        "answer":        answer,
        # latency
        "retrieval_ms":  retrieval_ms,
        "generation_ms": generation_ms,
        "total_ms":      total_ms,
    }


# ══════════════════════════════════════════════════════════════════════
#  MAIN RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_evaluation(domain: str | None = None,
                   k: int = 5,
                   verbose: bool = True,
                   make_plots: bool = True) -> dict:

    items = GOLDEN_SET if domain is None else [
        x for x in GOLDEN_SET if x["domain"] == domain
    ]
    if not items:
        print(f"No items for domain: {domain}")
        return {}

    label = domain or "all"
    print(f"\n{'═'*70}")
    print(f"📊  EVALUATION  [{label.upper()}]  —  {len(items)} questions,  K={k}")
    print(f"{'═'*70}\n")

    results  = []
    failures = []

    for i, item in enumerate(items, 1):
        r = evaluate_item(item, k=k)
        results.append(r)
        if not r["hit"] or not r["fact_match"]:
            failures.append(r)

        if verbose:
            hit_icon  = "✅" if r["hit"]        else "❌"
            fact_icon = "✅" if r["fact_match"] else "❌"
            rank_str  = f"rank {r['rank']}" if r["rank"] else "NOT FOUND"
            print(f"  [{i:02d}] {r['question'][:55]}")
            print(f"        Ret {hit_icon} ({rank_str})  "
                  f"Ans {fact_icon}  BLEU {r['bleu1']:.2f}  "
                  f"Faith {r['faithfulness']:.2f}  "
                  f"{r['total_ms']:.0f}ms")
            if not r["hit"]:
                print(f"        ⚠️  Expected {item['expected_dafa']} | Got {r['retrieved'][:3]}")
            if not r["fact_match"]:
                print(f"        ⚠️  Missing: {r['missing']}")
                print(f"        📝  {r['answer'][:100]}…")
            print()

    # ── Aggregate ────────────────────────────────────────────────────
    n = len(results)

    def avg(key): return sum(r[key] for r in results) / n

    # Domain breakdown
    domain_stats: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    category_stats: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for r in results:
        d = r["domain"]
        c = r["category"]
        for key in ("hit", "fact_match", "bleu1", "faithfulness", "ndcg_k"):
            domain_stats[d][key]   += r[key]
            category_stats[c][key] += r[key]
        domain_stats[d]["n"]   += 1
        category_stats[c]["n"] += 1

    for d in domain_stats:
        nn = domain_stats[d]["n"]
        for key in ("hit", "fact_match", "bleu1", "faithfulness", "ndcg_k"):
            domain_stats[d][key] /= nn
    for c in category_stats:
        nn = category_stats[c]["n"]
        for key in ("hit", "fact_match", "bleu1", "faithfulness", "ndcg_k"):
            category_stats[c][key] /= nn

    # NDCG at multiple K
    ndcg_curve = {}
    for ki in range(1, k + 1):
        vals = []
        for item, r in zip(items, results):
            vals.append(_ndcg_at_k(r["retrieved"], item["expected_dafa"], ki))
        ndcg_curve[ki] = sum(vals) / n

    # Confidence calibration (bin by confidence quartile)
    sorted_r = sorted(results, key=lambda x: x["confidence"])
    bin_size = max(1, n // 4)
    calib_bins = []
    for start in range(0, n, bin_size):
        chunk = sorted_r[start:start + bin_size]
        if chunk:
            calib_bins.append({
                "avg_conf": sum(c["confidence"] for c in chunk) / len(chunk),
                "fact_acc": sum(c["fact_match"] for c in chunk) / len(chunk),
            })

    summary = {
        "n":               n,
        "k":               k,
        "domain":          label,
        # retrieval
        "hit_rate":        avg("hit"),
        "mrr":             avg("reciprocal"),
        "precision_k":     avg("precision_k"),
        "ndcg_k":          avg("ndcg_k"),
        "ndcg_curve":      ndcg_curve,
        # answer
        "fact_acc":        avg("fact_match"),
        "bleu1":           avg("bleu1"),
        "faithfulness":    avg("faithfulness"),
        "hallucination_rate": 1 - avg("faithfulness"),
        "avg_ans_len":     avg("answer_len"),
        # system
        "avg_conf":        avg("confidence"),
        "avg_total_ms":    avg("total_ms"),
        "avg_retrieval_ms":avg("retrieval_ms"),
        "avg_gen_ms":      avg("generation_ms"),
        # breakdown
        "domain_stats":    dict(domain_stats),
        "category_stats":  dict(category_stats),
        "calib_bins":      calib_bins,
        "failures":        failures,
        "results":         results,
    }

    _print_summary(summary)

    if make_plots:
        os.makedirs("output", exist_ok=True)
        _plot_all(summary)

    return summary


# ══════════════════════════════════════════════════════════════════════
#  TERMINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════

def _grade(score: float) -> str:
    if score >= 0.85: return "Excellent "
    if score >= 0.70: return "Good "
    if score >= 0.55: return "Fair  "
    return "Poor "


def _print_summary(s: dict):
    k = s["k"]
    print(f"\n{'═'*70}")
    print(f"📋  EVALUATION SUMMARY  [{s['domain'].upper()}]")
    print(f"{'═'*70}")
    print(f"  Questions: {s['n']}   K={k}   Avg latency: {s['avg_total_ms']:.0f}ms/q\n")

    print(f"  ┌──────────────────────────────────────────────────────────┐")
    print(f"  │  RETRIEVAL                                               │")
    print(f"  │  Hit Rate @ {k}    : {s['hit_rate']:.1%}   {_grade(s['hit_rate']):20s}    │")
    print(f"  │  MRR            : {s['mrr']:.3f}   {_grade(s['mrr']):20s}    │")
    print(f"  │  Precision @ {k}  : {s['precision_k']:.1%}   {_grade(s['precision_k']):20s}    │")
    print(f"  │  NDCG @ {k}       : {s['ndcg_k']:.3f}   {_grade(s['ndcg_k']):20s}    │")
    print(f"  ├──────────────────────────────────────────────────────────┤")
    print(f"  │  ANSWER QUALITY                                          │")
    print(f"  │  Fact Accuracy  : {s['fact_acc']:.1%}   {_grade(s['fact_acc']):20s}    │")
    print(f"  │  BLEU-1         : {s['bleu1']:.3f}   {_grade(s['bleu1']):20s}    │")
    print(f"  │  Faithfulness   : {s['faithfulness']:.1%}   {_grade(s['faithfulness']):20s}    │")
    print(f"  │  Hallucination  : {s['hallucination_rate']:.1%}                                 │")
    print(f"  │  Avg Ans Length : {s['avg_ans_len']:.0f} tokens                           │")
    print(f"  ├──────────────────────────────────────────────────────────┤")
    print(f"  │  SYSTEM                                                  │")
    print(f"  │  Avg Confidence : {s['avg_conf']:.1%}                                 │")
    print(f"  │  Retrieval time : {s['avg_retrieval_ms']:.0f}ms                              │")
    print(f"  │  Generation time: {s['avg_gen_ms']:.0f}ms                              │")
    print(f"  └──────────────────────────────────────────────────────────┘")

    if len(s["domain_stats"]) > 1:
        print(f"\n  Domain breakdown:")
        for d, ds in s["domain_stats"].items():
            print(f"    {d:15s}  Hit {ds['hit']:.0%}  "
                  f"Fact {ds['fact_match']:.0%}  "
                  f"BLEU {ds['bleu1']:.2f}  "
                  f"Faith {ds['faithfulness']:.2f}")

    if s["failures"]:
        print(f"\n  ❌ Failed ({len(s['failures'])}):")
        for f in s["failures"]:
            tags = []
            if not f["hit"]:        tags.append("retrieval")
            if not f["fact_match"]: tags.append("answer")
            print(f"    [{'+'.join(tags)}]  {f['question'][:60]}")
    else:
        print(f"\n  🎉  All questions passed!")

    print(f"{'═'*70}\n")


# ══════════════════════════════════════════════════════════════════════
#  MATPLOTLIB VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════

# Colour palette
C_BLUE   = "#2563b0"
C_NAVY   = "#1a3a6b"
C_GREEN  = "#16a34a"
C_RED    = "#dc2626"
C_ORANGE = "#ea580c"
C_GOLD   = "#ca8a04"
C_GREY   = "#94a3b8"
C_LIGHT  = "#e8f0fb"


def _set_style():
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "#f8fafc",
        "axes.grid":         True,
        "grid.color":        "#e2e8f0",
        "grid.linewidth":    0.6,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "font.family":       "sans-serif",
        "axes.titlesize":    13,
        "axes.labelsize":    11,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
    })


def _plot_all(s: dict):
    _set_style()
    plots = [
        ("radar",        _plot_radar),
        ("scatter",      _plot_scatter),
        ("rank_dist",    _plot_rank_dist),
        ("calibration",  _plot_calibration),
        ("domain_bar",   _plot_domain_bar),
        ("latency",      _plot_latency),
        ("ndcg_curve",   _plot_ndcg_curve),
        ("category_heat",_plot_category_heatmap),
    ]
    saved = []
    for name, fn in plots:
        try:
            path = f"output/eval_{name}.png"
            fn(s, path)
            saved.append(path)
        except Exception as e:
            print(f"  ⚠️  Plot '{name}' failed: {e}")

    print(f"\n  📈  Plots saved:")
    for p in saved:
        print(f"      {p}")
    print()


# ── 1. RADAR CHART ────────────────────────────────────────────────────
def _plot_radar(s: dict, path: str):
    labels   = ["Hit Rate", "MRR", "Precision@K", "NDCG@K",
                 "Fact Acc", "BLEU-1", "Faithfulness"]
    values   = [s["hit_rate"], s["mrr"], s["precision_k"], s["ndcg_k"],
                 s["fact_acc"], s["bleu1"],  s["faithfulness"]]

    N     = len(labels)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor("white")
    ax.plot(angles, values, "o-", linewidth=2, color=C_BLUE)
    ax.fill(angles, values, alpha=0.25, color=C_BLUE)

    # Reference line at 0.7
    ref = [0.7] * (N + 1)
    ax.plot(angles, ref, "--", linewidth=1, color=C_GREY, label="Target 0.70")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=8)
    ax.set_title("Overall Performance Radar", pad=20, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))

    # Annotate each vertex
    for angle, val, label in zip(angles[:-1], values[:-1], labels):
        ax.annotate(f"{val:.2f}",
                    xy=(angle, val), xytext=(angle, val + 0.07),
                    ha="center", fontsize=8, color=C_NAVY)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 2. SCATTER: Hit vs Fact per question ──────────────────────────────
def _plot_scatter(s: dict, path: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = {("traffic", True, True):   C_GREEN,
              ("traffic", True, False):  C_ORANGE,
              ("traffic", False, True):  C_GOLD,
              ("traffic", False, False): C_RED,
              ("citizenship", True, True):   C_BLUE,
              ("citizenship", True, False):  "#7c3aed",
              ("citizenship", False, True):  "#0891b2",
              ("citizenship", False, False): "#be123c"}

    for i, r in enumerate(s["results"]):
        key   = (r["domain"], r["hit"], r["fact_match"])
        col   = colors.get(key, C_GREY)
        xjit  = np.random.uniform(-0.02, 0.02)
        yjit  = np.random.uniform(-0.02, 0.02)
        ax.scatter(r["bleu1"] + xjit, r["faithfulness"] + yjit,
                   color=col, s=80, alpha=0.85, zorder=3)
        ax.annotate(str(i + 1), (r["bleu1"] + xjit, r["faithfulness"] + yjit),
                    textcoords="offset points", xytext=(5, 4), fontsize=7, color="#475569")

    patches = [
        mpatches.Patch(color=C_GREEN,  label="Traffic — Hit ✓ Fact ✓"),
        mpatches.Patch(color=C_ORANGE, label="Traffic — Hit ✓ Fact ✗"),
        mpatches.Patch(color=C_RED,    label="Traffic — Hit ✗ Fact ✗"),
        mpatches.Patch(color=C_BLUE,   label="Citizenship — Hit ✓ Fact ✓"),
        mpatches.Patch(color="#be123c",label="Citizenship — Hit ✗ Fact ✗"),
    ]
    ax.legend(handles=patches, fontsize=8, loc="lower right")
    ax.axhline(0.7, color=C_GREY, linestyle="--", linewidth=0.8, label="_")
    ax.axvline(0.5, color=C_GREY, linestyle="--", linewidth=0.8, label="_")

    ax.set_xlabel("BLEU-1 (fact word overlap)")
    ax.set_ylabel("Faithfulness (context grounding)")
    ax.set_title("BLEU-1 vs Faithfulness per Question", fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.10)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 3. RANK DISTRIBUTION ─────────────────────────────────────────────
def _plot_rank_dist(s: dict, path: str):
    ranks  = [r["rank"] for r in s["results"] if r["rank"] is not None]
    missed = sum(1 for r in s["results"] if r["rank"] is None)
    k      = s["k"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Bar chart of rank positions
    ax = axes[0]
    rank_counts = [ranks.count(i) for i in range(1, k + 1)]
    bars = ax.bar(range(1, k + 1), rank_counts, color=C_BLUE, alpha=0.8, edgecolor="white")
    if missed:
        ax.bar(k + 1, missed, color=C_RED, alpha=0.8, edgecolor="white", label="Not found")
        ax.set_xticks(list(range(1, k + 1)) + [k + 1])
        ax.set_xticklabels([str(i) for i in range(1, k + 1)] + ["—"])
    else:
        ax.set_xticks(range(1, k + 1))

    ax.set_xlabel("Rank position")
    ax.set_ylabel("Number of questions")
    ax.set_title("Retrieval Rank Distribution", fontweight="bold")
    for bar, count in zip(bars, rank_counts):
        if count > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(count), ha="center", fontsize=9)

    # Cumulative hit rate
    ax2 = axes[1]
    cum_hits = [sum(1 for rr in ranks if rr <= ki) / len(s["results"])
                for ki in range(1, k + 1)]
    ax2.plot(range(1, k + 1), cum_hits, "o-", color=C_BLUE, linewidth=2, markersize=7)
    ax2.fill_between(range(1, k + 1), cum_hits, alpha=0.15, color=C_BLUE)
    ax2.axhline(1.0, color=C_GREY, linestyle="--", linewidth=0.8)
    ax2.set_xlabel("K")
    ax2.set_ylabel("Cumulative Hit Rate")
    ax2.set_title("Cumulative Hit Rate @ K", fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(range(1, k + 1))
    for ki, v in zip(range(1, k + 1), cum_hits):
        ax2.annotate(f"{v:.0%}", (ki, v), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 4. CONFIDENCE CALIBRATION ─────────────────────────────────────────
def _plot_calibration(s: dict, path: str):
    bins = s["calib_bins"]
    if not bins:
        return

    fig, ax = plt.subplots(figsize=(6, 5))

    confs = [b["avg_conf"] for b in bins]
    accs  = [b["fact_acc"] for b in bins]

    ax.plot([0, 1], [0, 1], "--", color=C_GREY, linewidth=1, label="Perfect calibration")
    ax.plot(confs, accs, "o-", color=C_BLUE, linewidth=2, markersize=9, label="Model")
    ax.fill_between(confs, accs, confs, alpha=0.1, color=C_RED, label="Calibration gap")

    for c, a in zip(confs, accs):
        ax.annotate(f"({c:.2f},{a:.2f})", (c, a),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_xlabel("Average Confidence Score")
    ax.set_ylabel("Fact Accuracy")
    ax.set_title("Confidence Calibration Curve", fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 5. DOMAIN COMPARISON BAR ──────────────────────────────────────────
def _plot_domain_bar(s: dict, path: str):
    domains  = list(s["domain_stats"].keys())
    metrics  = ["hit", "fact_match", "bleu1", "faithfulness", "ndcg_k"]
    labels   = ["Hit Rate", "Fact Acc", "BLEU-1", "Faithfulness", "NDCG@K"]
    colors   = [C_BLUE, C_GREEN, C_GOLD, C_ORANGE, C_NAVY]

    x     = np.arange(len(metrics))
    width = 0.35
    offsets = np.linspace(-width * (len(domains) - 1) / 2,
                           width * (len(domains) - 1) / 2,
                           len(domains))
    dom_colors = [C_BLUE, C_ORANGE, "#7c3aed", C_GREEN]

    fig, ax = plt.subplots(figsize=(10, 5))

    for di, (dom, offset) in enumerate(zip(domains, offsets)):
        vals = [s["domain_stats"][dom].get(m, 0) for m in metrics]
        bars = ax.bar(x + offset, vals, width * 0.9,
                      label=dom, color=dom_colors[di % len(dom_colors)],
                      alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", fontsize=7.5, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Domain Comparison", fontweight="bold")
    ax.legend(fontsize=9)
    ax.axhline(0.7, color=C_GREY, linestyle="--", linewidth=0.7, alpha=0.7)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 6. LATENCY DISTRIBUTION ───────────────────────────────────────────
def _plot_latency(s: dict, path: str):
    ret_ms  = [r["retrieval_ms"]  for r in s["results"]]
    gen_ms  = [r["generation_ms"] for r in s["results"]]
    tot_ms  = [r["total_ms"]      for r in s["results"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Stacked bar per question
    ax = axes[0]
    x  = range(1, len(s["results"]) + 1)
    ax.bar(x, ret_ms, color=C_BLUE,   alpha=0.8, label="Retrieval")
    ax.bar(x, gen_ms, bottom=ret_ms,  color=C_ORANGE, alpha=0.8, label="Generation")
    ax.set_xlabel("Question #")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Latency per Question", fontweight="bold")
    ax.legend(fontsize=9)
    ax.axhline(sum(tot_ms) / len(tot_ms), color=C_RED, linestyle="--",
               linewidth=1, label=f"Avg {sum(tot_ms)/len(tot_ms):.0f}ms")

    # Box plot comparison
    ax2 = axes[1]
    bp  = ax2.boxplot([ret_ms, gen_ms, tot_ms],
                      labels=["Retrieval", "Generation", "Total"],
                      patch_artist=True,
                      medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], [C_BLUE, C_ORANGE, C_NAVY]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax2.set_ylabel("Time (ms)")
    ax2.set_title("Latency Distribution", fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 7. NDCG@K CURVE ───────────────────────────────────────────────────
def _plot_ndcg_curve(s: dict, path: str):
    ks   = sorted(s["ndcg_curve"].keys())
    vals = [s["ndcg_curve"][ki] for ki in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, vals, "o-", color=C_BLUE, linewidth=2.5, markersize=8)
    ax.fill_between(ks, vals, alpha=0.15, color=C_BLUE)

    ax.axhline(0.7, color=C_GREY, linestyle="--", linewidth=0.8, label="Target 0.70")
    for ki, v in zip(ks, vals):
        ax.annotate(f"{v:.3f}", (ki, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5, color=C_NAVY)

    ax.set_xlabel("K")
    ax.set_ylabel("NDCG@K")
    ax.set_title("NDCG@K Curve (Retrieval Quality)", fontweight="bold")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ── 8. CATEGORY HEATMAP ───────────────────────────────────────────────
def _plot_category_heatmap(s: dict, path: str):
    cats    = list(s["category_stats"].keys())
    metrics = ["hit", "fact_match", "bleu1", "faithfulness", "ndcg_k"]
    mlabels = ["Hit Rate", "Fact Acc", "BLEU-1", "Faithfulness", "NDCG@K"]

    data = np.array([[s["category_stats"][c].get(m, 0) for m in metrics]
                     for c in cats])

    fig, ax = plt.subplots(figsize=(9, max(3, len(cats) * 0.7 + 1.5)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(mlabels)))
    ax.set_xticklabels(mlabels, fontsize=10)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c.capitalize() for c in cats], fontsize=10)
    ax.set_title("Metric Heatmap by Question Category", fontweight="bold", pad=12)

    for i in range(len(cats)):
        for j in range(len(metrics)):
            val = data[i, j]
            txt_color = "white" if val < 0.4 or val > 0.75 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=txt_color, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="Score")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════
#  REPORT FILE
# ══════════════════════════════════════════════════════════════════════

def save_report(s: dict, path: str = "output/eval_report.txt"):
    os.makedirs("output", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(f"Nepali Legal RAG — Evaluation Report\n")
        f.write(f"Generated : {ts}\n")
        f.write(f"Domain    : {s['domain']}\n")
        f.write(f"Questions : {s['n']}   K={s['k']}\n")
        f.write(f"{'='*70}\n\n")

        f.write("RETRIEVAL\n")
        f.write(f"  Hit Rate @ {s['k']}   : {s['hit_rate']:.1%}\n")
        f.write(f"  MRR             : {s['mrr']:.3f}\n")
        f.write(f"  Precision @ {s['k']}  : {s['precision_k']:.1%}\n")
        f.write(f"  NDCG @ {s['k']}       : {s['ndcg_k']:.3f}\n\n")

        f.write("ANSWER QUALITY\n")
        f.write(f"  Fact Accuracy   : {s['fact_acc']:.1%}\n")
        f.write(f"  BLEU-1          : {s['bleu1']:.3f}\n")
        f.write(f"  Faithfulness    : {s['faithfulness']:.1%}\n")
        f.write(f"  Hallucination   : {s['hallucination_rate']:.1%}\n")
        f.write(f"  Avg Ans Length  : {s['avg_ans_len']:.0f} tokens\n\n")

        f.write("SYSTEM\n")
        f.write(f"  Avg Confidence  : {s['avg_conf']:.1%}\n")
        f.write(f"  Avg Latency     : {s['avg_total_ms']:.0f}ms\n\n")

        f.write("PER-QUESTION RESULTS\n")
        f.write(f"{'─'*70}\n")
        for i, r in enumerate(s["results"], 1):
            hit  = "HIT " if r["hit"]        else "MISS"
            fact = "PASS" if r["fact_match"] else "FAIL"
            rstr = str(r["rank"]) if r["rank"] else "—"
            f.write(f"[{i:02d}] {hit}|{fact}  rank:{rstr:2s}  "
                    f"BLEU:{r['bleu1']:.2f}  Faith:{r['faithfulness']:.2f}  "
                    f"{r['total_ms']:.0f}ms\n")
            f.write(f"     {r['question']}\n")
            if not r["hit"] or not r["fact_match"]:
                if not r["hit"]:
                    f.write(f"     Retrieved: {r['retrieved'][:4]}\n")
                if not r["fact_match"]:
                    f.write(f"     Missing  : {r['missing']}\n")
                    f.write(f"     Answer   : {r['answer'][:120]}\n")
            f.write("\n")

    print(f"  💾  Report → {path}")


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Nepali Legal RAG")
    parser.add_argument("--domain", choices=["citizenship", "traffic"])
    parser.add_argument("--k",      type=int, default=5)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    summary = run_evaluation(
        domain=args.domain,
        k=args.k,
        make_plots=not args.no_plots,
    )

    if args.report and summary:
        save_report(summary)

    print("Evaluation complete!")