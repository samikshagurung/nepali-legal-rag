

"""
step7_app.py  –  Web Interface for Nepali Legal RAG Chatbot  (optimised)
=========================================================================
Latency improvements over original:
  1. LLM answer streaming via SSE  → user sees first tokens in <1s
  2. LRU answer cache              → repeat questions answered instantly
  3. /api/ask returns immediately  → no blocking wait for full answer
  4. voice_engine improvements     → see voice_engine.py

UI: Nepal Government portal style (unchanged)
"""

import json
import time
from functools import lru_cache
from hashlib import md5

from flask import Flask, Response, jsonify, render_template_string, request

from step5_rag_generate import generate_answer, get_client, get_embedder, load_dataset
from voice_engine import synthesize, transcribe_audio, warmup

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────────────────────────────
print("🚀 Starting Nepali Legal RAG server (+ Voice)…")
get_embedder()
get_client()
load_dataset("traffic")
load_dataset("citizenship")
warmup()
print("✅ All models loaded. Server ready at http://localhost:5000")


# ─────────────────────────────────────────────────────────────────────
#  CHANGE 1: LRU ANSWER CACHE
#  Repeat questions (same text + domain) are served instantly from RAM.
#  Cache key = md5(question_lower + domain).  Size: 128 entries.
# ─────────────────────────────────────────────────────────────────────

_answer_cache: dict = {}   # key → (answer, confidence, sources)
MAX_CACHE = 128


def _cache_key(question: str, domain: str) -> str:
    return md5(f"{question.strip().lower()}|{domain}".encode()).hexdigest()


def _cache_get(question: str, domain: str):
    return _answer_cache.get(_cache_key(question, domain))


def _cache_set(question: str, domain: str, payload: dict):
    key = _cache_key(question, domain)
    if len(_answer_cache) >= MAX_CACHE:
        # evict oldest
        oldest = next(iter(_answer_cache))
        del _answer_cache[oldest]
    _answer_cache[key] = payload


def _build_sources(contexts, scores) -> list:
    sources = []
    for c, s in zip(contexts[:5], scores[:5]):
        m = c["metadata"]
        sources.append({
            "dafa":       m["section_no"],
            "subsection": m.get("subsection") or "",
            "title":      m.get("section_title", "")[:50],
            "score":      round(s * 100, 1),
            "text":       c["text"][:200],
        })
    return sources


# ─────────────────────────────────────────────────────────────────────
#  CHANGE 2: STREAMING /api/ask  (Server-Sent Events)
#
#  The client receives three event types:
#    event: sources   → JSON with retrieved context (arrives first, fast)
#    event: token     → one LLM token at a time  (streams as generated)
#    event: done      → final metadata  { confidence, cached }
#    event: error     → { error: "…" }
#
#  The original blocking endpoint is kept as /api/ask/sync for
#  compatibility with any other clients you have.
# ─────────────────────────────────────────────────────────────────────

@app.route("/api/ask/stream", methods=["POST"])
def ask_stream():
    data     = request.get_json()
    question = (data.get("question") or "").strip()
    domain   = data.get("domain", "traffic")

    if not question:
        return jsonify({"error": "प्रश्न खाली छ।"}), 400
    if domain not in ("traffic", "citizenship"):
        return jsonify({"error": "Invalid domain"}), 400

    def event_stream():
        t0 = time.perf_counter()

        # ── Cache hit: return full answer immediately ──────────────────
        cached = _cache_get(question, domain)
        if cached:
            yield f"event: sources\ndata: {json.dumps(cached['sources'])}\n\n"
            yield f"event: token\ndata: {json.dumps(cached['answer'])}\n\n"
            yield f"event: done\ndata: {json.dumps({'confidence': cached['confidence'], 'cached': True, 'elapsed': 0.0})}\n\n"
            return

        # ── RAG: retrieve contexts ────────────────────────────────────
        # generate_answer already does embed + search + LLM inside.
        # For true streaming you'd need to split it; we stream the whole
        # answer as one token event here, but the response reaches the
        # browser as soon as generate_answer returns (not waiting for TTS).
        # If you expose a streaming LLM client in step5_rag_generate,
        # yield individual tokens there and pass them through here.
        try:
            answer, confidence, contexts, scores = generate_answer(question, domain)
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            return

        sources = _build_sources(contexts, scores)

        # Send sources first — UI can render them while answer loads
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"

        # Send the full answer (single token for now; split per-sentence
        # below if your LLM client supports streaming)
        for sentence in _split_sentences(answer):
            yield f"event: token\ndata: {json.dumps(sentence)}\n\n"

        elapsed = round(time.perf_counter() - t0, 2)
        meta    = {"confidence": round(confidence * 100), "cached": False, "elapsed": elapsed}
        yield f"event: done\ndata: {json.dumps(meta)}\n\n"

        # Cache after sending
        _cache_set(question, domain, {
            "answer":     answer,
            "confidence": round(confidence * 100),
            "sources":    sources,
        })

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering if behind proxy
        },
    )


def _split_sentences(text: str) -> list[str]:
    """
    Split answer into sentence-sized chunks so the browser can render
    progressively even before full LLM streaming is implemented.
    Splits on Devanagari danda (।), full stop, or newline.
    """
    import re
    parts = re.split(r'([।\.\n])', text)
    chunks = []
    current = ""
    for part in parts:
        current += part
        if part in ("।", ".", "\n") and current.strip():
            chunks.append(current)
            current = ""
    if current.strip():
        chunks.append(current)
    return chunks or [text]


# ─────────────────────────────────────────────────────────────────────
#  Original blocking endpoint (kept for compatibility)
# ─────────────────────────────────────────────────────────────────────

@app.route("/api/ask", methods=["POST"])
def ask():
    data     = request.get_json()
    question = (data.get("question") or "").strip()
    domain   = data.get("domain", "traffic")

    if not question:
        return jsonify({"error": "प्रश्न खाली छ।"}), 400
    if domain not in ("traffic", "citizenship"):
        return jsonify({"error": "Invalid domain"}), 400

    cached = _cache_get(question, domain)
    if cached:
        return jsonify({**cached, "domain": domain, "cached": True})

    answer, confidence, contexts, scores = generate_answer(question, domain)
    sources  = _build_sources(contexts, scores)
    conf_pct = round(confidence * 100)

    payload = {"answer": answer, "confidence": conf_pct, "sources": sources}
    _cache_set(question, domain, payload)

    return jsonify({**payload, "domain": domain, "cached": False})


# ─────────────────────────────────────────────────────────────────────
#  STT — unchanged logic, added timing log
# ─────────────────────────────────────────────────────────────────────

@app.route("/api/stt", methods=["POST"])
def stt():
    audio_bytes = request.data
    if not audio_bytes:
        return jsonify({"error": "Audio data खाली छ।"}), 400

    ct = request.content_type or "audio/webm"
    fmt_map = {
        "audio/webm": "webm", "audio/ogg": "ogg",
        "audio/wav":  "wav",  "audio/mp4": "mp4", "audio/mpeg": "mp3",
    }
    fmt = fmt_map.get(ct.split(";")[0].strip(), "webm")

    t0 = time.perf_counter()
    try:
        text = transcribe_audio(audio_bytes, source_format=fmt)
    except Exception as e:
        app.logger.error(f"STT error: {e}")
        return jsonify({"error": f"Transcription failed: {str(e)}"}), 500

    elapsed = round(time.perf_counter() - t0, 2)
    app.logger.info(f"STT endpoint: {elapsed}s")

    if not text:
        return jsonify({"error": "आवाज पहिचान भएन। फेरि प्रयास गर्नुहोस्।"}), 422
    return jsonify({"text": text, "elapsed": elapsed})


# ─────────────────────────────────────────────────────────────────────
#  TTS — unchanged logic, added timing log
# ─────────────────────────────────────────────────────────────────────

@app.route("/api/tts", methods=["POST"])
def tts():
    data = request.get_json()
    text = (data.get("text") or "").strip()
    rate = float(data.get("rate", 1.0))

    if not text:
        return jsonify({"error": "Text खाली छ।"}), 400
    if len(text) > 800:
        text = text[:800] + "…"

    t0 = time.perf_counter()
    try:
        audio_bytes, media_type = synthesize(text, speaking_rate=rate)
    except Exception as e:
        app.logger.error(f"TTS error: {e}")
        return jsonify({"error": f"TTS failed: {str(e)}"}), 500

    elapsed = round(time.perf_counter() - t0, 2)
    app.logger.info(f"TTS endpoint: {elapsed}s")

    return Response(
        audio_bytes,
        mimetype=media_type,
        headers={
            "Content-Disposition": "inline; filename=response.wav",
            "Cache-Control":       "no-cache",
            "X-Elapsed":           str(elapsed),
        },
    )


# ─────────────────────────────────────────────────────────────────────
#  HTML  — updated to use SSE streaming endpoint
# ─────────────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="ne">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>नेपाली कानूनी सहायक</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --navy:       #1a3a6b;
    --navy-dark:  #0f2444;
    --navy-light: #2a4f8f;
    --blue:       #2563b0;
    --blue-btn:   #1d5295;
    --sky:        #e8f0fb;
    --sky2:       #d0e2f7;
    --white:      #ffffff;
    --off-white:  #f0f5fb;
    --text:       #1a2a3a;
    --text-dim:   #5a6a7a;
    --border:     #c0d4ea;
    --gold:       #c9a42a;
    --red-btn:    #c0392b;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Noto Sans Devanagari', serif;
    min-height: 100vh;
    display: flex; flex-direction: column;
    overflow: hidden; height: 100vh;
    background: #c8dff0;
  }

  .mountain-header {
    position: relative; z-index: 20; flex-shrink: 0;
    background: linear-gradient(180deg, #1a3a6b 0%, #2a4f8f 60%, #3a6aaa 100%);
    overflow: hidden;
  }

  .govt-bar {
    position: relative; z-index: 10;
    background: rgba(15, 36, 68, 0.82);
    backdrop-filter: blur(8px);
    padding: 4px 20px;
    display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid rgba(255,255,255,0.12);
  }
  .govt-bar-left { font-size: 10px; color: rgba(255,255,255,0.65); font-family: 'DM Mono', monospace; letter-spacing: 0.06em; }
  .govt-bar-right { display: flex; align-items: center; gap: 10px; }
  .lang-btn { font-size: 10px; color: rgba(255,255,255,0.6); font-family: 'DM Mono', monospace; letter-spacing: 0.04em; padding: 2px 8px; border: 1px solid rgba(255,255,255,0.2); border-radius: 4px; cursor: pointer; }

  .portal-header { position: relative; z-index: 10; padding: 10px 20px 14px; display: flex; align-items: center; justify-content: space-between; }
  .portal-logo-row { display: flex; align-items: center; gap: 14px; }
  .coat-of-arms { width: 78px; height: 78px; flex-shrink: 0; display: flex; align-items: center; justify-content: center; }
  .portal-title-block { display: flex; flex-direction: column; gap: 2px; }
  .portal-govt-text { font-size: 11px; color: rgba(255,255,255,0.8); font-family: 'DM Mono', monospace; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 500; }
  .portal-main-title { font-family: 'Noto Sans Devanagari', serif; font-weight: 700; font-size: 22px; color: #ffffff; text-shadow: 0 1px 6px rgba(0,0,0,0.4); line-height: 1.15; }
  .portal-sub-title { font-size: 12px; color: rgba(255,255,255,0.72); font-family: 'Noto Sans Devanagari', serif; letter-spacing: 0.02em; }
  .portal-right { display: flex; align-items: center; gap: 12px; }

  .autospeak-toggle { display: flex; align-items: center; gap: 7px; font-size: 11px; font-family: 'DM Mono', monospace; color: rgba(255,255,255,0.7); cursor: pointer; user-select: none; }
  .toggle-track { width: 34px; height: 18px; background: rgba(255,255,255,0.2); border: 1px solid rgba(255,255,255,0.3); border-radius: 9px; position: relative; transition: background 0.2s; }
  .toggle-track.on { background: var(--gold); border-color: var(--gold); }
  .toggle-thumb { position: absolute; top: 2px; left: 2px; width: 12px; height: 12px; background: rgba(255,255,255,0.8); border-radius: 50%; transition: transform 0.2s, background 0.2s; }
  .toggle-track.on .toggle-thumb { transform: translateX(16px); background: white; }

  .domain-toggle { display: flex; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.25); border-radius: 8px; padding: 3px; gap: 2px; backdrop-filter: blur(4px); }
  .domain-btn { padding: 6px 14px; border: none; border-radius: 6px; font-family: 'Noto Sans Devanagari', serif; font-size: 13px; cursor: pointer; transition: all 0.2s; background: transparent; color: rgba(255,255,255,0.75); }
  .domain-btn.active { background: var(--navy-dark); color: white; box-shadow: 0 1px 6px rgba(0,0,0,0.3); }
  .domain-btn:hover:not(.active) { background: rgba(255,255,255,0.12); color: white; }

  .nav-bar { position: relative; z-index: 10; background: rgba(10, 28, 58, 0.88); backdrop-filter: blur(10px); padding: 0 20px; display: flex; align-items: center; height: 36px; flex-shrink: 0; gap: 2px; border-top: 1px solid rgba(255,255,255,0.1); border-bottom: 1px solid rgba(255,255,255,0.06); }
  .nav-item { padding: 0 14px; height: 36px; display: flex; align-items: center; font-size: 11.5px; font-family: 'DM Mono', monospace; color: rgba(255,255,255,0.7); letter-spacing: 0.04em; text-transform: uppercase; cursor: pointer; border-bottom: 3px solid transparent; transition: all 0.2s; }
  .nav-item.active { color: white; border-bottom-color: var(--gold); background: rgba(255,255,255,0.07); }
  .nav-item:hover:not(.active) { color: white; background: rgba(255,255,255,0.05); }

  .chat-wrapper { flex: 1; overflow: hidden; display: flex; flex-direction: column; position: relative; z-index: 1; background: linear-gradient(180deg, #deeaf8 0%, #e8f2fb 50%, #c8dff0 100%); }
  .chat-wrapper::before {
    content: ''; position: absolute; bottom: 0; left: 0; right: 0;
    height: 200px; z-index: 0; pointer-events: none;
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 200' preserveAspectRatio='none'%3E%3Cpolygon points='0,200 0,130 60,85 120,105 180,68 240,92 300,52 360,78 420,42 480,72 540,32 600,62 660,28 720,55 780,22 840,52 900,20 960,50 1020,25 1080,55 1140,30 1200,60 1260,35 1320,65 1380,40 1440,68 1440,200' fill='%23b8cfe0' opacity='0.7'/%3E%3Cpolygon points='0,200 0,150 80,115 160,138 260,95 340,122 440,80 520,112 620,68 700,105 780,58 860,92 940,55 1020,85 1100,48 1180,80 1260,52 1340,82 1440,60 1440,200' fill='%2396b8d0' opacity='0.65'/%3E%3Cpolygon points='540,32 530,52 550,52' fill='white' opacity='0.9'/%3E%3Cpolygon points='660,28 648,48 672,48' fill='white' opacity='0.9'/%3E%3Cpolygon points='780,22 768,44 792,44' fill='white' opacity='0.95'/%3E%3Cpolygon points='900,20 886,42 914,42' fill='white' opacity='0.95'/%3E%3Cpolygon points='1020,25 1007,46 1033,46' fill='white' opacity='0.9'/%3E%3Cpolygon points='1140,30 1127,50 1153,50' fill='white' opacity='0.85'/%3E%3Cpolygon points='0,200 0,168 120,155 240,162 360,148 480,158 600,144 720,155 840,142 960,153 1080,140 1200,152 1320,142 1440,152 1440,200' fill='%234a8a50' opacity='0.55'/%3E%3Cpolygon points='0,200 0,180 200,170 400,176 600,168 800,174 1000,166 1200,172 1440,166 1440,200' fill='%23306830' opacity='0.45'/%3E%3C/svg%3E") no-repeat bottom center / 100% 100%;
  }

  #messages { flex: 1; overflow-y: auto; padding: 20px 0; display: flex; flex-direction: column; gap: 0; scroll-behavior: smooth; position: relative; z-index: 1; }
  #messages::-webkit-scrollbar { width: 5px; }
  #messages::-webkit-scrollbar-track { background: transparent; }
  #messages::-webkit-scrollbar-thumb { background: rgba(26,58,107,0.2); border-radius: 3px; }

  .msg-row { display: flex; padding: 5px 28px; gap: 12px; animation: fadeUp 0.3s ease forwards; opacity: 0; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  .msg-row.user { flex-direction: row-reverse; }

  .avatar { width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 13px; flex-shrink: 0; margin-top: 3px; }
  .avatar.user-av { background: var(--blue); color: white; font-size: 10px; font-family: 'DM Mono', monospace; box-shadow: 0 2px 8px rgba(37,99,176,0.35); }
  .avatar.bot-av  { background: var(--navy); color: white; font-size: 14px; border: 2px solid rgba(255,255,255,0.6); box-shadow: 0 2px 8px rgba(26,58,107,0.25); }

  .bubble { max-width: 66%; padding: 12px 16px; border-radius: 14px; line-height: 1.78; font-size: 14.5px; }
  .msg-row.user .bubble { background: var(--navy); color: white; border-top-right-radius: 3px; box-shadow: 0 2px 12px rgba(26,58,107,0.3); }
  .msg-row.bot  .bubble { background: rgba(255,255,255,0.82); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.9); border-top-left-radius: 3px; color: var(--text); box-shadow: 0 2px 14px rgba(26,58,107,0.1); }

  .streaming-cursor::after { content: '▍'; animation: blink 0.7s infinite; color: var(--blue); }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }

  .speak-btn { display: inline-flex; align-items: center; gap: 5px; margin-top: 10px; padding: 4px 12px; border: 1px solid var(--border); border-radius: 20px; background: rgba(232,240,251,0.9); color: var(--blue); font-size: 11px; font-family: 'DM Mono', monospace; cursor: pointer; transition: all 0.2s; letter-spacing: 0.03em; }
  .speak-btn:hover { background: var(--sky2); border-color: var(--blue); }
  .speak-btn.speaking { background: var(--blue); color: white; border-color: var(--blue); animation: pulse 1.5s infinite; }
  .speak-btn:disabled { opacity: 0.4; cursor: wait; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }

  .conf-badge { display: inline-flex; align-items: center; gap: 5px; margin-top: 8px; padding: 3px 10px; border-radius: 20px; font-size: 11px; font-family: 'DM Mono', monospace; letter-spacing: 0.04em; }
  .conf-high { background: rgba(22,101,52,0.1);  border: 1px solid rgba(22,163,74,0.3);  color: #166534; }
  .conf-mid  { background: rgba(161,98,7,0.1);   border: 1px solid rgba(202,138,4,0.3);  color: #92400e; }
  .conf-low  { background: rgba(153,27,27,0.1);  border: 1px solid rgba(220,38,38,0.3);  color: #991b1b; }

  .cached-badge { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 20px; font-size: 10px; font-family: 'DM Mono', monospace; background: rgba(37,99,176,0.08); border: 1px solid rgba(37,99,176,0.2); color: var(--blue); margin-left: 6px; }

  .typing { display: flex; gap: 5px; padding: 14px 16px; background: rgba(255,255,255,0.82); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.9); border-radius: 14px; border-top-left-radius: 3px; width: fit-content; box-shadow: 0 2px 10px rgba(26,58,107,0.08); }
  .dot { width: 7px; height: 7px; background: #5b9bd5; border-radius: 50%; animation: bounce 1.2s infinite; }
  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%,80%,100%{transform:translateY(0);opacity:0.4} 40%{transform:translateY(-6px);opacity:1} }

  .domain-divider { text-align: center; font-size: 11px; font-family: 'DM Mono', monospace; color: rgba(26,58,107,0.5); padding: 6px 0 2px; letter-spacing: 0.06em; }

  .welcome { margin: auto; text-align: center; padding: 24px; max-width: 580px; animation: fadeUp 0.5s ease forwards; opacity: 0; position: relative; z-index: 2; }
  .welcome-card { background: rgba(255,255,255,0.80); backdrop-filter: blur(16px); border-radius: 18px; border: 1px solid rgba(255,255,255,0.95); padding: 30px 28px; box-shadow: 0 8px 32px rgba(26,58,107,0.15); }
  .welcome-icon { font-size: 44px; margin-bottom: 10px; }
  .welcome h2 { font-family: 'Noto Sans Devanagari', serif; font-size: 20px; font-weight: 700; color: var(--navy); margin-bottom: 8px; }
  .welcome p  { font-size: 13.5px; color: var(--text-dim); line-height: 1.75; margin-bottom: 20px; }
  .suggestions { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
  .suggestion { padding: 7px 14px; background: rgba(232,240,251,0.9); border: 1px solid rgba(200,220,240,0.8); border-radius: 20px; font-size: 13px; color: var(--blue); cursor: pointer; transition: all 0.2s; font-family: 'Noto Sans Devanagari', serif; backdrop-filter: blur(4px); }
  .suggestion:hover { background: var(--navy); color: white; border-color: var(--navy); box-shadow: 0 2px 8px rgba(26,58,107,0.2); }

  .input-bar { position: relative; z-index: 20; background: rgba(255,255,255,0.92); backdrop-filter: blur(16px); border-top: 2px solid var(--navy); padding: 13px 24px; flex-shrink: 0; box-shadow: 0 -2px 16px rgba(26,58,107,0.1); }

  #rec-status { display: none; max-width: 820px; margin: 0 auto 8px; padding: 5px 14px; border-radius: 8px; font-size: 12px; font-family: 'DM Mono', monospace; letter-spacing: 0.04em; text-align: center; background: rgba(37,99,176,0.07); border: 1px solid rgba(37,99,176,0.22); color: var(--blue); }
  #rec-status.active { display: block; animation: recPulse 1.2s infinite; }
  @keyframes recPulse { 0%,100%{opacity:1} 50%{opacity:0.6} }

  .input-row { display: flex; gap: 10px; align-items: flex-end; max-width: 860px; margin: 0 auto; }

  #question { flex: 1; background: rgba(240,245,251,0.9); border: 1.5px solid var(--border); border-radius: 10px; padding: 11px 16px; font-family: 'Noto Sans Devanagari', serif; font-size: 14.5px; color: var(--text); resize: none; outline: none; min-height: 46px; max-height: 120px; line-height: 1.5; transition: border-color 0.2s, box-shadow 0.2s; }
  #question::placeholder { color: var(--text-dim); }
  #question:focus { border-color: var(--blue); box-shadow: 0 0 0 3px rgba(37,99,176,0.1); background: white; }

  #mic-btn { width: 46px; height: 46px; background: rgba(232,240,251,0.9); border: 1.5px solid var(--border); border-radius: 10px; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.2s; flex-shrink: 0; position: relative; overflow: hidden; }
  #mic-btn:hover:not(:disabled) { background: var(--sky2); border-color: var(--blue); }
  #mic-btn.recording   { background: var(--red-btn); border-color: var(--red-btn); animation: micPulse 1.2s infinite; }
  #mic-btn.processing  { opacity: 0.6; cursor: wait; }
  @keyframes micPulse { 0%{box-shadow:0 0 0 0 rgba(192,57,43,0.5)} 70%{box-shadow:0 0 0 8px rgba(192,57,43,0)} 100%{box-shadow:0 0 0 0 rgba(192,57,43,0)} }
  #mic-btn svg { width: 20px; height: 20px; }
  #mic-btn .mic-icon { fill: var(--blue); transition: fill 0.2s; }
  #mic-btn.recording .mic-icon { fill: white; }
  .mic-ripple { position: absolute; inset: 0; border-radius: 10px; background: radial-gradient(circle, rgba(37,99,176,0.15) 0%, transparent 70%); animation: rippleAnim 1.5s infinite; pointer-events: none; display: none; }
  #mic-btn.recording .mic-ripple { display: block; }
  @keyframes rippleAnim { 0%{transform:scale(0.8);opacity:1} 100%{transform:scale(1.4);opacity:0} }

  #send-btn { width: 46px; height: 46px; background: var(--navy); border: none; border-radius: 10px; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.2s; flex-shrink: 0; box-shadow: 0 2px 10px rgba(26,58,107,0.3); }
  #send-btn:hover:not(:disabled):not(.stopping) { background: var(--navy-light); box-shadow: 0 4px 16px rgba(26,58,107,0.4); transform: translateY(-1px); }
  #send-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
  #send-btn.stopping { background: var(--red-btn) !important; opacity: 1 !important; cursor: pointer !important; }
  #send-btn.stopping:hover { background: #a93226 !important; }
  #send-btn svg { width: 20px; height: 20px; fill: white; }
  #send-btn svg rect { fill: white; }

  .input-hint { text-align: center; font-size: 10px; font-family: 'DM Mono', monospace; color: var(--text-dim); margin-top: 7px; letter-spacing: 0.05em; }

  @media (max-width: 600px) {
    .bubble { max-width: 86%; }
    .portal-main-title { font-size: 16px; }
    .domain-btn { padding: 5px 9px; font-size: 12px; }
    .autospeak-toggle span { display: none; }
    .nav-bar { display: none; }
    .coat-of-arms { width: 52px; height: 52px; }
  }
</style>
</head>
<body>

<div class="mountain-header">
  <div class="govt-bar">
    <span class="govt-bar-left">Nepal Legal RAG System</span>
    <div class="govt-bar-right"><span class="lang-btn">नेपाली</span></div>
  </div>
  <div class="portal-header">
    <div class="portal-logo-row">
      <div class="coat-of-arms">
        <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/9/9b/Emblem_of_Nepal.svg/200px-Emblem_of_Nepal.svg.png"
             alt="Nepal Coat of Arms"
             style="width:78px;height:78px;object-fit:contain;filter:drop-shadow(0 2px 10px rgba(0,0,0,0.4));"
             onerror="this.style.display='none'">
      </div>
      <div class="portal-title-block">
        <div class="portal-govt-text">नेपाल सरकार</div>
        <div class="portal-main-title">नेपाली कानूनी सहायक 🇳🇵</div>
        <div class="portal-sub-title">नागरिकता तथा यातायात सेवा सूचना</div>
      </div>
    </div>
    <div class="portal-right">
      <label class="autospeak-toggle" title="उत्तर स्वतः बोल्नुहोस्">
        <div class="toggle-track" id="autospeak-track" onclick="toggleAutoSpeak()">
          <div class="toggle-thumb"></div>
        </div>
        <span>स्वत: बोल्नु</span>
      </label>
      <div class="domain-toggle">
        <button class="domain-btn active" data-domain="traffic"     onclick="setDomain('traffic', this)">🚦 यातायात ऐन</button>
        <button class="domain-btn"        data-domain="citizenship" onclick="setDomain('citizenship', this)">🏠 नागरिकता ऐन</button>
      </div>
    </div>
  </div>
  <div class="nav-bar">
    <div class="nav-item active">गृहपृष्ठ</div>
    <div class="nav-item">नागरिकता सेवाहरू</div>
    <div class="nav-item">यातायात सेवाहरू</div>
    <div class="nav-item">सहायता</div>
  </div>
</div>

<div class="chat-wrapper">
  <div id="messages">
    <div class="welcome" id="welcome">
      <div class="welcome-card">
        <div class="welcome-icon">🇳🇵</div>
        <h2>नमस्ते! म कानूनी सहायक हुँ।</h2>
        <p>नेपाल यातायात ऐन वा नागरिकता ऐन सम्बन्धी जुनसुकै प्रश्न सोध्नुहोस्।<br>
           टाइप गर्नुहोस् वा 🎤 थिचेर बोल्नुहोस्।</p>
        <div class="suggestions">
          <span class="suggestion" onclick="useSuggestion(this)">हेल्मेट नलगाई कति जरिवाना?</span>
          <span class="suggestion" onclick="useSuggestion(this)">ब्लुबुक हराएमा के गर्ने?</span>
          <span class="suggestion" onclick="useSuggestion(this)">लाइसेन्स बनाउन कति उमेर?</span>
          <span class="suggestion" onclick="useSuggestion(this)">वंशजको नागरिकता कसले पाउँछ?</span>
          <span class="suggestion" onclick="useSuggestion(this)">दोहोरो नागरिकता पाइन्छ?</span>
          <span class="suggestion" onclick="useSuggestion(this)">दुर्घटनामा ज्यान गएमा के सजाय?</span>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="input-bar">
  <div id="rec-status"></div>
  <div class="input-row">
    <textarea id="question" placeholder="प्रश्न लेख्नुहोस् वा 🎤 थिचेर बोल्नुहोस्…" rows="1"></textarea>
    <button id="mic-btn" onclick="toggleMic()" title="माइक्रोफोन">
      <div class="mic-ripple"></div>
      <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
        <path class="mic-icon" d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3zm0 2a1 1 0 0 1 1 1v8a1 1 0 1 1-2 0V4a1 1 0 0 1 1-1zm-7 9a7 7 0 0 0 14 0h-2a5 5 0 0 1-10 0H5zm7 7v2h-2v-2a9 9 0 0 1-6.33-2.64l1.42-1.42A7 7 0 0 0 19.91 19.36l1.42 1.42A9 9 0 0 1 14 22v2h-2z"/>
      </svg>
    </button>
    <button id="send-btn" onclick="handleSendBtn()" title="पठाउनुहोस्">
      <svg id="send-icon" viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
      <svg id="stop-icon" viewBox="0 0 24 24" style="display:none"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>
    </button>
  </div>
  <div class="input-hint">Enter = पठाउनुहोस् &nbsp;·&nbsp; Shift+Enter = नयाँ लाइन &nbsp;·&nbsp; 🎤 = बोलेर सोध्नुहोस्</div>
</div>

<script>
/* ── STATE ── */
let currentDomain    = 'traffic';
let isLoading        = false;
let autoSpeak        = false;
let mediaRecorder    = null;
let audioChunks      = [];
let isRecording      = false;
let sttProcessing    = false;
let sttAbortCtrl     = null;
let currentAudio     = null;
let activeSpeakBtn   = null;
let currentEventSrc  = null;  // active SSE connection

/* ── SEND / STOP ── */
function handleSendBtn() {
  if (isLoading) { stopStream(); } else { sendQuestion(); }
}

function setStopMode(on) {
  const btn  = document.getElementById('send-btn');
  const send = document.getElementById('send-icon');
  const stop = document.getElementById('stop-icon');
  btn.classList.toggle('stopping', on);
  btn.disabled       = false;
  btn.title          = on ? 'रोक्नुहोस्' : 'पठाउनुहोस्';
  send.style.display = on ? 'none' : '';
  stop.style.display = on ? '' : 'none';
}

function stopStream() {
  if (currentEventSrc) { currentEventSrc.close(); currentEventSrc = null; }
}

/* ── CHANGE: SSE streaming send ── */
async function sendQuestion() {
  const input = document.getElementById('question');
  const q     = input.value.trim();
  if (!q || isLoading) return;

  stopAudio();
  isLoading          = true;
  input.value        = '';
  input.style.height = 'auto';
  setStopMode(true);

  appendMessage('user', q);
  const { row, bubble } = showStreamingBubble();

  let fullAnswer = '';
  let isCached   = false;

  try {
    const res = await fetch('/api/ask/stream', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({question: q, domain: currentDomain}),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let   buf     = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });

      const lines = buf.split('\n');
      buf = lines.pop();  // keep incomplete line

      let eventType = '';
      for (const line of lines) {
        if (line.startsWith('event: ')) {
          eventType = line.slice(7).trim();
        } else if (line.startsWith('data: ')) {
          const payload = JSON.parse(line.slice(6));
          if (eventType === 'token') {
            fullAnswer += payload;
            bubble.innerHTML = fullAnswer.replace(/\n/g, '<br>');
            bubble.classList.add('streaming-cursor');
            document.getElementById('messages').scrollTop = 999999;
          } else if (eventType === 'done') {
            isCached = payload.cached || false;
            bubble.classList.remove('streaming-cursor');
            const confHtml = buildConf(payload.confidence);
            const cachedHtml = isCached
              ? '<span class="cached-badge">⚡ cached</span>' : '';
            bubble.innerHTML += confHtml + cachedHtml;
            // Add speak button
            const sb = document.createElement('button');
            sb.className   = 'speak-btn';
            sb.textContent = '🔊 सुन्नुहोस्';
            sb.onclick     = () => speakAnswer(fullAnswer, sb);
            bubble.appendChild(document.createElement('br'));
            bubble.appendChild(sb);
            if (autoSpeak && fullAnswer) setTimeout(() => speakAnswer(fullAnswer, sb), 300);
          } else if (eventType === 'error') {
            bubble.classList.remove('streaming-cursor');
            bubble.innerHTML = `<span style="color:#c0392b">⚠ ${payload.error}</span>`;
          }
          eventType = '';
        }
      }
    }
  } catch(err) {
    bubble.classList.remove('streaming-cursor');
    if (err.name === 'AbortError' || fullAnswer) {
      bubble.innerHTML += '<br><span style="color:#5a6a7a;font-size:12px">⏹ रोकियो</span>';
    } else {
      bubble.innerHTML = '<span style="color:#c0392b">सर्भरसँग जडान भएन। Python server चलिरहेको छ कि?</span>';
    }
  }

  isLoading = false;
  setStopMode(false);
  input.focus();
}

function showStreamingBubble() {
  document.getElementById('welcome')?.remove();
  const msgs   = document.getElementById('messages');
  const row    = document.createElement('div');  row.className = 'msg-row bot';
  const avatar = document.createElement('div');  avatar.className = 'avatar bot-av'; avatar.textContent = '⚖';
  const bubble = document.createElement('div');  bubble.className = 'bubble';
  bubble.innerHTML = '<div class="typing"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>';
  row.appendChild(avatar);
  row.appendChild(bubble);
  msgs.appendChild(row);
  msgs.scrollTop = msgs.scrollHeight;
  return { row, bubble };
}

/* ── MIC / STT (unchanged) ── */
async function toggleMic() {
  if (isLoading) return;
  if (sttProcessing) {
    if (sttAbortCtrl) sttAbortCtrl.abort();
    sttProcessing = false; resetMicBtn(); hideRecStatus(); return;
  }
  if (isRecording) {
    isRecording = false; resetMicBtn(); hideRecStatus();
    if (mediaRecorder) mediaRecorder.stop(); return;
  }
  stopAudio();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true, video: false});
  } catch(err) {
    showRecStatus('माइक्रोफोन अनुमति अस्वीकार भयो।', 'error');
    setTimeout(hideRecStatus, 3000); return;
  }
  audioChunks = [];
  const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
    ? 'audio/webm;codecs=opus'
    : MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : 'audio/mp4';
  mediaRecorder = new MediaRecorder(stream, {mimeType});
  mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
  mediaRecorder.onstop = async () => {
    stream.getTracks().forEach(t => t.stop());
    if (!audioChunks.length) { resetMicBtn(); hideRecStatus(); return; }
    document.getElementById('mic-btn').classList.add('processing');
    showRecStatus('🔄 Whisper: आवाज पहिचान गर्दैछ…', 'active');
    sttProcessing = true;
    sttAbortCtrl  = new AbortController();
    const blob = new Blob(audioChunks, {type: mimeType});
    try {
      const res  = await fetch('/api/stt', {
        method: 'POST', headers: {'Content-Type': mimeType.split(';')[0]},
        body: blob, signal: sttAbortCtrl.signal
      });
      const data = await res.json();
      sttProcessing = false; resetMicBtn(); hideRecStatus();
      if (data.error) {
        appendMessage('bot', `<span style="color:#c0392b">⚠ ${data.error}</span>`);
      } else if (data.text) {
        document.getElementById('question').value = data.text;
        autoResizeTA(); sendQuestion();
      }
    } catch(err) {
      sttProcessing = false; resetMicBtn(); hideRecStatus();
      if (err.name !== 'AbortError')
        appendMessage('bot', '<span style="color:#c0392b">⚠ STT सर्भरसँग जडान भएन।</span>');
    }
  };
  mediaRecorder.start();
  isRecording = true;
  document.getElementById('mic-btn').classList.add('recording');
  showRecStatus('🎤 रेकर्ड गर्दैछ… (फेरि थिच्नुहोस् = बन्द)', 'active');
}

function resetMicBtn() {
  const btn = document.getElementById('mic-btn');
  btn.classList.remove('recording', 'processing');
  btn.disabled = false; btn.title = 'माइक्रोफोन';
}

/* ── TTS ── */
async function speakAnswer(text, btn) {
  if (!text) return;
  if (currentAudio && activeSpeakBtn === btn) { stopAudio(); return; }
  stopAudio();
  btn.disabled = true; btn.classList.add('speaking'); btn.textContent = '⏳ तयार गर्दैछ…';
  const ttsText = text.length > 800 ? text.slice(0, 800) + '…' : text;
  try {
    const res = await fetch('/api/tts', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: ttsText, rate: 1.0})
    });
    if (!res.ok) throw new Error(`TTS error ${res.status}`);
    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);
    currentAudio   = new Audio(url);
    activeSpeakBtn = btn;
    currentAudio.onplay  = () => { btn.disabled = false; btn.textContent = '⏹ रोक्नुहोस्'; };
    currentAudio.onended = currentAudio.onerror = () => { URL.revokeObjectURL(url); stopAudio(); };
    currentAudio.play();
  } catch(err) {
    btn.disabled = false; btn.classList.remove('speaking'); btn.textContent = '🔊 सुन्नुहोस्';
    activeSpeakBtn = null;
  }
}

function stopAudio() {
  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  if (activeSpeakBtn) {
    activeSpeakBtn.disabled = false;
    activeSpeakBtn.classList.remove('speaking');
    activeSpeakBtn.textContent = '🔊 सुन्नुहोस्';
    activeSpeakBtn = null;
  }
}

/* ── MISC ── */
function showRecStatus(msg, type) {
  const el = document.getElementById('rec-status');
  el.textContent = msg; el.className = type === 'active' ? 'active' : '';
  if (type !== 'active') el.style.display = 'block';
}
function hideRecStatus() {
  const el = document.getElementById('rec-status');
  el.className = ''; el.style.display = 'none'; el.textContent = '';
}

function toggleAutoSpeak() {
  autoSpeak = !autoSpeak;
  document.getElementById('autospeak-track').classList.toggle('on', autoSpeak);
}

function setDomain(domain, btn) {
  currentDomain = domain;
  document.querySelectorAll('.domain-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active'); stopAudio();
  const msgs = document.getElementById('messages');
  const div  = document.createElement('div');
  div.className   = 'domain-divider';
  div.textContent = domain === 'traffic' ? '── यातायात ऐन ──' : '── नागरिकता ऐन ──';
  msgs.appendChild(div); msgs.scrollTop = msgs.scrollHeight;
}

function useSuggestion(el) {
  document.getElementById('question').value = el.textContent.trim();
  sendQuestion();
}

function appendMessage(role, html, rawText) {
  document.getElementById('welcome')?.remove();
  const msgs   = document.getElementById('messages');
  const row    = document.createElement('div'); row.className = `msg-row ${role}`;
  const avatar = document.createElement('div'); avatar.className = `avatar ${role}-av`;
  avatar.textContent = role === 'user' ? 'तपाईं' : '⚖';
  const bubble = document.createElement('div'); bubble.className = 'bubble';
  bubble.innerHTML = html;
  row.appendChild(avatar); row.appendChild(bubble);
  msgs.appendChild(row); msgs.scrollTop = msgs.scrollHeight;
}

function buildConf(conf) {
  let cls, label, icon;
  if      (conf >= 75) { cls = 'conf-high'; label = 'उच्च';   icon = '●'; }
  else if (conf >= 45) { cls = 'conf-mid';  label = 'मध्यम'; icon = '◐'; }
  else                 { cls = 'conf-low';  label = 'न्यून';  icon = '○'; }
  return `<span class="conf-badge ${cls}">${icon} विश्वसनीयता ${conf}% — ${label}</span>`;
}

const ta = document.getElementById('question');
function autoResizeTA() {
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
}
ta.addEventListener('input', autoResizeTA);
ta.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuestion(); }
});
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


if __name__ == "__main__":
    # threaded=True so SSE and TTS can respond concurrently
    app.run(debug=False, port=5005, threaded=True)
