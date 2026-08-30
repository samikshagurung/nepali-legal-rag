"""
main.py  –  Nepali Legal Assistant API  v3.0
=============================================
Voice pipeline:
  POST /stt  →  audio bytes → Whisper → Nepali text
  POST /tts  →  Nepali text → VITS MMS-npi → WAV audio

Install:
    pip install fastapi uvicorn faster-whisper transformers torch scipy soundfile pydub

Run:
    uvicorn main:app --reload --port 8000

Test docs:
    http://localhost:8000/docs
"""

import io
import time
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, validator

from step5_rag_generate import (
    generate_answer,
    get_embedder,
    get_client,
    load_dataset,
    CACHE,
    LLM_MODEL,
)
from voice_engine import transcribe_audio, synthesize, warmup, WHISPER_MODEL, VITS_MODEL_ID

# ─────────────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SUPPORTED_DOMAINS = ["citizenship", "traffic"]


# ─────────────────────────────────────────────────────────────────────
#  APP
# ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="नेपाली कानूनी सहायक API",
    description=(
        "Nepali Legal Assistant — Citizenship & Traffic laws\n\n"
        "**Voice pipeline:**\n"
        "- STT: `POST /stt` → faster-whisper (local)\n"
        "- TTS: `POST /tts` → facebook/mms-tts-npi VITS (local)"
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    print("\n" + "=" * 60)
    print("🚀 Starting Nepali Legal Assistant API v3 (Voice)…")
    print(f"   LLM     : {LLM_MODEL}")
    print(f"   STT     : Whisper {WHISPER_MODEL}")
    print(f"   TTS     : {VITS_MODEL_ID}")
    print("=" * 60)

    try:
        get_embedder()
        print("✅ Embedding model loaded")
    except Exception as e:
        print(f"⚠️  Embedding model failed: {e}")

    try:
        get_client()
        print("✅ Ollama connected")
    except Exception as e:
        print(f"⚠️  Ollama connection failed: {e}")

    for domain in SUPPORTED_DOMAINS:
        try:
            load_dataset(domain, hybrid=True)
            print(f"✅ {domain} index loaded")
        except FileNotFoundError:
            print(f"⚠️  {domain} index not found — run step3_embed_store.py first")
        except Exception as e:
            print(f"⚠️  {domain} index failed: {e}")

    # Pre-load voice models
    warmup()

    print("=" * 60)
    print("✅ API ready!")
    print("📖 Docs : http://localhost:8000/docs")
    print("🎙  STT  : POST http://localhost:8000/stt")
    print("🔊 TTS  : POST http://localhost:8000/tts")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────
#  REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    domain:   str  = "citizenship"
    hybrid:   bool = True

    @validator("question")
    def question_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("प्रश्न खाली हुन सक्दैन")
        if len(v.strip()) < 2:
            raise ValueError("प्रश्न धेरै छोटो छ")
        return v.strip()

    @validator("domain")
    def domain_must_be_valid(cls, v):
        if v not in SUPPORTED_DOMAINS:
            raise ValueError(f"domain must be one of {SUPPORTED_DOMAINS}")
        return v


class TTSRequest(BaseModel):
    text: str
    rate: float = 1.0   # speaking rate: 0.7–1.3

    @validator("text")
    def text_not_empty(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("text खाली हुन सक्दैन")
        return v[:800]   # hard-trim at 800 chars

    @validator("rate")
    def rate_in_range(cls, v):
        return max(0.5, min(2.0, v))


class STTResponse(BaseModel):
    text: str


# ─────────────────────────────────────────────────────────────────────
#  LOGGING MIDDLEWARE
# ─────────────────────────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start    = time.time()
    response = await call_next(request)
    ms       = int((time.time() - start) * 1000)
    log.info(f"{request.method} {request.url.path}  {response.status_code}  {ms}ms")
    return response


# ─────────────────────────────────────────────────────────────────────
#  HELPER
# ─────────────────────────────────────────────────────────────────────

def _build_sources(contexts: list, scores: list) -> list:
    sources = []
    for ctx, score in zip(contexts[:5], scores[:5]):
        meta = ctx.get("metadata", {})
        sources.append({
            "section_no":    meta.get("section_no", "?"),
            "subsection":    meta.get("subsection"),
            "section_title": meta.get("section_title", ""),
            "relevance_pct": round(float(score) * 100, 1),
        })
    return sources


# ─────────────────────────────────────────────────────────────────────
#  ENDPOINTS — INFO
# ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "name":    "नेपाली कानूनी सहायक API",
        "version": "3.0.0",
        "voice": {
            "stt_model":    f"Whisper {WHISPER_MODEL}",
            "tts_model":    VITS_MODEL_ID,
            "language":     "Nepali (ne / npi)",
            "fully_local":  True,
            "internet_req": False,
        },
        "endpoints": {
            "POST /ask":              "Q&A",
            "POST /ask/citizenship":  "Citizenship law shortcut",
            "POST /ask/traffic":      "Traffic law shortcut",
            "POST /stt":              "🎙 Speech-to-Text (upload audio file)",
            "POST /tts":              "🔊 Text-to-Speech (returns WAV)",
            "GET  /health":           "Health check",
            "GET  /domains":          "Available domains",
        },
    }


@app.get("/health", tags=["Info"])
def health():
    loaded = [d for d in SUPPORTED_DOMAINS if f"{d}_True" in CACHE["datasets"]]
    from voice_engine import _CACHE as VC
    return {
        "status":           "ok",
        "embedder_ready":   CACHE["embedder"]    is not None,
        "llm_ready":        CACHE["client"]      is not None,
        "whisper_loaded":   VC["whisper"]        is not None,
        "vits_loaded":      VC["vits_model"]     is not None,
        "llm_model":        LLM_MODEL,
        "whisper_model":    WHISPER_MODEL,
        "tts_model":        VITS_MODEL_ID,
        "loaded_domains":   loaded,
    }


@app.get("/domains", tags=["Info"])
def domains():
    return {
        "domains": [
            {"id": "citizenship", "name_nepali": "नागरिकता ऐन",         "name_english": "Nepal Citizenship Act 2063",              "sections": 24},
            {"id": "traffic",     "name_nepali": "यातायात व्यवस्था ऐन", "name_english": "Vehicle and Transport Management Act 2049", "sections": 180},
        ]
    }


# ─────────────────────────────────────────────────────────────────────
#  ENDPOINT — Q&A
# ─────────────────────────────────────────────────────────────────────

@app.post("/ask", tags=["Q&A"])
async def ask(req: QuestionRequest):
    """
    Main Q&A endpoint.

    ```json
    { "question": "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना?", "domain": "traffic" }
    ```
    """
    log.info(f"❓ [{req.domain}] {req.question[:80]}")
    start = time.time()

    try:
        answer, confidence, contexts, scores = generate_answer(
            req.question, req.domain, use_hybrid=req.hybrid
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Index not found. ({e})")
    except Exception as e:
        log.error(f"generate_answer error: {e}")
        raise HTTPException(status_code=500, detail=f"उत्तर उत्पन्न गर्दा त्रुटि: {str(e)}")

    elapsed = int((time.time() - start) * 1000)
    log.info(f"✅ answered in {elapsed}ms  conf={confidence:.2f}")

    return {
        "question":    req.question,
        "domain":      req.domain,
        "answer":      answer,
        "confidence":  round(float(confidence), 3),
        "sources":     _build_sources(contexts, scores),
        "response_ms": elapsed,
    }


@app.post("/ask/citizenship", tags=["Q&A"])
async def ask_citizenship(question: str, hybrid: bool = True):
    return await ask(QuestionRequest(question=question, domain="citizenship", hybrid=hybrid))


@app.post("/ask/traffic", tags=["Q&A"])
async def ask_traffic(question: str, hybrid: bool = True):
    return await ask(QuestionRequest(question=question, domain="traffic", hybrid=hybrid))


# ─────────────────────────────────────────────────────────────────────
#  ENDPOINT — STT  🎙
# ─────────────────────────────────────────────────────────────────────

@app.post("/stt", tags=["Voice"], response_model=STTResponse)
async def speech_to_text(
    file: UploadFile = File(..., description="Audio file (WebM, WAV, MP3, OGG, MP4)")
):
    """
    Transcribe Nepali speech to text using Whisper.

    Upload an audio file — accepts WebM (from browser MediaRecorder), WAV, MP3, OGG, MP4.

    **Browser JS example:**
    ```js
    const formData = new FormData();
    formData.append('file', audioBlob, 'recording.webm');
    const res  = await fetch('/stt', { method: 'POST', body: formData });
    const data = await res.json();
    console.log(data.text);   // Nepali transcript
    ```
    """
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    # Infer format from MIME type or filename
    ct = (file.content_type or "").lower()
    fn = (file.filename or "").lower()
    if "webm" in ct or fn.endswith(".webm"):
        fmt = "webm"
    elif "ogg" in ct or fn.endswith(".ogg"):
        fmt = "ogg"
    elif "mp4" in ct or fn.endswith(".mp4") or fn.endswith(".m4a"):
        fmt = "mp4"
    elif "mpeg" in ct or fn.endswith(".mp3"):
        fmt = "mp3"
    else:
        fmt = "wav"

    log.info(f"🎙 STT: {len(audio_bytes)} bytes  fmt={fmt}")
    start = time.time()

    try:
        text = transcribe_audio(audio_bytes, source_format=fmt)
    except Exception as e:
        log.error(f"STT error: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    elapsed = int((time.time() - start) * 1000)
    log.info(f"✅ STT done in {elapsed}ms → '{text[:60]}'")

    if not text:
        raise HTTPException(
            status_code=422,
            detail="आवाज पहिचान भएन। कृपया स्पष्ट रूपमा बोल्नुहोस् र फेरि प्रयास गर्नुहोस्।"
        )

    return {"text": text}


# ─────────────────────────────────────────────────────────────────────
#  ENDPOINT — TTS  🔊
# ─────────────────────────────────────────────────────────────────────

@app.post("/tts", tags=["Voice"])
async def text_to_speech(req: TTSRequest):
    """
    Convert Nepali text to speech using VITS (facebook/mms-tts-npi).

    Returns a WAV audio stream.

    **Example request:**
    ```json
    {
      "text": "हेल्मेट नलगाई मोटरसाइकल चलाएमा पाँच सय रुपैयाँ जरिवाना हुन्छ।",
      "rate": 1.0
    }
    ```

    **Browser JS example:**
    ```js
    const res   = await fetch('/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: answerText })
    });
    const audio = new Audio(URL.createObjectURL(await res.blob()));
    audio.play();
    ```
    """
    log.info(f"🔊 TTS: '{req.text[:60]}…' rate={req.rate}")
    start = time.time()

    try:
        audio_bytes, media_type = synthesize(req.text, speaking_rate=req.rate)
    except Exception as e:
        log.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=f"आवाज उत्पन्न गर्दा त्रुटि: {str(e)}")

    elapsed = int((time.time() - start) * 1000)
    ext     = "wav" if "wav" in media_type else "mp3"
    log.info(f"✅ TTS done in {elapsed}ms  size={len(audio_bytes)}B  type={media_type}")

    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="response.{ext}"',
            "X-Response-Ms":       str(elapsed),
        },
    )


# ─────────────────────────────────────────────────────────────────────
#  VALIDATION ERROR HANDLER
# ─────────────────────────────────────────────────────────────────────

@app.exception_handler(422)
async def validation_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "error":   "अमान्य अनुरोध",
            "detail":  "Request body सही तरिकाले पठाउनुहोस्।",
            "domains": SUPPORTED_DOMAINS,
        },
    )


# ─────────────────────────────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")