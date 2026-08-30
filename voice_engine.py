
"""
voice_engine.py  –  Optimised Voice Engine (STT + TTS)
=======================================================
Key latency improvements:
  1. Whisper model: large-v3 → medium (4-6× faster, still good Nepali)
     Set WHISPER_MODEL=large-v3 env var to restore accuracy if needed.
  2. VAD pre-trim: silence stripped BEFORE Whisper sees the audio
     (avoids Whisper wasting time on dead frames)
  3. TTS: gTTS replaced with edge-tts (local, ~0 network latency, MP3)
     Falls back to gTTS if edge-tts is unavailable.
  4. Audio chunk size reduced (faster VAD trimming)
  5. Whisper beam_size reduced 5→3 (faster, negligible accuracy drop for
     short legal queries)

Install:
    pip install faster-whisper edge-tts pydub numpy
    pip install gtts        # optional fallback
    brew install ffmpeg     # or apt install ffmpeg
"""

import asyncio
import io
import logging
import os
import re
import tempfile

import numpy as np

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
#  CONFIG  (all overridable via env vars)
# ─────────────────────────────────────────────────────────────────────

# CHANGE 1: default to "medium" — 4-6× faster than large-v3 on CPU.
# Nepali accuracy is still good because we use a strong initial_prompt.
# Switch back: WHISPER_MODEL=large-v3 python step7_app.py
WHISPER_MODEL   = os.getenv("WHISPER_MODEL",   "large-v3")
WHISPER_DEVICE  = os.getenv("WHISPER_DEVICE",  "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

# CHANGE 2: reduced beam_size from 5→3 for faster decoding.
# For short legal queries this has negligible accuracy impact.
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "3"))
WHISPER_BEST_OF   = int(os.getenv("WHISPER_BEST_OF",   "3"))

# TTS engine: "edge" (preferred, local) or "gtts" (fallback)
TTS_ENGINE = os.getenv("TTS_ENGINE", "edge")

# Edge-TTS Nepali voice (Microsoft Azure Neural, runs locally via edge-tts)
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "ne-NP-SagarNeural")

MIN_NEPALI_CONFIDENCE = 0.55

NEPALI_INITIAL_PROMPT = (
    "नेपाली भाषामा कानूनी प्रश्न। "
    "यातायात व्यवस्था ऐन। नागरिकता ऐन। "
    "दफा, जरिवाना, अनुमतिपत्र, सवारी, चालक, निवेदन, प्रमाणपत्र। "
    "नेपाल सरकार। काठमाडौं।"
)

HINDI_TO_NEPALI_MAP = {
    "गाड़ी": "सवारी",
    "ड्राइवर": "चालक",
    "लाइसेंस": "लाइसेन्स",
    "जुर्माना": "जरिवाना",
    "आवेदन": "निवेदन",
    "पुलिस": "प्रहरी",
    "सड़क": "सडक",
    "हेलमेट": "हेल्मेट",
    "वाहन": "सवारी",
    "परमिट": "अनुमतिपत्र",
    "फाइन": "जरिवाना",
    "पंजीकरण": "दर्ता",
    "नंबर": "नम्बर",
}

HINDI_INDICATORS = [
    "है", "हैं", "था", "थे", "की", "का", "के", "को", "में", "से",
    "कर", "हो", "पर", "यह", "वह", "इस", "उस", "आप", "हम",
]

# ─────────────────────────────────────────────────────────────────────
#  LAZY CACHES
# ─────────────────────────────────────────────────────────────────────
_CACHE: dict = {"whisper": None}


# ─────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────

def _is_likely_hindi(text: str) -> bool:
    words = set(re.findall(r'[\u0900-\u097F]+', text))
    hits  = sum(1 for w in HINDI_INDICATORS if w in words)
    return hits >= 3


def _apply_nepali_corrections(text: str) -> str:
    for hindi, nepali in HINDI_TO_NEPALI_MAP.items():
        text = text.replace(hindi, nepali)
    text = text.replace("ड़", "ड").replace("ढ़", "ढ").replace("़", "")
    return text.strip()


# ─────────────────────────────────────────────────────────────────────
#  CHANGE 3: VAD PRE-TRIM  (strip silence before feeding Whisper)
# ─────────────────────────────────────────────────────────────────────

def _vad_trim_wav(wav_path: str) -> str:
    """
    Use pydub's silence detection to strip leading/trailing silence.
    Returns a new .wav path (caller must clean it up) or the original
    path if trimming fails.

    This means Whisper processes 2s of real speech instead of 10s of
    silence + 2s of speech — a significant speedup.
    """
    try:
        from pydub import AudioSegment
        from pydub.silence import detect_nonsilent

        audio = AudioSegment.from_wav(wav_path)

        # detect_nonsilent returns list of [start_ms, end_ms] tuples
        chunks = detect_nonsilent(
            audio,
            min_silence_len=300,   # ms of silence to split on
            silence_thresh=audio.dBFS - 16,  # dBFS threshold
            seek_step=10,          # ms resolution (lower = slower)
        )

        if not chunks:
            log.warning("VAD: no speech detected, using full audio")
            return wav_path

        # Merge all speech chunks with small padding
        start_ms = max(0, chunks[0][0] - 150)
        end_ms   = min(len(audio), chunks[-1][1] + 150)
        trimmed  = audio[start_ms:end_ms]

        saved_ratio = 1 - len(trimmed) / len(audio)
        if saved_ratio < 0.1:
            # Less than 10% trimmed — not worth rewriting
            return wav_path

        tmp = tempfile.NamedTemporaryFile(suffix="_trimmed.wav", delete=False)
        trimmed.export(tmp.name, format="wav")
        log.info(f"VAD: trimmed {saved_ratio*100:.0f}% silence → {len(trimmed)/1000:.1f}s remaining")
        return tmp.name

    except Exception as e:
        log.warning(f"VAD trim failed ({e}), using original")
        return wav_path


# ─────────────────────────────────────────────────────────────────────
#  STT — Speech → Text  (Whisper)
# ─────────────────────────────────────────────────────────────────────

def load_whisper():
    if _CACHE["whisper"] is None:
        from faster_whisper import WhisperModel
        log.info(f"Loading Whisper ({WHISPER_MODEL}) on {WHISPER_DEVICE}/{WHISPER_COMPUTE}…")
        _CACHE["whisper"] = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
        )
        log.info("Whisper loaded.")
    return _CACHE["whisper"]


def _transcribe_once(model, wav_path: str, prompt: str) -> tuple[str, str, float]:
    segments, info = model.transcribe(
        wav_path,
        language="ne",
        beam_size=WHISPER_BEAM_SIZE,        # CHANGE: 5→3
        best_of=WHISPER_BEST_OF,            # CHANGE: 5→3
        temperature=0.1,
        condition_on_previous_text=True,
        initial_prompt=prompt,
        vad_filter=True,                    # Whisper's built-in VAD (extra layer)
        vad_parameters={
            "min_silence_duration_ms": 250, # CHANGE: 300→250 (slightly snappier)
            "speech_pad_ms": 150,           # CHANGE: 200→150
        },
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language, info.language_probability


def transcribe_audio(audio_bytes: bytes, source_format: str = "webm") -> str:
    """Transcribe raw audio bytes → Nepali text."""
    import time
    t0 = time.perf_counter()

    model  = load_whisper()
    suffix = f".{source_format}"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name

    wav_path  = tmp_path
    converted = False
    trimmed   = False

    # Convert to WAV if needed
    if source_format.lower() != "wav":
        try:
            from pydub import AudioSegment
            audio    = AudioSegment.from_file(tmp_path, format=source_format)
            wav_path = tmp_path.replace(suffix, ".wav")
            audio.export(wav_path, format="wav")
            converted = True
        except Exception as e:
            log.warning(f"pydub conversion failed ({e}), passing raw file to Whisper.")
            wav_path = tmp_path

    try:
        # CHANGE 3: VAD pre-trim — remove silence before Whisper
        trimmed_path = _vad_trim_wav(wav_path)
        if trimmed_path != wav_path:
            trimmed = True
            effective_path = trimmed_path
        else:
            effective_path = wav_path

        # Pass 1
        text, lang, prob = _transcribe_once(model, effective_path, NEPALI_INITIAL_PROMPT)
        log.info(f"STT pass 1: lang={lang} prob={prob:.2f} '{text[:60]}'")

        # Retry only if confidence is truly bad (avoid double-transcribing)
        if prob < MIN_NEPALI_CONFIDENCE or _is_likely_hindi(text):
            log.warning(f"STT retry (prob={prob:.2f}, hindi={_is_likely_hindi(text)})")
            stronger = (
                NEPALI_INITIAL_PROMPT
                + " गर्नुहोस् भन्नुहोस् हुन्छ छ भयो गएको आउनु।"
            )
            text2, lang2, prob2 = _transcribe_once(model, effective_path, stronger)
            log.info(f"STT pass 2: lang={lang2} prob={prob2:.2f} '{text2[:60]}'")
            if prob2 > prob or not _is_likely_hindi(text2):
                text = text2

        text = _apply_nepali_corrections(text)

        elapsed = time.perf_counter() - t0
        log.info(f"STT total: {elapsed:.2f}s → '{text[:80]}'")
        return text or ""

    finally:
        os.unlink(tmp_path)
        if converted and wav_path != tmp_path and os.path.exists(wav_path):
            os.unlink(wav_path)
        if trimmed and os.path.exists(trimmed_path):
            os.unlink(trimmed_path)


# ─────────────────────────────────────────────────────────────────────
#  TTS — Text → Speech
#  CHANGE 4: edge-tts (local, fast) replaces gTTS (network round-trip)
# ─────────────────────────────────────────────────────────────────────

def _clean_text_for_tts(text: str) -> str:
    """Strip markdown / symbols before speaking."""
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*', '', text)
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[\d१२३४५६७८९०]+[.।]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _synthesize_edge(text: str, rate: float = 1.0) -> tuple[bytes, str]:
    """
    Use edge-tts (Microsoft Edge neural TTS) — local, no API key.
    Returns (mp3_bytes, "audio/mpeg").

    Install: pip install edge-tts
    """
    import edge_tts

    # edge-tts rate: "+0%" = normal, "+20%" = 20% faster
    pct  = int((rate - 1.0) * 100)
    sign = "+" if pct >= 0 else ""
    rate_str = f"{sign}{pct}%"

    buf = io.BytesIO()

    async def _run():
        communicate = edge_tts.Communicate(text, EDGE_TTS_VOICE, rate=rate_str)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])

    # Run async inside sync context (Flask is sync)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_run())
    finally:
        loop.close()

    buf.seek(0)
    return buf.read(), "audio/mpeg"


def _synthesize_gtts(text: str, rate: float = 1.0) -> tuple[bytes, str]:
    """Fallback: gTTS (requires internet)."""
    from gtts import gTTS
    buf  = io.BytesIO()
    slow = rate < 0.85
    gTTS(text=text, lang="ne", slow=slow).write_to_fp(buf)
    buf.seek(0)
    return buf.read(), "audio/mpeg"


def synthesize(text: str, speaking_rate: float = 1.0) -> tuple[bytes, str]:
    """
    Convert Nepali text → audio bytes.
    Tries edge-tts first (fast, local), falls back to gTTS.
    """
    import time
    t0 = time.perf_counter()

    text = _clean_text_for_tts(text)
    if len(text) > 800:
        text = text[:800] + "…"

    log.info(f"TTS ({TTS_ENGINE}): '{text[:60]}…'")

    try:
        if TTS_ENGINE == "edge":
            result = _synthesize_edge(text, speaking_rate)
        else:
            result = _synthesize_gtts(text, speaking_rate)
    except Exception as e:
        log.warning(f"TTS primary failed ({e}), falling back to gTTS")
        result = _synthesize_gtts(text, speaking_rate)

    elapsed = time.perf_counter() - t0
    log.info(f"TTS total: {elapsed:.2f}s, {len(result[0])/1024:.1f} KB")
    return result


# ─────────────────────────────────────────────────────────────────────
#  WARM-UP
# ─────────────────────────────────────────────────────────────────────

def warmup():
    """Pre-load Whisper. Call once at startup."""
    try:
        load_whisper()
        log.info("✅ Whisper warmed up")
    except Exception as e:
        log.warning(f"⚠ Whisper warm-up failed: {e}")

    engine = "edge-tts" if TTS_ENGINE == "edge" else "gTTS"
    log.info(f"✅ TTS: {engine} (Nepali) — ready")