"""
step1_parse.py  –  Nepali Legal Document Parser
================================================
Tailored exactly to the two real datasets:

  citizenship_cleaned.txt
    • दफा X  /  दफा Xक  headers on their own line
    • Body always follows on subsequent lines
    • Subsections marked as  (१)(२)…  at start of line

  traffic_cleaned.txt
    • परिच्छेद--N  chapter headers  → stored as single "chapter" chunks
    • दफा X  /  दफा Xक  section headers on their own line
    • Subsections marked as  (१)(२)…  at start of line
    • Windows-style line endings (\r\n) cleaned automatically

Each section is sub-chunked by its subsections so the embedder gets a
small, focused piece of text for every legal provision.
"""

import os
import re


# ─────────────────────────────────────────────────────────────────────────────
#  COMPILED REGEX PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

# Matches a दफा header line exactly, e.g.:
#   दफा ३ – वंशजको नाताले...
#   दफा ७क. गैर आवासीय...
#   दफा १६४ - यातायात निरीक्षक...
_DAFA_HEADER = re.compile(
    r'^(दफा\s+\d+[क-ह]*[क]*\.?\s*[-–—]?\s*[^\n]*)$',
    re.MULTILINE,
)

# Matches a परिच्छेद (chapter) header line, e.g.:
#   परिच्छेद--१ प्रारम्भिक
#   परिच्छेद–४ : चालक अनुमतिपत्र...
_CHAPTER_HEADER = re.compile(
    r'^(परिच्छेद[-–—]+\d+[^\n]*)$',
    re.MULTILINE,
)

# Combined pattern: splits on BOTH chapter and section headers (traffic only)
_TRAFFIC_SPLIT = re.compile(
    r'^((?:परिच्छेद[-–—]+\d+|दफा\s+\d+[क-ह]*[क]*\.?)\s*[-–—]?\s*[^\n]*)$',
    re.MULTILINE,
)

# Subsection marker AT THE START OF A LINE — (१) (२) (३क) etc.
# This avoids false matches on inline references like  उपदफा (२)
_SUBSECTION = re.compile(
    r'^(\(\d+[कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहक्षत्रज्ञ]*\))',
    re.MULTILINE,
)

_SEC_NO_RE = re.compile(r'दफा\s+(\d+[क-ह]*[क]*)')


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def parse_all_documents(domain: str | None = None) -> list[dict]:
    """
    Parse one or both legal documents. Returns a flat list of chunk dicts.

    Each chunk dict:
        {
          "text":     str,          # text to embed
          "metadata": {
              "domain":        "citizenship" | "traffic",
              "act_name":      str,
              "section_no":    str,   # e.g. "३", "७क", "chapter_1"
              "subsection":    str | None,   # "(१)", "intro", or None
              "section_title": str,
              "chapter":       str,   # traffic only
              "chapter_no":    str,   # traffic only
              "source_file":   str,
          }
        }
    """
    configs = [
        {
            "domain":   "citizenship",
            "path":     "data/citizenship/citizenship_cleaned.txt",
            "act_name": "नेपाल नागरिकता ऐन, २०६३",
            "parser":   _parse_citizenship,
        },
        {
            "domain":   "traffic",
            "path":     "data/traffic/traffic_cleaned.txt",
            "act_name": "सवारी तथा यातायात व्यवस्था ऐन, २०४९",
            "parser":   _parse_traffic,
        },
    ]

    all_chunks: list[dict] = []

    for cfg in configs:
        if domain and cfg["domain"] != domain:
            continue

        path = cfg["path"]
        if not os.path.exists(path):
            print(f"⚠️  File not found: {path}")
            continue

        with open(path, encoding="utf-8") as f:
            raw = f.read()

        # Normalise line endings — traffic file uses CRLF
        text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()

        chunks = cfg["parser"](text, cfg["domain"], cfg["act_name"], path)
        all_chunks.extend(chunks)

    return all_chunks


# ─────────────────────────────────────────────────────────────────────────────
#  CITIZENSHIP PARSER
# ─────────────────────────────────────────────────────────────────────────────

def _parse_citizenship(text: str, domain: str, act_name: str, path: str) -> list[dict]:
    """
    citizenship_cleaned.txt structure:
        दफा १ – ...            ← header on its own line
        (१) ...                ← subsection
        (२) ...
        दफा २ – ...
        ...

    24 sections  →  ~75 sub-chunks after subsection splitting.
    """
    source = os.path.basename(path)
    parts  = _DAFA_HEADER.split(text)   # [preamble, hdr, body, hdr, body, …]
    chunks: list[dict] = []

    # parts[0] = act title line ("नेपाल नागरिकता ऐन, २०६३") — skip
    for i in range(1, len(parts) - 1, 2):
        header = parts[i].strip()
        body   = parts[i + 1].strip()

        chunks.extend(
            _subsection_chunks(header, body, domain, act_name, source)
        )

    print(f"✅ Citizenship: {len(chunks)} chunks from {(len(parts)-1)//2} sections")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
#  TRAFFIC PARSER
# ─────────────────────────────────────────────────────────────────────────────

def _parse_traffic(text: str, domain: str, act_name: str, path: str) -> list[dict]:
    """
    traffic_cleaned.txt structure:
        परिच्छेद--१ प्रारम्भिक   ← chapter header
        दफा १ – ...              ← section header
        (१) ...
        (२) ...
        परिच्छेद--२ ...          ← next chapter
        दफा ३- ...
        ...

    8 chapter headers + 189 दफा sections  →  ~362 sub-chunks.
    परिच्छेद headers with body text are stored as separate chapter chunks.
    """
    source  = os.path.basename(path)
    parts   = _TRAFFIC_SPLIT.split(text)   # [preamble, hdr, body, …]
    chunks: list[dict] = []

    current_chapter    = "प्रारम्भिक"
    current_chapter_no = "0"

    for i in range(1, len(parts) - 1, 2):
        header = parts[i].strip()
        body   = parts[i + 1].strip()

        # ── Chapter header ─────────────────────────────────────────────
        if header.startswith("परिच्छेद"):
            m = re.match(r'परिच्छेद[-–—]+(\d+)\s*(.*)', header)
            if m:
                current_chapter_no = m.group(1)
                current_chapter    = m.group(2).strip().lstrip(':–—').strip()

            chunk_text = f"{header}\n{body}".strip() if body else header
            chunks.append(_make_chunk(
                text        = chunk_text,
                domain      = domain,
                section_no  = f"chapter_{current_chapter_no}",
                subsection  = None,
                sec_title   = current_chapter,
                act_name    = act_name,
                source      = source,
                chapter     = current_chapter,
                chapter_no  = current_chapter_no,
            ))
            continue

        # ── Section (दफा) header ───────────────────────────────────────
        chunks.extend(
            _subsection_chunks(
                header, body, domain, act_name, source,
                chapter=current_chapter, chapter_no=current_chapter_no,
            )
        )

    print(f"✅ Traffic: {len(chunks)} chunks from {(len(parts)-1)//2} headers")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
#  SUBSECTION SPLITTER  (used by both parsers)
# ─────────────────────────────────────────────────────────────────────────────

def _subsection_chunks(
    header:     str,
    body:       str,
    domain:     str,
    act_name:   str,
    source:     str,
    chapter:    str = "",
    chapter_no: str = "",
) -> list[dict]:
    """
    Split a section body into sub-chunks on Nepali subsection markers (१)(२)…
    that appear at the start of a line.

    Returns at minimum 1 chunk.
    """
    sec_no    = _extract_sec_no(header)
    sec_title = _extract_title(header)

    sub_parts   = _SUBSECTION.split(body)
    pre_text    = sub_parts[0].strip()
    subsections = [
        (sub_parts[j].strip(), sub_parts[j + 1].strip())
        for j in range(1, len(sub_parts) - 1, 2)
        if sub_parts[j + 1].strip()
    ]

    results: list[dict] = []

    # ── No subsection markers → one chunk ─────────────────────────────
    if not subsections:
        results.append(_make_chunk(
            text        = f"{header}\n{body}".strip() if body else header,
            domain      = domain,
            section_no  = sec_no,
            subsection  = None,
            sec_title   = sec_title,
            act_name    = act_name,
            source      = source,
            chapter     = chapter,
            chapter_no  = chapter_no,
        ))
        return results

    # ── Preamble text before first (१) ────────────────────────────────
    if pre_text:
        results.append(_make_chunk(
            text        = f"{header}\n{pre_text}",
            domain      = domain,
            section_no  = sec_no,
            subsection  = "intro",
            sec_title   = sec_title,
            act_name    = act_name,
            source      = source,
            chapter     = chapter,
            chapter_no  = chapter_no,
        ))

    # ── Individual subsections ─────────────────────────────────────────
    # Each chunk includes the section header for full retrieval context
    for marker, content in subsections:
        results.append(_make_chunk(
            text        = f"{header} {marker}\n{content}",
            domain      = domain,
            section_no  = sec_no,
            subsection  = marker,          # "(१)", "(२)", "(३क)", …
            sec_title   = sec_title,
            act_name    = act_name,
            source      = source,
            chapter     = chapter,
            chapter_no  = chapter_no,
        ))

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _make_chunk(
    text:       str,
    domain:     str,
    section_no: str,
    subsection,
    sec_title:  str,
    act_name:   str,
    source:     str,
    chapter:    str = "",
    chapter_no: str = "",
) -> dict:
    return {
        "text": text,
        "metadata": {
            "domain":        domain,
            "act_name":      act_name,
            "section_no":    section_no,
            "subsection":    subsection,
            "section_title": sec_title,
            "chapter":       chapter,
            "chapter_no":    chapter_no,
            "source_file":   source,
        },
    }


def _extract_sec_no(header: str) -> str:
    """'दफा ७क. ...' → '७क'"""
    m = _SEC_NO_RE.search(header)
    return m.group(1) if m else "unknown"


def _extract_title(header: str) -> str:
    """
    'दफा ३ – वंशजको नाताले नेपाली नागरिकता प्राप्त:'
     → 'वंशजको नाताले नेपाली नागरिकता प्राप्त'
    """
    title = _SEC_NO_RE.sub("", header).strip()
    title = re.sub(r'^[.\s–—:-]+', '', title).strip()
    return title.rstrip(':').strip()