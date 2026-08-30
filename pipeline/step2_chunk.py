"""
step2_chunk.py  –  Chunk Builder
=================================
Wraps step1_parse and adds:
  • Unique chunk IDs
  • Chunk length filtering  (removes empty / very short chunks)
  • Statistics summary

Chunks are the final unit passed to step3_embed_store.py for embedding.
"""

import os
import json
from step1_parse import parse_all_documents


# Minimum text length (characters) to keep a chunk.
# Very short chunks (blank sections, placeholder lines like "दफा ४ – .......।")
# add noise and hurt retrieval quality.
MIN_CHUNK_LEN = 20


def chunk_documents(domain: str | None = None, verbose: bool = True) -> list[dict]:
    """
    Build and return a list of embedding-ready chunks.

    Each chunk dict:
        {
          "id":       str,       # unique  e.g. "citizenship_chunk_4"
          "text":     str,
          "metadata": {
              "domain", "act_name", "section_no", "subsection",
              "section_title", "chapter", "chapter_no", "source_file"
          }
        }
    """
    raw_chunks = parse_all_documents(domain)

    # Filter out very short / empty chunks
    valid = [c for c in raw_chunks if len(c["text"].strip()) >= MIN_CHUNK_LEN]
    dropped = len(raw_chunks) - len(valid)

    # Assign stable IDs
    for i, chunk in enumerate(valid):
        chunk["id"] = f"{chunk['metadata']['domain']}_chunk_{i}"

    if verbose:
        _print_stats(valid, dropped, domain)

    return valid


def _print_stats(chunks: list[dict], dropped: int, domain: str | None) -> None:
    label = domain or "all"
    print(f"\n{'='*60}")
    print(f"📦 Chunking Summary  [{label}]")
    print(f"{'='*60}")
    print(f"  Total chunks : {len(chunks)}")
    print(f"  Dropped      : {dropped}  (text < {MIN_CHUNK_LEN} chars)")

    # Per-domain breakdown
    domains: dict[str, int] = {}
    for c in chunks:
        d = c["metadata"]["domain"]
        domains[d] = domains.get(d, 0) + 1
    for d, n in domains.items():
        print(f"  {d:15s} : {n} chunks")

    # Length statistics
    lengths = [len(c["text"]) for c in chunks]
    if lengths:
        print(f"\n  Text length (chars):")
        print(f"    min  = {min(lengths)}")
        print(f"    max  = {max(lengths)}")
        print(f"    avg  = {sum(lengths)//len(lengths)}")

    # Show one sample per domain
    seen: set[str] = set()
    print(f"\n  Sample chunks:")
    for c in chunks:
        d = c["metadata"]["domain"]
        if d not in seen:
            seen.add(d)
            sec   = c["metadata"]["section_no"]
            sub   = c["metadata"]["subsection"] or ""
            title = c["metadata"]["section_title"][:30]
            preview = c["text"].replace("\n", " ")[:80]
            print(f"\n  [{d}]  दफा {sec} {sub}  –  {title}")
            print(f"     {preview}…")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build chunks for embedding")
    parser.add_argument(
        "--domain", choices=["citizenship", "traffic"],
        help="Process one domain only (default: both)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save chunks to output/chunked_documents.json"
    )
    args = parser.parse_args()

    chunks = chunk_documents(domain=args.domain)

    if args.save:
        out_dir  = "output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "chunked_documents.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"💾 Chunks saved to: {os.path.abspath(out_path)}")