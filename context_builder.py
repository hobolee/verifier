"""
Converts content_list_v3.json blocks into a compact, LLM-readable text format.

Each block is rendered as a single line:
  [<id>] (<type>) <text>

Noise blocks (page numbers) are skipped in rendering.
Page header/footer blocks are removed from the page lists entirely so they never
appear in LLM text or block-id lists.
Image/table blocks remain first-class evidence objects by preserving their block type,
caption/footnote metadata, and a compact representation of table HTML.
"""
import json
import re
from pathlib import Path

# Dropped from page structure before building context (not sent to the LLM).
_FILTERED_BLOCK_TYPES = frozenset({"page_header", "page_footer"})

# Block types skipped only at render time (still excluded from output text)
_NOISE_TYPES = _FILTERED_BLOCK_TYPES | {"page_number"}

# Maximum characters to include from raw table HTML (avoid token explosion)
_HTML_TRUNCATE = 800


def _render_block(block: dict) -> str:
    """Render one block as a single readable line. Returns '' to skip."""
    btype = block.get("type", "")
    if btype in _NOISE_TYPES:
        return ""

    bid = block.get("id", "")
    content = block.get("content", "")

    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, dict):
        parts = []
        if caption := content.get("caption", ""):
            parts.append(f"[caption: {caption}]")
        if footnote := content.get("footnote", ""):
            parts.append(f"[footnote: {footnote}]")
        if src := content.get("image_source", ""):
            parts.append(f"[image: {src}]")
        if html := content.get("html", ""):
            compact_html = re.sub(r"\s+", " ", html).strip()
            truncated = compact_html[:_HTML_TRUNCATE] + ("…" if len(compact_html) > _HTML_TRUNCATE else "")
            parts.append(f"[table html: {truncated}]")
        text = " ".join(parts)
    else:
        text = str(content)

    if not text:
        return ""

    return f"[{bid}] ({btype}) {text}"


def _truncate_after_acknowledgements(path: Path, pages: list[list[dict]]) -> list[list[dict]]:
    """
    For paper files only, ignore all content after the last title block whose content is
    exactly 'Acknowledgements'. Peer-review files are left untouched.
    """
    if path.parent.name.endswith("-peer-review"):
        return pages

    last_ack = None
    for page_idx, page in enumerate(pages):
        for block_idx, block in enumerate(page):
            content = block.get("content")
            normalized = content.strip().casefold() if isinstance(content, str) else ""
            if block.get("type") == "title" and normalized == "acknowledgements":
                last_ack = (page_idx, block_idx)

    if last_ack is None:
        return pages

    ack_page_idx, ack_block_idx = last_ack
    truncated_pages: list[list[dict]] = []
    for page_idx, page in enumerate(pages):
        if page_idx < ack_page_idx:
            truncated_pages.append(page)
        elif page_idx == ack_page_idx:
            truncated_pages.append(page[:ack_block_idx])
            break

    return truncated_pages


def _drop_page_header_footer_blocks(pages: list[list[dict]]) -> list[list[dict]]:
    """Remove page_header / page_footer blocks from every page."""
    return [
        [b for b in page if b.get("type") not in _FILTERED_BLOCK_TYPES]
        for page in pages
    ]


def load_as_text(path: Path) -> tuple[str, list[str]]:
    """
    Load a content_list_v3.json and return:
      - full_text : all blocks joined by newlines (noise blocks omitted)
      - block_ids : list of every block id in document order (page_header/page_footer excluded)
    """
    with open(path, encoding="utf-8") as f:
        pages = json.load(f)

    pages = _truncate_after_acknowledgements(path, pages)
    pages = _drop_page_header_footer_blocks(pages)

    lines: list[str] = []
    block_ids: list[str] = []

    for page_idx, page in enumerate(pages, start=1):
        lines.append(f"[[PAGE {page_idx}]]")
        for block in page:
            block_ids.append(block.get("id", ""))
            line = _render_block(block)
            if line:
                lines.append(line)

    return "\n".join(lines), block_ids


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (1 token ≈ 4 chars)."""
    return len(text) // 4
