"""
Converts content_list_v3.json blocks into a compact, LLM-readable text format.

Each block is rendered as a single line:
  [<id>] (<type>) <text>

Noise blocks (page headers/footers/numbers) are skipped.
Image/table blocks remain first-class evidence objects by preserving their block type,
caption/footnote metadata, and a compact representation of table HTML.
"""
import json
import re
from pathlib import Path

# Block types that carry no useful semantic content for the LLM
_NOISE_TYPES = {"page_header", "page_footer", "page_number"}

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


def load_as_text(path: Path) -> tuple[str, list[str]]:
    """
    Load a content_list_v3.json and return:
      - full_text : all blocks joined by newlines (noise blocks omitted)
      - block_ids : list of every block id in document order (including noise)
    """
    with open(path, encoding="utf-8") as f:
        pages = json.load(f)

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
