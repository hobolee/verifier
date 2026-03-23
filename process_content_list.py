"""
Process content_list_v2.json files:
  - Flatten nested content structures into simple strings (or dicts for image/table)
  - Add a hybrid id to each block: "{doc_id}__{zero_padded_index}"
    e.g. "s41467-025-56200-6__0003"
    - doc_id   = parent directory name  → unique across documents
    - index    = zero-padded sequential counter → preserves reading order, stays short
"""
import json
from pathlib import Path


def merge_inline_items(items: list) -> str:
    """Join a list of text/equation_inline items into one string.

    Inline equations are wrapped with $...$ (LaTeX notation).
    """
    parts = []
    for item in items:
        t = item.get("type", "")
        c = item.get("content", "")
        if t == "equation_inline":
            parts.append(f"${c}$")
        else:
            parts.append(c)
    return "".join(parts).strip()


def merge_content(block_type: str, content: dict):
    """Flatten the content dict of a block into a simplified representation."""

    if block_type == "title":
        return merge_inline_items(content.get("title_content", []))

    if block_type == "paragraph":
        return merge_inline_items(content.get("paragraph_content", []))

    if block_type in ("page_header", "page_footer", "page_footnote", "page_number"):
        key = f"{block_type}_content"
        return merge_inline_items(content.get(key, []))

    if block_type == "equation_interline":
        return content.get("math_content", "")

    if block_type == "image":
        result = {}
        src = content.get("image_source")
        if src:
            result["image_source"] = src.get("path", "")
        caption = merge_inline_items(content.get("image_caption") or [])
        footnote = merge_inline_items(content.get("image_footnote") or [])
        if caption:
            result["caption"] = caption
        if footnote:
            result["footnote"] = footnote
        return result

    if block_type == "table":
        result = {}
        src = content.get("image_source")
        if src:
            result["image_source"] = src.get("path", "")
        if content.get("html"):
            result["html"] = content["html"]
        caption = merge_inline_items(content.get("table_caption") or [])
        footnote = merge_inline_items(content.get("table_footnote") or [])
        if caption:
            result["caption"] = caption
        if footnote:
            result["footnote"] = footnote
        return result

    if block_type == "list":
        lines = []
        for item in content.get("list_items", []):
            lines.append(merge_inline_items(item.get("item_content", [])))
        return "\n".join(lines)

    # Fallback: return as-is
    return content


def process_file(input_path: Path, output_path: Path) -> None:
    dir_name = input_path.parent.name  # e.g. "s41467-025-56200-6" or "s41467-025-56200-6-peer-review"
    if dir_name.endswith("-peer-review"):
        doc_id = dir_name[: -len("-peer-review")] + "_r"  # e.g. "s41467-025-56200-6_r"
    else:
        doc_id = dir_name  # e.g. "s41467-025-56200-6"

    with open(input_path, encoding="utf-8") as f:
        pages = json.load(f)

    # Count total blocks first so we know how many digits to zero-pad
    total_blocks = sum(len(page) for page in pages)
    pad = len(str(total_blocks - 1))+2  # e.g. 209 blocks → pad=3 → "007"

    processed_pages = []
    counter = 0
    for page in pages:
        processed_page = []
        for block in page:
            block_type = block.get("type", "")
            raw_content = block.get("content", {})
            block_id = f"{doc_id}_{str(counter).zfill(pad)}"
            new_block = {
                "id": block_id,
                "type": block_type,
                "content": merge_content(block_type, raw_content),
                "bbox": block.get("bbox"),
            }
            # Carry over extra top-level fields (e.g. page index if present)
            for k, v in block.items():
                if k not in ("type", "content", "bbox"):
                    new_block[k] = v
            processed_page.append(new_block)
            counter += 1
        processed_pages.append(processed_page)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed_pages, f, ensure_ascii=False, indent=4)

    print(f"  {input_path} -> {output_path}  ({total_blocks} blocks, id width={pad})")


def main():
    root = Path(__file__).parent / "data"
    input_files = sorted(root.rglob("content_list_v2.json"))

    if not input_files:
        print("No content_list_v2.json files found.")
        return

    for input_path in input_files:
        output_path = input_path.parent / "content_list_v3.json"
        process_file(input_path, output_path)


if __name__ == "__main__":
    main()
