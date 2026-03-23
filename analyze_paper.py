"""
analyze_paper.py

Calls the OpenAI API to extract structured peer-review analysis for one or
all papers in the data/ directory.

Prerequisites:
  1. Run process_content_list.py first to generate content_list_v3.json files.
  2. Set the OPENAI_API_KEY environment variable.

Usage:
  # Analyse all papers found in data/
  python analyze_paper.py

  # Analyse a single paper
  python analyze_paper.py --paper s41467-025-56200-6

  # Use a different model
  python analyze_paper.py --model gpt-4o-mini
"""
import argparse
import json
import os
import sys
from pathlib import Path

from openai import OpenAI

from context_builder import estimate_tokens, load_as_text
from schemas import PaperReviewAnalysis

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert scientific literature analyst specialising in peer review analysis.

Your job is to read a scientific paper (provided as labelled content blocks) and its
peer review file (reviewer reports + author rebuttals across one or more rounds) and
extract every distinct concern or positive point raised by each reviewer.

The peer review file uses block IDs ending in _r__NNN.
The final paper uses block IDs ending in __NNN (no _r).

=== FIELD RULES ===

version / reviewer / is_pro / severity / point_text / point_type / target_scope
  Standard fields. version = 'v0', 'v1', … based on "Version 0:" headers etc.
  is_pro=true for praise, false for concerns. severity null when is_pro=true.

point_text_block_ids  ← REQUIRED
  Block IDs from the PEER REVIEW FILE (_r__NNN) where the reviewer wrote this
  specific comment. Cite 1–3 blocks covering the exact text.

evidence_for_concern  ← REQUIRED for concerns
  Block IDs from the PAPER (__NNN, not _r__NNN) that are the direct subject of
  this point. Match by: figure number, equation number, section heading, or
  keywords from the reviewer's text.
  - "Fig. 3" → find the image block with that figure caption.
  - "method section" / "event plane" → find the relevant paragraph blocks.
  - "Eq. (1)" → find the equation_interline block.
  Only use [] for completely general statements with no paper anchor.

author_response_text / author_response_block_ids
  The authors' rebuttal text for this specific point, plus the peer review file
  block IDs (_r__NNN) where that rebuttal appears.

claimed_action_type / evidence_for_response
  What the authors claimed to do, and the paper blocks (__NNN) where the change
  is verifiable.

=== RESOLUTION LOGIC (follow this decision tree) ===

To assign resolution_label and evidence_for_label, use ALL three signals:

  Signal A — Later reviewer comment (highest weight)
    After the authors responded, does the same reviewer comment on this issue
    in a later round (v1, v2, …)?
      • Reviewer says "satisfied", "addressed", "thank you", "this is now clear"
        → resolved. Cite those peer review blocks (_r__NNN) in evidence_for_label.
      • Reviewer repeats or escalates the same concern
        → unresolved. Cite those peer review blocks in evidence_for_label.
      • Reviewer partially acknowledges but raises follow-up sub-questions
        → partially_resolved. Cite those blocks.
      • No later comment on this issue → use Signals B and C.

  Signal B — Paper content (find the actual change)
    Can you find the change claimed by the authors in the final paper?
      • Change is clearly present → supports resolved or partially_resolved.
        Cite the paper blocks (__NNN) in evidence_for_label.
      • Change is absent → supports unresolved.

  Signal C — Author response tone
    Did the authors agree and act, or disagree?
      • Agreed + cited specific paper location → supports resolved.
      • Disagreed or gave no_change → supports unresolved.

  Final rule: evidence_for_label MUST be non-empty unless truly unverifiable.
  Combine paper blocks AND peer review blocks as needed.

label_confidence  1–10, be honest about uncertainty.

Return a single JSON object matching the PaperReviewAnalysis schema."""


def build_user_prompt(paper_text: str, review_text: str, paper_id: str) -> str:
    return f"""\
## Paper ID: {paper_id}

## ── FINAL PAPER blocks ──  IDs format: {paper_id}__NNN
## Cite these in: evidence_for_concern, evidence_for_response, evidence_for_label
{paper_text}

## ── PEER REVIEW FILE blocks ──  IDs format: {paper_id}_r__NNN
## Cite these in: point_text_block_ids, author_response_block_ids, evidence_for_label
{review_text}

---
Extract every reviewer concern and positive point. For each point:
1. Cite the peer review blocks (_r__NNN) where the comment and author response appear.
2. Scan the paper blocks (__NNN) to find what the reviewer is referring to → evidence_for_concern.
3. Apply the resolution decision tree from the system prompt → evidence_for_label must be non-empty.
Return a JSON object matching the PaperReviewAnalysis schema.
"""


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------

# Token budget: leave ~4 K for the output; gpt-4o has 128 K context.
_CONTEXT_TOKEN_LIMIT = 120_000


def analyze(paper_dir: Path, client: OpenAI, model: str = "gpt-4o") -> PaperReviewAnalysis:
    paper_id = paper_dir.name
    paper_path = paper_dir / "content_list_v3.json"
    review_dir = paper_dir.parent / f"{paper_id}-peer-review"
    review_path = review_dir / "content_list_v3.json"

    if not paper_path.exists():
        raise FileNotFoundError(f"Paper blocks not found: {paper_path}")
    if not review_path.exists():
        raise FileNotFoundError(f"Peer-review blocks not found: {review_path}")

    paper_text, _ = load_as_text(paper_path)
    review_text, _ = load_as_text(review_path)

    estimated = estimate_tokens(paper_text) + estimate_tokens(review_text)
    if estimated > _CONTEXT_TOKEN_LIMIT:
        print(
            f"  WARNING: estimated {estimated} tokens exceeds limit "
            f"{_CONTEXT_TOKEN_LIMIT}. The API call may fail or be truncated."
        )

    user_prompt = build_user_prompt(paper_text, review_text, paper_id)
    print(f"  Model: {model}  |  estimated input tokens: ~{estimated:,}")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=PaperReviewAnalysis,
        temperature=0.1,
    )

    result = completion.choices[0].message.parsed
    usage = completion.usage
    print(
        f"  Tokens used — prompt: {usage.prompt_tokens:,} | "
        f"completion: {usage.completion_tokens:,} | "
        f"total: {usage.total_tokens:,}"
    )
    return result


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_one(paper_dir: Path, client: OpenAI, model: str, overwrite: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"Analysing: {paper_dir.name}")
    print(f"{'='*60}")
    output_path = paper_dir / "review_analysis.json"
    if output_path.exists() and not overwrite:
        print(f"  Skipping — already done. Use --overwrite to re-run.")
        return
    try:
        result = analyze(paper_dir, client, model)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))
        print(f"  -> saved {output_path}  ({len(result.review_points)} review points)")
    except FileNotFoundError as e:
        print(f"  Skipping: {e}")
    except Exception as e:
        print(f"  ERROR: {e}")
        raise



# ---------------------------------------------------------------------------
# Default relay endpoints (comment/uncomment as needed)
# ---------------------------------------------------------------------------
_DEFAULT_BASE_URL = "http://35.220.164.252:3888/v1/"
# _DEFAULT_BASE_URL = "http://34.13.73.248:3888/v1"          # 谷歌负载均衡，适合国外访问
# _DEFAULT_BASE_URL = "https://api.boyuerichdata.opensphereai.com/v1"  # 直连香港 https


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse peer reviews with GPT.")
    parser.add_argument(
        "--paper",
        metavar="PAPER_ID",
        help="Process a single paper directory (e.g. s41467-025-56200-6). "
             "Defaults to all papers.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI model to use (default: gpt-4o).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", _DEFAULT_BASE_URL),
        help="API base URL. Overrides OPENAI_BASE_URL env var and the built-in default.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run and overwrite existing review_analysis.json files.",
    )
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAI_API_KEY environment variable is not set.")

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    print(f"Using base_url : {args.base_url}")
    print(f"Using model    : {args.model}")
    root = Path(__file__).parent / "data"

    if args.paper:
        paper_dir = root / args.paper
        if not paper_dir.is_dir():
            sys.exit(f"Error: directory not found: {paper_dir}")
        run_one(paper_dir, client, args.model, overwrite=args.overwrite)
    else:
        paper_dirs = sorted(
            d for d in root.iterdir()
            if d.is_dir() and not d.name.endswith("-peer-review")
        )
        if not paper_dirs:
            sys.exit("No paper directories found under data/.")
        total = len(paper_dirs)
        for i, paper_dir in enumerate(paper_dirs, 1):
            print(f"\n[{i}/{total}]", end="")
            run_one(paper_dir, client, args.model, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
