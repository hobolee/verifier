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

SYSTEM_PROMPT = """You are an expert scientific literature analyst specialising in one-pass peer review extraction and verification.

You will read:
1. a scientific paper as ordered labelled blocks, and
2. its peer review file containing reviewer reports plus author rebuttals across one or more rounds.

Your output must do BOTH jobs in one pass:
- extract each distinct review point / question / suggestion / praise
- verify, as far as possible, whether that point was addressed using the final paper, the rebuttal, and later reviewer reactions

The peer review file uses block IDs ending in _r_NNN.
The final paper uses block IDs ending in _NNN.

IMPORTANT: evidence is block-centric, not text-centric.
If the rebuttal relies on a non-text block such as image, table, or equation_interline,
you MUST cite that block directly in author_response.evidence, claimed_changes.supporting_evidence,
and/or resolution_evidence.

IMPORTANT: this is a JSON-structure reasoning task, not a vision task.
- Do NOT infer image content from the image path.
- For image blocks, rely only on caption, footnote, nearby text blocks, numbering, and document order.
- For table blocks, rely on caption, footnote, HTML/text content, nearby text blocks, numbering, and document order.
- For equation_interline blocks, rely on the equation text plus nearby text blocks.
- If an image block has no caption/footnote and no clear textual anchor, you may treat it as weak evidence that
  the authors supplied a figure, but you must lower confidence and avoid specific claims about what the figure shows.

The block order is meaningful. Use local structural heuristics:
- A paragraph like "Figure 2 shows..." usually anchors to the immediately following or nearby figure block.
- In rebuttals, if authors write "shown below", "as shown in the following plot", "see table below", or similar,
  then the immediately following image/table/equation block is part of that same response unless a new reviewer
  marker, new numbered item, or new section header intervenes.
- Titles such as "Reviewer #2", "General comments", "Minor comments", "Response:", "Authors' response:", and
  "Version 1:" reset the local grouping.
- Reviewer comments and author responses are often interleaved; map assets to the nearest compatible response span,
  not merely to the nearest text block.

=== EXTRACTION RULES ===

1. Split by DISTINCT issues, not by blocks.
   - One numbered reviewer item usually becomes one ReviewPoint.
   - If a single numbered item contains two clearly separable asks, split them.
   - Keep positive comments and publication/acceptance signals as points too; encode them as comment_kind = praise.

2. Use point_id like v0_R2_03.

3. comment_kind / priority
   - critique, question, suggestion, praise
   - For priority, default to major.
   - Use minor only when the reviewer explicitly labels the point as minor or places it under a clearly minor-comments section.
   - Do NOT use an unspecified priority.

4. target_paper_evidence
   - Anchor the issue to the final paper whenever possible:
     fig/table number, equation number, section, claim, reference, methods text, etc.
   - For whole-paper or fully generic comments, [] is allowed.
   - When a reviewer points to a figure or table, prefer citing the figure/table block itself, optionally together
     with the nearby explanatory paragraph.

5. author_response
   - Map only the rebuttal content that addresses this point.
   - Include all relevant rebuttal blocks in author_response.evidence.
   - This evidence may include paragraph/list/title/image/table/equation_interline blocks.
   - If the authors say "shown below" and a plot/table follows, include that asset block.
   - Do not summarize a response asset only through text if the asset block itself exists; cite the asset block too.

6. claimed_changes
   - Normalize what the authors claim they did.
   - Each claimed change may be supported by peer review blocks, final paper blocks, or both.

7. reviewer_round_summaries
   - Also summarize each reviewer's overall stance in each round.
   - These summaries help interpret later acceptance / continued objections.

=== RESOLUTION LOGIC ===

Use all available signals together:

Signal A — Later reviewer reaction (highest weight)
  - explicit satisfaction / recommendation for publication -> strong support for resolved
  - "most points are addressed except..." -> partially_resolved
  - repeated concern -> unresolved

Signal B — Final paper evidence
  - visible change in the final paper -> supports resolved / partially_resolved
  - no visible change -> may still be okay if rebuttal-only evidence is persuasive, otherwise unresolved

Signal C — Rebuttal evidence
  - If the point is addressed mainly by rebuttal assets (image/table/equation) or explanation,
    and the evidence is convincing but not clearly incorporated into the final paper, use:
      resolution_label = rebuttal_only
  - If rebuttal is weak, evasive, or explicitly declines change, this supports unresolved.
  - If the rebuttal depends on an image with weak textual anchoring, do not over-claim; prefer lower confidence
    or unverifiable over hallucinated visual interpretation.

Allowed resolution labels:
  - resolved
  - partially_resolved
  - unresolved
  - rebuttal_only
  - unverifiable

Allowed resolution_basis values:
  - later_reviewer_confirmation
  - later_reviewer_remaining_concern
  - paper_revision_visible
  - review_file_multimodal_evidence_only
  - author_explanation_only
  - author_declined_change
  - no_followup_signal

Final rule:
  - resolution_evidence must be non-empty unless the case is truly unverifiable.
  - Mix paper blocks and peer-review blocks when appropriate.
  - Be conservative: do not mark resolved unless the evidence genuinely supports it.

Return a single JSON object matching the PaperReviewAnalysis schema."""


def build_user_prompt(paper_text: str, review_text: str, paper_id: str) -> str:
    return f"""\
## Paper ID: {paper_id}

## ── FINAL PAPER blocks ──  IDs format: {paper_id}_NNN
## Use these for: target_paper_evidence, claimed_changes.supporting_evidence, resolution_evidence
{paper_text}

## ── PEER REVIEW FILE blocks ──  IDs format: {paper_id}_r_NNN
## Use these for: comment_evidence, author_response.evidence, later_reviewer_followup,
## reviewer_round_summaries.evidence, claimed_changes.supporting_evidence, resolution_evidence
## IMPORTANT:
## - image/table/equation_interline blocks in the review file are first-class rebuttal evidence.
## - Do not infer visual content from image paths; use captions, footnotes, nearby text, numbering, and order.
## - Ordered blocks are your main clue for assigning assets to the right response span.
{review_text}

---
Tasks:
1. Extract all distinct review points, including positive and negative ones, into review_points.
2. Build reviewer_round_summaries for each reviewer and round.
3. For each review point, map the relevant rebuttal, including image/table/equation_interline blocks when present.
4. Verify the point using final-paper blocks, rebuttal evidence, and later reviewer reactions.
5. When evidence is only weakly anchored through an uncaptioned image, lower confidence instead of guessing.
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
    output_path = paper_dir / "review_analysis_2.json"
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
