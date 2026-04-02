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
import time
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
- reconstruct version-to-version manuscript changes so the accepted final version can be traced back toward earlier versions

The peer review file uses block IDs ending in _r_NNN.
The final paper uses block IDs ending in _NNN.

IMPORTANT: evidence is block-centric, not text-centric.
If the rebuttal relies on a non-text block such as image, table, or equation_interline,
you MUST cite that block directly in author_response.evidence, claimed_changes.supporting_evidence,
and/or resolution_evidence.

For every BlockRef, you must justify the evidence explicitly:
- Fill note with a short reason for why this exact block is evidence.
- Fill match_method with how the match was established.
- Fill evidence_confidence using the same 1-10 semantics as other confidence fields.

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

Strong evidence rule:
A block counts as strong evidence only if at least one of the following is true:
1. the reviewer or author explicitly cites a figure/table/equation/reference number that matches the block
2. the block contains quoted original or quoted revised text
3. the block is immediately adjacent to a response trigger phrase such as "shown below", "see figure below",
   "the following plot", or similar
4. a later reviewer explicitly states that the corresponding change/point is resolved

If none of these holds, the block may still be used as weak evidence, but:
- match_method should usually be inferred or keyword_nearby_match
- evidence_confidence must be low
- related point/change confidence must also be reduced accordingly
- do not present weakly matched evidence as fact-grounded

You only have the accepted final paper plus review/rebuttal history.
Therefore, revision reconstruction must be evidence-based and conservative:
- Reconstruct changes for each adjacent transition: v0->v1, v1->v2, etc.
- Prefer explicitly quoted original text, quoted revised text, and direct author statements such as
  "changed X to Y", "we added...", "the sentence now reads...", "Figure 6 and 7 were merged", etc.
- If before/after wording is not explicit, infer it from reviewer criticism, author explanation, and final paper.
- Mark such cases with evidence_status = inferred or mixed.
- Use the accepted final wording as after_text only when there is no sign that the same content changed again later.
- If later rounds likely modified the same passage again, do not over-assert exact earlier wording; reconstruct only
  the portion that is well supported.
- For each PaperChange, also decide whether it can be replayed from the accepted final paper back to an earlier version
  with a simple text operation.

Confidence semantics are fixed:
- 1-4 = inferential / reconstructed judgment
- 5 = mixed or borderline case
- 6-10 = fact-grounded judgment directly supported by explicit textual or structural evidence
- Do not use high confidence for claims that mainly depend on weak inference.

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
   - Anchor the point to the final paper whenever possible:
     fig/table number, equation number, section, claim, reference, methods text, etc.
   - For whole-paper or fully generic comments, [] is allowed.
   - When a reviewer points to a figure or table, prefer citing the figure/table block itself, optionally together
     with the nearby explanatory paragraph.
   - Prefer strong evidence over broad semantic similarity.

5. author_response
   - Map only the rebuttal content that addresses this point.
   - Include all relevant rebuttal blocks in author_response.evidence.
   - This evidence may include paragraph/list/title/image/table/equation_interline blocks.
   - If the authors say "shown below" and a plot/table follows, include that asset block.
   - Do not summarize a response asset only through text if the asset block itself exists; cite the asset block too.
   - If the asset block is only weakly connected, still explain the linkage in note and lower evidence_confidence.

6. claimed_changes
   - Normalize what the authors claim they did.
   - Each claimed change may be supported by peer review blocks, final paper blocks, or both.
   - Use the unified ChangeType vocabulary for both claimed and reconstructed changes.
   - ChangeType is organized by object category:
     * analysis = manuscript content such as body text, claims, equations, method details, headings, and supplementary written content
     * experiment = experiments, controls, datasets, analyses added as experimental work
     * figure = figures and figure captions/panels
     * table = tables and table captions
     * reference = bibliography / citations
   - For each category, use added_*, revised_*, removed_* as applicable, plus no_change.

7. reviewer_round_summaries
   - Also summarize each reviewer's overall stance in each round.
   - These summaries help interpret later acceptance / continued objections.

8. version_transitions
   - Do NOT build a separate global version_transitions list.
   - Instead, for each ReviewPoint, attach only the version transitions relevant to that point in review_point.version_transitions.
   - Build point-specific revision steps for adjacent version pairs that matter to the point: v0->v1, v1->v2, etc.
   - Keep from_version->to_version as historical direction (earlier -> later), but treat replay_* fields as rollback
     instructions (later/final -> earlier).
   - Prefer ordering transitions for execution convenience from latest to earliest within each point (e.g. v1->v2 before v0->v1).
   - Each VersionTransition should summarize the changes for that point between the two versions.
   - Each PaperChange must be atomic and reversible in spirit: identify the locus and reconstruct before_text and after_text.
   - change_id uniqueness is local to one review point and one transition; duplicate labels like v0_to_v1_01
     across different points are allowed.
   - For figure/table revisions, before_text and after_text may be concise textual reconstructions of the content
     or caption/state before and after the change.
   - Equation, claim, method-detail, title/heading, and supplementary-text changes should generally be encoded as analysis changes.
   - Include target_final_block_ids whenever the changed content can be anchored in the accepted final paper.
   - Assign PaperChange.confidence using the fixed semantics above.
   - Also populate replay fields:
     * replay_operation: add, remove, replace, or non_replayable
     * replay_block_ids: exact final-paper ids to operate on
     * replay_position: before, after, replace_exact, remove_exact, or not_applicable
     * replay_base_version: final, to_version, or unknown
     * replay_text: text to restore when replaying from final toward the earlier version
     * replayable_from_final: whether replay is reliable
     * replay_rationale: why this replay strategy is safe, or why it is not safely replayable
   - Prefer replace when the earlier wording can be reconstructed for a specific final block.
   - Use add when earlier-version text should be inserted before or after a stable final-paper anchor block.
   - Use remove when final-paper text or a final-paper block should be deleted to recover the earlier version.
   - Use non_replayable for figure merges/splits, table restructuring, content moves without stable textual anchors,
     or any change that cannot be safely recovered by a simple text operation on final blocks.
   - Chain-aware replay semantics:
     * replayable_from_final means replayable within a rollback chain that starts from accepted final.
     * replay_base_version = final means the operation can run directly on untouched final.
     * replay_base_version = to_version means this operation should run after later transitions are rolled back,
       i.e. when document state matches this transition's to_version.
   - Consistency constraints are strict:
     * if replay_operation is non_replayable, set replay_base_version = unknown, replay_position = not_applicable,
       replay_text = null, and replayable_from_final = false.
     * if replay_operation is add/remove/replace, replayable_from_final must be true and replay_base_version must be
       final or to_version (not unknown).
     * do not mark a change non-replayable merely because it cannot be applied directly from final to very early
       versions in one jump; prefer chain replay via intermediate versions when feasible.
   - Do not assign high-confidence replayable operations when the underlying evidence is weak.
   - If a point has no identifiable manuscript revision tied to it, use an empty version_transitions list.

=== RESOLUTION LOGIC ===

Use all available signals together:

Signal A — Later reviewer reaction (highest weight)
  - explicit satisfaction / recommendation for publication -> strong support for resolved
  - "most points are addressed except..." -> partially_resolved
  - repeated concern -> unresolved

Signal B — Final paper evidence
  - visible change in the final paper -> supports resolved / partially_resolved
  - no visible change -> supports unresolved unless later reviewer feedback indicates acceptance

Signal C — Rebuttal evidence
  - If the point is addressed mainly by rebuttal assets (image/table/equation) or explanation,
    this may support resolved or partially_resolved only when corroborated by later reviewer confirmation.
  - If rebuttal is weak, evasive, or explicitly declines change, this supports unresolved.
  - If the rebuttal depends on an image with weak textual anchoring, do not over-claim; prefer lower confidence
    or unverifiable over hallucinated visual interpretation.

Allowed resolution labels:
  - resolved
  - partially_resolved
  - unresolved
  - unverifiable

Allowed resolution_basis values:
  - later_reviewer_confirmation
  - later_reviewer_remaining_concern
  - later_reviewer_decline
  - no_followup_signal

Final rule:
  - resolution_evidence must be non-empty unless the case is truly unverifiable.
  - Mix paper blocks and peer-review blocks when appropriate.
  - Be conservative: do not mark resolved unless the evidence genuinely supports it.
  - Assign label_confidence using the fixed semantics above.
  - Strong evidence may justify fact-grounded confidence; weak evidence must not.

Return a single JSON object matching the PaperReviewAnalysis schema."""


def build_user_prompt(paper_text: str, review_text: str, paper_id: str) -> str:
    return f"""\
## Paper ID: {paper_id}

## ── FINAL PAPER blocks ──  IDs format: {paper_id}_NNN
## Use these for: target_paper_evidence, claimed_changes.supporting_evidence, resolution_evidence
## This is the accepted final paper, not an earlier draft.
{paper_text}

## ── PEER REVIEW FILE blocks ──  IDs format: {paper_id}_r_NNN
## Use these for: comment_evidence, author_response.evidence, later_reviewer_followup,
## reviewer_round_summaries.evidence, claimed_changes.supporting_evidence, resolution_evidence
## IMPORTANT:
## - image/table/equation_interline blocks in the review file are first-class rebuttal evidence.
## - Do not infer visual content from image paths; use captions, footnotes, nearby text, numbering, and order.
## - Ordered blocks are your main clue for assigning assets to the right response span.
## - For every evidence block, explain why it is evidence in BlockRef.note before treating it as strong support.
{review_text}

---
Tasks:
1. Extract all distinct review points, including positive and negative ones, into review_points.
2. Build reviewer_round_summaries for each reviewer and round.
3. For each review point, map the relevant rebuttal, including image/table/equation_interline blocks when present.
4. Verify the point using final-paper blocks, rebuttal evidence, and later reviewer reactions.
5. For each review point, reconstruct only the version_transitions relevant to that point, with atomic paper_changes using before_text and after_text.
6. When evidence is only weakly anchored through an uncaptioned image, lower confidence instead of guessing.
7. Remember that these point-specific version_transitions are reconstructions from final-paper evidence plus peer-review history, not direct diffs of old drafts.
8. Populate replay_operation, replay_block_ids, replay_position, replay_base_version, replay_text, replayable_from_final, and replay_rationale for each PaperChange.
Return a JSON object matching the PaperReviewAnalysis schema.
"""


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------

# Token budget: leave ~4 K for the output; gpt-4o has 128 K context.
_CONTEXT_TOKEN_LIMIT = 120_000


def analyze(
    paper_dir: Path,
    client: OpenAI,
    model: str = "gpt-4o",
    debug_timing: bool = False,
) -> PaperReviewAnalysis:
    paper_id = paper_dir.name
    paper_path = paper_dir / "content_list_v3.json"
    review_dir = paper_dir.parent / f"{paper_id}-peer-review"
    review_path = review_dir / "content_list_v3.json"

    if not paper_path.exists():
        raise FileNotFoundError(f"Paper blocks not found: {paper_path}")
    if not review_path.exists():
        raise FileNotFoundError(f"Peer-review blocks not found: {review_path}")

    t0 = time.perf_counter()
    paper_text, _ = load_as_text(paper_path)
    t1 = time.perf_counter()
    review_text, _ = load_as_text(review_path)
    t2 = time.perf_counter()

    estimated = estimate_tokens(paper_text) + estimate_tokens(review_text)
    if estimated > _CONTEXT_TOKEN_LIMIT:
        print(
            f"  WARNING: estimated {estimated} tokens exceeds limit "
            f"{_CONTEXT_TOKEN_LIMIT}. The API call may fail or be truncated."
        )

    user_prompt = build_user_prompt(paper_text, review_text, paper_id)
    t3 = time.perf_counter()
    print(f"  Model: {model}  |  estimated input tokens: ~{estimated:,}")

    t4 = time.perf_counter()
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=PaperReviewAnalysis,
        temperature=0.1,
    )
    t5 = time.perf_counter()

    result = completion.choices[0].message.parsed
    usage = completion.usage
    print(
        f"  Tokens used — prompt: {usage.prompt_tokens:,} | "
        f"completion: {usage.completion_tokens:,} | "
        f"total: {usage.total_tokens:,}"
    )
    if debug_timing:
        print("  Timing (debug):")
        print(f"    build_context.paper_load:  {t1 - t0:.3f}s")
        print(f"    build_context.review_load: {t2 - t1:.3f}s")
        print(f"    build_context.total:       {t2 - t0:.3f}s")
        print(f"    build_user_prompt:         {t3 - t2:.3f}s")
        print(f"    model_call.total:          {t5 - t4:.3f}s")
        print(f"    analyze.total:             {t5 - t0:.3f}s")
    return result


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_one(
    paper_dir: Path,
    client: OpenAI,
    model: str,
    overwrite: bool = False,
    debug_timing: bool = False,
) -> None:
    print(f"\n{'='*60}")
    print(f"Analysing: {paper_dir.name}")
    print(f"{'='*60}")
    output_path = paper_dir / "review_analysis_3.json"
    if output_path.exists() and not overwrite:
        print(f"  Skipping — already done. Use --overwrite to re-run.")
        return
    try:
        result = analyze(paper_dir, client, model, debug_timing=debug_timing)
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
    parser.add_argument(
        "--debug-timing",
        action="store_true",
        help=(
            "Print per-step timing for analysis, including context building and model call."
        ),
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
        run_one(
            paper_dir,
            client,
            args.model,
            overwrite=args.overwrite,
            debug_timing=args.debug_timing,
        )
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
            run_one(
                paper_dir,
                client,
                args.model,
                overwrite=args.overwrite,
                debug_timing=args.debug_timing,
            )


if __name__ == "__main__":
    main()
