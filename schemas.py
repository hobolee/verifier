"""
Pydantic schemas for one-pass peer-review extraction + verification.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Literal types
# ---------------------------------------------------------------------------

DocSource = Literal["paper", "peer_review"]

BlockType = Literal[
    "title",
    "paragraph",
    "list",
    "image",
    "table",
    "equation_interline",
]

CommentKind = Literal[
    "critique",
    "question",
    "suggestion",
    "praise",
]

PriorityLabel = Literal["major", "minor"]

PointType = Literal[
    "novelty/significance",
    "claim-evidence support",
    "methodological soundness",
    "experimental adequacy",
    "baseline coverage",
    "ablation coverage",
    "statistical/reporting quality",
    "reproducibility/implementation detail",
    "writing/organization",
    "figure/table presentation",
    "theoretical/mechanistic justification",
    "artifact/confound",
    "clinical/application relevance",
    "dataset/evaluation protocol",
    "citation/related work",
    "notation/internal consistency",
    "supplementary/raw-evidence sufficiency",
    "editorial/journal compliance",
    "conclusion/generalization scope",
    "limitation/scope",
]

TargetScope = Literal[
    "title",
    "abstract",
    "section",
    "subsection",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "paragraph",
    "sentence",
    "equation",
    "figure",
    "table",
    "caption",
    "reference",
    "supplementary_figure",
    "supplementary_table",
    "supplementary_note",
    "claim",
    "whole_paper",
]

ResponseActionType = Literal[
    "added_experiment",
    "added_control",
    "added_baseline",
    "added_ablation",
    "performed_additional_analysis",
    "added_detail",
    "added_reference",
    "added_supplementary_figure",
    "added_supplementary_table",
    "added_equation_or_derivation",
    "clarified",
    "revised_text",
    "reorganized_manuscript",
    "revised_figure",
    "revised_table",
    "toned_down_claim",
    "acknowledged_limitation",
    "justified_no_change",
    "future_work_only",
    "disagreed",
    "no_change",
]

ResolutionLabel = Literal[
    "resolved",
    "partially_resolved",
    "unresolved",
    "rebuttal_only",
    "unverifiable",
]

ResolutionBasis = Literal[
    "later_reviewer_confirmation",
    "later_reviewer_remaining_concern",
    "paper_revision_visible",
    "review_file_multimodal_evidence_only",
    "author_explanation_only",
    "author_declined_change",
    "no_followup_signal",
]

ReviewerRoundStance = Literal[
    "accept",
    "positive_with_requests",
    "neutral",
    "negative_with_requests",
    "negative",
    "unknown",
]


# ---------------------------------------------------------------------------
# Reusable evidence records
# ---------------------------------------------------------------------------

class BlockRef(BaseModel):
    block_id: str = Field(
        description=(
            "Exact block id, e.g. s41467-..._012 or s41467-..._r_045."
        )
    )
    source: DocSource = Field(
        description="Whether this block comes from the final paper or the peer review file."
    )
    block_type: BlockType = Field(
        description=(
            "Semantic block type. image/table/equation_interline are first-class evidence "
            "and should be cited directly when they carry the response."
        )
    )
    note: Optional[str] = Field(
        default=None,
        description=(
            "Very short note on why this block matters, e.g. 'reviewer comment', "
            "'response plot', 'final revised figure', 'later reviewer acceptance'."
        ),
    )


class ClaimedChange(BaseModel):
    action_type: ResponseActionType = Field(
        description="Normalized type of author action claimed in the rebuttal."
    )
    description: str = Field(
        description="1-2 sentence summary of what the authors said they changed or defended."
    )
    supporting_evidence: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "Supporting blocks from either peer review or final paper. Include non-text "
            "response assets (image/table/equation_interline) when they are part of the response."
        ),
    )


class AuthorResponse(BaseModel):
    summary: Optional[str] = Field(
        default=None,
        description="Concise summary of the author response for this issue."
    )
    evidence: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "All key rebuttal blocks for this issue. These may include paragraph/list/title "
            "blocks as well as image/table/equation_interline blocks."
        ),
    )
    claimed_changes: list[ClaimedChange] = Field(
        default_factory=list,
        description="Normalized changes or defenses claimed by the authors."
    )


class ReviewerRoundSummary(BaseModel):
    version: str = Field(description="Review round, e.g. v0, v1, v2.")
    reviewer: str = Field(description="Reviewer identifier, e.g. R1.")
    stance: ReviewerRoundStance = Field(
        description="Reviewer's overall stance in this round."
    )
    summary: str = Field(
        description=(
            "1-2 sentence summary of this reviewer's overall position in the round."
        )
    )
    evidence: list[BlockRef] = Field(
        default_factory=list,
        description="Blocks supporting the round-level stance."
    )


# ---------------------------------------------------------------------------
# Core issue record
# ---------------------------------------------------------------------------

class ReviewPoint(BaseModel):
    point_id: str = Field(
        description=(
            "Stable point identifier within the paper, e.g. 'v0_R2_03'. "
            "Use one id per distinct review point, whether positive or negative."
        )
    )
    version: str = Field(
        description="Round in which the point was first raised, e.g. v0."
    )
    reviewer: str = Field(description="Reviewer identifier, e.g. R1.")
    comment_kind: CommentKind = Field(
        description=(
            "Whether this point is a critique, question, suggestion, or praise. "
            "Use praise for both substantive positive feedback and explicit acceptance/publication signals."
        )
    )
    priority: PriorityLabel = Field(
        description=(
            "Default to major unless the reviewer explicitly labels the point as minor "
            "or places it under a clearly minor-comments section."
        )
    )
    summary: str = Field(
        description="Faithful paraphrase of the distinct reviewer point."
    )
    comment_evidence: list[BlockRef] = Field(
        default_factory=list,
        description="Peer review blocks containing the reviewer point itself."
    )
    point_type: PointType = Field(
        description="Normalized category for what the reviewer is discussing."
    )
    target_scope: TargetScope = Field(
        description="Granularity of the paper element or claim being targeted."
    )
    target_paper_evidence: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "Final paper blocks that are the direct target of the point. Use [] only if the "
            "point truly targets the whole paper or cannot be anchored."
        ),
    )
    author_response: Optional[AuthorResponse] = Field(
        default=None,
        description="Author rebuttal mapped to this point, if present."
    )
    later_reviewer_followup: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "Later-round reviewer blocks that confirm resolution, partial resolution, or "
            "continued dissatisfaction for this point."
        ),
    )
    resolution_label: ResolutionLabel = Field(
        description="Best judgment of whether this point was resolved."
    )
    resolution_basis: list[ResolutionBasis] = Field(
        default_factory=list,
        description="Signals used to justify the resolution label."
    )
    resolution_summary: str = Field(
        description=(
            "1-3 sentence explanation of how the point was addressed, including whether the "
            "support comes from the final paper, the rebuttal only, or later reviewer reaction."
        )
    )
    resolution_evidence: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "Blocks that justify the resolution label. This may mix final-paper blocks and "
            "peer-review blocks, including multimodal rebuttal assets."
        ),
    )
    label_confidence: int = Field(
        ge=1,
        le=10,
        description="Confidence in the resolution label, from 1 (low) to 10 (high)."
    )


# ---------------------------------------------------------------------------
# Top-level output
# ---------------------------------------------------------------------------

class PaperReviewAnalysis(BaseModel):
    paper_id: str = Field(
        description="Directory name of the paper, e.g. 's41467-025-56200-6'."
    )
    n_review_rounds: int = Field(
        description="Number of review rounds present in the peer review file."
    )
    reviewer_ids: list[str] = Field(
        default_factory=list,
        description="Sorted reviewer ids observed in the peer review file."
    )
    reviewer_round_summaries: list[ReviewerRoundSummary] = Field(
        default_factory=list,
        description="Round-level reviewer stance summaries."
    )
    review_points: list[ReviewPoint] = Field(
        description="All distinct review points, including both positive and negative ones, ordered by version then reviewer."
    )
