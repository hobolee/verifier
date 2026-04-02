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

ChangeType = Literal[
    "added_analysis",
    "revised_analysis",
    "removed_analysis",
    "added_experiment",
    "revised_experiment",
    "removed_experiment",
    "added_figure",
    "revised_figure",
    "removed_figure",
    "added_table",
    "revised_table",
    "removed_table",
    "added_reference",
    "revised_reference",
    "removed_reference",
    "no_change",
]

ResolutionLabel = Literal[
    "resolved",
    "partially_resolved",
    "unresolved",
    "unverifiable",
]

ResolutionBasis = Literal[
    "later_reviewer_confirmation",
    "later_reviewer_remaining_concern",
    "later_reviewer_decline",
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

RevisionEvidenceStatus = Literal["explicit", "inferred", "mixed"]

EvidenceMatchMethod = Literal[
    "explicit_figure_number",
    "explicit_table_number",
    "explicit_equation_number",
    "explicit_reference_number",
    "quoted_text_match",
    "section_title_match",
    "keyword_nearby_match",
    "response_locality_match",
    "later_reviewer_confirmation",
    "later_reviewer_remaining_concern",
    "inferred",
]

ReplayOperation = Literal["add", "remove", "replace", "non_replayable"]

ReplayPosition = Literal[
    "before",
    "after",
    "replace_exact",
    "remove_exact",
    "not_applicable",
]

ReplayBaseVersion = Literal["final", "to_version", "unknown"]


# ---------------------------------------------------------------------------
# Reusable evidence records
# ---------------------------------------------------------------------------

class BlockRef(BaseModel):
    note: str = Field(
        description=(
            "Short explanation of why this block is evidence, e.g. "
            "'explicit Fig. 2 match', 'quoted revised sentence', "
            "'immediately follows shown below', 'later reviewer says satisfied'."
        )
    )
    match_method: EvidenceMatchMethod = Field(
        description="How this block was matched as evidence."
    )
    evidence_confidence: int = Field(
        ge=1,
        le=10,
        description=(
            "Confidence that this specific block is the correct evidence. "
            "Use 6-10 only for strong evidence, and 1-4 for weak/inferred evidence."
        )
    )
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


class ClaimedChange(BaseModel):
    action_type: ChangeType = Field(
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
# Revision history record
# ---------------------------------------------------------------------------

class PaperChange(BaseModel):
    change_id: str = Field(
        description=(
            "Stable change identifier scoped to one review point + one transition, "
            "e.g. 'v0_to_v1_03'. It is not required to be globally unique across all review points."
        )
    )
    from_version: str = Field(description="Source version, e.g. v0.")
    to_version: str = Field(description="Target version, e.g. v1.")
    change_type: ChangeType = Field(
        description="Normalized type of paper revision between the two versions."
    )
    target_scope: TargetScope = Field(
        description="Granularity of the paper content changed by this revision."
    )
    target_description: str = Field(
        description=(
            "Human-readable description of what part of the paper changed, e.g. "
            "'summary claim on page 1', 'Fig. 3 caption', 'Methods event-plane paragraph'."
        )
    )
    target_final_block_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Final-paper block ids corresponding to the changed content, when a stable anchor "
            "exists in the accepted version."
        ),
    )
    before_text: Optional[str] = Field(
        default=None,
        description=(
            "Best reconstruction of the content before this transition. Prefer quoted original "
            "text from the peer review file when available; otherwise infer conservatively."
        ),
    )
    after_text: Optional[str] = Field(
        default=None,
        description=(
            "Best reconstruction of the content after this transition. Prefer quoted revised "
            "text when available; otherwise use the accepted-version wording only if there is "
            "no evidence of later changes to the same content."
        ),
    )
    persisted_to_final: bool = Field(
        description=(
            "True if the after_text for this transition is believed to persist into the accepted "
            "final version without later modification."
        )
    )
    evidence_status: RevisionEvidenceStatus = Field(
        description=(
            "Whether before/after reconstruction is explicit in the review file, inferred from "
            "available evidence, or a mix of both."
        )
    )
    evidence: list[BlockRef] = Field(
        default_factory=list,
        description=(
            "Blocks supporting this change reconstruction. May include reviewer comments, author "
            "responses, quoted original/revised text, rebuttal assets, and final paper blocks."
        ),
    )
    rationale: str = Field(
        description=(
            "1-3 sentence explanation of how the before/after texts were reconstructed and why "
            "this change belongs to this version transition."
        )
    )
    confidence: int = Field(
        ge=1,
        le=10,
        description=(
            "Confidence in this change reconstruction. "
            "Use 1-4 for inferential reconstruction, 5 for mixed/borderline cases, "
            "and 6-10 for fact-grounded reconstruction directly supported by explicit evidence."
        )
    )
    replay_operation: ReplayOperation = Field(
        description=(
            "How to replay this change when rolling the accepted final paper back toward an earlier version "
            "(rollback direction, i.e. later -> earlier). "
            "Prefer add/remove/replace with exact ids. Use non_replayable when the change cannot be safely "
            "expressed as a simple operation on specific final-paper ids."
        )
    )
    replay_block_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Exact final-paper block ids to operate on. "
            "For replace/remove this is usually the directly changed block. "
            "For add this is usually the neighboring anchor block relative to which the text should be inserted."
        ),
    )
    replay_position: ReplayPosition = Field(
        description=(
            "How replay_text should be applied relative to replay_block_ids. "
            "Use before/after for add, replace_exact for replace, remove_exact for remove, "
            "and not_applicable for non_replayable."
        )
    )
    replay_base_version: ReplayBaseVersion = Field(
        description=(
            "Which paper state this replay operation expects before execution. "
            "'final' means it can be applied directly on the accepted final paper state. "
            "'to_version' means it should be applied after later transitions have already been rolled back, "
            "i.e. when the document state is at this change's to_version. "
            "'unknown' is only for non_replayable or uncertain cases."
        )
    )
    replay_text: Optional[str] = Field(
        default=None,
        description=(
            "Text to write back when replaying from the final paper toward the earlier version. "
            "For replace, this is usually before_text. For add, this is the text to insert. "
            "For remove, keep null. For non_replayable, usually null."
        ),
    )
    replayable_from_final: bool = Field(
        description=(
            "Whether this change is reliably replayable in a rollback pipeline starting from the accepted final paper. "
            "This is chain-aware: a change may be replayable after rolling back later transitions first "
            "(replay_base_version = to_version), even if not directly replayable on untouched final state."
        )
    )
    replay_rationale: str = Field(
        description=(
            "1-2 sentence explanation of why the replay operation is safe on those exact ids, "
            "or why the change is non_replayable."
        )
    )


class VersionTransition(BaseModel):
    from_version: str = Field(description="Source version, e.g. v0.")
    to_version: str = Field(description="Target version, e.g. v1.")
    summary: str = Field(
        description=(
            "1-3 sentence summary of the changes relevant to one specific review point between the two versions."
        )
    )
    paper_changes: list[PaperChange] = Field(
        default_factory=list,
        description=(
            "Atomic manuscript changes for this review point believed to have occurred between from_version and to_version."
            "Note: replay_* fields inside each PaperChange are rollback operations from later to earlier."
        )
    )


# ---------------------------------------------------------------------------
# Core review-point record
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
        description=(
            "Confidence in the resolution label. "
            "Use 1-4 for inferential judgment, 5 for mixed/borderline cases, "
            "and 6-10 for fact-grounded judgment directly supported by explicit evidence."
        )
    )
    version_transitions: list[VersionTransition] = Field(
        default_factory=list,
        description=(
            "Only the manuscript revision steps relevant to this review point. "
            "For points first raised in v0, this may include v0->v1 and later transitions "
            "if the same locus keeps changing. For points first raised later, only include "
            "subsequent relevant transitions."
        )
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
