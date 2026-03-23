"""
Pydantic schemas for the peer review analysis output.
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Literal types
# ---------------------------------------------------------------------------

PointType = Literal[
    "novelty/significance",               # strength/weakness of contribution novelty or impact
    "claim-evidence support",             # whether specific claims are backed by specific evidence
    "methodological soundness",           # quality and correctness of the methodology
    "experimental adequacy",              # sufficiency and rigor of experiments
    "baseline coverage",                  # presence/absence of relevant baselines
    "ablation coverage",                  # presence/absence of ablation studies
    "statistical/reporting quality",      # rigour of statistical analysis and reporting
    "reproducibility/implementation detail",  # clarity of implementation for replication
    "writing/organization",               # prose quality, structure, and paper flow
    "figure/table presentation",          # quality and clarity of figures and tables
    "conclusion/generalization scope",    # whether conclusions are appropriately scoped to the study
    "limitation/scope",                   # acknowledgement and discussion of limitations
    "citation/related work",              # coverage and accuracy of related work
    "dataset/evaluation protocol",        # suitability of datasets and evaluation setup
]

TargetScope = Literal[
    "paragraph",
    "section",
    "figure",
    "table",
    "whole_paper",
]

ClaimedActionType = Literal[
    "added_experiment",
    "added_baseline",
    "added_ablation",
    "added_detail",
    "toned_down_claim",
    "revised_text",
    "revised_figure",
    "clarified",
    "disagreed",
    "no_change",
]

ResolutionLabel = Literal[
    "resolved",
    "partially_resolved",
    "unresolved",
    "unverifiable",
]


# ---------------------------------------------------------------------------
# Core record
# ---------------------------------------------------------------------------

class ReviewPoint(BaseModel):
    version: str = Field(
        description=(
            "Review round in which this point was raised. "
            "Use 'v0' for the first round, 'v1' for the second, etc."
        )
    )
    reviewer: str = Field(
        description="Reviewer identifier, e.g. 'R1', 'R2', 'R3'."
    )
    is_pro: bool = Field(
        description=(
            "True if this point is positive feedback (praise). "
            "False if it is a concern or criticism."
        )
    )
    severity: Optional[Literal["major", "minor"]] = Field(
        default=None,
        description=(
            "Severity of the concern. "
            "'minor' only when the reviewer explicitly labels it minor. "
            "Always null when is_pro is True."
        ),
    )
    point_text: str = Field(
        description=(
            "Verbatim or faithfully paraphrased text of the concern or positive point "
            "as written by the reviewer."
        )
    )
    point_text_block_ids: list[str] = Field(
        description=(
            "Block IDs from the PEER REVIEW FILE where this reviewer point appears "
            "(format: s41467-..._r__NNN). Cite the exact block(s) containing the comment."
        )
    )
    point_type: PointType = Field(
        description=(
            "The aspect of the paper this point is about. "
            "Applies equally to praise and criticism — the severity field distinguishes them."
        )
    )
    target_scope: TargetScope = Field(
        description="Granularity of the paper targeted by this concern."
    )
    evidence_for_concern: list[str] = Field(
        description=(
            "Block IDs from the PAPER file (s41467-...__NNN) that are the direct subject "
            "of this point. Search the paper blocks carefully: match figure numbers, "
            "equation numbers, section names, or keywords mentioned by the reviewer."
        )
    )
    author_response_text: Optional[str] = Field(
        default=None,
        description=(
            "The authors' rebuttal text that directly addresses this specific point. "
            "null if no response exists."
        ),
    )
    author_response_block_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Block IDs from the PEER REVIEW FILE (s41467-..._r__NNN) where the "
            "authors' response to this specific point appears."
        ),
    )
    claimed_action_type: Optional[ClaimedActionType] = Field(
        default=None,
        description=(
            "The type of action the authors claimed to take in their response. "
            "null if there is no response."
        ),
    )
    evidence_for_response: list[str] = Field(
        default_factory=list,
        description=(
            "Block IDs from the FINAL PAPER (s41467-...__NNN) where the authors' "
            "claimed changes can be verified."
        ),
    )
    resolution: Optional[str] = Field(
        default=None,
        description=(
            "1-2 sentence description of how (or whether) the concern was addressed, "
            "based on the final paper content and any later reviewer reactions."
        ),
    )
    resolution_label: ResolutionLabel = Field(
        description=(
            "Classification of how well the concern was resolved. "
            "See the system prompt for the full decision logic."
        )
    )
    evidence_for_label: list[str] = Field(
        description=(
            "Block IDs (from PAPER or PEER REVIEW FILE) that justify the resolution_label. "
            "This field MUST be populated — use paper blocks showing the change was made, "
            "and/or peer review blocks from a later round showing reviewer satisfaction "
            "or continued dissatisfaction. Only leave empty for 'unverifiable' with no "
            "traceable signal at all."
        )
    )
    label_confidence: int = Field(
        ge=1,
        le=10,
        description=(
            "How confident the model is in the resolution_label. "
            "1 = completely unsure, 10 = certain."
        ),
    )


# ---------------------------------------------------------------------------
# Top-level output
# ---------------------------------------------------------------------------

class PaperReviewAnalysis(BaseModel):
    paper_id: str = Field(description="Directory name of the paper, e.g. 's41467-025-56200-6'.")
    review_points: list[ReviewPoint] = Field(
        description="All review points extracted, ordered by version then reviewer."
    )
