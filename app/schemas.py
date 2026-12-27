"""Unified Pydantic v2 schemas shared across LangChain, MongoDB validation, and JSONL SFT."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

LanguageCode = Literal["en", "hi", "hinglish"]
ApplianceType = Literal[
    "ac", "washing_machine", "refrigerator", "microwave", "geyser", "other"
]
SlotId = Literal["09:00-11:00", "11:00-13:00", "14:00-16:00", "16:00-18:00"]
IntentUpdate = Literal[
    "confirm",
    "cancel",
    "reschedule",
    "opt_out",
    "safety_emergency",
    "faq_question",
    "none",
]
UrgencyLevel = Literal["critical", "high", "normal"]
HandoffPriority = Literal["P0_SAFETY", "P1_URGENT", "P2_STANDARD"]
DecisionAction = Literal[
    "keep_confirmed",
    "assign_new_slot",
    "cancel_and_free_slot",
    "fill_from_waitlist",
    "offer_alternatives",
    "hold_pending_retry",
    "escalate_human",
    "dnd_suppress",
]


class ExtractedVisitDetails(BaseModel):
    """Structured output contract for the Detail Agent (also validated against JSONL)."""

    language: LanguageCode = Field(
        description="Detected language of the customer reply: en, hi (Devanagari), or hinglish."
    )
    appliance_type: ApplianceType | None = Field(
        default=None,
        description="Appliance mentioned or implied in the conversation.",
    )
    problem_description: str | None = Field(
        default=None,
        description="Concise English summary of the appliance issue.",
    )
    problem_raw: str | None = Field(
        default=None,
        description="Short excerpt of customer phrasing describing the issue.",
    )
    address_landmark: str | None = Field(
        default=None,
        description="Nearby landmark or address hint if provided.",
    )
    preferred_time_raw: str | None = Field(
        default=None,
        description="Customer's raw time preference phrase (e.g., 'after lunch, maybe').",
    )
    preferred_slot_id: SlotId | None = Field(
        default=None,
        description=(
            "Exact slot ONLY when unambiguous (09:00-11:00, 11:00-13:00, 14:00-16:00, "
            "or 16:00-18:00). Must be null if vague (e.g., 'after lunch, maybe')."
        ),
    )
    slot_is_ambiguous: bool = Field(
        default=False,
        description="True when customer gave a vague/hedged window rather than a clear slot.",
    )
    intent_update: IntentUpdate = Field(
        default="none",
        description=(
            "Effective intent from the latest reply. Detect contradictions such as "
            "pressing 1 then saying 'I will not be home' -> 'cancel'."
        ),
    )
    urgency: UrgencyLevel = Field(
        default="normal",
        description="critical for burning smell/smoke/sparks/shock; high for urgent disruption.",
    )
    safety_hazards: list[str] = Field(
        default_factory=list,
        description="List of detected safety hazard tags, e.g., ['burning_smell'].",
    )
    faq_question: str | None = Field(
        default=None,
        description="Customer's explicit question about pricing, warranty, visiting fee, etc.",
    )
    extraction_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0–1.0); lower when details are vague or incomplete.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Subset of ['problem_description', 'address_landmark', 'preferred_slot_id'].",
    )
    needs_human_review: bool = Field(
        default=False,
        description="True if urgent hazard, DND opt-out, unresolved ambiguity, or pricing question.",
    )
    followup_question: str | None = Field(
        default=None,
        description="One concise clarifying question in the customer's language if needed.",
    )


    @field_validator("safety_hazards", "missing_fields", mode="before")
    @classmethod
    def _none_to_empty_list(cls, value: object) -> object:
        return [] if value is None else value


class RagAnswer(BaseModel):
    """Grounded FAQ/price-list response; supported MUST be false if fact is absent."""

    supported: bool = Field(
        description=(
            "True ONLY if the exact requested answer is explicitly stated in the retrieved "
            "FAQ/price-list snippets. Must be false for diagnosis-dependent repair costs."
        )
    )
    answer: str = Field(
        description="Polite, concise customer-facing answer strictly grounded in retrieved docs."
    )
    cited_sections: list[str] = Field(
        default_factory=list,
        description="Section headers/sources used to ground the answer.",
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    escalate_reason: str | None = Field(
        default=None,
        description="One-line reason for human escalation when supported is false.",
    )


    @field_validator("cited_sections", mode="before")
    @classmethod
    def _none_to_empty_citations(cls, value: object) -> object:
        return [] if value is None else value


class DecisionCandidate(BaseModel):
    """Explains why a technician/slot pair was selected or rejected."""

    technician_id: str
    technician_name: str
    slot_id: str
    outcome: Literal["selected", "rejected"]
    reason: str


class ScheduleDecision(BaseModel):
    """Structured output persisted by the Decision Agent."""

    action: DecisionAction
    visit_id: str
    assigned_technician_id: str | None = None
    assigned_slot_id: str | None = None
    backfilled_waitlist_id: str | None = None
    backfilled_customer_name: str | None = None
    offered_alternatives: list[str] = Field(default_factory=list)
    needs_human: bool = False
    handoff_priority: HandoffPriority | None = None
    one_line_reason: str
    decision_trace: list[DecisionCandidate] = Field(default_factory=list)


class DecisionReasonText(BaseModel):
    """Optional concise natural-language phrasing helper for Groq rationale polish."""

    one_line_reason: str = Field(
        description="Crisp single sentence (<= 160 chars) stating the action and exact justification."
    )
