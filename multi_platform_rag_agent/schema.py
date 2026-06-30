import operator
from typing import Annotated, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

# --- Data Models for Structured Output ---


class RequestTypeOutput(BaseModel):
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"] = Field(
        description="The classified request type"
    )


class SubjectRelevanceOutput(BaseModel):
    relevance: Literal["relevant", "partial", "noisy", "irrelevant", "blank"] = Field(
        description="The classified subject relevance"
    )


class ProductAreaOutput(BaseModel):
    product_area: str = Field(description="The classified product area")


class UrgencyRiskOutput(BaseModel):
    urgency: int = Field(ge=0, le=3, description="Urgency score (0-3)")
    risk: int = Field(ge=0, le=3, description="Risk score (0-3)")


class SearchQueryOutput(BaseModel):
    keywords: List[str] = Field(description="List of search keywords")


class RelevanceCheckOutput(BaseModel):
    is_relevant: bool = Field(description="Whether the snippet is relevant")


class CompanyExtractionOutput(BaseModel):
    context_type: Literal["specific", "generic", "cross-domain"] = Field(
        description="Type of company context"
    )
    company_names: List[str] = Field(description="Extracted company names")


class TriageResponse(BaseModel):
    response: str = Field(description="The user-facing response")
    status: Literal["replied", "escalated"] = Field(description="Final status")
    justification: str = Field(description="Reasoning for the triage decision")


# --- Graph State ---


class GraphState(TypedDict):
    issue: str
    subject: str
    company: Optional[str]

    product_area: str
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
    subject_relevance: Literal["relevant", "partial", "noisy", "irrelevant", "blank"]

    urgency_score: int
    risk_score: int

    company_type: Literal["specific", "generic", "cross-domain"]
    related_companies: List[str]
    related_docs: Annotated[List[str], operator.add]
    # search_queries: List[str]
    grep_terms: List[str]

    response_status: Literal["replied", "escalated"]
    response: str
    response_justification: str
