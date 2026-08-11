"""
schemas.py
Pydantic output schemas for the two detection tasks. Passed to
llm.with_structured_output() so the model's response is validated and
parsed automatically — no manual JSON parsing needed.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class ProfanityResult(BaseModel):
    agent_profanity: bool = Field(description="True if the Agent used profane/abusive language")
    agent_evidence: List[str] = Field(default_factory=list, description="Exact quoted line(s) showing agent profanity, empty if none")
    customer_profanity: bool = Field(description="True if the Customer used profane/abusive language")
    customer_evidence: List[str] = Field(default_factory=list, description="Exact quoted line(s) showing customer profanity, empty if none")
    confidence: float = Field(description="Overall confidence in this judgment, 0 to 1")


class ComplianceResult(BaseModel):
    violation_present: bool = Field(description="True if sensitive info was disclosed before identity verification")
    speaker: Optional[str] = Field(default=None, description="Who committed the violation, typically 'Agent', or null if none")
    verification_line: Optional[int] = Field(default=None, description="Line number where identity verification completed, null if never verified")
    disclosure_line: Optional[int] = Field(default=None, description="Line number where sensitive info was first disclosed, null if none")
    evidence: List[str] = Field(default_factory=list, description="Exact quoted line(s) relevant to the violation")
    confidence: float = Field(description="Overall confidence in this judgment, 0 to 1")
    reasoning: str = Field(description="One sentence explanation of the decision")