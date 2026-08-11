
from typing import Dict, List,Optional
from Backend.data_loader import build_transcript
from Backend.helpers.llm_client import call_llm
from Backend.schema.schemas import ProfanityResult, ComplianceResult
from Backend.helpers.prompts import (
    PROFANITY_SYSTEM_PROMPT,
    PROFANITY_FEWSHOT,
    PROFANITY_USER_TEMPLATE,
    COMPLIANCE_SYSTEM_PROMPT,
    COMPLIANCE_FEWSHOT,
    COMPLIANCE_USER_TEMPLATE,
)

# Fallback result shapes, used when the LLM call fails after retries
PROFANITY_FALLBACK = {
    "agent_profanity": False,
    "agent_evidence": [],
    "customer_profanity": False,
    "customer_evidence": [],
    "confidence": 0.0,
    "error": "LLM call failed after retries",
}

COMPLIANCE_FALLBACK = {
    "violation_present": False,
    "speaker": None,
    "verification_line": None,
    "disclosure_line": None,
    "evidence": [],
    "confidence": 0.0,
    "reasoning": "",
    "error": "LLM call failed after retries",
}



# --------------------------------------------------------------------
# LLM approach
# --------------------------------------------------------------------

def detect_profanity_llm(utterances: List[Dict], api_key: Optional[str] = None) -> Dict:
    """Run LLM-based profanity detection on a single call's utterances."""
    transcript = build_transcript(utterances)
    user_prompt = PROFANITY_USER_TEMPLATE.format(
        fewshot=PROFANITY_FEWSHOT, transcript=transcript
    )
    try:
        result = call_llm(PROFANITY_SYSTEM_PROMPT, user_prompt, ProfanityResult, api_key=api_key)
    except Exception as e:
        fallback = dict(PROFANITY_FALLBACK)
        fallback["error"] = str(e)
        return fallback
    return result.model_dump() if result is not None else PROFANITY_FALLBACK


def detect_compliance_llm(utterances: List[Dict], api_key: Optional[str] = None) -> Dict:
    """Run LLM-based compliance violation detection on a single call's utterances."""
    transcript = build_transcript(utterances)
    user_prompt = COMPLIANCE_USER_TEMPLATE.format(
        fewshot=COMPLIANCE_FEWSHOT, transcript=transcript
    )
    try:
        result = call_llm(COMPLIANCE_SYSTEM_PROMPT, user_prompt, ComplianceResult, api_key=api_key)
    except Exception as e:
        fallback = dict(COMPLIANCE_FALLBACK)
        fallback["error"] = str(e)
        return fallback
    return result.model_dump() if result is not None else COMPLIANCE_FALLBACK


