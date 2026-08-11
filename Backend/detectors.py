


"""
detectors.py
High-level detection functions for both tasks, for all three approaches
(Rule-Based, ML, LLM). 
"""

from typing import Dict, List, Optional

from Backend.detectors_type.rule_based_detectors import (
    detect_profanity_rule_based,
    detect_compliance_rule_based,
)
from Backend.detectors_type.ml_based_detectors import (
    detect_profanity_ml,
    detect_compliance_ml,
)

from Backend.detectors_type.llm_based_detectors import(
    detect_profanity_llm,
    detect_compliance_llm,
)



# --------------------------------------------------------------------
# Unified dispatch used by the Streamlit app
# --------------------------------------------------------------------

def run_detector(task: str, approach: str, utterances: List[Dict], api_key: Optional[str] = None) -> Dict:
    """
    task:     "profanity" | "compliance"
    approach: "rule_based" | "ml" | "llm"
    """
    if task == "profanity":
        if approach == "rule_based":
            return detect_profanity_rule_based(utterances)
        if approach == "ml":
            return detect_profanity_ml(utterances)
        if approach == "llm":
            return detect_profanity_llm(utterances, api_key=api_key)
    elif task == "compliance":
        if approach == "rule_based":
            return detect_compliance_rule_based(utterances)
        if approach == "ml":
            return detect_compliance_ml(utterances)
        if approach == "llm":
            return detect_compliance_llm(utterances, api_key=api_key)

    raise ValueError(f"Unknown task/approach combination: {task}/{approach}")
