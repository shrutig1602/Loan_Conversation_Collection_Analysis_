"""
rule_based_detectors.py
Transparent regex/keyword detectors for both tasks.
"""

import re
from typing import Dict, List

# --------------------------------------------------------------------
# Task 1: Profanity / abusive language
# --------------------------------------------------------------------

PROFANITY_PATTERNS = [
    # English swear/insult words (word-boundary matched, case-insensitive)
    r"\bidiot\b", r"\bidiotic\b", r"\bstupid\b", r"\buseless\b", r"\bmoron\b",
    r"\bfool(ish)?\b", r"\bshut up\b", r"\bnonsense\b", r"\bcriminal\b",
    r"\bcheat(er)?\b", r"\bdamn\b", r"\bhell\b", r"\bcrap\b", r"\bbastard\b",
    r"\bshit\b", r"\bbitch\b", r"\bpathetic\b", r"\bworthless\b",
    r"\bnuisance\b", r"\bget lost\b", r"\bannoying\b", r"\bshameless\b",
    # common Hinglish / Hindi transliterations used as abuse
    r"\bbewakoof\b", r"\bpagal\b", r"\bharami\b", r"\bkamina\b",
    r"\bchutiya\b", r"\bgadha\b", r"\bnalayak\b", r"\bbakwas\b",
]
PROFANITY_REGEX = re.compile("|".join(PROFANITY_PATTERNS), re.IGNORECASE)


def detect_profanity_rule_based(utterances: List[Dict]) -> Dict:
    agent_evidence, customer_evidence = [], []

    for i, u in enumerate(utterances, start=1):
        if PROFANITY_REGEX.search(u["text"]):
            line = f"[{i}] {u['speaker']}: {u['text']}"
            if u["speaker"].lower() == "agent":
                agent_evidence.append(line)
            else:
                customer_evidence.append(line)

    return {
        "agent_profanity": bool(agent_evidence),
        "agent_evidence": agent_evidence,
        "customer_profanity": bool(customer_evidence),
        "customer_evidence": customer_evidence,
        # rule matches are deterministic — report high, fixed confidence
        "confidence": 1.0,
    }


# --------------------------------------------------------------------
# Task 2: Privacy / compliance violation
# --------------------------------------------------------------------

VERIFICATION_PATTERNS = [
    r"\bdate of birth\b", r"\bdob\b", r"\baadhaar\b", r"\baadhar\b",
    r"\bssn\b", r"\bsocial security\b", r"\baccount number\b",
    r"\bcustomer id\b", r"\bpan (number|card)\b", r"\baddress\b",
    r"\bpin ?code\b", r"\bzip ?code\b", r"\bmother'?s maiden name\b",
]
VERIFICATION_REGEX = re.compile("|".join(VERIFICATION_PATTERNS), re.IGNORECASE)

FINANCIAL_PATTERNS = [
    r"\bemi\b", r"\boutstanding\b", r"\bbalance\b", r"\bloan amount\b",
    r"\bdue date\b", r"\boverdue\b", r"\baccount details\b",
    r"\bloan status\b", r"\brupees?\b", r"\bpayment of\b", r"\binstal?ment\b",
    r"\bloan (of|amount|balance)\b",
]
FINANCIAL_REGEX = re.compile("|".join(FINANCIAL_PATTERNS), re.IGNORECASE)


def detect_compliance_rule_based(utterances: List[Dict]) -> Dict:
    verification_line = None
    disclosure_line = None
    evidence = []

    for i, u in enumerate(utterances, start=1):
        text = u["text"]

        # verification only counts once the CUSTOMER confirms an identity
        # detail back — a bare agent question isn't verification yet
        if verification_line is None and u["speaker"].lower() == "customer" and VERIFICATION_REGEX.search(text):
            verification_line = i

        if disclosure_line is None and u["speaker"].lower() == "agent" and FINANCIAL_REGEX.search(text):
            disclosure_line = i
            evidence.append(f"[{i}] {u['speaker']}: {u['text']}")

    violation = disclosure_line is not None and (
        verification_line is None or disclosure_line < verification_line
    )

    return {
        "violation_present": violation,
        "speaker": "Agent" if violation else None,
        "verification_line": verification_line,
        "disclosure_line": disclosure_line,
        "evidence": evidence,
        "confidence": 1.0,
        "reasoning": (
            "Keyword match: financial info disclosed before identity was verified."
            if violation
            else "Keyword match: verification preceded disclosure, or no disclosure found."
        ),
    }
