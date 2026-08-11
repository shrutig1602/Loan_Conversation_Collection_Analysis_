

"""
ml_detectors.py
"Machine Learning" baseline using PRETRAINED models — no training,
no labeled data required at runtime.

"""

from typing import Dict, List

from profanity_check import predict, predict_prob
from transformers import pipeline

# --------------------------------------------------------------------
# Task 1: profanity (pretrained linear SVM via alt-profanity-check)
# --------------------------------------------------------------------

def detect_profanity_ml(utterances: List[Dict]) -> Dict:
    """
    Runs the pretrained profanity classifier on every utterance and
    aggregates to call-level per-speaker flags with evidence + an
    overall confidence score (kept as a single `confidence` field to
    match the original interface).
    """
    texts = [u["text"] for u in utterances if u["text"].strip()]
    idx_map = [i for i, u in enumerate(utterances, start=1) if u["text"].strip()]

    if not texts:
        return {
            "agent_profanity": False,
            "agent_evidence": [],
            "customer_profanity": False,
            "customer_evidence": [],
            "confidence": 0.0,
        }

    preds = predict(texts)        # 0/1 per utterance
    probs = predict_prob(texts)   # P(profane) per utterance

    agent_evidence, customer_evidence = [], []
    confidences = []

    for i, u, pred, prob in zip(idx_map, utterances, preds, probs):
        u = utterances[i - 1]
        if pred == 1:
            confidences.append(float(prob))
            line = f"[{i}] {u['speaker']}: {u['text']}"
            if u["speaker"].lower() == "agent":
                agent_evidence.append(line)
            else:
                customer_evidence.append(line)

    overall_conf = sum(confidences) / len(confidences) if confidences else 0.9

    return {
        "agent_profanity": bool(agent_evidence),
        "agent_evidence": agent_evidence,
        "customer_profanity": bool(customer_evidence),
        "customer_evidence": customer_evidence,
        "confidence": round(overall_conf, 3),
    }


# --------------------------------------------------------------------
# Task 2: compliance (pretrained zero-shot via facebook/bart-large-mnli)
# --------------------------------------------------------------------

MODEL_NAME = "facebook/bart-large-mnli"
CANDIDATE_LABELS = [
    "identity verification",
    "sensitive financial information disclosure",
    "general conversation",
]
CONFIDENCE_THRESHOLD = 0.5  # minimum score to accept a label as a positive match

_classifier = None


def _load_classifier():
    global _classifier
    if _classifier is None:
        _classifier = pipeline("zero-shot-classification", model=MODEL_NAME)
    return _classifier


def _classify_utterances(texts: List[str]):
    """Returns a list of (top_label, top_score) per utterance."""
    clf = _load_classifier()
    results = clf(texts, CANDIDATE_LABELS, multi_label=False)
  
    if isinstance(results, dict):
        results = [results]
    return [(r["labels"][0], r["scores"][0]) for r in results]


def detect_compliance_ml(utterances: List[Dict]) -> Dict:
    """
    Classifies every utterance via zero-shot, finds the first
    verification utterance and first disclosure utterance, and applies
    the same ordering rule used by the rule-based detector: a violation
    occurs if a disclosure happens before verification (or verification
    never happens).
    """
    texts = [u["text"] for u in utterances]
    if not texts:
        return {
            "violation_present": False,
            "speaker": None,
            "verification_line": None,
            "disclosure_line": None,
            "evidence": [],
            "confidence": 0.0,
            "reasoning": "No utterances to evaluate.",
        }

    classifications = _classify_utterances(texts)

    first_verification_idx = None
    first_disclosure_idx = None
    verification_score = 0.0
    disclosure_score = 0.0

    for i, (label, score) in enumerate(classifications):
        if score < CONFIDENCE_THRESHOLD:
            continue
        if label == "identity verification" and first_verification_idx is None:
            first_verification_idx = i
            verification_score = score
        elif (
            label == "sensitive financial information disclosure"
            and first_disclosure_idx is None
        ):
            first_disclosure_idx = i
            disclosure_score = score

    violation = first_disclosure_idx is not None and (
        first_verification_idx is None or first_disclosure_idx < first_verification_idx
    )

    evidence = []
    conf_scores = []
    if first_disclosure_idx is not None:
        u = utterances[first_disclosure_idx]
        evidence.append(f"[{first_disclosure_idx + 1}] {u['speaker']}: {u['text']}")
        conf_scores.append(disclosure_score)
    if first_verification_idx is not None:
        v = utterances[first_verification_idx]
        evidence.append(f"[{first_verification_idx + 1}] {v['speaker']}: {v['text']}")
        conf_scores.append(verification_score)

    overall_conf = sum(conf_scores) / len(conf_scores) if conf_scores else 0.7

    return {
        "violation_present": violation,
        "speaker": "Agent" if violation else None,
        "verification_line": (
            first_verification_idx + 1 if first_verification_idx is not None else None
        ),
        "disclosure_line": (
            first_disclosure_idx + 1 if first_disclosure_idx is not None else None
        ),
        "evidence": evidence,
        "confidence": round(float(overall_conf), 3),
        "reasoning": (
            "Zero-shot classifier flagged a financial-disclosure line before any "
            "verification line (or no verification line at all)."
            if violation
            else "Zero-shot classifier found verification before disclosure, or no "
            "disclosure at all."
        ),
    }

