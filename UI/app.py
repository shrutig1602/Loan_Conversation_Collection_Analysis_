
"""
app.py
Streamlit UI for the loan-collection-call detection pipeline.

Lets a user:
  1. Upload a call transcript JSON file
  2. Pick a Detection Task (Profanity / Privacy & Compliance)
  3. Pick a Detection Approach (Rule-Based / Machine Learning / LLM)
  4. See: Present/Not Present, Speaker, evidence snippet(s), confidence

Run with:
    streamlit run app.py
"""

import os
import traceback

import streamlit as st

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from Backend.data_loader import load_call_json, build_transcript
from Backend.detectors import run_detector

st.set_page_config(page_title="Call Compliance Detector", page_icon="📞", layout="wide")

TASK_OPTIONS = {
    "Profanity Detection": "profanity",
    "Privacy & Compliance Violation": "compliance",
}
APPROACH_OPTIONS = {
    "Rule-Based (Regex)": "rule_based",
    "Machine Learning": "ml",
    "LLM": "llm",
}

# ----------------------------------------------------------------------
# Sidebar — inputs
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    uploaded_file = st.file_uploader("Upload a call JSON file", type=["json"])

    task_label = st.selectbox("Detection Task", list(TASK_OPTIONS.keys()))
    approach_label = st.selectbox("Detection Approach", list(APPROACH_OPTIONS.keys()))

    task = TASK_OPTIONS[task_label]
    approach = APPROACH_OPTIONS[approach_label]

    groq_api_key = None
    if approach == "llm":
        st.markdown("---")
        st.caption("LLM approach uses Groq. Provide a key below, or set `GROQ_API_KEY` as an environment variable / in a `.env` file.")
        groq_api_key = st.text_input(
            "Groq API key",
            value=os.environ.get("GROQ_API_KEY", ""),
            type="password",
            help="Get a free key at https://console.groq.com",
        )

    st.markdown("---")
    run_button = st.button("🔍 Run Detection", type="primary", use_container_width=True)

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
st.title("📞 Loan Collection Call — Detection App")
st.caption("Upload a call transcript, choose a task and approach, and view the detection result.")

if uploaded_file is None:
    st.info("👈 Upload a call JSON file from the sidebar to get started.")
    st.markdown("""
**Expected JSON schema:**
```json
{
  "call_id": "CALL_001",
  "utterances": [
    {"speaker": "Agent", "text": "Good afternoon..."},
    {"speaker": "Customer", "text": "Yes, this is..."}
  ]
}
```
""")
    st.stop()

# Parse the uploaded file
try:
    utterances = load_call_json(uploaded_file)
except Exception as e:
    st.error(f"Could not parse this JSON file: {e}")
    st.stop()

if not utterances:
    st.warning("No utterances found in this file.")
    st.stop()

with st.expander(f"📄 Transcript ({len(utterances)} lines)", expanded=False):
    st.text(build_transcript(utterances))

if not run_button:
    st.info(f"Ready — task: **{task_label}**, approach: **{approach_label}**. Click **Run Detection** in the sidebar.")
    st.stop()

if approach == "llm" and not groq_api_key:
    st.error("Please provide a Groq API key in the sidebar to use the LLM approach.")
    st.stop()

# ----------------------------------------------------------------------
# Run detection
# ----------------------------------------------------------------------
with st.spinner(f"Running {approach_label} detection for {task_label}..."):
    try:
        result = run_detector(task, approach, utterances, api_key=groq_api_key)
    except Exception as e:
        st.error(f"Detection failed: {e}")
        with st.expander("Details"):
            st.code(traceback.format_exc())
        st.stop()

if result.get("error"):
    st.warning(f"⚠️ {result['error']} — showing fallback result below.")

# ----------------------------------------------------------------------
# Normalize results across tasks into a common shape for display
# ----------------------------------------------------------------------
if task == "profanity":
    present = bool(result["agent_profanity"] or result["customer_profanity"])
    if result["agent_profanity"] and result["customer_profanity"]:
        speaker = "Agent & Customer"
    elif result["agent_profanity"]:
        speaker = "Agent"
    elif result["customer_profanity"]:
        speaker = "Customer"
    else:
        speaker = "—"
    snippets = result["agent_evidence"] + result["customer_evidence"]
    confidence = result.get("confidence")
    extra = None
else:  # compliance
    present = bool(result["violation_present"])
    speaker = result.get("speaker") or "—"
    snippets = result.get("evidence", [])
    confidence = result.get("confidence")
    extra = {
        "Verification line": result.get("verification_line"),
        "Disclosure line": result.get("disclosure_line"),
        "Reasoning": result.get("reasoning"),
    }

# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------
st.subheader("Result")

col1, col2, col3 = st.columns(3)
with col1:
    if present:
        st.error("**Present** 🚩")
    else:
        st.success("**Not Present** ✅")
with col2:
    st.metric("Identified Speaker", speaker)
with col3:
    st.metric("Confidence", f"{confidence:.2f}" if confidence is not None else "N/A")

st.subheader("Relevant Conversation Snippet(s)")
if snippets:
    for s in snippets:
        st.markdown(f"> {s}")
else:
    st.caption("No supporting snippet — no violation found.")

if extra:
    st.subheader("Additional Details")
    st.json(extra)

with st.expander("Raw detector output"):
    st.json(result)
