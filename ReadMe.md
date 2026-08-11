# 📞 Call Compliance Detector

A Streamlit app that analyzes loan-collection call transcripts for two things:

1. **Profanity Detection** — did the Agent or Customer use abusive language?
2. **Privacy & Compliance Violation** — did the Agent disclose sensitive financial
   information (EMI amount, balance, loan status, etc.) *before* verifying the
   customer's identity?

Each task can be run using three different detection approaches, so you can
compare cost, speed, and accuracy trade-offs side by side.

---

## How it works

For each task, you can choose one of three approaches:

| Approach | Method | Notes |
|---|---|---|
| **Rule-Based** | Regex keyword matching | Fast, free, fully deterministic. Includes English profanity + common Hinglish/Hindi transliterations (e.g. `bewakoof`, `chutiya`). For compliance, verification only counts once the *customer* confirms a detail — not just when the agent asks. |
| **Machine Learning** | Pretrained classifiers | Profanity: linear SVM (`alt-profanity-check`). Compliance: zero-shot classification (`facebook/bart-large-mnli`) against verification / disclosure / general-conversation labels. |
| **LLM** | `openai/gpt-oss-120b` via Groq | Understands context, sarcasm, and code-mixed language. Returns structured output (Pydantic schema) including a `reasoning` field explaining the verdict. Requires a Groq API key. |

All three approaches return a common result shape so they're directly
comparable in the UI and in the evaluation script.

---

## Project structure

```
.
├── app.py                     # Streamlit UI
├── data_loader.py              # Parses call JSON, builds transcripts, timing stats
├── detectors.py                # Dispatches task+approach to the right detector
├── rule_based_detectors.py     # Regex-based profanity & compliance detectors
├── ml_detectors.py             # Pretrained ML classifiers
├── llm_based_detectors.py      # LLM-based detectors
├── llm_client.py                # Groq client wrapper with retries + structured output
├── schemas.py                   # Pydantic schemas for LLM outputs
├── prompts.py                   # System/user prompts + few-shot examples for the LLM
├── eval.py                      # Evaluation script (all approaches vs. ground truth)
├── ground_truth.example.json    # Example labeling schema for eval.py
└── requirements_eval.txt        # Extra deps needed only for evaluation (sklearn, ragas)
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
# for running eval.py as well:
pip install -r requirements_eval.txt
```

### 2. Set your Groq API key (only needed for the LLM approach)
Get a free key at https://console.groq.com, then either:

- Add it to a `.env` file in the project root:
  ```
  GROQ_API_KEY=your_key_here
  ```
- Or export it as an environment variable:
  ```bash
  export GROQ_API_KEY=your_key_here
  ```
- Or paste it directly into the sidebar when running the app.

### 3. Run the app
```bash
streamlit run app.py
```

---

## Input format

Upload a call transcript as JSON. Expected schema:

```json
{
  "call_id": "CALL_0002",
  "utterances": [
    { "speaker": "Agent",    "text": "Hi, is this Mr. Karan?", "stime": 0.9, "etime": 5.2 },
    { "speaker": "Customer", "text": "Yes.",                    "stime": 6.6, "etime": 9.4 }
  ]
}
```

- `stime` / `etime` are optional — if present, the app computes talk-time
  share, pauses, and words-per-second.
- The loader is flexible about key names: `utterances`, `conversation`,
  `transcript`, or `messages` are all accepted for the list, and
  `speaker`/`role`/`sender` and `text`/`utterance`/`message`/`content` are
  all accepted per line.

---

## Using the app

1. Upload a call JSON from the sidebar.
2. Choose a **Detection Task** (Profanity or Compliance).
3. Choose a **Detection Approach** (Rule-Based, ML, or LLM).
4. Click **Run Detection**.
5. Review:
   - Whether the issue is **Present**
   - Which **speaker** was responsible
   - **Confidence** score
   - The relevant **conversation snippet(s)** as evidence
   - For compliance: the verification/disclosure line numbers and the
     model's reasoning
   - Raw detector output, if you want to inspect everything

---

## Evaluating & comparing approaches

`eval.py` runs all three approaches against a hand-labeled ground truth set
and produces a comparison report.

### 1. Label some calls
Create `ground_truth.json` (see `ground_truth.example.json` for the format):

```json
{
  "profanity": {
    "CALL_0002": { "agent_profanity": false, "customer_profanity": true }
  },
  "compliance": {
    "CALL_0002": { "violation_present": false, "disclosure_line": 5, "verification_line": 4 }
  }
}
```

Put the labeled call files in a folder, e.g. `calls/CALL_0002.json`
(filename must match the `call_id` key in ground_truth.json).

Aim for at least 20–30 labeled calls with a mix of violations/no-violations
and profane/clean examples — too few or too one-sided a sample makes
precision/recall meaningless.

### 2. Run the evaluation
```bash
python eval.py \
  --calls_dir ./calls \
  --ground_truth ./ground_truth.json \
  --groq_api_key $GROQ_API_KEY \
  --with_ragas
```

### 3. Review the output (in `./eval_output/`)
- **`report.md`** — accuracy / precision / recall / F1 + confusion matrix
  for every task × approach combination, plus RAGAS faithfulness scores
  for the LLM's compliance reasoning (is it actually grounded in the
  transcript, or hallucinated?).
- **`comparison_matrix.csv`** — same metrics, machine-readable.
- **`report_raw.csv`** — every individual prediction vs. ground truth, for
  manual error analysis.

---

## Notes & known trade-offs

- **Rule-based** is fastest and fully transparent, but only catches what's
  explicitly in its keyword lists.
- **ML (zero-shot / pretrained SVM)** generalizes better than fixed regex
  for standard English, but wasn't trained on this domain's Hinglish
  code-mixing, so it may under-perform rule-based on profanity here.
- **LLM** handles context and code-mixed language best, but costs
  per-token, adds latency, and depends on external API availability
  (falls back to a default "not present" result after 3 failed retries).

Run `eval.py` on your own labeled sample before deciding which approach to
use in production — the trade-offs above are architectural expectations,
not guarantees.
