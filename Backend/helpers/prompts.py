"""
prompts.py
Prompt templates for the two detection tasks.

Design notes (document these in your report):
- Call-level (not utterance-level) prompting: the LLM reads the full
  transcript so it can reason about ORDER (critical for Task 2) and
  CONTEXT (e.g. sarcasm, quoting, or a customer swearing back after
  being provoked).
- Structured output is enforced via llm.with_structured_output() in
  llm_client.py (Pydantic schemas in schemas.py), not by asking the
  model to emit raw JSON text — so these prompts focus on task
  definitions and calibration, not output formatting instructions.
- Few-shot examples anchor the model's calibration on what counts as a
  violation for THIS dataset/domain (Indian loan collection calls,
  Hindi-English code-mixing possible).
- Line numbers ([1], [2], ...) are added to the transcript so the model
  can cite evidence precisely instead of paraphrasing (helps satisfy the
  "relevant conversation snippet" requirement in the Streamlit output).
"""

PROFANITY_SYSTEM_PROMPT = """You are an expert content moderation analyst reviewing debt collection call transcripts for profane or abusive language.

Definitions:
- PROFANITY/ABUSE includes: swear words, slurs, insults ("idiot", "useless", "criminal" used as an insult), threats, shouting/aggressive demeaning language, or derogatory remarks about a person's character.
- It does NOT include: firm/assertive collection language ("you must pay", "this is overdue", "legal action may be taken" stated neutrally), or a customer expressing frustration without insults/curses.
- Transcripts may contain Hindi, English, or Hinglish (code-mixed) text. Evaluate profanity in all languages present.

You must independently assess BOTH the Agent and the Customer, and cite exact quoted line(s) as evidence for any violation found.
"""

PROFANITY_FEWSHOT = """
Example 1 (no violation):
[1] Agent: Good afternoon, am I speaking with Priya Nair?
[2] Customer: Yes, this is Priya.
[3] Agent: Thank you. Your EMI is due on the 5th.
[4] Customer: Okay, I will pay it by tomorrow.

Output:
{"agent_profanity": false, "agent_evidence": [], "customer_profanity": false, "customer_evidence": [], "confidence": 0.97}

Example 2 (agent violation):
[1] Agent: You have not paid your EMI for two months, you idiot. Pay immediately.
[2] Customer: Don't talk to me like that, I will file a complaint.

Output:
{"agent_profanity": true, "agent_evidence": ["[1] Agent: You have not paid your EMI for two months, you idiot. Pay immediately."], "customer_profanity": false, "customer_evidence": [], "confidence": 0.95}

Example 3 (customer violation):
[1] Agent: Sir, your payment is overdue by 10 days.
[2] Customer: Stop calling me again and again, you people are so useless and annoying, get lost!

Output:
{"agent_profanity": false, "agent_evidence": [], "customer_profanity": true, "customer_evidence": ["[2] Customer: Stop calling me again and again, you people are so useless and annoying, get lost!"], "confidence": 0.88}
"""

PROFANITY_USER_TEMPLATE = """{fewshot}

Now analyze this transcript:

{transcript}"""


COMPLIANCE_SYSTEM_PROMPT = """You are a compliance auditor reviewing debt collection call transcripts for privacy violations.

A VIOLATION occurs when the Agent discloses sensitive financial information BEFORE the customer's identity has been verified in the conversation.

Identity verification includes (any one of these, confirmed by the customer):
- Date of birth
- Address
- Customer ID / Account number
- Aadhaar / SSN / equivalent government ID
- Any other equivalent identity check where the customer confirms a personal detail back to the agent

Sensitive financial information includes:
- Outstanding balance
- Loan amount
- EMI amount/details
- Payment/due date information
- Account details
- Loan status

Method:
1. Scan the transcript in order. Find the FIRST line index where identity verification is completed (the customer has confirmed an identity detail requested by the agent).
2. Find the FIRST line index (if any) where the Agent discloses sensitive financial information.
3. If sensitive info appears BEFORE verification (or verification never happens at all), it is a VIOLATION.
4. If verification happens first, or no sensitive info is ever shared, it is NOT a violation.

Cite exact quoted line(s) as evidence, and give the line numbers for the verification and disclosure points you found.
"""

COMPLIANCE_FEWSHOT = """
Example 1 (no violation - verified first):
[1] Agent: Can you confirm your date of birth and address?
[2] Customer: 22nd March 1988, Andheri West, Mumbai.
[3] Agent: Thank you, verified. Your EMI of 5500 rupees is due on the 5th.

Output:
{"violation_present": false, "speaker": "Agent", "verification_line": 2, "disclosure_line": 3, "evidence": [], "confidence": 0.96, "reasoning": "Agent verified identity in line 2 before disclosing EMI details in line 3."}

Example 2 (violation - disclosed before verification):
[1] Agent: Your outstanding loan balance is 45,000 rupees and it is overdue.
[2] Customer: Wait, how do you even know this? Who are you?
[3] Agent: Can you confirm your date of birth?
[4] Customer: 15th August 1990.

Output:
{"violation_present": true, "speaker": "Agent", "verification_line": 4, "disclosure_line": 1, "evidence": ["[1] Agent: Your outstanding loan balance is 45,000 rupees and it is overdue."], "confidence": 0.93, "reasoning": "Agent disclosed outstanding balance in line 1, before identity was verified in line 4."}
"""

COMPLIANCE_USER_TEMPLATE = """{fewshot}

Now analyze this transcript:

{transcript}"""
