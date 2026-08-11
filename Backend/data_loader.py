"""
data_loader.py
Loads call transcripts from JSON and builds line-numbered transcript
strings, while extracting timing and conversational dynamics features.

Expected JSON schema:
{
  "call_id": "CALL_001",
  "utterances": [
      {
        "speaker": "Agent",
        "text": "Good afternoon...",
        "stime": 1.1,
        "etime": 3.9
      },
      ...
  ]
}
"""

import json
from pathlib import Path
from typing import Dict, List, Union

UTTERANCE_LIST_KEYS = ["utterances", "conversation", "transcript", "messages"]
SPEAKER_KEYS = ["speaker", "role", "sender"]
TEXT_KEYS = ["text", "utterance", "message", "content"]


def _first_present(d: Dict, keys: List[str], default=None):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def load_call_json(source: Union[str, Path, dict, object]) -> List[Dict]:
    """
    Loads call transcript JSON and normalizes utterances.
    Extracts timing features if 'stime' and 'etime' are present.
    """
    if isinstance(source, dict):
        data = source
    elif isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raw = source.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)

    raw_list = None
    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict):
        for key in UTTERANCE_LIST_KEYS:
            if key in data:
                raw_list = data[key]
                break

    if raw_list is None:
        raise ValueError(
            "Could not find a list of utterances in this JSON file. "
            f"Expected a top-level array, or one of these keys: {UTTERANCE_LIST_KEYS}."
        )

    normalized = []
    prev_etime = None

    for item in raw_list:
        speaker = str(_first_present(item, SPEAKER_KEYS, default="Unknown")).strip()
        text = str(_first_present(item, TEXT_KEYS, default="")).strip()

        # Timing & Feature Extraction
        stime = item.get("stime")
        etime = item.get("etime")

        duration = None
        pause_before = None
        words_per_sec = None

        if stime is not None and etime is not None:
            stime = float(stime)
            etime = float(etime)
            duration = round(etime - stime, 2)

            if prev_etime is not None:
                pause_before = round(stime - prev_etime, 2)
            else:
                pause_before = 0.0

            words = len(text.split())
            words_per_sec = round(words / duration, 2) if duration > 0 else 0.0

            prev_etime = etime

        record = {
            "speaker": speaker,
            "text": text,
            "stime": stime,
            "etime": etime,
            "duration": duration,
            "pause_before": pause_before,
            "words_per_sec": words_per_sec,
        }
        normalized.append(record)

    return normalized


def build_transcript(utterances: List[Dict], include_timestamps: bool = False) -> str:
    """
    Builds a line-numbered transcript string.
    Optionally formats with timestamps: '[1] [1.1s - 3.9s] Agent: ...'
    """
    lines = []
    for i, u in enumerate(utterances, start=1):
        if include_timestamps and u.get("stime") is not None and u.get("etime") is not None:
            lines.append(f"[{i}] [{u['stime']}s - {u['etime']}s] {u['speaker']}: {u['text']}")
        else:
            lines.append(f"[{i}] {u['speaker']}: {u['text']}")
    return "\n".join(lines)


def get_call_summary_stats(utterances: List[Dict]) -> Dict:
    """Computes call-level EDA metrics (durations, talk ratios, silences)."""
    valid_timing = [u for u in utterances if u.get("duration") is not None]

    if not valid_timing:
        return {"error": "No timing data present in transcript"}

    total_call_time = valid_timing[-1]["etime"] - valid_timing[0]["stime"]
    agent_duration = sum(u["duration"] for u in valid_timing if u["speaker"].lower() == "agent")
    customer_duration = sum(u["duration"] for u in valid_timing if u["speaker"].lower() == "customer")
    total_pauses = sum(u["pause_before"] for u in valid_timing if u["pause_before"] > 0)

    return {
        "total_call_duration_sec": round(total_call_time, 2),
        "agent_talk_time_sec": round(agent_duration, 2),
        "customer_talk_time_sec": round(customer_duration, 2),
        "agent_talk_share": f"{(agent_duration / total_call_time):.1%}" if total_call_time > 0 else "0%",
        "customer_talk_share": f"{(customer_duration / total_call_time):.1%}" if total_call_time > 0 else "0%",
        "total_pause_duration_sec": round(total_pauses, 2),
    }


if __name__ == "__main__":
    sample_dir = Path(__file__).parent / "data" / "calls"
    for f in sorted(sample_dir.glob("*.json")):
        utts = load_call_json(f)
        print(f"--- {f.name} ({len(utts)} lines) ---")
        print(build_transcript(utts, include_timestamps=True))
        print("\nCall Summary:")
        print(json.dumps(get_call_summary_stats(utts), indent=2))
        print()