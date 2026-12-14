"""Optional LLM narrator: turns the measured numbers into a short analyst-style write-up.

The model only explains numbers and sentences the pipeline already computed; it is told
not to introduce facts of its own. Needs OPENAI_API_KEY (in .env or Streamlit secrets).
Results are cached per filing in cache/narratives/ so each filing is paid for once.
"""
import hashlib
import json
import os
from pathlib import Path

import requests

CACHE_DIR = Path("cache/narratives")
API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a careful equity research analyst. You receive measured facts about one
company's latest SEC filing: computed metrics, rule-based takeaways and sentences newly added to
its Risk Factors / MD&A. Write a concise explanation for an investor.

Rules:
- Use ONLY the facts provided. Never invent numbers, events, filings or peers.
- Do not do new arithmetic; quote the numbers as given.
- When citing new filing language, quote it briefly in quotation marks.
- If the model has no reliable signal, say so plainly. This is not investment advice.

Format (Markdown):
**Bottom line:** one or two sentences.
**What changed:** 2-4 bullets.
**Why it matters:** 2-3 bullets linking language to ratios / distress / pricing.
**What to watch next:** 2-3 bullets."""


def api_key():
    return os.getenv("OPENAI_API_KEY", "").strip()


def available():
    return bool(api_key())


def _num(x):
    try:
        x = float(x)
        return round(x, 4) if x == x else None  # drop NaN
    except (TypeError, ValueError):
        return None


def build_facts(R, evidence, max_sentences=8):
    latest, pred = R["latest"], R["prediction"]
    metrics = {k: _num(latest.get(k)) for k in
               ("fcs", "zscore", "dz_yoy", "icr", "risk_cos", "mdna_cos", "risk_n_added",
                "mdna_n_added", "d_tone_negative")}
    added = [{"section": e.get("section"), "themes": e.get("themes"), "text": e.get("text", "")[:400]}
             for e in (evidence or {}).get("added", [])[:max_sentences]]
    return {
        "company": R["meta"]["name"], "ticker": R["ticker"],
        "industry": R["meta"].get("sic_description"),
        "filing": {"form": latest.get("form"), "filed": str(latest.get("filing_date")),
                   "compared_against": latest.get("cmp_basis")},
        "metrics": {k: v for k, v in metrics.items() if v is not None},
        "pricing_signal": R.get("pricing_label"),
        "pricing_model_has_out_of_sample_skill": bool(R.get("model_ok")),
        "expected_excess_return_next_quarter": _num(pred.get("expected")),
        "distress_probability_12m": _num(pred.get("distress")),
        "rule_based_takeaways": list(R.get("takeaways", [])),
        "new_sentences": added,
    }


def narrate(facts, model=None, timeout=60):
    model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    payload = json.dumps(facts, sort_keys=True, default=str)
    key = hashlib.sha256(f"{model}|{SYSTEM_PROMPT}|{payload}".encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.md"
    if path.exists():
        return path.read_text()

    if not available():
        raise RuntimeError("OPENAI_API_KEY is not set.")
    r = requests.post(API_URL, timeout=timeout,
                      headers={"Authorization": f"Bearer {api_key()}"},
                      json={"model": model, "temperature": 0.2,
                            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                         {"role": "user", "content": payload}]})
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI API error {r.status_code}: {r.text[:300]}")
    text = r.json()["choices"][0]["message"]["content"].strip()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
