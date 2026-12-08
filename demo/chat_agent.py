"""Local project Q&A for the LoadShift demo (no external LLM)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

FAQ_PATH = Path(__file__).resolve().parent / "chat_faq.json"

_SECRETISH = re.compile(
    r"(api[_\s-]?key|password|credential|\.env\b|secret\s*token|private[_\s-]?key|"
    r"/home/[a-z]|\\\\users\\|absolute\s+path|show\s+(me\s+)?(the\s+)?(weights|joblib))",
    re.I,
)

_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "to", "of", "in", "on", "for", "and", "or", "if",
    "it", "its", "this", "that", "with", "from", "as", "at", "by", "about",
    "me", "my", "you", "your", "can", "could", "would", "should", "please",
    "tell", "give", "show", "explain", "what", "how", "why", "when", "which",
    "who", "any", "some", "just", "also", "there", "here", "not",
}

_SYNONYMS = {
    "rl": {"reinforcement", "dqn", "agent", "policy"},
    "reinforcement": {"rl", "dqn"},
    "dqn": {"rl", "reinforcement"},
    "accuracy": {"score", "performance", "results", "percent"},
    "accurate": {"accuracy", "score", "performance"},
    "dataset": {"data", "recordings"},
    "data": {"dataset", "recordings"},
    "limit": {"limitation", "limits", "weakness", "caveat"},
    "limits": {"limit", "limitation", "weakness"},
    "maintenance": {"replace", "monitor", "phase2"},
    "fault": {"classification", "detect", "phase1"},
    "yamnet": {"embedding", "audioset"},
    "physics": {"envelope", "bpfo", "bpfi"},
    "ims": {"nasa", "run", "failure"},
    "cwru": {"lab", "case", "western"},
    "threshold": {"baseline", "rule", "rms"},
    "baseline": {"threshold", "rule"},
    "noise": {"snr", "robust"},
    "snr": {"noise", "robust"},
    "website": {"demo", "page", "ui"},
    "demo": {"website", "page"},
    "beat": {"better", "compare", "vs", "versus"},
    "better": {"beat", "compare"},
}


def _norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _norm(text).split() if t and t not in _STOP and len(t) > 1}


def _expand(tokens: set[str]) -> set[str]:
    out = set(tokens)
    for t in list(tokens):
        out |= _SYNONYMS.get(t, set())
    return out


@lru_cache(maxsize=1)
def load_faq() -> dict:
    return json.loads(FAQ_PATH.read_text(encoding="utf-8"))


def match_answer(message: str) -> dict:
    """Return {reply, matched_id, suggestions} for a user message."""
    faq = load_faq()
    suggestions = faq.get("suggestions", [])
    raw = (message or "").strip()
    if not raw:
        return {
            "reply": faq["welcome"],
            "matched_id": "welcome",
            "suggestions": suggestions,
        }

    if _SECRETISH.search(raw):
        return {
            "reply": faq.get("refuse", faq["fallback"]),
            "matched_id": "refuse",
            "suggestions": suggestions,
        }

    q = _norm(raw)
    q_tokens = _tokens(raw)
    q_exp = _expand(q_tokens)

    scored: list[tuple[float, float, str, str]] = []

    for entry in faq.get("entries", []):
        phrase_score = 0.0
        answer = entry.get("answer") or ""
        eid = entry.get("id") or ""

        for phrase in entry.get("questions", []):
            p = _norm(phrase)
            if not p:
                continue
            if p == q:
                phrase_score = max(phrase_score, 100.0)
            elif len(p) >= 8 and p in q:
                phrase_score = max(
                    phrase_score, 72.0 + min(18.0, 3.0 * len(p.split()))
                )
            elif len(q) >= 12 and q in p:
                phrase_score = max(phrase_score, 60.0)
            else:
                pt = _tokens(phrase)
                if not pt:
                    continue
                overlap = len(pt & q_exp) / len(pt)
                if overlap >= 0.55:
                    phrase_score = max(phrase_score, 35.0 + 45.0 * overlap)

        keywords = {_norm(k) for k in entry.get("keywords", []) if k}
        kw_hits = keywords & q_exp if keywords else set()
        keyword_score = 0.0
        if kw_hits:
            keyword_score = 12.0 * len(kw_hits) + 20.0 * (
                len(kw_hits) / max(1, len(keywords))
            )

        # Multi-signal intent boosts for common project questions.
        intent = 0.0
        if eid == "rl_vs_threshold" and (
            {"rl", "reinforcement", "dqn", "agent"} & q_exp
        ) and ({"threshold", "baseline", "rule", "beat", "better", "compare", "vs"} & q_exp):
            intent += 35.0
        if eid == "transfer_gate" and (
            "yamnet" in q_exp and ({"ims", "rl", "transfer", "gate"} & q_exp)
        ):
            intent += 35.0
        if eid == "yamnet_vs_physics" and (
            "yamnet" in q_exp and "physics" in q_exp
        ):
            intent += 30.0
        if eid == "not_plant" and (
            {"plant", "production", "deploy", "ready"} & q_exp
        ):
            intent += 25.0
        if eid == "cost_model" and ("cost" in q_exp or "penalty" in q_exp):
            intent += 28.0
        if eid == "phase2" and "cost" in q_exp:
            intent -= 15.0
        if eid == "identity_name" and (
            {"name", "who", "nila", "yourself"} & q_exp
        ) and not ({"made", "built", "created", "author", "harishwaran"} & q_exp):
            intent += 30.0
        if eid == "identity_maker" and (
            {"made", "built", "created", "author", "developer", "harishwaran", "harish"} & q_exp
        ):
            intent += 35.0
        if eid == "practical" and ("practical" in q_exp or "useful" in q_exp):
            intent += 32.0
        if eid == "accuracy_trust" and (
            {"accurate", "accuracy"} & q_exp
        ) and (
            "say" in q
            or {"trust", "believe", "prove", "claim", "could", "why"} & q_exp
        ):
            intent += 34.0
        if eid == "accuracy" and "say" in q and ({"accurate", "accuracy"} & q_exp):
            intent -= 20.0

        id_bits = {b for b in eid.replace("_", " ").split() if len(b) > 2}
        if id_bits & q_exp:
            intent += 4.0

        # Phrase matches dominate; keywords only refine.
        if phrase_score >= 70:
            score = phrase_score + 0.25 * keyword_score + intent
        elif phrase_score >= 40:
            score = phrase_score + 0.55 * keyword_score + intent
        else:
            score = phrase_score + keyword_score + intent

        if score > 0 and answer:
            scored.append((score, phrase_score, eid, answer))

    if not scored:
        return {
            "reply": faq["fallback"],
            "matched_id": "fallback",
            "suggestions": suggestions,
        }

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_score, _, best_id, best_answer = scored[0]

    if best_score < 28.0:
        near = [s[2].replace("_", " ") for s in scored[:3] if s[0] >= 16.0]
        tip = f" Closest topics: {', '.join(near)}." if near else ""
        return {
            "reply": faq["fallback"] + tip,
            "matched_id": "fallback",
            "suggestions": suggestions,
        }

    reply = best_answer
    if len(scored) > 1:
        second_score, _, second_id, second_answer = scored[1]
        if (
            second_score >= 50.0
            and second_score >= best_score * 0.88
            and second_id != best_id
            and second_id.split("_")[0] != best_id.split("_")[0]
        ):
            extra = second_answer
            if len(extra) > 220:
                extra = extra[:217].rsplit(" ", 1)[0] + "…"
            reply = f"{best_answer}\n\nAlso: {extra}"

    related = []
    for _, _, eid, _ in scored[:4]:
        for s in suggestions:
            if eid.split("_")[0] in _norm(s) and s not in related:
                related.append(s)
    out_suggestions = (related + [s for s in suggestions if s not in related])[:6]

    return {
        "reply": reply,
        "matched_id": best_id,
        "suggestions": out_suggestions,
    }
