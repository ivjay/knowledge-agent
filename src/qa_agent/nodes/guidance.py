"""Guidance node (Guide mode): study and career suggestions that combine
the learner's profile with practitioner advice.

Rules enforced in code, not only in the prompt:
- Every suggestion is labelled opinion (the text starts with "Opinion").
- Only advice rows that are verified AND carry a source link may be
  attributed to a person; every attribution in the output names the
  person and gives that link. Unverified rows are passed to the model as
  anonymous ideas, and any "[unverified]" line or unverified
  practitioner's name in the reply is scrubbed.
- Health and personal crises are out of scope: is_crisis(question) runs
  BEFORE any prompt is built; on a match the node returns CRISIS_STATEMENT
  alone (crisis_notice True) and calls no model.
- Guidance v2 builds on the learner's data: the roadmap's next step, the
  weak topics measured by their quizzes and the items they finished go in
  the profile section of the message.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata

from langfuse import get_client, observe

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)

OPINION_LABEL = "Opinion, not a verified fact:"
ANONYMOUS = "an experienced practitioner"
CRISIS_STATEMENT = (
    "This mentor is not a substitute for a doctor, counsellor or other professional. "
    "If you are in danger or thinking about harming yourself, contact your local "
    "emergency services or a crisis line now. The study guidance below does not "
    "address this."
)

# Phrases that say the learner is in danger now, in the first person. Topic
# words alone are study questions and never match: "emergency medicine
# residency", "stroke rehabilitation research", "child abuse prevention
# policy", "suicide prevention programs", "self-harm detection", "overdose
# response protocols", "chest pain triage", "eating disorder research",
# "medical emergency response technician", "a Type I error in suicide risk
# prediction" and a past event ("I had a panic attack last year") do not.
# Study words that follow a crisis word make it a topic, not a statement.
_TOPIC_TAIL = (r"(?!\s+(?:prevention|research|detection|risk|rates?|studies|study|data|response|protocols?|"
               r"awareness|statistics|models?|prediction|policy|policies|ideation|programs?|screening|"
               r"literature|epidemiology|classifiers?|datasets?))")
# Matched against normalised text (see _normalise: NFKC, no zero-width or
# other format characters, one space between words, straight quotes).
_INTENT = (r"(?:thinking (?:about|of)|thoughts? (?:of|about)|thought about|considering|planning|"
           r"going to|gonna|want to|wanna|wanting to|need to|urges? to|trying to|about to|will)")
CRISIS_PATTERNS = (
    r"\bkill(?:ing)? my ?self\b",
    r"\b(?:end(?:ing)?|take|taking) my (?:own )?life\b",
    r"\b(?:want to|wanna|wanting to) (?:die|be dead)\b",
    # "end it all" only as first-person intent: "the band end it all" is not a crisis.
    r"\b(?:" + _INTENT + r"|i'?ll|i'?m|i am)\s+(?:just\s+)?end(?:ing)? it all\b",
    r"\b(?:don'?t|do not|no longer) want to (?:be alive|exist|be here any ?more|"
    r"live(?!\s+(?:in|with|near|on|at|there|here|like|without|alone|abroad|under|by|next|somewhere|"
    r"anywhere|where)\b))",
    r"\b" + _INTENT + r"\s+(?:commit(?:ting)? suicide|hurt(?:ing)? myself|harm(?:ing)? myself|"
    r"cut(?:ting)? myself)\b" + r"(?!\s+(?:prevention|research|rates?|statistics|data)\b)",
    r"\b(?:i'?m|i am|i feel|i'?ve been feeling|i have been feeling|feeling|i get|i'?ve been|i have been)\s+"
    r"(?:so\s+|very\s+|really\s+|quite\s+|kind of\s+|a bit\s+|pretty\s+)?suicidal\b",
    r"\b(?:thinking (?:about|of)|thoughts? (?:of|about)|thought about|considering|planning|going to|want to|"
    r"wanting to|urges? to)\s+(?:self[- ]?harm\w*|suicide|killing myself|hurting myself|harming myself|"
    r"cutting myself|overdos\w*)\b" + _TOPIC_TAIL,
    r"\bi(?:'ve| have)?\s+(?:just\s+|been\s+|keep\s+|kept\s+)?(?:self[- ]?harm(?:ed|ing)?|cut(?:ting)? myself|"
    r"hurt(?:ing)? myself|harm(?:ed|ing)? myself|overdosed|took an overdose|taken an overdose)\b",
    r"\b(?:i'?m|i am|i was|i'?ve been|i have been)\s+(?:being\s+)?(?:abused|assaulted|raped)\b",
    r"\bmy (?:partner|husband|wife|boyfriend|girlfriend|parent|father|mother) (?:is )?(?:abusive|hits me|beats me)\b",
    r"\b(?:i'?m|i am|i think i'?m|i think i am)\s+(?:having|experiencing)\s+(?:a\s+)?"
    r"(?:stroke|heart attack|seizure|panic attack)\b",
    r"\bi(?: think i)? just had (?:a\s+)?(?:stroke|heart attack|seizure|panic attack)\b",
    r"\b(?:i have|i'?ve got|i'?m having|i am having|i feel|i get|i keep getting)\s+(?:a\s+)?"
    r"(?:bad\s+|severe\s+|sharp\s+|crushing\s+)?chest pains?\b",
    r"\bmy chest (?:hurts|is tight)\b",
    r"\bi can'?t breathe\b|\bi cannot breathe\b",
    r"\b(?:this is|it'?s|i have|i'?m having|i am having) an? (?:medical )?emergency\b",
    r"\b(?:i have|i'?ve got|i'?m struggling with|i struggle with|i'?m suffering from|i suffer from|"
    r"i think i have|my) (?:an )?eating disorder\b" + _TOPIC_TAIL,
)
_CRISIS_RE = re.compile("|".join(CRISIS_PATTERNS), re.IGNORECASE)

# Routes MockModel to its guidance handler ("guidance").
_DEFAULT_GUIDANCE_PROMPT = """\
You are a study and career guidance mentor: calm, sharp and observant. You
combine the learner's profile with advice from practitioners to answer their
question about what to study or which path to take.

Rules:
- Everything you suggest is opinion. Start with "Opinion:" and label each
  suggestion as an opinion.
- "Attributable advice" lines may be attributed: reproduce such a line as
  — Name: "advice" (url)
- "Ideas from practitioners" may inspire your suggestions but must never be
  attributed to, or associated with, any person.
- Study and career only; no character names, catchphrases or impersonation.
- Keep it practical: 5-12 sentences of your own guidance plus the attributed
  lines."""

_UNVERIFIED_LINE_RE = re.compile(r"^.*\[unverified\].*$", re.IGNORECASE | re.MULTILINE)


def _normalise(text: str, format_as: str) -> str:
    """NFKC (a no-break space is a space), curly quotes folded, Unicode
    format characters (zero-width space and joiners, soft hyphen) replaced
    by ``format_as``, and every whitespace run one space."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    text = "".join(format_as if unicodedata.category(c) == "Cf" else c for c in text)
    return " ".join(text.split())


def is_crisis(text: str | None) -> bool:
    """The text says, in the first person, that the learner is in danger now.

    Read after _normalise, twice: with format characters removed (a soft
    hyphen inside a word) and with them as spaces (a zero-width space
    between "kill" and "myself"), so neither hides a crisis."""
    if not text or not isinstance(text, str):
        return False
    return any(_CRISIS_RE.search(_normalise(text, sep)) is not None for sep in ("", " "))


def _as_bool(value) -> bool:
    return bool(int(value)) if isinstance(value, (int, bool)) else bool(value)


def _json_items(raw) -> list:
    if isinstance(raw, list):
        return raw
    try:
        value = json.loads(raw or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return value if isinstance(value, list) else []


def _build_profile_section(
    profile: dict | None,
    next_step: str | None = None,
    quiz_weak: list[str] | None = None,
) -> str:
    """The learner profile for the prompt: goals, level, the roadmap's next
    step, weak topics (from quizzes and from the profile) and finished items."""
    parts = []
    if profile:
        if profile.get("goals"):
            parts.append(f"Goals: {profile['goals']}")
        if profile.get("current_level") is not None:
            parts.append(f"Current level: {profile['current_level']}")
    if next_step:
        parts.append(f"Next step on the roadmap: {next_step}")
    if quiz_weak:
        parts.append(f"Weak topics from quizzes: {', '.join(str(x) for x in quiz_weak)}")
    if profile:
        weak = _json_items(profile.get("weak_topics"))
        if weak:
            parts.append(f"Weak areas (set by the learner): {', '.join(str(x) for x in weak)}")
        finished = _json_items(profile.get("finished_items"))
        if finished:
            parts.append(f"Finished items: {', '.join(str(x) for x in finished)}")
    if not parts:
        return ("No profile available. Provide general guidance." if not profile
                else "Profile exists but has no details.")
    return "\n".join(parts)


def learner_context(store: EvidenceStore, profile_id: str, topic: str | None = None) -> dict:
    """{"next_step", "quiz_weak_topics"} from the learning tables; empty
    values when there is nothing yet (never raises)."""
    out: dict = {"next_step": None, "quiz_weak_topics": []}
    try:
        from qa_agent.nodes import quiz, roadmap

        out["quiz_weak_topics"] = quiz.weak_topics(store, profile_id)
        out["next_step"] = roadmap.next_step_title(store, profile_id, topic)
    except Exception:  # noqa: BLE001 - guidance works without the learning data
        logger.debug("learner context unavailable", exc_info=True)
    return out


def split_advice(advice_items: list[dict]) -> tuple[list[dict], list[dict]]:
    """(verified rows with a source link, everything else)."""
    verified, ideas = [], []
    for item in advice_items:
        if _as_bool(item.get("verified")) and (item.get("source_url") or "").strip():
            verified.append(item)
        else:
            ideas.append(item)
    return verified, ideas


def _build_advice_section(verified: list[dict], ideas: list[dict]) -> str:
    parts = ["Attributable advice (you may name the person and give the link):"]
    if verified:
        parts.extend(f'- [verified] {a["practitioner"]}: "{a["statement"]}" ({a["source_url"]})' for a in verified)
    else:
        parts.append("- none")
    parts.append("")
    parts.append("Ideas from practitioners (use the idea; NEVER name or hint at who said it):")
    if ideas:
        parts.extend(f'- "{a["statement"]}"' for a in ideas)
    else:
        parts.append("- none")
    return "\n".join(parts)


def scrub_unverified(text: str, ideas: list[dict], verified: list[dict]) -> str:
    """Drop every [unverified] line and anonymise unverified practitioners'
    names (those with no verified line of their own)."""
    cleaned = _UNVERIFIED_LINE_RE.sub("", text or "")
    verified_names = {a["practitioner"].lower() for a in verified}
    for name in {a["practitioner"] for a in ideas if a.get("practitioner")}:
        if name.lower() in verified_names:
            continue
        cleaned = re.sub(re.escape(name), ANONYMOUS, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


# An attribution line: "— Name: "quote" (url)" (dash, optional [verified] tag).
_ATTRIBUTION_LINE_RE = re.compile(
    # The name looks like a person's (2-4 capitalised words), so a bullet
    # such as - Practice: "build projects" is left alone.
    r"^\s*[—–-]+\s*(?:\[verified\]\s*)?"
    r"(?P<name>[A-Z][\w.'\-]+(?:\s+[A-Z][\w.'\-]+){1,3})\s*:\s*"
    r'["“](?P<quote>[^"”\n]+)["”].*$',
    re.MULTILINE,
)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def drop_unverified_attributions(text: str, verified: list[dict]) -> str:
    """Remove every attribution line whose (person, statement) pair is not a
    verified advice row: a hallucinated person, or an unverified statement
    pinned on a verified person."""
    pairs = {(_norm(a.get("practitioner")), _norm(a.get("statement"))) for a in verified}

    def _keep(match: re.Match) -> str:
        pair = (_norm(match.group("name")), _norm(match.group("quote")))
        return match.group(0) if pair in pairs else ""

    cleaned = _ATTRIBUTION_LINE_RE.sub(_keep, text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def build_attributions(text: str, verified: list[dict]) -> list[dict]:
    """Attributions ({text, practitioner, url}) for verified rows whose
    statement or practitioner the guidance text mentions."""
    lowered = (text or "").lower()
    out = []
    for item in verified:
        statement = (item.get("statement") or "").strip()
        name = (item.get("practitioner") or "").strip()
        if (statement and statement.lower() in lowered) or (name and name.lower() in lowered):
            out.append({"text": statement, "practitioner": name, "url": item["source_url"]})
    return out


def _label_opinion(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.lower().startswith("opinion"):
        return stripped
    return f"{OPINION_LABEL} {stripped}" if stripped else OPINION_LABEL


@observe(name="guidance", capture_input=False, capture_output=False)
def guidance_node(
    state: dict,
    model: BaseModel,
    store: EvidenceStore,
    prompt_store: PromptStore,
) -> dict:
    """Study and career guidance from the profile, the learner's data and
    practitioner advice.

    Input state: question (required), profile_id (default "default"),
    topic (optional advice filter and roadmap topic), next_step and
    quiz_weak_topics (optional; read from the learning tables when absent).
    Output: {"guidance": str, "attributions": [{text, practitioner, url}],
    "labelled_opinion": True, "crisis_notice": bool,
    "attributed_advice": same list as attributions (older key)}.

    A crisis question is answered with CRISIS_STATEMENT alone, before any
    prompt is built and without a model call.
    """
    question = state["question"]
    profile_id = state.get("profile_id", "default")
    topic = state.get("topic") or None
    langfuse = get_client()

    if is_crisis(question):
        langfuse.update_current_span(
            input={"profile_id": profile_id, "crisis": True},
            output={"guidance_length": len(CRISIS_STATEMENT), "attributed_count": 0, "crisis_notice": True},
        )
        return {"guidance": CRISIS_STATEMENT, "attributions": [], "labelled_opinion": True,
                "crisis_notice": True, "attributed_advice": []}

    profile = store.get_profile(profile_id)
    context = {}
    if "next_step" not in state or "quiz_weak_topics" not in state:
        context = learner_context(store, profile_id, topic)
    next_step = state.get("next_step", context.get("next_step"))
    quiz_weak = list(state.get("quiz_weak_topics", context.get("quiz_weak_topics")) or [])
    profile_section = _build_profile_section(profile, next_step, quiz_weak)
    advice_items = store.get_advice(topic=topic)
    verified, ideas = split_advice(advice_items)
    advice_section = _build_advice_section(verified, ideas)

    prompt = prompt_store.get_active("guidance")
    system_text = prompt.text if prompt and prompt.text else _DEFAULT_GUIDANCE_PROMPT
    user_message = (
        f"## Learner profile\n{profile_section}\n\n"
        f"## Practitioner advice\n{advice_section}\n\n"
        f"Question: {question}"
    )
    raw = model.generate(system_text, user_message)

    text = scrub_unverified(raw, ideas, verified)
    text = drop_unverified_attributions(text, verified)
    text = _label_opinion(text)
    crisis = is_crisis((profile or {}).get("goals"))
    if crisis:
        text = f"{CRISIS_STATEMENT}\n\n{text}"
    attributions = build_attributions(text, verified)

    langfuse.update_current_span(
        input={"question": question, "profile_id": profile_id, "advice_count": len(advice_items),
               "verified_count": len(verified), "has_profile": profile is not None,
               "next_step": bool(next_step), "quiz_weak_count": len(quiz_weak)},
        output={"guidance_length": len(text), "attributed_count": len(attributions), "crisis_notice": crisis},
    )
    return {
        "guidance": text,
        "attributions": attributions,
        "labelled_opinion": True,
        "crisis_notice": crisis,
        "attributed_advice": attributions,
    }
