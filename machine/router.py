"""Natural-language persona routing for typed or spoken requests.

Catches things like:
    "let me talk to guardian"            "switch to the machine"
    "put me through to TARS"             "hey jarvis"
    "I want the one with more knowledge of God"      "give me the sarcastic one"
It only fires when a request cue ("talk to", "switch", "I want the", "hey" ...) is followed by a
persona name or a description of one, so ordinary sentences such as "tell me about machine
learning" are left alone. Anything fuzzier is handled by the model through its switch_persona tool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

WINDOW = 70   # how far after a cue we look for the persona

NAMES = {
    "jarvis": r"\bjar[vw]is\b",
    "tars": r"\btar'?s\b|\btarz\b|\bt\.a\.r\.s\b",
    "machine": r"\bmachine\b(?!\s+(?:learning|code|language|translation|vision|gun))",
    "guardian": r"\bguardian\b",
    "sage": r"\bsage\b",
    "critic": r"\bcritic\b|\bultron\b",
}

INTENTS = {
    "sage": (r"\bgods?\b|\breligio\w*|\bspiritual\w*|\bphilosoph\w*|\bmeaning of life\b|\bexistential\w*"
             r"|\bconsciousness\b|\bmetaphysic\w*|\bwise\b|\bwisdom\b|\bbig questions\b"
             r"|\bscience and philosophy\b"),
    "guardian": r"\bsarcas\w*|\bsnark\w*|\bsassy\b|\broast\w*|\bprotective\b|\bamerican dad\b",
    "critic": (r"\bharsh\b|\bruthless\b|\bbrutal\w*|\bred[- ]?team\b|\bdevil'?s advocate\b"
               r"|\bcold logic\b|\bcritical\b"),
    "machine": r"\bserious\b|\banalyst\b|\bstrateg\w+|\ball[- ]seeing\b|\bperson of interest\b",
    "tars": r"\binterstellar\b|\bdeadpan\b|\brobot\b|\bmilitary\b",
    "jarvis": (r"\bbutler\b|\bpolite\b|\bpolished\b|\bbritish\b|\biron man\b|\bnormal one\b"
               r"|\bdefault\b|\beveryday\b"),
}

NAME_RX = {k: re.compile(v, re.I) for k, v in NAMES.items()}
INTENT_RX = {k: re.compile(v, re.I) for k, v in INTENTS.items()}
# a described persona ("the sarcastic ONE") needs a noun like this, so "give me a funny joke" is ignored
INTENT_NOUN = re.compile(
    r"\b(?:one|ones|someone|somebody|persona|personality|mode|voice|side|character|version|ai)\b", re.I)

_TALK = re.compile(
    r"\b(?:talk|speak|chat)(?:ing)?\s+(?:to|with)\s+(?!(?:me|us|you|him|her|them)\b)", re.I)
_GENERIC = [re.compile(p, re.I) for p in (
    r"\bswitch\b",
    r"\bchange\s+(?:me\s+)?to\b",
    r"\bput\s+(?:me|us)\b",
    r"\b(?:get|give)\s+(?:me|us)\b",
    r"\bbring\s+(?:me\s+)?(?:in|up|on)\b",
    r"\bcall\s+in\b",
    r"\bhand\s+(?:me|us)\b",
    r"\blet\s+(?:me|us)\s+(?:talk|speak|chat|hear)\b",
    r"\b(?:i|we)\s+(?:want|need|wanna)\s+(?:the|a|an|someone|somebody)\b",
    r"\b(?:i|we)(?:'d|\s+would)\s+like\s+(?:the|a|an|someone|somebody)\b",
    r"\bback\s+to\b",
)]
_CALL = re.compile(r"\b(?:hey|hi|hello|yo|okay|ok)\b[\s,]+", re.I)

CUES = [("talk", _TALK)] + [("generic", rx) for rx in _GENERIC] + [("call", _CALL)]

FILLER = {"please", "and", "now", "so", "then", "okay", "ok", "hey", "hi", "hello", "yo", "thanks",
          "thank", "you", "can", "could", "would", "i", "we", "want", "need", "to", "the", "a", "an",
          "one", "ones", "let", "me", "us", "with", "for", "do", "it", "that", "this", "there"}
MIN_REQUEST_WORDS = 2   # fewer leftover words than this means "just switch", nothing to answer


@dataclass
class Route:
    persona: str
    forward: bool   # True when the sentence also contains a real request to pass to the model


def _earliest(patterns: dict, text: str, adjacent: bool = False):
    best = None
    for persona, rx in patterns.items():
        m = rx.search(text)
        if m and (not adjacent or m.start() == 0) and (best is None or m.start() < best[1]):
            best = (persona, m.start(), m.end())
    return best


def alias_patterns(names: dict) -> dict:
    """{persona: 'Saint Michael'} -> {persona: regex} matching the full name or its last word."""
    out = {}
    for persona, name in (names or {}).items():
        words = re.findall(r"[A-Za-z0-9']+", name)
        options = [" ".join(re.escape(w) for w in words)] if words else []
        if len(words) > 1 and len(words[-1]) >= 4:
            options.append(re.escape(words[-1]))
        if len(words) > 1 and len(words[0]) >= 3:
            options.append(re.escape(words[0]))       # "Saint Michael" also answers to "Saint"
        if options:
            out[persona] = r"\b(?:" + "|".join(options) + r")\b"
    return out


def route(text: str, names: dict | None = None) -> Route | None:
    """names: optional {persona: custom name} so 'let me talk to Saint Michael' works."""
    t = text.strip()
    name_rx = NAME_RX
    if names:
        name_rx = dict(NAME_RX)
        for persona, pat in alias_patterns(names).items():
            base = NAMES.get(persona, "")
            name_rx[persona] = re.compile((base + "|" if base else "") + pat, re.I)
    for kind, rx in CUES:
        for c in rx.finditer(t):
            tail_start = c.end()
            tail = t[tail_start:tail_start + WINDOW]
            hit = _earliest(name_rx, tail, adjacent=(kind == "call"))
            if hit is None and kind != "call" and INTENT_NOUN.search(t):
                hit = _earliest(INTENT_RX, tail)
            if hit is None:
                continue
            persona, a_start, a_end = hit
            if kind == "talk" and re.search(r"\babout\b", tail[:a_start], re.I):
                continue    # "talk to X about the machine": the alias is the topic, not the target
            rest = t[:c.start()] + " " + t[tail_start + a_end:]
            words = [w for w in re.findall(r"[A-Za-z0-9']+", rest) if w.lower() not in FILLER]
            return Route(persona, len(words) >= MIN_REQUEST_WORDS)
    return None


# ---------------------------------------------------------------------------- naming by speech
def _name_regexes(names: dict | None) -> dict:
    rx = dict(NAME_RX)
    for persona, pat in alias_patterns(names or {}).items():
        base = NAMES.get(persona, "")
        rx[persona] = re.compile((base + "|" if base else "") + pat, re.I)
    return rx


def clean_name(raw: str) -> str:
    """'saint michael.' / 'called "Saint Michael", okay?' -> 'Saint Michael' ('' if it is not a name)."""
    t = re.sub(r"^(?:to\s+|as\s+|called\s+|named\s+)+", "", raw.strip(), flags=re.I)
    t = re.split(r"[.,;!?]|\s+(?:okay|ok|please|and\s+(?:you|then|now))\b", t, maxsplit=1, flags=re.I)[0]
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'.-]*", t)]
    if not 1 <= len(words) <= 4:
        return ""
    return " ".join(w[:1].upper() + w[1:] for w in words)


_NOT_NAMES = {"a", "an", "the", "so", "very", "just", "not", "quite", "really", "pretty", "kind", "sort", "too",
              "what", "who", "how", "why", "that", "this", "it", "my", "your", "our", "always", "never", "also",
              "still", "actually", "basically", "weird", "funny", "good", "bad", "important", "wrong", "right",
              "silly", "stupid", "great", "nice", "long", "short", "hard", "easy", "better", "worse", "like"}


def _plausible_name(name: str) -> bool:
    words = name.split()
    return (len(words) <= 3 and all(len(w) <= 14 for w in words)
            and words[0].lower() not in _NOT_NAMES)


_WHO = r"(?:the\s+)?(?P<who>[A-Za-z']+(?:\s+[A-Za-z']+)?)"
RENAME_PATTERNS = [
    re.compile(r"^\W*(?:(?:hey|ok|okay)\W+)?" + _WHO + r"[,:]?\s+(?:your|ur)\s+names?\s+(?:is|will be)\s+(?P<name>.+)$", re.I),
    re.compile(r"^\W*(?:(?:hey|ok|okay|so)\W+)?(?:your|ur)\s+names?\s+(?:is|will be)\s+(?P<name>.+)$", re.I),
    re.compile(r"^\W*(?:(?:hey|ok|okay)\W+)?(?:you(?:'re|\s+are)\s+(?:now\s+)?called|i(?:'ll|\s+will)\s+call\s+you)\s+(?P<name>.+)$", re.I),
    re.compile(r"\b(?:call|rename)\s+" + _WHO + r"\s+(?:to\s+|as\s+)?(?P<name>.+)$", re.I),
    re.compile(r"\b(?:from now on|going forward)\W+" + _WHO + r"\s+(?:is|will be|should be)\s+(?:called\s+)?(?P<name>.+)$", re.I),
]


def parse_rename(text: str, names: dict | None, active: str) -> tuple[str, str] | None:
    """'Guardian, your name is Saint Michael' -> ('guardian', 'Saint Michael'). None if it is not a rename."""
    rx = _name_regexes(names)
    for pattern in RENAME_PATTERNS:
        m = pattern.search(text.strip())
        if not m:
            continue
        name = clean_name(m.group("name"))
        if not name or not _plausible_name(name):
            continue
        persona = active
        if "who" in pattern.groupindex and m.group("who"):
            hit = _earliest(rx, m.group("who"), adjacent=True)
            if hit is None:
                continue                      # "call my dog Rex" and similar are not renames
            persona = hit[0]
        return persona, name
    return None


# ---------------------------------------------------------------------------- waking by name
def match_name_wake(text: str, names: dict | None = None) -> tuple[str, str] | None:
    """'Saint, what is the score' -> ('guardian', 'what is the score'). The name must come first."""
    for persona, rx in _name_regexes(names).items():
        m = re.match(r"^\W*(?:(?:hey|hi|hello|yo|ok|okay)\W+)?(?:the\s+)?(?:" + rx.pattern + r")\b[\s,.:!?-]*(.*)$",
                     text.strip(), re.I | re.S)
        if m:
            return persona, m.group(m.lastindex).strip()
    return None
