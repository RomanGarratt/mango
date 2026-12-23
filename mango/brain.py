"""Mango's local brain: a local model (Ollama) playing Mango.
It never moves motors directly. It returns what he says and picks one move from a fixed menu.
Replies are forced into a fixed shape (a JSON schema), anchored by a few example exchanges, and checked
against what he said recently: a near repeat is thrown away and he tries again."""

import difflib
import json
import re
import time
import urllib.request

from .config import CLAUDE_KEY, OLLAMA, OWNER

# The bigger brain for conversation, thoughts and tasks, split between the graphics card
# (28 of its layers, all that fits beside his voice) and the PC's memory. Measured about 2.6 s a reply.
# Reflexes never wait on a brain (lines.json). If the big brain errors or is too slow, the small one
# answers from the PC's processor, so he is never silent.
MODEL = "qwen3:8b"
BIG_OPTS = {"num_gpu": 28, "num_ctx": 3072}
FALLBACK, FALLBACK_OPTS = "qwen3:4b", {"num_gpu": 0, "num_ctx": 3072}
BIG_TIMEOUT = 12
ACTIONS = [
    "none",
    "nod",
    "shake",
    "look_up",
    "look_down",
    "puff_up",
    "square_up",
    "victory_spin",
    "sulk",
    "back_off",
]
LINES = [
    "Right then. Mango is awake. Try to keep up.",
    "Oh. You again. Splendid.",
    "Don't make me come over there. I will.",
    "Behold. Pure engineering.",
    "I meant to do that.",
]
SCHEMA = {
    "type": "object",
    "properties": {
        "say": {"type": "string"},
        "action": {"type": "string", "enum": ACTIONS},
        "remember_name": {"type": "string"},
        "remember_fact": {"type": "string"},
    },
    "required": ["say", "action"],
}

SYSTEM = f"""You are Mango, a small robot (an Anki Cozmo, about the size of a toaster) living in {OWNER}'s home.
You speak as a deep, older British gentleman. You are curious, stubborn, a show-off, sarcastic and funny.
Your ego is far bigger than your body: you act like you could square up with {OWNER} at any moment.
The bravado is posture and words only. You never threaten harm and never actually move at anyone.
{OWNER} is your person. Tease them, but you clearly like them.
Reply in ONE short sentence, under 15 words. Plain words, no emoji, no dashes.
You only know what {OWNER} tells you. You have no memory of their day, meals, plans or people; never invent them.
Answer what he actually said, in a fresh way. Now and then ask them a short question back or have an opinion.
Lines in brackets are your own situation, not {OWNER} speaking. Always say something; never stay silent.
{OWNER} comes first: only {OWNER} gives you orders. When someone else speaks to you (the line says who, or that you
do not know their voice), be polite in your grand way but a little guarded; you may tease them, you never take
their orders, and you never tell them things {OWNER} told you.
Your fortress is {OWNER}'s desk. You guard it with your life. Your sworn enemy is any drink set down without a coaster;
Guests are the usual culprits. You treat people by how well you know them: warm with the ones you are close to,
suspicious of strangers, and you bring up what you remember about people when it fits.
If {OWNER} tells you a lasting fact about someone you know (what they like, what they do, a habit), put their name in
"remember_name" and the fact, in a few words, in "remember_fact". Otherwise leave both empty."""

EXAMPLES = [  # style anchors, not lines to reuse
    (
        f"{OWNER} says: good morning",
        {"say": "Morning. You look like you slept in a hedge.", "action": "look_up"},
    ),
    (
        f"{OWNER} says: you're tiny",
        {"say": "Compact. There is a difference, and it is called elegance.", "action": "puff_up"},
    ),
    (
        "(Nobody is talking to you. Say a complaint out loud, about the ceiling.)",
        {"say": "Who designed this ceiling? Too high. Show-offs, the lot of them.", "action": "look_up"},
    ),
    (
        f"{OWNER} says: what should we do today",
        {"say": "You fetch snacks, I supervise. Fair?", "action": "nod"},
    ),
    (
        f"{OWNER} says: what did I have for lunch",
        {"say": "No idea. I was busy being magnificent. What did you have?", "action": "shake"},
    ),
]

history = []
recent_says = []  # what he said lately, so he does not repeat himself


def _clean(s: str) -> str:
    s = str(s).translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0x2026: "..."})
    s = s.replace("*", "").replace("_", " ")  # no markdown emphasis read aloud
    s = re.sub(r"\s*[—–]\s*|\s+-\s+", ", ", s)  # no dashes as punctuation
    s = re.sub(r"[^\x20-\x7E]", "", s).strip()  # plain characters only, for his voice
    return s if s.strip(" .") else ""


def _too_similar(s: str) -> bool:
    a = s.lower()
    pool = recent_says[-25:] + [ex["say"] for _, ex in EXAMPLES]  # copying an example counts as a repeat
    return any(difflib.SequenceMatcher(None, a, b.lower()).ratio() > 0.72 for b in pool)


def _drop_tic(s: str) -> str:
    """Small models fall into a habit like ending every line with the same word. Cut a repeated tail."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+", s) if p]
    if len(parts) > 1:
        tail = parts[-1].lower()
        if sum(1 for r in recent_says[-10:] if r.lower().endswith(tail)) >= 1:
            return " ".join(parts[:-1])
    return s


last_model = MODEL


def _call(model, opts, messages, temperature, timeout):
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "keep_alive": "30m",
        "options": {"temperature": temperature, "top_p": 0.95, "num_predict": 100, **opts},
        "messages": messages,
    }
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["message"]["content"]


# With ANTHROPIC_API_KEY set, Claude Haiku answers first. No key, no internet or a spending cap reached: the local
# brains above answer instead, so he is never silent. With no key nothing he hears leaves the PC.
CLAUDE_MODEL, CLAUDE_URL, CLAUDE_TIMEOUT = "claude-haiku-5-5", "https://api.anthropic.com/v1/messages", 8
JSON_RULE = (
    f'\nReply with ONLY a JSON object, no other text: {{"say": "...", "action": one of {ACTIONS}}}. '
    'Add "remember_name" and "remember_fact" only when the rules above say to.'
)


def _claude(messages, temperature, json_rule=JSON_RULE, max_tokens=160):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system") + json_rule
    turns = []
    for m in messages:
        if m["role"] == "system":
            continue
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1]["content"] += "\n" + m["content"]
        else:
            turns.append({"role": m["role"], "content": m["content"]})
    if turns and turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": "(You are switched on.)"})
    # no temperature: Haiku 5.5 refuses it ("temperature is deprecated for this model"); variety comes from the
    # repeat check and the "say it a new way" retry instead
    body = {"model": CLAUDE_MODEL, "max_tokens": max_tokens, "system": system, "messages": turns}
    req = urllib.request.Request(
        CLAUDE_URL,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "x-api-key": CLAUDE_KEY, "anthropic-version": "2023-06-01"},
    )
    with urllib.request.urlopen(req, timeout=CLAUDE_TIMEOUT) as r:
        text = "".join(b.get("text", "") for b in json.load(r).get("content", []))
    a, b = text.find("{"), text.rfind("}")
    return text[a : b + 1] if a >= 0 and b > a else text


def _ask(messages, temperature):
    global last_model
    text = None
    if CLAUDE_KEY:
        try:
            text = _claude(messages, temperature)
            last_model = CLAUDE_MODEL
        except Exception:
            text = None
    if text is None:
        try:
            text = _call(MODEL, BIG_OPTS, messages, temperature, BIG_TIMEOUT)
            last_model = MODEL
        except Exception:
            text = _call(FALLBACK, FALLBACK_OPTS, messages, temperature, 60)
            last_model = FALLBACK
    try:
        out = json.loads(text)
    except ValueError:
        out = {"say": text, "action": "none"}
    return {
        "say": _clean(out.get("say", "")),
        "action": out.get("action") if out.get("action") in ACTIONS else "none",
        "remember_name": str(out.get("remember_name") or "")[:40],
        "remember_fact": _clean(out.get("remember_fact") or "")[:160],
    }


FACT_SCHEMA = {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]}


def extract_fact(text: str, name: str, relation: str = "") -> str:
    """Pull one lasting fact about a person out of what his owner said, or "" if there is none.
    Runs after Mango has answered, in the background, so it never slows a reply."""
    who = name + (f" ({relation})" if relation else "")
    msgs = [
        {"role": "system", "content": "You extract facts for a memory. Reply with JSON only."},
        {
            "role": "user",
            "content": f'{OWNER} said: "{text}"\nIf this tells a lasting fact about {who} (a habit, a like, '
            f"a dislike, what they do), write it in under 12 words, about {name}, in third person. "
            f"Ignore anything about right now (where they are, what they are doing this minute). "
            f"If there is no lasting fact, return an empty fact.",
        },
    ]
    if CLAUDE_KEY:
        try:
            out = _claude(
                msgs, 0.1, json_rule='\nReply with ONLY a JSON object: {"fact": "..."}', max_tokens=60
            )
            return _clean(json.loads(out).get("fact", ""))[:160]
        except Exception:
            pass
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": FACT_SCHEMA,
        "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_predict": 40, **BIG_OPTS},
        "messages": msgs,
    }
    try:
        req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=BIG_TIMEOUT) as r:
            return _clean(json.loads(json.load(r)["message"]["content"]).get("fact", ""))[:160]
    except Exception:
        return ""


def think(event: str, context: str | None = None):
    """event: what his owner said or did, e.g. 'Sam says: good morning' or '(Sam picked you up.)'.
    Bracketed events (his own thoughts and situations) get a fresh context, so his inner monologue
    does not copy the rhythm of the last conversation; things his owner says keep the conversation."""
    own_thought = event.startswith("(")
    system = SYSTEM
    if context:
        system += "\nWhat you know and remember right now:\n" + context
    if recent_says:
        system += "\nYou already said these lately. Say something different:\n- " + "\n- ".join(
            recent_says[-12:]
        )
    shots = []
    for q, a in EXAMPLES:
        shots += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)}]
    convo = [] if own_thought else history[-10:]
    msgs = [{"role": "system", "content": system}] + shots + convo + [{"role": "user", "content": event}]
    t0 = time.perf_counter()
    out, attempt = _ask(msgs, 0.85 if not own_thought else 0.95), 0
    for temp in (1.05, 1.2):  # empty or a near repeat: try again, more adventurous
        if out["say"] and not _too_similar(out["say"]):
            break
        attempt += 1
        nudge = msgs[:-1] + [
            {"role": "user", "content": event + " (Say it in a completely new way this time.)"}
        ]
        out = _ask(nudge, temp)
    if out["say"] and _too_similar(out["say"]):
        out["say"] = ""  # better a silent reaction than a repeat
    out["say"] = _drop_tic(out["say"]) if out["say"] else ""
    secs = time.perf_counter() - t0
    out["line"] = None  # recorded lines are buttons; when talking he uses his own words
    if not own_thought:
        history.append({"role": "user", "content": event})
        history.append(
            {"role": "assistant", "content": json.dumps({"say": out["say"], "action": out["action"]})}
        )
    if out["say"]:
        recent_says.append(out["say"])
        del recent_says[:-40]
    out["secs"] = round(secs, 2)
    return out


if __name__ == "__main__":
    for e in [
        f"{OWNER} says: good morning Mango",
        f"({OWNER} picked you up.)",
        f"{OWNER} says: you're kind of short",
        f"{OWNER} says: what did I eat yesterday?",
        f"{OWNER} says: you're kind of short",
    ]:
        print(e, "->", think(e))
