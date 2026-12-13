"""
VYRO CLIPS - LivePulse chat intelligence (Batch 3, version 4.1.0).

Standard library only, so it can be tested without FastAPI, Whisper or FFmpeg.
It classifies public live-chat messages. It never downloads, stores or reads
video footage, and it never returns chat author identifiers.

Public entry point:
    analyse_chat(entries, topic_limit=10) -> dict

    entries: list of dicts with keys
        "text"             str   the chat message
        "published_at"     str | None
        "relative_seconds" int | None   seconds since the stream start, if known
        "author"           str | None   channel id, used only to limit floods

Heuristics are explained in docs/CHAT_INTELLIGENCE.md. They are approximations
and are not a language model.
"""

import difflib
import re
import unicodedata
from collections import Counter

VERSION = "4.1.0"

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

ZERO_WIDTH_RE = re.compile("[​-‏‪-‮⁠⁦-⁩﻿]")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
WORD_RE = re.compile(r"[a-z0-9ऀ-ॿఀ-౿]+")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B50\U00002B55\U00002190-\U000021FF]"
)

# Limits that stop one visitor or a copy-paste flood from dominating the analysis.
MAX_REPEATS_PER_TEXT = 2        # identical message allowed this many times
MAX_MESSAGES_PER_AUTHOR = 20    # messages per author in one batch before extras count as flood
MAX_TOPIC_MESSAGES_PER_AUTHOR = 3
MIN_USABLE_FOR_TOPICS = 5
MIN_TOPIC_SUPPORT = 2           # distinct messages a topic must appear in


def normalize(text):
    """Lower-case, strip URLs and invisible characters, shorten long letter runs."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = ZERO_WIDTH_RE.sub("", s)
    s = URL_RE.sub(" ", s)
    s = s.lower().replace("’", "").replace("'", "")
    s = re.sub(r"(\w)\1{2,}", r"\1\1", s)          # "sooooo" -> "soo", "yesss" -> "yess"
    return re.sub(r"\s+", " ", s).strip()


def tokenize(norm):
    return WORD_RE.findall(norm)


def emoji_counts(text):
    return Counter(EMOJI_RE.findall(str(text or "")))


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

STOPWORDS = {
    # English
    "the", "and", "for", "you", "are", "this", "that", "with", "have", "what",
    "when", "where", "why", "how", "who", "was", "were", "will", "would", "can",
    "could", "should", "just", "not", "but", "all", "they", "them", "his", "her",
    "she", "him", "its", "our", "your", "from", "there", "here", "about", "then",
    "than", "too", "very", "also", "got", "get", "going", "make", "know", "like",
    "think", "sure", "really", "much", "more", "some", "any", "one", "out", "into",
    "over", "only", "same", "been", "being", "does", "did", "doing", "done", "has",
    "had", "having", "isn", "dont", "cant", "its", "its", "im", "thats", "theres",
    "lets", "let", "yes", "yeah", "yep", "nope", "okay", "ok", "hello", "hey",
    "hi", "thanks", "thank", "please", "plz", "pls", "anyone", "everyone", "someone",
    "video", "stream", "live", "chat", "channel", "sir", "mam", "madam", "maam",
    "bro", "bruh", "guys", "guy", "lol", "lmao", "haha", "hahaha", "rofl", "xd",
    "omg", "wow", "good", "nice", "great", "super", "bad", "way", "see", "say",
    "said", "want", "need", "back", "still", "even", "well", "now", "new",
    # Hinglish
    "hai", "hain", "ha", "haan", "nahi", "nhi", "kya", "kyu", "kyun", "kyon",
    "kaise", "kab", "kahan", "kaha", "kaun", "kitna", "kitni", "kitne", "kaisa",
    "kaisi", "aur", "ki", "ka", "ke", "ko", "se", "me", "mein", "hum", "tum",
    "aap", "hm", "hmm", "mujhe", "mujhko", "ye", "yeh", "wo", "woh", "bhi", "to",
    "toh", "par", "lekin", "jab", "tab", "agar", "phir", "abhi", "bahut", "bohot",
    "accha", "acha", "achha", "theek", "thik", "sahi", "hona", "hota", "hoti",
    "tha", "thi", "ho", "raha", "rha", "rahi", "rahe", "kar", "karo", "karna",
    "kr", "karke", "dekh", "dekho", "dekha", "bol", "bolo", "bata", "batao",
    "samjha", "samjhao", "samajh", "aaya", "gaya", "gaye", "wala", "wali", "wale",
    "sab", "kuch", "koi", "abhi", "yahan", "yaha", "wahan", "waha", "baat", "bat",
    "thoda", "zyada", "ya", "bas", "bhai", "bhaiya", "didi", "ji", "bilkul",
    "ekdum", "matlab", "mera", "meri", "mere", "tera", "teri", "tere", "apna",
    # Telugu (romanised)
    "enti", "ela", "emi", "ekkada", "eppudu", "enduku", "evaru", "entha", "ento",
    "undi", "unnadi", "ledu", "ante", "anni", "chala", "baga", "bagundi", "meeru",
    "meeku", "nenu", "nuvvu", "naku", "manam", "mana", "ippudu", "appudu", "idi",
    "adi", "ayyo", "ra", "ani", "cheyali", "cheyyali", "unnaru", "ayindi",
}

# Educational topics. Canonical label -> spelling variants (lower case).
# Multi-word variants are matched as phrases. Single-word variants are also
# matched fuzzily to catch common chat misspellings.
EDUCATION_TERMS = {
    "Physics": ["physics", "phsyics", "phisics", "fisics", "fizics", "physic"],
    "Chemistry": ["chemistry", "chemestry", "kemistry", "chemistery", "chemisty", "chem"],
    "Mathematics": ["mathematics", "mathematic", "maths", "math", "mathz", "mths"],
    "JEE": ["jee", "jee main", "jee mains", "jee advanced", "jee adv"],
    "Circular Motion": ["circular motion", "circular mot", "circular motn", "circlar motion", "circular mtn"],
    "Rotation": ["rotation", "rotational motion", "rotaion", "roatation", "rotatin", "rotational"],
    "SHM": ["shm", "s.h.m", "simple harmonic motion", "simple harmonic"],
    "Ray Optics": ["ray optics", "rayoptics", "ray optic", "ray optcs"],
    "Angular Momentum": ["angular momentum", "angular momentm", "angular momntum"],
    "Kinematics": ["kinematics", "kinematic", "kinemtics"],
    "Electrostatics": ["electrostatics", "electrostatic"],
    "Thermodynamics": ["thermodynamics", "thermodynamic"],
    "Organic Chemistry": ["organic chemistry", "organic chem"],
    "Calculus": ["calculus", "integration", "differentiation"],
    "Probability": ["probability"],
    "Newton's Laws": ["newton laws", "newtons laws", "newton law", "newtons law"],
    "Wave Optics": ["wave optics", "wave optic"],
}

EDU_LABELS = set(EDUCATION_TERMS)

# Words that belong to multi-word educational phrases. They are not used as
# general topics on their own, so "circular motion" is not split into two topics.
_EDU_PHRASE_WORDS = set()
for _variants in EDUCATION_TERMS.values():
    for _variant in _variants:
        if " " in _variant or "." in _variant:
            _EDU_PHRASE_WORDS.update(re.findall(r"[a-z]+", _variant))
_EDU_PHRASE_WORDS -= {"s", "h", "m"}

# Single-word variant -> canonical label, plus the list used for fuzzy matching.
SINGLE_ALIAS = {}
for _label, _variants in EDUCATION_TERMS.items():
    for _variant in _variants:
        if re.fullmatch(r"[a-z]+", _variant):
            SINGLE_ALIAS[_variant] = _label
SINGLE_VARIANTS = sorted(SINGLE_ALIAS)

# Common words that look like education words to a fuzzy matcher. Never fuzzy-match them.
FUZZY_EXCLUDE = {
    "physical", "physically", "chemical", "chemically", "mathematical", "rotated",
    "rotate", "rotating", "integrated", "integrate", "calculate", "calculation",
    "physician", "probable", "probably", "mathew", "matter", "orbit", "motion",
    "moment", "momentum", "energy", "kinetic", "potential", "lecture",
}

# Phrase regex for educational terms, compiled once.
EDU_PATTERNS = []
for _label, _variants in EDUCATION_TERMS.items():
    _alts = "|".join(re.escape(v) for v in sorted(_variants, key=len, reverse=True))
    EDU_PATTERNS.append(
        (_label, re.compile(r"(?<![a-z0-9])(?:" + _alts + r")(?![a-z0-9])"))
    )


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

QUESTION_STARTERS = {
    # English
    "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
    "is", "are", "was", "were", "can", "could", "should", "would", "will",
    "do", "does", "did", "has", "have", "am", "shall", "may", "might",
    # Hinglish
    "kya", "kyu", "kyun", "kyon", "kaise", "kab", "kahan", "kaha", "kaun",
    "kitna", "kitni", "kitne", "kaisa", "kaisi", "kaunsa", "kaunsi", "konsa", "konsi",
    # Telugu (romanised)
    "enti", "ela", "emi", "ekkada", "eppudu", "enduku", "evaru", "entha", "ento",
}

# Auxiliary verbs ("is", "can", "do"...) start statements as often as questions,
# so without a "?" they only count when a question phrase is present.
AUXILIARY_STARTERS = {
    "is", "are", "was", "were", "can", "could", "should", "would", "will", "do",
    "does", "did", "has", "have", "am", "shall", "may", "might",
}
QUESTION_WORD_STARTERS = QUESTION_STARTERS - AUXILIARY_STARTERS

QUESTION_PHRASES = [
    "can someone", "can anyone", "does anyone", "anyone know", "any one know",
    "someone explain", "koi bata", "koi batao", "koi samjhao", "koi samjha",
    "explain plz", "explain pls", "please explain", "pls explain", "plz explain",
    "can you explain", "can u explain", "can u tell", "can you tell",
    "what is", "what are", "how to", "how do", "how does", "why is", "why are",
    "kya hota", "kya hai", "kya hoga", "matlab kya", "matlab kaise", "kaise karte",
    "kaise karu", "kaise hota", "kaise hoga", "kaise banta", "kab hoga",
    "enti idi", "ela cheyali", "ela cheyyali", "ekkada undi",
]
_QUESTION_PHRASE_RES = [
    re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])") for p in QUESTION_PHRASES
]

# Exclamations that start with a question word but are not questions.
EXCLAMATION_RE = re.compile(
    r"^(what an?|how (cool|good|great|beautiful|nice|amazing|awesome|sweet|funny|crazy|"
    r"lucky|cute|fun|epic|smart|brave|wow)|kya baat|kya bat|why not|kitna accha)\b"
)


def is_question(norm, tokens, raw):
    if not tokens:
        return False
    if "?" in norm:
        return True
    if EXCLAMATION_RE.search(norm):
        return False
    if any(rx.search(norm) for rx in _QUESTION_PHRASE_RES):
        return True
    if tokens[0] in QUESTION_WORD_STARTERS and len(tokens) >= 3:
        stripped = str(raw or "").rstrip()
        if not stripped.endswith((".", "!")):
            return True
    return False


# ---------------------------------------------------------------------------
# Reactions
# ---------------------------------------------------------------------------

# Phrases are matched with word boundaries. Positive-leaning categories ignore a
# phrase that follows a negation ("not good" is not positive).
REACTION_PHRASES = {
    "surprise": ["wow", "omg", "oh my god", "no way", "wait what", "unbelievable",
                 "shocked", "didnt expect", "bapre", "arey baap re", "hey bhagwan"],
    "confusion": ["confused", "confusing", "dont understand", "didnt understand",
                  "not getting", "lost me", "samajh nahi", "samjh nahi",
                  "samajh nahi aaya", "samjha nahi", "what do you mean", "huh", "??"],
    "disagreement": ["disagree", "wrong", "incorrect", "not true", "nope", "no no",
                     "galat", "ye galat", "false", "thats wrong", "that is wrong",
                     "nahi sahi", "not correct"],
    "agreement": ["agree", "agreed", "exactly", "true", "correct", "facts",
                  "same here", "bilkul", "sahi hai", "sahi", "absolutely", "haan"],
    "excitement": ["lets go", "poggers", "pog", "insane", "goat", "hype", "lfg",
                   "bomb", "legend", "goosebumps", "yess"],
    "positive": ["good", "nice", "awesome", "great", "love it", "love this", "superb",
                 "excellent", "perfect", "well done", "good job", "mast",
                 "bahut accha", "bohot accha", "bahut acha", "accha", "acha", "achha",
                 "wonderful", "amazing", "beautiful", "thanks", "thank you"],
    "humour": ["lol", "lmao", "lmfao", "haha", "hahaha", "rofl"],
}

NEGATABLE = {"excitement", "positive", "agreement"}
NEGATION_PREFIXES = ["not ", "no ", "nahi ", "nhi ", "never "]

REACTION_PATTERNS = {}
for _category, _phrases in REACTION_PHRASES.items():
    _compiled = []
    for _phrase in _phrases:
        _body = r"(?<![a-z0-9])" + re.escape(_phrase) + r"(?![a-z0-9])"
        if _category in NEGATABLE:
            _lookbehinds = "".join("(?<!" + re.escape(n) + ")" for n in NEGATION_PREFIXES)
            _body = _lookbehinds + _body
        _compiled.append(re.compile(_body))
    REACTION_PATTERNS[_category] = _compiled

EMOJI_CATEGORY = {
    "\U0001F602": "humour", "\U0001F923": "humour", "\U0001F480": "humour",
    "\U0001F525": "excitement", "\U0001F389": "excitement", "\U0001F4A5": "excitement",
    "\U0001F680": "excitement",
    "\U0001F92F": "surprise", "\U0001F62E": "surprise", "\U0001F631": "surprise",
    "\U0001F632": "surprise",
    "\U0001F914": "confusion",
    "\U0001F44D": "agreement", "\U0001F4AF": "agreement", "✅": "agreement",
    "\U0001F44E": "disagreement", "❌": "disagreement",
    "❤": "positive", "\U0001F60D": "positive", "\U0001F970": "positive",
    "\U0001F44F": "positive", "\U0001F60A": "positive", "\U0001F64F": "positive",
}

# Priority decides the single "primary" reaction shown for a message.
REACTION_PRIORITY = ["surprise", "confusion", "disagreement", "agreement",
                     "excitement", "positive", "humour"]


def reaction_types(norm, emojis):
    """Return the set of reaction categories for one message.

    A single emoji is NOT a reaction. An emoji counts only when the same emoji
    is repeated (two or more times in one message).
    """
    found = set()
    for category, patterns in REACTION_PATTERNS.items():
        if any(p.search(norm) for p in patterns):
            found.add(category)
    for emoji, count in emojis.items():
        if count >= 2 and emoji in EMOJI_CATEGORY:
            found.add(EMOJI_CATEGORY[emoji])
    return found


def primary_reaction(types):
    for category in REACTION_PRIORITY:
        if category in types:
            return category
    return None


# ---------------------------------------------------------------------------
# Spam and floods
# ---------------------------------------------------------------------------

def has_url(raw):
    return bool(URL_RE.search(str(raw or "")))


def is_empty_noise(norm, tokens, emojis):
    """Nothing usable: no words, no emoji, and no question or confusion mark."""
    return not tokens and not emojis and "?" not in norm


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------

def canonical_tokens(tokens):
    """Map common spellings to the educational label, and fuzzy-match close misspellings."""
    out = []
    for token in tokens:
        if token in SINGLE_ALIAS:
            out.append(SINGLE_ALIAS[token])
            continue
        if (len(token) >= 5 and token.isalpha() and token not in FUZZY_EXCLUDE
                and token not in STOPWORDS and token not in _EDU_PHRASE_WORDS):
            match = difflib.get_close_matches(token, SINGLE_VARIANTS, n=1, cutoff=0.84)
            if match:
                out.append(SINGLE_ALIAS[match[0]])
                continue
        out.append(token)
    return out


def _is_general_content(token):
    return (
        token not in EDU_LABELS
        and token not in STOPWORDS
        and token not in _EDU_PHRASE_WORDS
        and len(token) >= 3
        and not token.isdigit()
    )


def topic_keys(norm, tokens):
    """Return {topic: category} for one message."""
    keys = {}
    for label, pattern in EDU_PATTERNS:
        if pattern.search(norm):
            keys[label] = "educational"

    canon = canonical_tokens(tokens)
    for token in canon:
        if token in EDU_LABELS:
            keys[token] = "educational"

    for index, token in enumerate(canon):
        if not _is_general_content(token):
            continue
        keys[token] = "general"
        if index + 1 < len(canon) and _is_general_content(canon[index + 1]):
            keys[token + " " + canon[index + 1]] = "phrase"
    return keys


def count_topics(usable_rows, topic_limit):
    """usable_rows: list of (author, keys). Returns the ranked topic list."""
    counts = Counter()
    categories = {}
    per_author = Counter()

    for author, keys in usable_rows:
        if author is not None:
            per_author[author] += 1
            if per_author[author] > MAX_TOPIC_MESSAGES_PER_AUTHOR:
                continue
        for key, category in keys.items():
            counts[key] += 1
            categories.setdefault(key, category)

    # Drop a single word when a phrase containing it is almost as common.
    for key in list(counts):
        if categories.get(key) != "general":
            continue
        for other in counts:
            if other != key and " " in other and key in other.split():
                if counts[other] >= 0.8 * counts[key]:
                    counts.pop(key, None)
                    break

    ranked = []
    for key, count in counts.items():
        if count < MIN_TOPIC_SUPPORT:
            continue
        category = categories.get(key, "general")
        weight = 1.5 if category == "educational" else 1.0
        if category == "phrase":
            weight = 1.2
        ranked.append((count * weight, count, key, category))

    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))

    result = []
    for _score, count, key, category in ranked[:topic_limit]:
        result.append({
            "topic": key,
            "word": key,          # kept so older page versions still show the topic
            "count": count,
            "category": category,  # educational | general | phrase
        })
    return result


# ---------------------------------------------------------------------------
# Highlight moments (same bucket scoring as Batch 2, using the new flags)
# ---------------------------------------------------------------------------

def build_moments(rows):
    """Score 30-second buckets. Callers must pass ONLY usable (non-spam) rows,
    so spam can never raise a moment's score, its message count or its ranking."""
    buckets = {}
    for row in rows:
        seconds = row["relative_seconds"]
        if seconds is None:
            continue
        start = (seconds // 30) * 30
        bucket = buckets.setdefault(start, {
            "start_seconds": start,
            "end_seconds": start + 30,
            "messages": 0,
            "questions": 0,
            "reactions": 0,
        })
        bucket["messages"] += 1
        bucket["questions"] += int(row["is_question"])
        bucket["reactions"] += int(row["is_reaction"])

    moments = []
    for bucket in buckets.values():
        score = (
            bucket["messages"]
            + bucket["questions"] * 1.5
            + bucket["reactions"] * 0.75
        )
        moments.append({**bucket, "score": round(score, 2)})
    moments.sort(key=lambda item: item["score"], reverse=True)
    return moments[:8]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def analyse_chat(entries, topic_limit=10):
    rows = []
    seen_text = Counter()
    author_total = Counter()

    for entry in entries:
        raw = str(entry.get("text") or "")
        if not raw.strip():
            continue

        author = entry.get("author") or None
        norm = normalize(raw)
        tokens = tokenize(norm)
        emojis = emoji_counts(raw)

        seen_text[norm] += 1
        if author:
            author_total[author] += 1

        flood = (
            (norm and seen_text[norm] > MAX_REPEATS_PER_TEXT)
            or (len(tokens) >= 3 and len(set(tokens)) == 1)
            or (author is not None and author_total[author] > MAX_MESSAGES_PER_AUTHOR)
        )
        url = has_url(raw)
        empty = is_empty_noise(norm, tokens, emojis)
        spam = bool(flood or url or empty)

        types = set() if spam else reaction_types(norm, emojis)
        question = (not spam) and is_question(norm, tokens, raw)

        rows.append({
            "text": re.sub(r"\s+", " ", raw).strip()[:500],
            "published_at": entry.get("published_at"),
            "relative_seconds": entry.get("relative_seconds"),
            "is_question": bool(question),
            "is_reaction": bool(types),
            "reaction_types": sorted(types, key=REACTION_PRIORITY.index),
            "spam": spam,
            "author": author,
            "norm": norm,
            "tokens": tokens,
            "emojis": emojis,
        })

    usable = [row for row in rows if not row["spam"]]

    # Raw counts: computed on EVERY non-empty message, spam included, for transparency.
    raw_questions = 0
    raw_reactions = 0
    for row in rows:
        if is_question(row["norm"], row["tokens"], row["text"]):
            raw_questions += 1
        if reaction_types(row["norm"], row["emojis"]):
            raw_reactions += 1

    breakdown = Counter()
    for row in usable:
        for category in row["reaction_types"]:
            breakdown[category] += 1

    if len(usable) < MIN_USABLE_FOR_TOPICS:
        topics, topics_status = [], "insufficient_data"
    else:
        topic_rows = [(row["author"], topic_keys(row["norm"], row["tokens"]))
                      for row in usable if row["tokens"]]
        topics = count_topics(topic_rows, topic_limit)
        topics_status = "ok" if topics else "no_repeated_topics"

    return {
        # --- raw (every non-empty message, spam included)
        "message_count": len(rows),
        "raw_question_count": raw_questions,
        "raw_reaction_count": raw_reactions,
        # --- filtered (spam/noise removed)
        "usable_message_count": len(usable),
        "spam_count": len(rows) - len(usable),
        "question_count": sum(1 for row in usable if row["is_question"]),
        "reaction_count": sum(1 for row in usable if row["is_reaction"]),
        # Categories may overlap: one message can be both "positive" and "humour".
        # Do NOT expect sum(reaction_breakdown) == reaction_count.
        "reaction_breakdown": {k: breakdown[k] for k in REACTION_PRIORITY if breakdown[k]},
        "top_topics": topics,
        "topics_status": topics_status,
        "highlight_moments": build_moments(usable),
        "sample_messages": [
            {
                "text": row["text"],
                "published_at": row["published_at"],
                "is_question": row["is_question"],
                "is_reaction": row["is_reaction"],
                "reaction_type": primary_reaction(set(row["reaction_types"])),
                "relative_seconds": row["relative_seconds"],
            }
            for row in rows[-30:]
        ],
    }
