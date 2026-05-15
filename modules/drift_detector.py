"""
Part 1: Adaptive Persona Engine — Drift Detector
Tracks mood/tone changes per day and identifies triggers.
"""

import re
import json
from collections import Counter


# Lexicons for tone scoring (offline, no external model needed)
CURIOSITY_MARKERS = {"why", "how", "what", "when", "where", "which", "wonder", "curious",
                     "understand", "explain", "elaborate", "question", "clarify", "know"}
FORMAL_MARKERS = {"therefore", "furthermore", "shall", "would", "could", "please", "appreciate",
                  "additionally", "comprehend", "however", "regarding", "subsequently", "sincerely"}
CASUAL_MARKERS = {"lol", "haha", "hey", "yeah", "yep", "nope", "cool", "btw", "gonna",
                  "wanna", "kinda", "sorta", "dunno", "ugh", "okay", "ooh", "oops"}
FRUSTRATION_MARKERS = {"frustrated", "annoyed", "angry", "ugh", "terrible", "disaster", "broken",
                       "wrong", "fail", "awful", "can't", "won't", "doesn't", "done", "exhausted",
                       "impossible", "mess", "stuck", "ugh", "sucks", "useless", "again"}
PLAYFUL_MARKERS = {"haha", "lol", "emoji", "imagine", "dream", "fun", "weirdest", "cool",
                   "great", "nice", "high five", "yay", "wow", "hilarious", "joke", "laugh"}
NEGATIVE_WORDS = {"terrible", "disaster", "broken", "wrong", "awful", "horrible", "bad", "worst",
                  "hate", "frustrated", "angry", "annoyed", "sad", "worried", "anxious", "stressed",
                  "exhausted", "overwhelmed", "disappointed", "failed", "fallout", "withdrawn"}
POSITIVE_WORDS = {"good", "great", "nice", "excellent", "wonderful", "happy", "better", "relief",
                  "clear", "optimistic", "thankful", "sorry", "improved", "resolved", "calm", "fine"}


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def sentiment_score(messages: list[str]) -> float:
    """Simple lexicon-based sentiment: range [-1, 1]."""
    total = 0
    count = 0
    for msg in messages:
        words = set(tokenize(msg))
        pos = len(words & POSITIVE_WORDS)
        neg = len(words & NEGATIVE_WORDS)
        if pos + neg > 0:
            total += (pos - neg) / (pos + neg)
            count += 1
    return round(total / max(count, 1), 3)


def formality_score(messages: list[str]) -> float:
    """Higher = more formal. Range [0, 1]."""
    scores = []
    for msg in messages:
        words = tokenize(msg)
        if not words:
            continue
        formal_hits = sum(1 for w in words if w in FORMAL_MARKERS)
        casual_hits = sum(1 for w in words if w in CASUAL_MARKERS)
        has_contractions = len(re.findall(r"\b\w+'\w+\b", msg)) > 0
        # avg word length also proxies formality
        avg_len = sum(len(w) for w in words) / len(words)
        score = (formal_hits - casual_hits - (1 if has_contractions else 0)) / max(len(words), 1)
        score += (avg_len - 4) / 10  # normalise around avg word length 4
        scores.append(score)
    raw = sum(scores) / max(len(scores), 1)
    return round(min(max(raw, -1), 1), 3)  # clamp to [-1,1]; positive=formal


def curiosity_score(messages: list[str]) -> float:
    """Proportion of curiosity-marker words. Range [0, 1]."""
    total_words = 0
    hits = 0
    for msg in messages:
        words = tokenize(msg)
        total_words += len(words)
        hits += sum(1 for w in words if w in CURIOSITY_MARKERS)
        hits += msg.count("?")  # question marks signal curiosity
    return round(hits / max(total_words, 1), 3)


def frustration_score(messages: list[str]) -> float:
    """Proportion of frustration markers. Range [0, 1]."""
    total_words = 0
    hits = 0
    for msg in messages:
        words = tokenize(msg)
        total_words += len(words)
        hits += sum(1 for w in words if w in FRUSTRATION_MARKERS)
        hits += msg.count("!")
    return round(hits / max(total_words, 1), 3)


def playfulness_score(messages: list[str]) -> float:
    """Range [0, 1]."""
    total_words = 0
    hits = 0
    for msg in messages:
        words = tokenize(msg)
        total_words += len(words)
        hits += sum(1 for w in words if w in PLAYFUL_MARKERS)
        # emoji presence
        hits += len(re.findall(r"[\U00010000-\U0010ffff]|😂|🙌|😄|😊", msg)) * 2
    return round(hits / max(total_words, 1), 3)


def dominant_tone(scores: dict) -> str:
    """Map numeric scores to a human-readable tone label."""
    tones = []
    if scores["curiosity"] > 0.04:
        tones.append("curious")
    if scores["formality"] > 0.01:
        tones.append("formal")
    elif scores["formality"] < -0.01:
        tones.append("casual")
    if scores["frustration"] > 0.04:
        tones.append("frustrated")
    if scores["playfulness"] > 0.04:
        tones.append("playful")
    if scores["sentiment"] < -0.2:
        tones.append("withdrawn")
    elif scores["sentiment"] > 0.2:
        tones.append("optimistic")
    return " & ".join(tones) if tones else "neutral"


def extract_entities(messages: list[str], known_entities: dict) -> list[str]:
    """Find which known people/topics appear in a day's messages."""
    all_text = " ".join(messages).lower()
    found = []
    for entity in known_entities.get("people", []):
        if entity.lower() in all_text:
            found.append(entity)
    for topic in known_entities.get("topics", []):
        if any(word in all_text for word in topic.lower().split()):
            found.append(topic)
    return list(set(found))


def detect_triggers(prev_scores: dict, curr_scores: dict, curr_entities: list[str]) -> str:
    """
    Identify the likely trigger for a drift by comparing score deltas
    and correlating with entities present that day.
    """
    deltas = {k: curr_scores[k] - prev_scores[k] for k in curr_scores}
    triggers = []

    if deltas["frustration"] > 0.02:
        person_trigger = [e for e in curr_entities if e in ["Mark", "manager"]]
        if person_trigger:
            triggers.append(f"conflict with {', '.join(person_trigger)}")
        else:
            triggers.append("rising frustration (no specific person identified)")

    if deltas["sentiment"] < -0.2:
        if "sister" in curr_entities:
            triggers.append("sister health crisis mentioned")
        else:
            triggers.append("significant negative sentiment shift")

    if deltas["sentiment"] > 0.2:
        if "sister" in curr_entities:
            triggers.append("sister recovery / positive personal news")
        elif "manager" in curr_entities:
            triggers.append("manager resolution / work situation improved")

    if deltas["playfulness"] > 0.02:
        triggers.append("mood lifted — playful shift")

    if deltas["formality"] < -0.05:
        triggers.append("communication became notably more casual")

    return "; ".join(triggers) if triggers else "gradual drift (no sharp trigger detected)"


def build_timeline(persona_data: dict) -> list[dict]:
    """
    Main function: returns a timeline of tone profiles per day
    with drift detected and triggers identified.
    """
    conversations = persona_data["conversations"]
    entities = persona_data.get("entities", {})
    timeline = []
    prev_scores = None

    for conv in conversations:
        messages = conv["messages"]
        scores = {
            "sentiment": sentiment_score(messages),
            "formality": formality_score(messages),
            "curiosity": curiosity_score(messages),
            "frustration": frustration_score(messages),
            "playfulness": playfulness_score(messages),
        }
        tone = dominant_tone(scores)
        day_entities = extract_entities(messages, entities)

        entry = {
            "day": conv["day"],
            "date": conv["date"],
            "tone": tone,
            "scores": scores,
            "entities_mentioned": day_entities,
            "drift_detected": False,
            "trigger": None,
        }

        if prev_scores is not None:
            delta_sentiment = abs(scores["sentiment"] - prev_scores["sentiment"])
            delta_frustration = scores["frustration"] - prev_scores["frustration"]
            delta_playful = scores["playfulness"] - prev_scores["playfulness"]
            drift = delta_sentiment > 0.15 or abs(delta_frustration) > 0.02 or abs(delta_playful) > 0.02

            if drift:
                entry["drift_detected"] = True
                entry["trigger"] = detect_triggers(prev_scores, scores, day_entities)

        timeline.append(entry)
        prev_scores = scores

    return timeline


def format_timeline(timeline: list[dict]) -> str:
    """Pretty-print the timeline."""
    lines = ["=== PERSONA DRIFT TIMELINE ===\n"]
    for entry in timeline:
        drift_flag = " *** DRIFT DETECTED ***" if entry["drift_detected"] else ""
        lines.append(f"Day {entry['day']} ({entry['date']}): {entry['tone'].upper()}{drift_flag}")
        if entry["entities_mentioned"]:
            lines.append(f"  Entities: {', '.join(entry['entities_mentioned'])}")
        if entry["trigger"]:
            lines.append(f"  Trigger:  {entry['trigger']}")
        s = entry["scores"]
        lines.append(
            f"  Scores  sentiment:{s['sentiment']:+.2f}  formal:{s['formality']:+.2f}  "
            f"curiosity:{s['curiosity']:.3f}  frustration:{s['frustration']:.3f}  playful:{s['playfulness']:.3f}"
        )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    with open("data/persona_sample.json") as f:
        data = json.load(f)
    timeline = build_timeline(data)
    print(format_timeline(timeline))
