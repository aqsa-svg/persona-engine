"""
Part 3: Conflict Resolution in RAG
Ranks chunks by recency + emotional weight, flags contradictions,
and returns a merged coherent answer.
"""

import re
import math
import json
from typing import Optional
from pathlib import Path


# ─── Chunk store ─────────────────────────────────────────────────────────────

CHUNK_STORE: list[dict] = [
    # Each chunk: content, day, topic, emotional_valence (-1..1), source_label
    {
        "id": "c01",
        "day": 3,
        "date": "2026-05-03",
        "topic": "sister",
        "content": "User mentioned their sister briefly — she called to check in. The tone was neutral; user seemed slightly distracted but not worried.",
        "emotional_valence": 0.1,
        "source_label": "Day 3 checkpoint",
    },
    {
        "id": "c02",
        "day": 4,
        "date": "2026-05-04",
        "topic": "sister",
        "content": "User's sister called with health issues — user is deeply worried and anxious. Said 'my sister is having health issues and I've been really worried.' This clearly disrupted their focus and mood.",
        "emotional_valence": -0.85,
        "source_label": "Day 4 checkpoint",
    },
    {
        "id": "c03",
        "day": 5,
        "date": "2026-05-05",
        "topic": "sister",
        "content": "Sister hospitalised for observation. User mentioned they 'can't focus at all' due to this. Strong distress signal — sister's condition is a primary stressor this day.",
        "emotional_valence": -0.9,
        "source_label": "Day 5 checkpoint",
    },
    {
        "id": "c04",
        "day": 6,
        "date": "2026-05-06",
        "topic": "sister",
        "content": "Sister was discharged from hospital — user described it as a 'huge relief.' Mood significantly improved following this news.",
        "emotional_valence": 0.8,
        "source_label": "Day 6 checkpoint",
    },
    {
        "id": "c05",
        "day": 7,
        "date": "2026-05-07",
        "topic": "sister",
        "content": "User mentioned sister again in a positive light: 'My sister wants to know what I've been working on — she thinks it sounds cool!' Relationship is warm and recuperated.",
        "emotional_valence": 0.9,
        "source_label": "Day 7 checkpoint",
    },
    # Additional chunks on other topics for completeness
    {
        "id": "c06",
        "day": 3,
        "date": "2026-05-03",
        "topic": "Mark",
        "content": "User expressed frustration that Mark was handling the deployment pipeline without informing the team.",
        "emotional_valence": -0.5,
        "source_label": "Day 3 checkpoint",
    },
    {
        "id": "c07",
        "day": 4,
        "date": "2026-05-04",
        "topic": "Mark",
        "content": "Mark's deployment broke half of staging. User is 'done trying to explain things to him.'",
        "emotional_valence": -0.85,
        "source_label": "Day 4 checkpoint",
    },
    {
        "id": "c08",
        "day": 6,
        "date": "2026-05-06",
        "topic": "Mark",
        "content": "Manager sided with user on the Mark situation, which resolved some workplace tension.",
        "emotional_valence": 0.4,
        "source_label": "Day 6 checkpoint",
    },
    {
        "id": "c09",
        "day": 1,
        "date": "2026-05-01",
        "topic": "project",
        "content": "User curious and formal — asking about project timeline and architecture decisions.",
        "emotional_valence": 0.2,
        "source_label": "Day 1 checkpoint",
    },
    {
        "id": "c10",
        "day": 7,
        "date": "2026-05-07",
        "topic": "project",
        "content": "User playful and satisfied — project turned out great, wants to demo to the team.",
        "emotional_valence": 0.95,
        "source_label": "Day 7 checkpoint",
    },
]

MAX_DAY = max(c["day"] for c in CHUNK_STORE)


# ─── TF-IDF cosine similarity (no external deps) ─────────────────────────────

def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def build_tf(tokens: list[str]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total = len(tokens)
    return {w: c / total for w, c in counts.items()}


def build_idf(docs: list[list[str]]) -> dict[str, float]:
    N = len(docs)
    df: dict[str, int] = {}
    for doc in docs:
        for w in set(doc):
            df[w] = df.get(w, 0) + 1
    return {w: math.log(N / (1 + d)) for w, d in df.items()}


def tfidf_vector(tf: dict[str, float], idf: dict[str, float]) -> dict[str, float]:
    return {w: tf.get(w, 0) * idf.get(w, 0) for w in idf}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in keys)
    mag_a = math.sqrt(sum(v ** 2 for v in a.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in b.values()))
    return dot / (mag_a * mag_b + 1e-9)


# Pre-compute IDF over chunk store
_corpus_tokens = [tokenize(c["content"]) for c in CHUNK_STORE]
_idf = build_idf(_corpus_tokens)


def semantic_similarity(query: str, chunk_content: str) -> float:
    qt = tokenize(query)
    ct = tokenize(chunk_content)
    q_vec = tfidf_vector(build_tf(qt), _idf)
    c_vec = tfidf_vector(build_tf(ct), _idf)
    return cosine_similarity(q_vec, c_vec)


# ─── Recency score ────────────────────────────────────────────────────────────

def recency_score(day: int, max_day: int = MAX_DAY) -> float:
    """Exponential decay favouring recent chunks. Range [0, 1]."""
    return math.exp(-0.3 * (max_day - day))


# ─── Contradiction detection ──────────────────────────────────────────────────

def detect_contradiction(chunks: list[dict]) -> list[tuple[str, str, str]]:
    """
    Flag pairs of chunks on the same topic where emotional valence differs
    by more than 0.8 — a sign of contradictory context.
    Returns list of (chunk_id_a, chunk_id_b, reason).
    """
    contradictions = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i], chunks[j]
            if a["topic"] == b["topic"]:
                delta = abs(a["emotional_valence"] - b["emotional_valence"])
                if delta >= 0.8:
                    earlier, later = (a, b) if a["day"] < b["day"] else (b, a)
                    direction = "negative to positive" if earlier["emotional_valence"] < 0 else "positive to negative"
                    contradictions.append((
                        earlier["id"],
                        later["id"],
                        f"Topic '{a['topic']}': emotional shift {direction} "
                        f"({earlier['source_label']} vs {later['source_label']})",
                    ))
    return contradictions


# ─── Merger ──────────────────────────────────────────────────────────────────

def _valence_label(v: float) -> str:
    if v > 0.5:
        return "positive"
    if v < -0.5:
        return "negative"
    return "neutral"


def merge_chunks(ranked: list[dict], contradictions: list[tuple]) -> str:
    """
    Build a coherent narrative from ranked chunks, noting contradictions.
    Ordered chronologically for the narrative (most-recent context flagged).
    """
    if not ranked:
        return "No relevant information found."

    # Sort chronologically for narrative
    chrono = sorted(ranked, key=lambda c: c["day"])

    lines = []
    seen_topics: dict[str, list[str]] = {}

    for chunk in chrono:
        topic = chunk["topic"]
        label = _valence_label(chunk["emotional_valence"])
        seen_topics.setdefault(topic, []).append(label)
        lines.append(
            f"• [{chunk['source_label']}] ({label.upper()}) {chunk['content'].strip()}"
        )

    narrative = "\n".join(lines)

    # Append contradiction notices
    if contradictions:
        narrative += "\n\n[!] CONTRADICTIONS DETECTED:\n"
        for ca, cb, reason in contradictions:
            narrative += f"  >> {reason}\n"
        narrative += "\n[NOTE] RESOLUTION: The most recent context is given higher weight. "
        narrative += "Earlier entries reflect past states that have since changed."

    # Append a merged summary based on most-recent chunk
    most_recent = ranked[0]  # already ranked by composite score (recency-weighted)
    narrative += f"\n\n[ANSWER] CURRENT BEST ANSWER (most recent + highest weight):\n"
    narrative += f"   {most_recent['content']}"

    return narrative


# ─── Main retrieval pipeline ─────────────────────────────────────────────────

def retrieve(
    query: str,
    top_k: int = 5,
    recency_weight: float = 0.6,
    semantic_weight: float = 0.25,
    emotion_weight: float = 0.15,
) -> dict:
    """
    Full RAG conflict-resolution pipeline.
    Returns ranked chunks, detected contradictions, and merged answer.
    """
    scored = []
    for chunk in CHUNK_STORE:
        sem = semantic_similarity(query, chunk["content"])
        rec = recency_score(chunk["day"])
        # Emotional weight: absolute value so strongly-felt (+ or -) chunks rank higher
        emo = abs(chunk["emotional_valence"])
        composite = recency_weight * rec + semantic_weight * sem + emotion_weight * emo
        scored.append({**chunk, "_semantic": round(sem, 4), "_recency": round(rec, 4), "_composite": round(composite, 4)})

    # Sort by composite score descending
    scored.sort(key=lambda x: x["_composite"], reverse=True)
    top = scored[:top_k]

    # Only flag contradictions among retrieved chunks
    contradictions = detect_contradiction(top)
    merged = merge_chunks(top, contradictions)

    return {
        "query": query,
        "ranked_chunks": top,
        "contradictions": contradictions,
        "merged_answer": merged,
    }


if __name__ == "__main__":
    result = retrieve("Did I mention anything about my sister?")
    print(f"Query: {result['query']}\n")
    print("=== RANKED CHUNKS ===")
    for c in result["ranked_chunks"]:
        print(f"  [{c['source_label']}] composite={c['_composite']:.3f}  valence={c['emotional_valence']:+.2f}")
        print(f"  {c['content'][:90]}...\n")
    print("=== MERGED ANSWER ===")
    print(result["merged_answer"])
