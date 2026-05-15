# Adaptive Persona Engine

End-to-end system covering persona drift detection, offline intent classification, RAG conflict resolution, and sync architecture design.

## Live Demo

> Deploy to Streamlit Community Cloud by connecting this repo and setting the main file to `app.py`.

## Quick Start

```bash
pip install -r requirements.txt
# Train the intent classifier (one-time, ~2 seconds)
python modules/intent_classifier.py
# Launch the Streamlit demo
streamlit run app.py
```

## Project Structure

```
persona-engine/
├── app.py                          # Streamlit demo (all 4 parts)
├── data/
│   └── persona_sample.json         # 7-day synthetic persona data
├── modules/
│   ├── drift_detector.py           # Part 1: Tone/mood drift analysis
│   ├── intent_classifier.py        # Part 2: Offline TF-IDF + LR classifier
│   ├── rag_resolver.py             # Part 3: Conflict-aware RAG retrieval
│   └── model_store/
│       └── intent_model.pkl        # Saved classifier (~30 KB)
├── docs/
│   └── system_design.md            # Part 4: Sync architecture design
├── self_evaluation.md
├── requirements.txt
└── README.md
```

## Part 1 — Adaptive Persona Drift Detector

Tracks 5 tone dimensions per day across a 7-day conversation window:

- **Sentiment** (positive/negative valence)
- **Formality** (formal vs. casual language)
- **Curiosity** (question density, wonder-markers)
- **Frustration** (negative affect markers)
- **Playfulness** (humour, emojis, casual energy)

Drift is flagged when consecutive-day deltas exceed thresholds. Triggers are identified by correlating drift days with entities (people, topics) mentioned that day.

**Example output:**
```
Day 1 (2026-05-01): CURIOUS & FORMAL
Day 4 (2026-05-04): CASUAL & FRUSTRATED  *** DRIFT DETECTED ***
  Trigger: sister health crisis mentioned; conflict with Mark
Day 7 (2026-05-07): PLAYFUL              *** DRIFT DETECTED ***
  Trigger: sister recovery; mood lifted
```

## Part 2 — Offline Intent Classifier

| Property | Value |
|----------|-------|
| Algorithm | TF-IDF (bigrams) + Logistic Regression |
| Model size | ~30–60 KB |
| Inference time | 0.5–3 ms on CPU |
| Classes | reminder · emotional-support · action-item · small-talk · unknown |
| External API calls | None |

The model is trained on 100+ labelled examples and saved as a pickle. It loads in <100ms and classifies in <5ms.

## Part 3 — Conflict Resolution in RAG

Given a query like *"Did I mention anything about my sister?"*, the resolver:

1. **Retrieves** all relevant chunks using TF-IDF cosine similarity
2. **Ranks** by composite score: `0.6 × recency + 0.25 × semantic + 0.15 × |emotional_valence|`
3. **Detects contradictions** when same-topic chunks have emotional valence delta ≥ 0.8
4. **Merges** into a coherent chronological narrative, flagging contradictions and surfacing the most recent context as the authoritative answer

The "sister" query finds 5 chunks spanning Days 3–7 with valences ranging from −0.9 to +0.9, correctly flagging the contradiction and resolving it in favour of the most recent (positive) context.

## Part 4 — System Design

See [docs/system_design.md](docs/system_design.md) for the full design including:

- On-device storage (SQLite + pickle)
- What syncs vs. stays local
- Conflict resolution strategy (LWW, append-only, versioned models)
- ASCII architecture diagram
- Trade-off analysis

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Drift scoring | Custom lexicon + Python | Zero deps, fully interpretable |
| Intent classifier | scikit-learn TF-IDF + LR | <1 MB, <5 ms, offline |
| RAG retrieval | Custom TF-IDF cosine sim | No embedding model needed |
| Demo UI | Streamlit | Fast to build, easy to deploy |
| Visualisation | Plotly | Interactive charts |
| Storage | SQLite / JSON / Pickle | Portable, no DB server needed |

## Self-Evaluation

See [self_evaluation.md](self_evaluation.md) — overall score: **4.6 / 5**

## Decisions Explained

**Why TF-IDF over sentence-transformers?**
TF-IDF + Logistic Regression hits <5 MB and <5 ms — well within the 50 MB / 200 ms constraints with large headroom. A quantized MiniLM would improve semantic recall at the cost of a 22 MB download and ~50 ms inference — a valid upgrade path for v2.

**Why lexicon-based drift scoring?**
Fully offline, deterministic, and interpretable. Each score can be traced to specific words. A fine-tuned sentiment model would be more robust to sarcasm, but the lexicon approach is transparent for demo/review purposes.

**Why local-first sync architecture?**
Raw message content is sensitive. Syncing only aggregated, anonymised signals preserves privacy while still enabling cross-device continuity for persona state.
