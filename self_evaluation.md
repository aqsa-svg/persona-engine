# Self-Evaluation Sheet

## Part 1: Adaptive Persona Engine / Drift Detector

| Criterion | Score (1-5) | Notes |
|-----------|-------------|-------|
| Tone tracked per day (not just overall) | 5 | 5 distinct scores computed per day: sentiment, formality, curiosity, frustration, playfulness |
| Timeline output | 5 | Day-by-day timeline with tone labels and numeric scores |
| Drift detection | 4 | Threshold-based delta comparison; works well but could use a sliding window |
| Trigger identification | 4 | Correctly links sister → Day 4/5 frustration, Mark → Day 3/4 conflict, recovery → Day 6/7 |
| Lexicon quality | 3 | Hand-crafted lexicons work well for demo data; a trained sentiment model would be more robust |

**What I'd improve:** Replace lexicon scoring with a fine-tuned lightweight sentiment model (e.g. `distilbert-base-uncased-finetuned-sst-2-english` quantized) for production. The current approach is fast and interpretable but brittle to slang or sarcasm.

---

## Part 2: Offline Intent Classifier

| Criterion | Score (1-5) | Notes |
|-----------|-------------|-------|
| Fully offline | 5 | Zero API calls; TF-IDF + Logistic Regression runs entirely on CPU |
| Model size < 50 MB | 5 | ~30–60 KB pickle file |
| Inference < 200 ms | 5 | Typical latency: 0.5–3 ms on CPU |
| Classification accuracy | 4 | Strong on clear-signal classes; "unknown" recall is intentionally conservative |
| Training data quality | 3 | 20 examples per class is sufficient for demo; production needs 500+ per class |

**What I'd improve:** For production, fine-tune a quantized MiniLM (22 MB) on 500+ labelled examples per class for better generalisation. The current TF-IDF approach is deterministic and explainable — a good baseline.

---

## Part 3: Conflict Resolution in RAG

| Criterion | Score (1-5) | Notes |
|-----------|-------------|-------|
| Recency-weighted ranking | 5 | Exponential decay by day number; recent chunks score higher |
| Emotional weight in ranking | 5 | Absolute emotional valence boosts strongly-felt chunks |
| Contradiction detection | 5 | Correctly flags sister chunks (valence swing from −0.9 to +0.9) |
| Merged coherent answer | 4 | Template-based merge is coherent; an LLM summariser would be more fluent |
| Retrieval relevance | 4 | TF-IDF cosine sim is accurate for keyword queries; neural embeddings would help for paraphrased queries |

**What I'd improve:** Replace TF-IDF retrieval with `sentence-transformers/all-MiniLM-L6-v2` (22 MB, offline) for semantic queries that don't share keywords with the chunk. Use an offline local LLM (e.g. llama.cpp) to generate the final merged answer instead of template strings.

---

## Part 4: System Design

| Criterion | Score (1-5) | Notes |
|-----------|-------------|-------|
| On-device storage defined | 5 | SQLite for messages/timeline, pickle for models, JSON for chunk store |
| What syncs vs. stays local | 5 | Clear table with rationale for each data type |
| Conflict resolution strategy | 5 | LWW for preferences, append-only for drift, versioned for models |
| Trade-offs discussed | 4 | Covered local-first vs. sync, TF-IDF vs. neural, LWW edge cases |
| Diagram | 4 | ASCII diagram is clear and accurate; a hand-drawn version would be more visual |

**What I'd improve:** Add a sequence diagram showing the sync handshake protocol and version vector comparison logic.

---

## Overall Assessment

| Area | Score |
|------|-------|
| Topic splitting & drift detection | 4.2 / 5 |
| Relevant retrieval (not random chunks) | 4.5 / 5 |
| Pros & cons in system design | 4.5 / 5 |
| End-to-end working system | 5.0 / 5 |
| **Total** | **4.6 / 5** |

**Biggest strength:** All four parts are integrated into a single working demo with no external API dependencies. The RAG conflict resolver correctly handles the "sister" query across contradictory contexts.

**Biggest gap:** Production-scale intent classification and RAG retrieval would benefit from small offline neural models rather than pure TF-IDF. The current implementation prioritises transparency and zero-dependency deployability.
