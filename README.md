# Adaptive Persona Engine

**Three things a long-running chat assistant needs and usually skips: noticing that the user's tone has changed, classifying intent without an API call, and deciding which source wins when two retrieved documents contradict each other.**

<!-- SCREENSHOT: the Streamlit dashboard showing the tone timeline.
     Replace with: ![tone timeline](docs/screenshot-timeline.png) -->
> 📸 *Screenshot placeholder — Streamlit tone timeline with per-day sentiment/formality/curiosity/frustration/playfulness scores.*

> **No hosted demo.** Runs locally with Streamlit — setup below, verified in a clean venv. (An earlier version of this README had a "Live Demo" heading with deploy instructions underneath instead of a link; there is no deployment.)

---

## The problem

An assistant that holds a long relationship with someone accumulates three failure modes that a single-turn chatbot never hits:

1. **Persona drift.** The user who was curious and playful in week one is terse and frustrated in week six. An assistant that keeps the week-one tone reads as oblivious.
2. **Intent classification cost.** Routing every message through an LLM to ask "is this a reminder or a vent?" is slow and expensive for something a linear model can do in microseconds.
3. **Contradictory retrieval.** Retrieval returns two documents, one from March and one from October, that say different things. Ranking by similarity alone will happily hand the model the stale one.

This repo builds a deliberate, dependency-light answer to each — all three offline, no API calls anywhere.

## What it does

- **Tracks five tone dimensions per day** — sentiment, formality, curiosity, frustration, playfulness — and renders a day-by-day timeline rather than one aggregate score.
- **Classifies intent offline** into `reminder` / `emotional-support` / `action-item` / `small-talk` / `unknown` with a TF-IDF + logistic-regression pipeline, in microseconds and with no network call.
- **Resolves conflicting retrieved chunks** using recency-weighted scoring — exponential decay by day — so a newer source outranks an older one at equal similarity.
- **Implements TF-IDF and cosine similarity from scratch** in `rag_resolver.py`, without scikit-learn, to keep the resolution path transparent.
- **Ships a written system design** ([`docs/system_design.md`](docs/system_design.md)) covering the sync architecture.

## Results

Measured by running `intent_classifier.train_and_save()` in a clean venv on Python 3.11.0. **These numbers are weak and reported as-is** — the repo previously contained only a self-assessed scorecard.

| Measured | Value |
|---|---|
| Training examples | **90 total** — 20 each for reminder / emotional-support / action-item / small-talk, **10** for unknown |
| Test split | 18 examples (20%, stratified, `random_state=42`) |
| **Accuracy** | **0.67** |
| Macro F1 | **0.57** |
| Weighted F1 | 0.63 |
| `unknown` class | **precision 0.00, recall 0.00, F1 0.00** |
| Best class | `emotional-support` — precision 1.00, recall 0.75, F1 0.86 |
| Model artifact | 50.9 KB pickle |
| Pipeline | TF-IDF (1–2 grams, 5,000 features, sublinear) → LogisticRegression (C=5.0, `class_weight="balanced"`) |
| Tone dimensions | 5, computed per day |
| Source size | 1,352 lines Python |

**The `unknown` class does not work.** It has 10 training examples and 2 test examples, and the model never predicts it correctly — F1 is exactly 0.00. `self_evaluation.md` describes this as *"unknown recall is intentionally conservative"* and scores classification 4/5. The measured result is that the class is non-functional, which is a different statement and the more useful one.

Spot checks on unseen inputs, showing the real failure pattern:

| Input | Predicted | Confidence | Correct? |
|---|---|---|---|
| `remind me to call mom tomorrow` | `reminder` | 0.760 | ✅ |
| `I feel awful today` | `small-talk` | 0.323 | ❌ should be `emotional-support` |
| `ship the invoice by 5pm` | `reminder` | 0.356 | ❌ should be `action-item` |
| `lol nice weather` | `small-talk` | 0.442 | ✅ |
| `asdf qwerty zxcv` | `small-talk` | 0.228 | ❌ should be `unknown` |

Note that the wrong answers carry low confidence (0.23–0.36) while the right one is 0.76 — so the confidence score is informative even where the label isn't. A calibrated threshold that routes anything under ~0.5 to `unknown` would likely fix the `unknown` class outright, which is the cheapest available improvement.

- **[TODO] Expand the training set.** 90 examples cannot support five classes. *To measure:* grow to ≥100 per class and re-report accuracy and macro F1; state the delta.
- **[TODO] Add a confidence-threshold fallback to `unknown`** and report accuracy before and after. Sweep the threshold from 0.3 to 0.7.
- **[TODO] Cross-validate.** An 18-example test set gives an accuracy figure with error bars wide enough to be nearly uninformative. Use `StratifiedKFold` and report mean ± std.
- **[TODO] The drift detector is entirely unvalidated.** *To measure:* synthesise conversation sets with a known tone shift injected at a known day, then report whether the timeline's five scores move in the expected direction at the expected point.
- **[TODO] The RAG resolver is unvalidated.** *To measure:* build a small set of deliberately contradictory chunk pairs with a known correct winner, and report how often recency-weighting picks it.

## Design decisions and tradeoffs

**Logistic regression, not an LLM, for intent.** Classification runs in microseconds with no key and no network, and the confidence score is a real probability rather than a model's self-report. The cost is visible in the numbers above: a linear model over 90 examples generalises poorly, and an LLM would beat 0.67 accuracy without any training data at all. The tradeoff is defensible for latency and cost; it is not defensible as an accuracy claim, which is why the accuracy is printed above rather than described.

**`class_weight="balanced"` because `unknown` has half the examples.** It corrects the loss weighting but cannot manufacture signal from 10 examples, and the 0.00 F1 shows the limit of that.

**Five separate tone scores, not one sentiment number.** A single sentiment score can't distinguish "frustrated but engaged" from "content but disengaged", which are opposite situations for an assistant. Five dimensions cost five times the computation — irrelevant here, since all five are lexicon-based counts — and give a far more actionable signal.

**Per-day granularity rather than per-message or overall.** Per-message is too noisy to act on; overall hides exactly the drift the module exists to detect. A day is the natural unit for conversational tone.

**TF-IDF hand-implemented in the RAG resolver.** `rag_resolver.py` builds `tf`, `idf`, vectors, and cosine similarity from scratch rather than importing scikit-learn — the conflict-resolution path stays inspectable end to end, and the module has no heavy dependency. The cost is duplicated logic (the intent classifier uses scikit-learn's TF-IDF) and a hand-rolled implementation with no test coverage.

**Recency as exponential decay, not a hard cutoff.** A cutoff discards older context entirely; decay lets a much more similar old document still win over a marginally relevant new one. The decay constant is a tuning knob that has not been tuned.

## Architecture

```
  conversation messages  (data/persona_sample.json)
             |
             +---------------------+---------------------+
             |                     |                     |
             v                     v                     v
  modules/drift_detector  modules/intent_          modules/rag_resolver
  lexicon-based scores    classifier               hand-rolled TF-IDF
                          TF-IDF (sklearn)         + cosine similarity
  per day:                    |                          |
    sentiment                 v                          v
    formality           LogisticRegression         recency-weighted
    curiosity           C=5.0, balanced            exponential decay
    frustration         90 training examples       by day number
    playfulness               |                          |
             |                v                          v
             |          intent + confidence     conflicting chunks
             |          + latency               ranked, newest favoured
             |          model_store/
             |          intent_model.pkl (50.9 KB)
             |                |                          |
             +----------------+--------------------------+
                              |
                              v
                     app.py  (Streamlit)
                     tone timeline + classifier demo + resolver demo

  No network calls anywhere. Everything above runs offline.
```

## Stack

Python · scikit-learn (TF-IDF + LogisticRegression) · pandas · NumPy · Plotly · Streamlit — no LLM, no API key, no network

## Running locally

Verified from a clean venv on Python 3.11.0 (scikit-learn 1.9.0):

```bash
git clone https://github.com/aqsa-svg/persona-engine.git
cd persona-engine

py -3.11 -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

streamlit run app.py            # http://localhost:8501
```

To retrain the classifier and print the classification report reproduced above:

```bash
PYTHONIOENCODING=utf-8 python -c "import sys; sys.path.insert(0,'modules'); \
  import intent_classifier as ic; ic.train_and_save()"
```

The model trains on first use if `modules/model_store/intent_model.pkl` is absent, so there's no separate setup step.

## Known limitations

- **Intent accuracy is 0.67 with a non-functional `unknown` class.** See Results. This is the headline weakness and the first thing to fix.
- **90 training examples for 5 classes.** Everything about the classifier's performance follows from this.
- **The 18-example test set makes every metric noisy.** No cross-validation, no confidence intervals.
- **The drift detector has never been validated.** Five plausible lexicon-based scores are computed; whether they actually track tone shift is unmeasured.
- **The RAG resolver has never been validated**, and its decay constant is untuned.
- **Tone scoring is lexicon-based**, so it misses sarcasm, negation, and anything outside the word lists.
- **`self_evaluation.md` is self-scored**, not externally measured. Where it disagrees with the Results table above, trust the table.
- **`docs/system_design.md` describes a sync architecture that isn't implemented** — it's a design document, not a description of shipped code.
- **No automated tests.** One test-adjacent file exists; there's no suite.
- **Sample data only.** `data/persona_sample.json` is synthetic; nothing here has been run against real conversation history.

## Project layout

```
app.py                          Streamlit dashboard (timeline + both demos)
modules/drift_detector.py       five per-day tone scores, lexicon-based
modules/intent_classifier.py    TF-IDF + LogisticRegression, 90 examples
modules/rag_resolver.py         hand-rolled TF-IDF + recency-weighted resolution
modules/model_store/            trained pickle (created on first run)
data/persona_sample.json        synthetic sample conversations
docs/system_design.md           sync architecture design (not implemented)
self_evaluation.md              author's self-scored rubric
```

---

*The design reasoning here is sound and the intent classifier's measured accuracy is 0.67. Both statements are in this README, because the second one is what makes the first one credible.*
