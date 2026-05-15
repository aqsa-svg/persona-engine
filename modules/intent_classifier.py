"""
Part 2: Offline Intent Classifier
TF-IDF + Logistic Regression — fully offline, <5MB, <10ms CPU inference.
"""

import os
import pickle
import time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

MODEL_PATH = Path(__file__).parent / "model_store" / "intent_model.pkl"

INTENTS = ["reminder", "emotional-support", "action-item", "small-talk", "unknown"]

# Synthetic training data — 30+ examples per class
TRAINING_DATA = [
    # --- reminder ---
    ("remind me to call the doctor tomorrow", "reminder"),
    ("don't forget to submit the report by Friday", "reminder"),
    ("set an alarm for 7am please", "reminder"),
    ("can you remind me about the meeting at 3pm", "reminder"),
    ("I need a reminder to take my medicine tonight", "reminder"),
    ("please remember to buy groceries on the way home", "reminder"),
    ("note to self: review the contract before signing", "reminder"),
    ("schedule a reminder to water the plants every week", "reminder"),
    ("remind me to follow up with Sarah next Monday", "reminder"),
    ("don't let me forget the dentist appointment", "reminder"),
    ("add a reminder for the team sync at noon", "reminder"),
    ("ping me in two hours about the deployment", "reminder"),
    ("I keep forgetting to charge my laptop, remind me", "reminder"),
    ("set a reminder to call mum this weekend", "reminder"),
    ("please note that I need to submit this by EOD", "reminder"),
    ("alert me when the build finishes", "reminder"),
    ("remind me to review the pull request before bed", "reminder"),
    ("I need to remember the password reset, remind me", "reminder"),
    ("don't forget to cancel the subscription before the trial ends", "reminder"),
    ("schedule a reminder for the quarterly review next week", "reminder"),
    # --- emotional-support ---
    ("I'm feeling really overwhelmed today", "emotional-support"),
    ("I don't know what to do anymore, I'm so stressed", "emotional-support"),
    ("my sister is in the hospital and I'm terrified", "emotional-support"),
    ("I feel like I'm failing at everything", "emotional-support"),
    ("I just need someone to talk to right now", "emotional-support"),
    ("everything feels hopeless lately", "emotional-support"),
    ("I'm anxious about the presentation tomorrow", "emotional-support"),
    ("I had a really bad day and I'm exhausted emotionally", "emotional-support"),
    ("I feel so lonely and I don't know why", "emotional-support"),
    ("I'm scared about my health results", "emotional-support"),
    ("I can't stop crying and I don't even know why", "emotional-support"),
    ("I feel like nobody understands me", "emotional-support"),
    ("I'm struggling with my mental health this week", "emotional-support"),
    ("I just got some really bad news and I'm devastated", "emotional-support"),
    ("I'm so angry and hurt by what happened", "emotional-support"),
    ("I need help dealing with all this pressure", "emotional-support"),
    ("I feel like I'm drowning in responsibilities", "emotional-support"),
    ("I'm really sad about the breakup", "emotional-support"),
    ("I've been feeling numb and detached lately", "emotional-support"),
    ("things are really hard at home right now", "emotional-support"),
    # --- action-item ---
    ("can you fix the bug in the login module", "action-item"),
    ("please send the report to the client today", "action-item"),
    ("update the documentation for the new API", "action-item"),
    ("deploy the latest build to staging", "action-item"),
    ("review the pull request and approve it", "action-item"),
    ("write a test for the edge case we discussed", "action-item"),
    ("refactor the database connection code", "action-item"),
    ("create a ticket for the performance issue", "action-item"),
    ("merge the feature branch into main", "action-item"),
    ("could you help me set up the development environment", "action-item"),
    ("I need you to analyze this log file", "action-item"),
    ("please summarize the meeting notes", "action-item"),
    ("can you generate a list of action items from our discussion", "action-item"),
    ("write an email to the team about the deadline change", "action-item"),
    ("set up the CI pipeline for the new service", "action-item"),
    ("can you look into why the tests are failing", "action-item"),
    ("schedule a meeting with the design team", "action-item"),
    ("translate this document into Spanish please", "action-item"),
    ("create a summary of this research paper", "action-item"),
    ("help me debug this Python script", "action-item"),
    # --- small-talk ---
    ("how are you doing today", "small-talk"),
    ("what's the weather like", "small-talk"),
    ("did you watch the game last night", "small-talk"),
    ("tell me something interesting", "small-talk"),
    ("what do you think about the latest news", "small-talk"),
    ("I had the weirdest dream last night haha", "small-talk"),
    ("do you have any fun facts for me", "small-talk"),
    ("just checking in, how's it going", "small-talk"),
    ("what's your favorite movie", "small-talk"),
    ("I'm just chatting, no agenda", "small-talk"),
    ("this is a nice day isn't it", "small-talk"),
    ("I've been thinking about getting a pet", "small-talk"),
    ("have you heard any good jokes lately", "small-talk"),
    ("let's talk about something random", "small-talk"),
    ("what do you do when you're bored", "small-talk"),
    ("I just finished reading a great book", "small-talk"),
    ("any recommendations for a show to watch", "small-talk"),
    ("I feel like talking today, what should we discuss", "small-talk"),
    ("you know what I love most about Fridays", "small-talk"),
    ("just rambling, don't mind me", "small-talk"),
    # --- unknown ---
    ("xkjdha sklj askd", "unknown"),
    ("42 banana satellite moon", "unknown"),
    ("aaaaaaa", "unknown"),
    ("the color seven smells like Tuesday", "unknown"),
    ("purple monkey dishwasher", "unknown"),
    ("if then else foreach while true false", "unknown"),
    ("Lorem ipsum dolor sit amet", "unknown"),
    ("qwerty uiop asdf ghjkl", "unknown"),
    ("spaghetti code infinity loop debug override", "unknown"),
    ("blue red green yellow purple orange", "unknown"),
]

TEXTS = [t for t, _ in TRAINING_DATA]
LABELS = [l for _, l in TRAINING_DATA]


def train_and_save() -> Pipeline:
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        TEXTS, LABELS, test_size=0.2, random_state=42, stratify=LABELS
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print(classification_report(y_test, preds, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"Model saved to {MODEL_PATH} ({size_kb:.1f} KB)")
    return pipeline


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        print("Model not found, training now...")
        return train_and_save()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def classify(text: str, model: Pipeline | None = None) -> dict:
    """
    Classify a single message. Returns intent, confidence, and latency.
    """
    if model is None:
        model = load_model()

    start = time.perf_counter()
    intent = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    classes = model.classes_.tolist()
    confidence = float(proba[classes.index(intent)])
    all_scores = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

    return {
        "text": text,
        "intent": intent,
        "confidence": round(confidence, 4),
        "all_scores": all_scores,
        "latency_ms": round(elapsed_ms, 2),
    }


if __name__ == "__main__":
    model = load_model()
    tests = [
        "remind me to call the dentist tomorrow",
        "I'm feeling really down today, everything is going wrong",
        "can you deploy the latest build to production",
        "what's up, just chatting",
        "xkjdha asdkjh askldjh",
    ]
    print("\n=== INTENT CLASSIFICATION RESULTS ===\n")
    for t in tests:
        r = classify(t, model)
        print(f"Text:    {r['text']}")
        print(f"Intent:  {r['intent']}  (confidence: {r['confidence']:.2%})")
        print(f"Latency: {r['latency_ms']:.2f}ms")
        print(f"Scores:  {r['all_scores']}")
        print()
