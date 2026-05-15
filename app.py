"""
Adaptive Persona Engine — Streamlit Demo
Covers all 4 parts: Drift Detector, Intent Classifier, RAG Resolver, System Design.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from modules.drift_detector import build_timeline, format_timeline
from modules.intent_classifier import classify, load_model
from modules.rag_resolver import retrieve, CHUNK_STORE

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Adaptive Persona Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load data & models ───────────────────────────────────────────────────────
@st.cache_data
def load_persona_data():
    path = os.path.join(os.path.dirname(__file__), "data", "persona_sample.json")
    with open(path) as f:
        return json.load(f)

@st.cache_resource
def get_intent_model():
    return load_model()

@st.cache_data
def get_timeline(data):
    return build_timeline(data)


persona_data = load_persona_data()
timeline = get_timeline(persona_data)
intent_model = get_intent_model()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("🧠 Adaptive Persona Engine")
st.sidebar.markdown("**Round 2 Submission**")
st.sidebar.markdown("---")
st.sidebar.markdown("**User:** Alex (user_001)")
st.sidebar.markdown("**Period:** May 1–7, 2026 (7 days)")
st.sidebar.markdown("---")
tab_choice = st.sidebar.radio(
    "Navigate to",
    ["Part 1 · Drift Detector", "Part 2 · Intent Classifier",
     "Part 3 · RAG Resolver", "Part 4 · System Design"],
)

# ─────────────────────────────────────────────────────────────────────────────
# PART 1: DRIFT DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
if tab_choice == "Part 1 · Drift Detector":
    st.title("Part 1: Adaptive Persona Drift Detector")
    st.markdown(
        "Tracks mood/tone changes across days, outputs a timeline, and identifies "
        "the **trigger** (person, topic, or event) that caused each drift."
    )

    # Build DataFrame for charts
    rows = []
    for e in timeline:
        rows.append({
            "Day": f"Day {e['day']}",
            "Date": e["date"],
            "Tone": e["tone"],
            "Sentiment": e["scores"]["sentiment"],
            "Formality": e["scores"]["formality"],
            "Curiosity": e["scores"]["curiosity"],
            "Frustration": e["scores"]["frustration"],
            "Playfulness": e["scores"]["playfulness"],
            "Drift": e["drift_detected"],
            "Trigger": e.get("trigger") or "—",
            "Entities": ", ".join(e["entities_mentioned"]) if e["entities_mentioned"] else "—",
        })
    df = pd.DataFrame(rows)

    # ── Timeline chart ──
    st.subheader("Tone Timeline")
    fig = go.Figure()
    metrics = ["Sentiment", "Formality", "Curiosity", "Frustration", "Playfulness"]
    colors  = ["#2ecc71",  "#3498db",   "#9b59b6",    "#e74c3c",      "#f39c12"]
    for metric, color in zip(metrics, colors):
        fig.add_trace(go.Scatter(
            x=df["Day"], y=df[metric], mode="lines+markers",
            name=metric, line=dict(color=color, width=2),
            marker=dict(size=8),
        ))
    # Mark drift days
    drift_days = df[df["Drift"] == True]
    fig.add_trace(go.Scatter(
        x=drift_days["Day"], y=[0] * len(drift_days),
        mode="markers", name="Drift Detected",
        marker=dict(symbol="star", size=16, color="red"),
    ))
    fig.update_layout(
        height=420, xaxis_title="Day", yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Timeline table ──
    st.subheader("Day-by-Day Breakdown")
    display_df = df[["Day", "Date", "Tone", "Drift", "Trigger", "Entities"]].copy()
    display_df["Drift"] = display_df["Drift"].map({True: "⚠️ YES", False: "—"})

    def row_style(row):
        if row["Drift"] == "⚠️ YES":
            return ["background-color: #fff3cd"] * len(row)
        return [""] * len(row)

    st.dataframe(display_df.style.apply(row_style, axis=1), use_container_width=True, hide_index=True)

    # ── Narrative summary ──
    st.subheader("Narrative Summary")
    drift_entries = [e for e in timeline if e["drift_detected"]]
    if drift_entries:
        for e in drift_entries:
            st.warning(
                f"**Day {e['day']} ({e['date']})** — Drift to *{e['tone']}*\n\n"
                f"**Trigger:** {e['trigger']}\n\n"
                f"**Entities involved:** {', '.join(e['entities_mentioned']) if e['entities_mentioned'] else 'none detected'}"
            )
    else:
        st.info("No significant drift detected.")

    with st.expander("Raw timeline text output"):
        st.code(format_timeline(timeline))


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: INTENT CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
elif tab_choice == "Part 2 · Intent Classifier":
    st.title("Part 2: Offline Intent Classifier")
    st.markdown(
        "Fully offline TF-IDF + Logistic Regression pipeline. **No API calls.** "
        "Classifies into: `reminder` · `emotional-support` · `action-item` · `small-talk` · `unknown`"
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        user_input = st.text_area(
            "Enter a message to classify",
            placeholder="e.g. remind me to call the doctor tomorrow",
            height=100,
        )
        classify_btn = st.button("Classify", type="primary")

    with col2:
        st.markdown("**Quick Examples**")
        examples = {
            "Reminder": "remind me to submit the report by Friday",
            "Emotional Support": "I'm feeling really overwhelmed and anxious",
            "Action Item": "can you deploy the latest build to staging",
            "Small Talk": "I had the weirdest dream last night haha",
            "Unknown": "xkjdha sklj asdk banana",
        }
        selected = st.selectbox("Load example", ["— choose —"] + list(examples.keys()))
        if selected != "— choose —":
            user_input = examples[selected]
            st.info(f"Loaded: *{user_input}*")

    if classify_btn and user_input.strip():
        result = classify(user_input.strip(), intent_model)

        st.markdown("---")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Intent", result["intent"])
        col_b.metric("Confidence", f"{result['confidence']:.1%}")
        col_c.metric("Latency", f"{result['latency_ms']:.1f} ms")

        st.subheader("Score Distribution")
        scores_df = pd.DataFrame(
            {"Intent": list(result["all_scores"].keys()),
             "Score": list(result["all_scores"].values())}
        ).sort_values("Score", ascending=True)
        fig2 = px.bar(
            scores_df, x="Score", y="Intent", orientation="h",
            color="Score", color_continuous_scale="blues",
            text=scores_df["Score"].map(lambda v: f"{v:.2%}"),
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(height=300, showlegend=False, xaxis_range=[0, 1])
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Model Info")
    c1, c2, c3 = st.columns(3)
    model_path = os.path.join(os.path.dirname(__file__), "modules", "model_store", "intent_model.pkl")
    size_kb = os.path.getsize(model_path) / 1024 if os.path.exists(model_path) else 0
    c1.metric("Model Type", "TF-IDF + LogReg")
    c2.metric("Model Size", f"{size_kb:.0f} KB")
    c3.metric("Inference Mode", "CPU / fully offline")


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: RAG RESOLVER
# ─────────────────────────────────────────────────────────────────────────────
elif tab_choice == "Part 3 · RAG Resolver":
    st.title("Part 3: Conflict Resolution in RAG")
    st.markdown(
        "Retrieves chunks ranked by **recency × emotional weight × semantic similarity**, "
        "flags contradictions, and returns a merged coherent answer."
    )

    preset_queries = {
        "Sister (contradictory context)": "Did I mention anything about my sister?",
        "Mark / colleague conflict": "What happened with Mark?",
        "Project sentiment": "How did I feel about the project overall?",
        "Custom": "",
    }
    preset = st.selectbox("Choose a query", list(preset_queries.keys()))
    query_text = preset_queries[preset]
    if preset == "Custom":
        query_text = st.text_input("Enter your query", placeholder="e.g. Did I mention my sister?")
    else:
        st.info(f"Query: *{query_text}*")

    col_rw, col_sw, col_ew = st.columns(3)
    recency_w = col_rw.slider("Recency weight", 0.0, 1.0, 0.6, 0.05)
    semantic_w = col_sw.slider("Semantic weight", 0.0, 1.0, 0.25, 0.05)
    emotion_w  = col_ew.slider("Emotion weight", 0.0, 1.0, 0.15, 0.05)
    top_k = st.slider("Top-K chunks", 1, len(CHUNK_STORE), 5)

    if st.button("Retrieve & Resolve", type="primary") and query_text.strip():
        res = retrieve(query_text, top_k=top_k,
                       recency_weight=recency_w, semantic_weight=semantic_w, emotion_weight=emotion_w)

        st.subheader("Ranked Chunks")
        for i, chunk in enumerate(res["ranked_chunks"]):
            valence = chunk["emotional_valence"]
            valence_color = "green" if valence > 0.3 else ("red" if valence < -0.3 else "orange")
            with st.expander(
                f"#{i+1}  [{chunk['source_label']}]  "
                f"composite={chunk['_composite']:.3f}  valence={valence:+.2f}",
                expanded=(i == 0),
            ):
                cols = st.columns(4)
                cols[0].metric("Day", chunk["day"])
                cols[1].metric("Recency", f"{chunk['_recency']:.3f}")
                cols[2].metric("Semantic", f"{chunk['_semantic']:.3f}")
                cols[3].metric("Valence", f"{valence:+.2f}")
                st.markdown(chunk["content"])

        if res["contradictions"]:
            st.subheader("Contradictions Detected")
            for ca, cb, reason in res["contradictions"]:
                st.error(f"⚠️ {reason}")
        else:
            st.success("No contradictions detected among retrieved chunks.")

        st.subheader("Merged Answer")
        answer = res["merged_answer"]
        # Render contradiction block as error, answer block as success
        if "[!] CONTRADICTIONS DETECTED:" in answer:
            parts = answer.split("[!] CONTRADICTIONS DETECTED:")
            st.markdown(parts[0])
            rest = parts[1]
            if "[ANSWER]" in rest:
                contra_part, answer_part = rest.split("[ANSWER]")
                st.error("**Contradictions Detected:**\n" + contra_part.strip())
                st.success("**Current Best Answer:**\n" + answer_part.replace("CURRENT BEST ANSWER (most recent + highest weight):", "").strip())
            else:
                st.error("**Contradictions:**\n" + rest.strip())
        elif "[ANSWER]" in answer:
            parts = answer.split("[ANSWER]")
            st.markdown(parts[0])
            st.success("**Answer:** " + parts[1].replace("CURRENT BEST ANSWER (most recent + highest weight):", "").strip())
        else:
            st.markdown(answer)

    st.markdown("---")
    with st.expander("View full chunk store"):
        chunks_df = pd.DataFrame([
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in CHUNK_STORE
        ])
        st.dataframe(chunks_df[["id", "day", "date", "topic", "emotional_valence", "source_label"]], hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# PART 4: SYSTEM DESIGN
# ─────────────────────────────────────────────────────────────────────────────
elif tab_choice == "Part 4 · System Design":
    st.title("Part 4: Sync Architecture & System Design")

    doc_path = os.path.join(os.path.dirname(__file__), "docs", "system_design.md")
    with open(doc_path) as f:
        st.markdown(f.read())
