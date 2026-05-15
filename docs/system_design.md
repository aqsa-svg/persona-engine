# System Design: Sync Architecture for Adaptive Persona Engine

## Overview

The system operates on a **local-first** principle: all sensitive user data stays on-device by default. Only anonymised, aggregated signals sync to the cloud for cross-device continuity.

---

## What Lives Where

| Layer | Stored Locally | Synced to Cloud |
|-------|---------------|-----------------|
| **Raw messages** | ✅ Always local | ❌ Never |
| **Persona JSON** (baseline traits) | ✅ Primary copy | ✅ Encrypted snapshot |
| **Tone scores / drift timeline** | ✅ Full history | ✅ Aggregated (day-level) |
| **Intent model** (TF-IDF + LR) | ✅ Bundled in app | ✅ Updated via model registry |
| **RAG chunk store** | ✅ Full chunks + embeddings | ❌ Only chunk IDs + metadata |
| **Contradiction flags** | ✅ Stored locally | ✅ De-identified flags only |
| **User preferences / settings** | ✅ Local | ✅ Synced (last-write-wins) |

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER DEVICE                              │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ Raw Messages │───▶│ Drift Engine │───▶│ Timeline Store   │  │
│  │  (SQLite)    │    │ (Part 1)     │    │ (SQLite)         │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│         │                                        │              │
│         ▼                                        │              │
│  ┌──────────────┐    ┌──────────────┐            │              │
│  │ Intent Model │    │  RAG Chunk   │            │              │
│  │ (Part 2)     │    │  Store+Index │            │              │
│  │ .pkl  <5MB   │    │  (Part 3)    │            │              │
│  └──────────────┘    └──────────────┘            │              │
│                              │                   │              │
└──────────────────────────────┼───────────────────┼─────────────┘
                               │  SYNC LAYER       │
                         (encrypted, delta-only)   │
                               │                   │
┌──────────────────────────────▼───────────────────▼─────────────┐
│                        CLOUD / SERVER                           │
│                                                                 │
│  ┌──────────────────┐    ┌─────────────────────────────────┐   │
│  │ Persona Snapshot │    │ Drift Signals (aggregated,      │   │
│  │ (AES-256 blob)   │    │  no raw text, day-level only)   │   │
│  └──────────────────┘    └─────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────────┐    ┌─────────────────────────────────┐   │
│  │ Model Registry   │    │  Chunk Metadata (IDs only,      │   │
│  │ (versioned .pkl) │    │  no content)                    │   │
│  └──────────────────┘    └─────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## On-Device Storage

| Store | Technology | Purpose |
|-------|-----------|---------|
| Raw messages | **SQLite** | Append-only log, never leaves device |
| Tone/drift timeline | **SQLite** | Queryable history per day |
| RAG chunks | **SQLite + JSON** | Content + emotional metadata |
| Embeddings / TF-IDF index | **Pickle / FAISS** | Fast cosine retrieval |
| Intent model | **Pickle** | Bundled at install, <5 MB |

---

## What Syncs and Why

**Synced (encrypted):**
- **Persona snapshot** — allows continuity across devices (e.g., phone ↔ laptop)
- **Aggregated drift signals** — day-level tone labels only (no raw text), used to train future model versions
- **Model updates** — new `.pkl` files pulled from the model registry when the app updates
- **User preferences** — theme, notification settings (last-write-wins)

**Never synced:**
- Raw message content (privacy)
- Full RAG chunk text (contains personal details)
- Exact timestamps of messages

---

## Conflict Resolution Strategy

### 1. Persona Snapshot (cloud ↔ device)
**Strategy: Last-write-wins with version vectors**

Each persona snapshot carries a `version_id` (UUID + timestamp). When a conflict is detected (two devices wrote diverging snapshots), the system:
1. Compares `updated_at` timestamps
2. Takes the **more recent** snapshot as the base
3. Merges any non-conflicting fields (e.g., `baseline_traits`)
4. Flags to the user if critical fields diverged

### 2. Drift Timeline
**Strategy: Append-only, no conflicts possible**

Each day's entry is keyed by `(user_id, date)`. New devices pull all missing entries chronologically. Since drift entries are computed locally and never edited, conflicts don't arise.

### 3. Intent Model
**Strategy: Immutable versioned artifacts**

Models are versioned (`v1.2.pkl`). Devices always pull the latest version from the registry. No merge needed — the old file is replaced atomically.

### 4. User Preferences
**Strategy: Last-write-wins**

Preferences are scalar values (booleans, strings). The cloud store uses `updated_at` — most recent write wins. Edge case: two simultaneous writes within a 1-second window → cloud timestamp breaks the tie.

---

## Trade-offs

| Decision | Pro | Con |
|----------|-----|-----|
| Local-first storage | Privacy, works offline | Harder to cross-device sync |
| TF-IDF vs. neural embeddings | No GPU, <5 MB, instant | Lower semantic recall |
| Last-write-wins for prefs | Simple, predictable | Can lose a change in race condition |
| Day-level aggregation for sync | Privacy-preserving | Loses intra-day nuance in cloud |
| Append-only drift log | No conflicts, full history | Storage grows over time |

---

## Key Design Principles

1. **Privacy by default** — raw text never leaves the device
2. **Offline-first** — all 4 modules run fully without a network connection
3. **Minimal sync surface** — sync only what is necessary for continuity
4. **Deterministic conflict resolution** — no user prompts needed for most cases
5. **Lightweight models** — all ML components stay under 50 MB for mobile compatibility
