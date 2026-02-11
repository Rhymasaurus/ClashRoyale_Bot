# Prompt Spec vs Codebase Architecture - Key Differences

> Comparison of the "Lead AI Researcher" prompt against the existing ClashRoyale_Bot codebase design (`docs/main`, `docs/TeacherLearning`, `digrams/infrastructure.mermaid`)

---

## Overview Alignment

```mermaid
graph LR
    subgraph Prompt["Prompt Spec"]
        P1["20-50 layer heterogeneous workers"]
        P2["Imitation Learning ONLY<br/>Top 1% human data priority"]
        P3["JSON logs input"]
        P4["tf.keras Functional API"]
        P5["Denoising blunders"]
        P6["Knowledge Distillation<br/>between specialists"]
        P7["Adaptive LR/Batch/Dropout"]
        P8["Strategic Analysis"]
        P9["Mutations / Evolution"]
    end
    subgraph Codebase["Codebase Design"]
        C1["Teacher-Student dual model"]
        C2["RL + Imitation hybrid"]
        C3["Experience logs to S3<br/>state,action,reward,next_state"]
        C4["TFLite for students<br/>Large TF for teacher"]
        C5["Not mentioned"]
        C6["Teacher → Student distillation<br/>one direction only"]
        C7["Not mentioned"]
        C8["GetMoveValue + LLM lookup"]
        C9["Not mentioned"]
    end

    P1 -.-|"CONFLICT"| C1
    P2 -.-|"CONFLICT"| C2
    P3 -.-|"PARTIAL MATCH"| C3
    P4 -.-|"MATCH"| C4
    P5 -.-|"MISSING"| C5
    P6 -.-|"CONFLICT"| C6
    P7 -.-|"MISSING"| C7
    P8 -.-|"PARTIAL MATCH"| C8
    P9 -.-|"MISSING"| C9
```

---

## Difference 1: Worker Architecture - CONFLICT

### Prompt says:
> "Multiple heterogeneous TensorFlow workers (20-50 layers/parameters)"
> Workers have distinct specializations (e.g., "Defensive specialist", "Aggressive specialist")

### Codebase says:
> All student models are **identical copies** of the same distilled model from the teacher.
> There is ONE teacher and N identical students.

```mermaid
graph TD
    subgraph Prompt_Model["Prompt: Heterogeneous Workers"]
        W1["Worker A<br/>Defensive Specialist<br/>30 layers"]
        W2["Worker B<br/>Aggressive Specialist<br/>25 layers"]
        W3["Worker C<br/>Counter Specialist<br/>40 layers"]
        W4["Worker D<br/>Elixir Management<br/>20 layers"]
        W1 -.->|"cross-pollinate"| W2
        W2 -.->|"cross-pollinate"| W3
    end

    subgraph Codebase_Model["Codebase: Homogeneous Students"]
        T["Teacher Model<br/>(Large, GPU)"]
        S1["Student Copy 1<br/>(Identical TFLite)"]
        S2["Student Copy 2<br/>(Identical TFLite)"]
        S3["Student Copy N<br/>(Identical TFLite)"]
        T -->|"distill same model"| S1
        T -->|"distill same model"| S2
        T -->|"distill same model"| S3
    end
```

**Key difference:** The prompt envisions a **population of diverse specialists** that evolve. The codebase has a **single teacher producing clones**. These are fundamentally different paradigms.

**Impact:** The prompt's "mutations" and "evolution" concept has no counterpart in the codebase. There is no mechanism for workers to have different architectures or for cross-worker knowledge transfer.

---

## Difference 2: Learning Paradigm - CONFLICT

### Prompt says:
> "The primary objective is Imitation Learning; workers must prioritize moves that align with Top 1% Professional human data over random exploration."

### Codebase says:
> Training Loop uses "RL + Imitation" (infrastructure.mermaid line 53)
> Experience data includes `reward` and `next_state` (docs/main lines 74-76) — these are RL constructs

```mermaid
graph TD
    subgraph Prompt_Learning["Prompt: Pure Imitation"]
        HD["Human Expert Data<br/>Top 1% Only"] --> IL["Imitation Learning"]
        IL --> Policy["Policy that mimics humans"]
        X["RL Exploration"] -.->|"DEPRIORITIZED"| Policy
    end

    subgraph Codebase_Learning["Codebase: RL + Imitation Hybrid"]
        HD2["Student Experience<br/>self-generated"] --> RL["RL Training"]
        HE["Human Data?<br/>Not yet defined"] --> IM["Imitation Learning"]
        RL --> Teacher["Teacher Policy"]
        IM --> Teacher
        Teacher --> Distill["Distilled Student"]
    end
```

**Key difference:** The prompt demands human data as the primary signal. The codebase generates its own data through self-play (students play matches, collect experience). There is **no pipeline for ingesting external human replay data** in the codebase design.

**Impact:** The prompt needs a human replay ingestion system that doesn't exist in the codebase. The codebase's `(state, action, reward, next_state, done)` format is RL-native, not IL-native.

---

## Difference 3: Data Format - PARTIAL MATCH

### Prompt says:
> "Structured JSON logs (Loss, Accuracy, Entropy, and specific game-state Success/Failure snapshots)"

### Codebase says:
> Experience logs: `(state, action, reward, next_state, done)` + model logits
> Teacher logs: Video/Recording, Actions, Plays, Model version, Date/Time, Win/Lose

```mermaid
graph LR
    subgraph Prompt_Data["Prompt Expects"]
        J1["loss: float"]
        J2["accuracy: float"]
        J3["entropy: float"]
        J4["game_state_snapshots[]"]
        J5["success/failure flags"]
    end

    subgraph Codebase_Data["Codebase Generates"]
        D1["state: tensor"]
        D2["action: int/vector"]
        D3["reward: float"]
        D4["next_state: tensor"]
        D5["done: bool"]
        D6["logits: vector (optional)"]
        D7["video: recording"]
        D8["win/lose: bool"]
    end

    J1 -.->|"NOT in codebase"| D1
    J2 -.->|"NOT in codebase"| D1
    J3 -.->|"NOT in codebase"| D1
    J4 -.-|"SIMILAR to"| D1
    J5 -.-|"SIMILAR to"| D8
```

**Key difference:** The prompt expects training metrics (loss, accuracy, entropy) as input. The codebase generates raw experience tuples. The prompt's data is **post-training diagnostic data**; the codebase's data is **pre-training raw experience**.

**Impact:** These serve different purposes. The prompt wants to analyze how workers are performing. The codebase feeds raw gameplay into the teacher. Both are needed but at different stages.

---

## Difference 4: Knowledge Distillation - CONFLICT

### Prompt says:
> "Extract successful sub-strategies from one worker and merge into another worker"
> Bidirectional, peer-to-peer distillation between specialists

### Codebase says:
> "Distillation: Teacher → Student" (one direction only)
> No peer-to-peer worker communication

```mermaid
graph TD
    subgraph Prompt_KD["Prompt: Peer-to-Peer Distillation"]
        WA["Defensive Worker"] -->|"share defense logic"| WB["Aggressive Worker"]
        WB -->|"share attack logic"| WA
        WA -->|"share"| WC["Balanced Worker"]
        WB -->|"share"| WC
    end

    subgraph Codebase_KD["Codebase: Top-Down Distillation"]
        Teacher2["Teacher"] -->|"distill"| SA["Student A"]
        Teacher2 -->|"distill"| SB["Student B"]
        Teacher2 -->|"distill"| SC["Student C"]
        SA -.->|"experience logs"| Teacher2
        SB -.->|"experience logs"| Teacher2
        SC -.->|"experience logs"| Teacher2
    end
```

**Key difference:** The prompt imagines a **population-based** approach where workers share knowledge laterally. The codebase uses a **hub-and-spoke** model where all knowledge flows through the teacher.

**Impact:** The codebase architecture cannot support the prompt's distillation model without a major redesign. Workers don't know about each other.

---

## Difference 5: Denoising - MISSING FROM CODEBASE

### Prompt says:
> "Identify and flag noisy human data (blunders) to prevent workers from learning suboptimal patterns"

### Codebase says:
> No mention of data quality filtering anywhere. All experience data is treated equally.

**Impact:** The codebase has no mechanism to:
- Score move quality
- Filter bad experiences
- Weight experiences by quality
- Detect blunders/suboptimal play

The `GetMoveValue` function in `TeacherLearning` is the closest concept, but it evaluates moves after the fact — it doesn't filter training data.

---

## Difference 6: Adaptive Tuning - MISSING FROM CODEBASE

### Prompt says:
> "Provide specific values for learning_rate, batch_size, and dropout based on loss curves and win-rate logs"

### Codebase says:
> No hyperparameter management system. No loss curve monitoring. No win-rate tracking infrastructure.

**Impact:** The codebase has no:
- Training metric collection pipeline
- Hyperparameter configuration system
- Any mechanism for dynamic tuning

---

## Difference 7: Evolutionary Mutations - MISSING FROM CODEBASE

### Prompt says:
> "Output precise mutations (hyperparameter tweaks or architectural adjustments) to evolve the next generation of workers"

### Codebase says:
> Model update is teacher distillation only. No evolutionary/genetic approach.

```mermaid
graph TD
    subgraph Prompt_Evo["Prompt: Evolutionary"]
        Gen1["Generation 1<br/>Workers A,B,C,D"] -->|"evaluate fitness"| Select["Selection"]
        Select -->|"mutate best"| Gen2["Generation 2<br/>Mutated Workers"]
        Gen2 -->|"evaluate"| Select2["Selection"]
        Select2 -->|"mutate"| Gen3["Generation 3"]
    end

    subgraph Codebase_Evo["Codebase: Distillation Loop"]
        Train["Teacher trains"] --> Dist["Distill"] --> Deploy["Deploy students"]
        Deploy -->|"collect data"| Train
    end
```

**Impact:** The prompt describes a **neuroevolution** strategy. The codebase uses a **gradient-based training + distillation** loop. These are entirely different optimization paradigms.

---

## Difference 8: Strategic Analysis - PARTIAL MATCH

### Prompt says:
> "Translate raw game-state metrics into high-level strategic advice"
> Example: "Worker A loses 80% of games where center is contested"

### Codebase says:
> `GetMoveValue` evaluates individual moves
> `Generate global model` uses LLM to look up card counters online
> No aggregate statistical analysis system

**Key difference:** The prompt wants **macro-level pattern recognition** across many games. The codebase's `GetMoveValue` operates at the **micro-level** of individual moves. The LLM lookup in `TeacherLearning` is the closest match but is external knowledge, not learned analysis.

---

## Difference 9: State Space Acknowledgment

### Prompt says:
> "Global optimum of a $1.37 \times 10^{137}$ state space"

### Codebase says:
> No explicit state space analysis. State represented as `(state, action, reward, next_state, done)` tuples. Vision module converts pixels to structured state.

**Impact:** A $10^{137}$ state space is larger than Go ($10^{170}$ positions but $10^{360}$ games). With 20-50 layer models and no search/planning component, neither the prompt nor the codebase addresses how to actually navigate this space. The codebase's Physics + State Engine could help with state compression, but it's not designed for it.

---

## Summary Table

| Aspect | Prompt Spec | Codebase Design | Status |
|--------|------------|-----------------|--------|
| Worker diversity | Heterogeneous specialists | Identical student clones | **CONFLICT** |
| Learning method | Imitation-first, human data | RL + Imitation hybrid, self-play | **CONFLICT** |
| Data source | Top 1% human replays | Self-generated bot experience | **CONFLICT** |
| Data format | JSON training metrics | Raw experience tuples + video | **PARTIAL** |
| Distillation | Peer-to-peer between workers | Teacher → Student only | **CONFLICT** |
| Denoising | Blunder detection & filtering | Not addressed | **MISSING** |
| Hyperparameter tuning | Adaptive per worker | Not addressed | **MISSING** |
| Evolution/mutations | Neuroevolution of workers | Gradient training + distill | **CONFLICT** |
| Strategic analysis | Aggregate macro patterns | Per-move micro evaluation | **PARTIAL** |
| State space handling | Acknowledged ($10^{137}$) | Implicit (no analysis) | **MISSING** |
| Framework | tf.keras Functional API | TF + TFLite | **MATCH** |
| 20-50 layer constraint | Explicit | Not specified (lightweight) | **PARTIAL** |

---

## Architecture Gap Visualization

```mermaid
graph TD
    subgraph EXISTS["What the Codebase Has"]
        style EXISTS fill:#2d5a2d,color:#fff
        E1["Teacher-Student dual model"]
        E2["TFLite deployment"]
        E3["S3 experience storage"]
        E4["Docker containerization"]
        E5["Vision → Physics → Model → Control pipeline"]
        E6["Auto-scaling infrastructure"]
        E7["GetMoveValue function"]
    end

    subgraph NEEDED["What the Prompt Requires but Codebase Lacks"]
        style NEEDED fill:#8b2500,color:#fff
        N1["Human replay ingestion pipeline"]
        N2["Heterogeneous worker population"]
        N3["Peer-to-peer distillation"]
        N4["Blunder detection / data denoising"]
        N5["Hyperparameter tracking & tuning"]
        N6["Evolutionary mutation system"]
        N7["Aggregate strategic analysis"]
        N8["JSON training metrics pipeline"]
        N9["Worker fitness evaluation"]
    end

    subgraph SHARED["Shared / Compatible"]
        style SHARED fill:#2d4a7a,color:#fff
        S1["TensorFlow / Keras"]
        S2["Knowledge distillation concept"]
        S3["Game state representation"]
        S4["Move valuation"]
    end
```

---

*The prompt and codebase share the same domain and framework, but describe fundamentally different training paradigms. The codebase is a hub-and-spoke RL system. The prompt describes a population-based evolutionary IL system. Reconciling these requires choosing one paradigm or designing a hybrid.*
