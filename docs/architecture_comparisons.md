# Neural Network Architecture Comparisons

## Attention Mechanism Comparison

```mermaid
graph TB
    subgraph Complexity
        direction LR
        A1["Standard Attention<br/>O(n²) time & memory"]
        A2["Flash Attention<br/>O(n²) time, O(n) memory"]
        A3["Linear Attention<br/>O(n) time & memory"]
        A4["Sliding Window<br/>O(n·w) time & memory"]
        A5["State Space Model<br/>O(n) time & memory"]
    end
    A1 -->|"IO-aware"| A2
    A1 -->|"kernel approx"| A3
    A1 -->|"local context"| A4
    A1 -->|"replace entirely"| A5
```

## Dense vs MoE vs SSM Tradeoffs

```mermaid
quadrantChart
    title Architecture Tradeoffs
    x-axis Low Inference Cost --> High Inference Cost
    y-axis Low Quality --> High Quality
    quadrant-1 "Ideal but rare"
    quadrant-2 "Dense Leaders"
    quadrant-3 "Efficient but weaker"
    quadrant-4 "Costly and weak"
    "Llama 3.1 405B": [0.85, 0.9]
    "GPT-4": [0.9, 0.95]
    "DeepSeek-V3 MoE": [0.45, 0.88]
    "Mixtral 8x7B": [0.35, 0.7]
    "Mamba-2 3B": [0.15, 0.55]
    "Phi-3 Mini": [0.12, 0.65]
    "RWKV-6": [0.18, 0.5]
    "Jamba": [0.4, 0.72]
```

## Transformer Block: Standard vs Modern

### Standard Transformer Block (2017)
```mermaid
graph TD
    I[Input] --> LN1[LayerNorm]
    LN1 --> MHA[Multi-Head Attention<br/>Learned Pos Embed<br/>Dense KV per head]
    MHA --> R1[+ Residual]
    I --> R1
    R1 --> LN2[LayerNorm]
    LN2 --> FFN[FFN<br/>ReLU activation<br/>4x expansion]
    FFN --> R2[+ Residual]
    R1 --> R2
    R2 --> O[Output]
```

### Modern Transformer Block (2024-25)
```mermaid
graph TD
    I[Input] --> RN1[RMSNorm Pre-Norm]
    RN1 --> GQA[Grouped Query Attention<br/>RoPE Embeddings<br/>Shared KV heads]
    GQA --> R1[+ Residual]
    I --> R1
    R1 --> RN2[RMSNorm Pre-Norm]
    RN2 --> SG[SwiGLU FFN<br/>SiLU gated activation<br/>8/3x expansion]
    SG --> R2[+ Residual]
    R1 --> R2
    R2 --> O[Output]
```

## Hybrid Architecture Patterns

```mermaid
graph TD
    subgraph Jamba["Jamba (AI21) - Interleaved"]
        J1[Mamba Block] --> J2[Mamba Block]
        J2 --> J3[Attention + MoE Block]
        J3 --> J4[Mamba Block]
        J4 --> J5[Mamba Block]
        J5 --> J6[Attention + MoE Block]
    end

    subgraph Zamba["Zamba (Zyphra) - Shared Attention"]
        Z1[Mamba Block] --> Z2[Mamba Block]
        Z2 --> Z3[Mamba Block]
        Z3 --> Z4[Mamba Block]
        Z4 --> Z5[Mamba Block]
        Z5 --> Z6[Mamba Block]
        Z3 -.->|"Shared Attn Layer"| ZA[Single Attention Block]
        Z6 -.->|"Shared Attn Layer"| ZA
    end

    subgraph Griffin["Griffin (Google) - Gated RNN"]
        G1[Local Attn Block] --> G2[Recurrence RLKV Block]
        G2 --> G3[Local Attn Block]
        G3 --> G4[Recurrence RLKV Block]
    end
```

## KV Cache Memory Comparison

```mermaid
graph LR
    subgraph Standard["Standard MHA (e.g. GPT-3)"]
        S1["32 heads × 128 dim × 2<br/>= 8192 per layer per token"]
    end
    subgraph GQA_KV["GQA (e.g. Llama 3)"]
        G1["8 KV heads × 128 dim × 2<br/>= 2048 per layer per token<br/>(4x reduction)"]
    end
    subgraph MLA_KV["MLA (e.g. DeepSeek-V2)"]
        M1["Latent dim 512 × 1<br/>= 512 per layer per token<br/>(16x reduction)"]
    end
    Standard -->|"4x savings"| GQA_KV
    GQA_KV -->|"4x savings"| MLA_KV
```

## Scaling Laws Visualization

```mermaid
graph TD
    A[Chinchilla Optimal<br/>2022] --> B["Tokens ≈ 20× Params"]
    B --> C["Llama Approach 2023-24<br/>Over-train on more data"]
    C --> D["Smaller model + more tokens<br/>= better inference efficiency"]
    D --> E["Llama 3 8B: 15T tokens<br/>~1875x params in data"]

    F[Scaling Dimensions] --> G[Parameters N]
    F --> H[Data D tokens]
    F --> I[Compute C FLOPs]
    F --> J["Inference Budget<br/>(new axis 2024+)"]
```

## Research Directions 2024-2025

```mermaid
mindmap
  root((Neural Net<br/>Research))
    Efficiency
      Quantization
        1-bit BitNet
        FP8 Training
        INT4 Inference
      Sparse Compute
        MoE Routing
        Conditional Compute
      Cache Optimization
        MLA
        Paged Attention
        GQA/MQA
    Architecture
      SSM Hybrids
        Jamba
        Zamba
        Griffin
      Long Context
        Ring Attention
        RoPE Scaling
        1M+ tokens
      Reasoning
        Chain-of-Thought
        Tree-of-Thought
        DeepSeek-R1
    Multimodal
      Vision-Language
        LLaVA
        Qwen-VL
      Audio
        Whisper v3
        GPT-4o voice
      Video
        Gemini native
        Long video understanding
    Training
      Multi-Token Prediction
      Distillation
      RLHF / DPO / GRPO
      Synthetic Data
```

---

*Knowledge cutoff: May 2025*
