# Neural Network Architecture Research - 2024/2025

> Data sourced from training knowledge (cutoff: May 2025). Web search was unavailable due to rate limits.

---

## 1. Major Architecture Families

### Transformer Evolution

```mermaid
graph TD
    A[Original Transformer 2017] --> B[GPT Series]
    A --> C[BERT / Encoder-Only]
    A --> D[Vision Transformer ViT]
    B --> E[GPT-4 / GPT-4o 2024]
    B --> F[DeepSeek-V2/V3]
    B --> G[Llama 3 / 3.1]
    B --> H[Mistral / Mixtral]
    F --> I[Multi-Head Latent Attention]
    F --> J[DeepSeekMoE]
    H --> K[Sliding Window Attention]
    H --> L[Mixture of Experts]
    A --> M[Hybrid Architectures]
    M --> N[Jamba SSM+Transformer]
    M --> O[Griffin RNN+Attention]
    M --> P[Zamba Mamba+Attention]
```

### State Space Models (SSMs)

```mermaid
graph TD
    A[S4 Structured State Spaces] --> B[Mamba 2023]
    B --> C[Mamba-2 2024]
    C --> D[Improved SSD Algorithm]
    C --> E[2-8x Faster than Mamba-1]
    B --> F[Jamba AI21 Labs]
    F --> G[SSM + Transformer Interleaved]
    F --> H[MoE Layers Integrated]
    B --> I[Zamba Zyphra]
    I --> J[Mamba Backbone + Shared Attention]
    A --> K[Linear Attention Variants]
    K --> L[RetNet Microsoft]
    K --> M[RWKV]
    M --> N[RWKV-5 Eagle]
    M --> O[RWKV-6 Finch]
```

---

## 2. Key Architecture Innovations (2024-2025)

### 2.1 DeepSeek-V2 / V3

| Feature | Detail |
|---------|--------|
| **Multi-Head Latent Attention (MLA)** | Compresses KV cache into a low-rank latent space, reducing KV cache by ~93% |
| **DeepSeekMoE** | Fine-grained MoE with shared + routed experts |
| **Params (V3)** | 671B total, ~37B active per token |
| **Training** | FP8 mixed precision, Multi-Token Prediction (MTP) |
| **Key Result** | Competitive with GPT-4 at fraction of inference cost |

### 2.2 Mixture of Experts (MoE) Trend

```mermaid
graph LR
    A[Dense Model] -->|"All params active"| B[High Compute Cost]
    C[MoE Model] -->|"Sparse routing"| D[Lower Compute Cost]
    C --> E[Router Network]
    E --> F[Expert 1]
    E --> G[Expert 2]
    E --> H[Expert N]
    E -->|"Top-K selection"| I[Only K experts active]
```

**Notable MoE Models:**
- **Mixtral 8x7B** - 8 experts, top-2 routing, 47B total / ~13B active
- **Mixtral 8x22B** - Scaled up, 176B total / ~44B active
- **DeepSeek-V3** - 256 routed + 1 shared expert, top-8 routing
- **Qwen2-MoE** - Alibaba's MoE variant
- **DBRX** - Databricks, 132B total / 36B active, fine-grained 16 experts top-4

### 2.3 Grouped Query Attention (GQA)

```mermaid
graph TD
    subgraph MHA ["Multi-Head Attention"]
        Q1[Q1] --> KV1[K1,V1]
        Q2[Q2] --> KV2[K2,V2]
        Q3[Q3] --> KV3[K3,V3]
        Q4[Q4] --> KV4[K4,V4]
    end
    subgraph GQA ["Grouped Query Attention"]
        Q5[Q1] --> KV5[K1,V1]
        Q6[Q2] --> KV5
        Q7[Q3] --> KV6[K2,V2]
        Q8[Q4] --> KV6
    end
    subgraph MQA ["Multi-Query Attention"]
        Q9[Q1] --> KV7[K1,V1]
        Q10[Q2] --> KV7
        Q11[Q3] --> KV7
        Q12[Q4] --> KV7
    end
```

**Adopted by:** Llama 2/3, Mistral, Gemma, DeepSeek, Qwen2

### 2.4 Mamba-2 (State Space Duality)

- Showed SSMs and attention are mathematically related through **Structured State Space Duality (SSD)**
- Unified framework connecting linear attention and state space models
- 2-8x faster than Mamba-1 with comparable quality
- Enables hardware-efficient implementations on modern GPUs

---

## 3. Positional Encoding Advances

```mermaid
graph TD
    A[Positional Encoding] --> B[Absolute Sinusoidal]
    A --> C[Learned Absolute]
    A --> D[Relative Position]
    D --> E[ALiBi]
    D --> F[RoPE Rotary]
    F --> G[Standard in most 2024-25 LLMs]
    F --> H[YaRN - Extended Context RoPE]
    F --> I[NTK-aware Interpolation]
    F --> J[LongRoPE - 2M+ context]
```

**RoPE (Rotary Position Embeddings)** is now the de facto standard, used in:
Llama 3, Mistral, Qwen2, DeepSeek, Gemma, Phi-3, Command-R

---

## 4. Activation Functions & Normalization

| Component | Traditional | Modern (2024-25) |
|-----------|------------|-------------------|
| **Activation** | ReLU, GELU | SwiGLU (Llama, Mistral, Qwen) |
| **Normalization** | LayerNorm | RMSNorm (faster, no mean centering) |
| **Norm Placement** | Post-Norm | Pre-Norm (standard), sometimes Pre+Post |

### SwiGLU FFN Block

```mermaid
graph LR
    X[Input x] --> L1[Linear W1]
    X --> L2[Linear W3]
    L1 --> S[SiLU/Swish]
    S --> M[Element-wise Multiply]
    L2 --> M
    M --> L3[Linear W2]
    L3 --> O[Output]
```

---

## 5. Long Context Architectures

| Model | Context Length | Method |
|-------|--------------|--------|
| Gemini 1.5 Pro | 1M-10M tokens | Ring Attention + architectural changes |
| Claude 3 | 200K tokens | Undisclosed |
| GPT-4 Turbo | 128K tokens | Undisclosed |
| Llama 3.1 | 128K tokens | RoPE scaling + progressive training |
| Command-R+ | 128K tokens | Sliding window + global attention |
| Yi-34B | 200K tokens | Extended YaRN |

---

## 6. Multimodal Architectures

```mermaid
graph TD
    subgraph Inputs
        T[Text Tokens]
        I[Image Patches / ViT]
        Au[Audio Encoder]
        V[Video Frames]
    end
    subgraph Projection
        I --> IP[Vision Projector / Adapter]
        Au --> AP[Audio Projector]
        V --> VP[Video Projector]
    end
    IP --> LLM[Large Language Model Backbone]
    AP --> LLM
    VP --> LLM
    T --> LLM
    LLM --> Out[Unified Output]
```

**Notable multimodal models:**
- **GPT-4o** - Native multimodal (text, vision, audio, video in/out)
- **Gemini 1.5** - Native multimodal with long context
- **LLaVA 1.5/1.6** - Vision-language with CLIP + Vicuna/Llama
- **Qwen-VL / Qwen2-VL** - Strong open-source vision-language
- **Phi-3 Vision** - Small but capable multimodal

---

## 7. Training Innovations

### Multi-Token Prediction (MTP)
- Predicts multiple future tokens simultaneously during training
- Used by DeepSeek-V3, Meta research
- Improves sample efficiency and downstream performance
- Can be used for speculative decoding at inference

### Distillation at Scale
- DeepSeek-R1 distilled reasoning capabilities from larger models
- Smaller models trained to mimic chain-of-thought behavior
- 7B-70B distilled models approaching larger model reasoning

---

## 8. Efficiency Trends

```mermaid
graph TD
    A[Efficiency Research] --> B[Quantization]
    A --> C[Sparse Attention]
    A --> D[MoE Routing]
    A --> E[KV Cache Optimization]
    A --> F[Speculative Decoding]
    B --> B1[GPTQ / AWQ / GGUF]
    B --> B2[FP8 Training DeepSeek-V3]
    B --> B3[1-bit LLMs BitNet]
    C --> C1[Flash Attention 2/3]
    C --> C2[Sliding Window]
    C --> C3[Sparse + Dense Hybrid]
    E --> E1[Multi-Head Latent Attention]
    E --> E2[Paged Attention vLLM]
    E --> E3[GQA / MQA]
    F --> F1[Draft model generates candidates]
    F --> F2[Main model verifies in parallel]
```

### BitNet (1-bit LLMs)
- Microsoft research on ternary weight models (-1, 0, 1)
- BitNet b1.58: each weight is {-1, 0, +1}
- Matches full precision at large scale with dramatically lower compute
- Potential for specialized hardware acceleration

---

## 9. Key Models Summary Table

| Model | Org | Params | Architecture Highlights |
|-------|-----|--------|------------------------|
| GPT-4o | OpenAI | Undisclosed | Native multimodal, unified model |
| Claude 3 Opus/Sonnet | Anthropic | Undisclosed | Constitutional AI, 200K context |
| Gemini 1.5 Pro | Google | Undisclosed | 1M+ context, native multimodal |
| Llama 3.1 405B | Meta | 405B dense | GQA, RoPE, SwiGLU, 128K context |
| DeepSeek-V3 | DeepSeek | 671B MoE | MLA, DeepSeekMoE, FP8, MTP |
| Mistral Large 2 | Mistral | 123B | Sliding window, function calling |
| Mixtral 8x22B | Mistral | 176B MoE | 8 experts, top-2 routing |
| Qwen2-72B | Alibaba | 72B | GQA, SwiGLU, RoPE, YaRN |
| Phi-3 | Microsoft | 3.8-14B | Small model, high quality data |
| Jamba | AI21 | 52B MoE | SSM-Transformer hybrid |
| Command-R+ | Cohere | 104B | RAG-optimized, 128K context |
| DBRX | Databricks | 132B MoE | Fine-grained 16 experts |

---

*Note: This data reflects knowledge up to May 2025. For the very latest developments (May 2025 - Feb 2026), a web search would be needed once rate limits reset.*
