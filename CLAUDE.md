## Goal
- Build and compare novel architectures for character-level language modeling on TinyShakespeare, exploring approaches beyond standard autoregressive transformers.

## Constraints & Preferences
- MLX framework on Apple Silicon, typically 300-second time budget per experiment
- TinyShakespeare dataset (~1M characters), dim=64 baseline for fair comparison
- Polish-language user ("researchuj kolejne architektury"), prefers to choose next direction from options

## Progress
### Done
- **Masked diffusion LM** (`diff_char.py`): 1.781 BPC (old 0-100%-mask eval) – non-autoregressive. New fixed 50%-mask eval: ~2.65-2.96 BPC.
- **Cosine masking schedule** added to `diff_char.py`, beats uniform. Scaled (dim=128, L=6, H=8, cosine, 600s): 2.654 BPC.
- **gMLP/MLP-Mixer** (`mixer_lm.py`): Spatial Gating Unit with learned L×L lower-triangular W + SwiGLU FFN. **1.923 BPC** (dim=64, L=4, seq=512, 300s) – 7.18M steps (24K/s). W analysis: 60-80% energy in lags 1-3, final layer is readout integrator (3-5× higher row norms). Learned > identity > conv.
- **gMLP param-matched** (seq=64, ~235K params): gMLP 2.364 vs transformer 2.392 BPC — only 1.2% gap. At >1M params transformer wins. **gMLP's edge is compute speed, not params.**
- **ACT LM** (`act_lm.py`): Hard (5.048 BPC), soft/cosmetic (2.217 BPC, depth=1.00), freeze (2.810 BPC, depth=1.05). Root cause: stop_gradient'd halting can't learn per-token depth.
- **Joint AR+diffusion** (`hybrid_lm.py`): Objectives fight (2.718 summed, 5.097 two-phase).
- **Confidence refinement** (`refine_lm.py`): Changes 97-98% of tokens, destroys coherence.
- **Mask bug found/fixed**: `mx.arange(L) >= mx.arange(L)[:, None]` is FUTURE-LEAKING upper triangular. Only hMSA affected. Fixed: 3.239 BPC.
- **HLA LM** (`hla_lm.py`): Hierarchical linearized attn (φ=ReLU+ε, U-Net). 3.198 BPC.
- **Flat linearized attn** (`flat_attn.py`): 4 blocks, φ=elu+1, cumsum outer products. 3.678 BPC.
- **hMSA** (`hmsa_lm.py`): U-Net multi-scale softmax (window=128 + stride 2/4). 3.239 BPC.
- **Log-Dense attn** (`logdense_lm.py`): O(log L) pattern (window=64 + log offsets 1,2,4,8...). 3.165 BPC (W=64). W=128: 3.274. W=0 (pure log): NaN.
- **Chunked FLASH** (`flash_lm.py`): Softmax intra-chunk + elu+1 inter-chunk. C=32: **2.595 BPC** (best alternative). C=64: 2.610. C=128: 2.772. C=512 (1 chunk): 3.374.
- **Windowed-only without RoPE** (`window_lm.py`): W=32: 2.582 BPC. W=512: 2.708. Pure local with learned abs pos — FLASH inter-chunk adds nothing.
- **Windowed RoPE ablation** (via `train.py`): **CRITICAL FINDING** — window=16-32 WITH RoPE beats full attention. RoPE provides position info, window removes long-range noise.

### In Progress
- (none)

### Blocked
- (none)

## Definitive Architecture Ranking (dim=64, 300s TinyShakespeare)
**All models evaluated on AR next-token BPC via `shakespeare.evaluate`, unless noted.**

| Architecture | Params | Steps | Val BPC | vs Transformer |
|---|---|---|---|---|
| **Full transformer (RoPE + qk-norm)** | 288K | 2,003 | **1.771** | — |
| **W=32 + RoPE** (same arch) | 288K | 2,061 | **1.697** | **−4.2%** |
| **W=16 + RoPE** | 288K | 2,027 | **1.704** | −3.8% |
| W=128 + RoPE | 288K | 2,233 | 1.710 | −3.5% |
| W=64 + RoPE | 288K | 2,072 | 1.724 | −2.7% |
| W=8 + RoPE | 288K | 2,063 | 1.818 | +2.7% |
| W=4 + RoPE | 288K | 2,082 | 1.869 | +5.5% |
| gMLP (L=4, learned W) | 836K | 7.18M | 1.923 | +8.6% |
| gMLP seq=64 (matched params) | 235K | — | 2.364 | +33% |
| Transformer seq=64 (matched params) | 235K | — | 2.392 | +35% |
| **FLASH C=32 (learned abs pos)** | 337K | 5,135 | **2.595** | — |
| **Window W=32 (learned abs pos)** | 285K | 3,605 | **2.582** | — |
| ACT soft (cosmetic) | 403K | ~2,300 | 2.217 | — |
| ACT freeze | 403K | ~2,300 | 2.810 | — |
| Log-Dense W=64 | 304K | 3,670 | 3.165 | — |
| HLA (U-Net linearized) | 354K | 9,327 | 3.198 | — |
| hMSA (U-Net softmax) | 395K | 7,255 | 3.239 | — |
| Flat linearized attn | 288K | 5,135 | 3.678 | — |
| Diffusion (dim=128, L=6) | 1.4M | 1,063 | 2.654* | *50%-mask metric |

## Overarching Lessons
- **Long-range attention is NOT needed** for character-level LM with RoPE. Window=16-32 beats full attention (1.704-1.697 vs 1.771 BPC).
- **RoPE is the key enabler**: without it, window=32 gives 2.582 BPC (learned abs pos). With RoPE, same window gives 1.697 BPC.
- **Softmax within ~32 local tokens** is all you need. The entire transformer advantage is local softmax, not global attention.
- **Linearized attention is dead**: elu+1 or ReLU+ε kernels lose 1.5-2.0 BPC. Softmax cannot be approximated for this task.
- **FLASH chunked (2.595 BPC) was a confounded experiment**: its quality came from within-chunk softmax only; the inter-chunk linear mechanism added noise (window=32 without RoPE: 2.582 BPC).
- **gMLP**: competitive speed-to-quality ratio (12% worse BPC, 3000× more steps), but only due to compute saturation, not architecture.
- **Mask bugs are catastrophic and silent**: `>=` instead of `>` gives future leakage (0.046 BPC). Always verify with `mx.triu(..., k=1)`.
- **Hierarchical U-Net**: pooling discards information → all hierarchical models (~3.2 BPC) underperform flat transformer.
- **ACT**: stop_gradient + uniform ponder loss fundamentally cannot learn per-token depth.
- **Joint AR+diffusion**: objectives fight at this scale.

## Next Steps
- Report final architecture analysis to user. All alternative architectures tested.
- Research directions completed: diffusion, gMLP, ACT, linearized attn, hierarchical attn, log-dense attn, chunked FLASH, windowed attention.
- Nothing left to try that would meaningfully close the gap to the plain RoPE transformer.

## Critical Context
- **RoPE + local window (16-32) is optimal** at 1.697 BPC. Full attention (1.771) is worse. No learned position embeddings needed.
- **BPC caveat**: Diffusion uses 50%-mask eval metric, incomparable to AR next-token BPC.
- gMLP: 7.18M steps in 300s vs transformer's ~2,000. Speed advantage is compute saturation (dense matmul), not architecture.
- Softmax attention is irreplaceable on this task. Every approximation (linearized, chunked linear, log-dense pattern) loses ≥1.0 BPC.
- `train.py` uses the correct mask (`mx.triu(..., k=1)`) and RoPE. All other models use learned abs pos unless noted.
- `--chunk-size C` in `flash_lm.py`, `--mode learned|identity|conv` in `mixer_lm.py`.

## Relevant Files
- `train.py`: Transformer with RoPE + qk-norm. Correct causal mask. For windowed runs: add `--window N` arg to CausalSelfAttention.
- `mixer_lm.py`: gMLP (1.923 BPC). `--mode learned|identity|conv --conv-kernel N`.
- `diff_char.py`: Masked diffusion LM. `--schedule cosine|uniform --big`.
- `flash_lm.py`: FLASH chunked attention (2.595-3.374 BPC). `--chunk-size N`.
- `logdense_lm.py`: Log-Dense attention (3.165 BPC). `--window N --base N`.
- `window_lm.py`: Windowed attention (learned abs pos, 2.582-2.708 BPC). `--window N`.
- `act_lm.py`, `soft_act.py`, `freeze_act.py`: Abandoned ACT variants.
- `analyze_w.py`: gMLP W matrix analysis.
- `transformer_lm.py`: Param-matched transformer (seq=64 → 2.392 BPC).
- `hla_lm.py`: Hierarchical linearized attn (3.198 BPC).
- `flat_attn.py`: Flat linearized attn (3.678 BPC).
- `hmsa_lm.py`: Hierarchical softmax attn (3.239 BPC). NOTE: had mask bug.
- `hybrid_lm.py`: Joint AR+diffusion (abandoned).
- `refine_lm.py`: Confidence refinement (abandoned).
- `shakespeare.py`: Dataset, `make_loader()`, `evaluate()`.
