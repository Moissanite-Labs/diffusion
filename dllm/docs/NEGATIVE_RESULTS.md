# Negative and Falsified Results

Results that did not meet their gates, documented with the same rigor as positive findings. Each entry states the hypothesis, the measured outcome, and the gap.

## Qwen3-0.6B-diffusion-mdlm-v0.1: Partial, Withheld From Release

A 0.6B masked-diffusion model derived from Qwen3 was quantized with three protection strategies and evaluated at 20%, 50% and 80% masking rates. The target was mean KL below 0.030 nats at 80% masking.

| Arm | Short KL (20/50/80%) | Long KL (20/50/80%) | vs RandProt (50/80%) |
|---|---|---|---|
| Base-Q4 | 0.0354 / 0.1308 / 0.1100 | 0.0185 / 0.0308 / 0.0567 | 0.91x / 0.84x |
| VB (Value-Brake) | 0.0143 / 0.0346 / 0.0439 | 0.0126 / 0.0214 / 0.0367 | 3.46x / 2.10x |
| PCWSC | 0.0145 / 0.0202 / 0.0348 | 0.0148 / 0.0181 / 0.0367 | 5.91x / 2.64x |
| RandProt-Q4 | 0.0325 / 0.1194 / 0.0920 | 0.0152 / 0.0215 / 0.0491 | 1.00x / 1.00x |

PCWSC beat RandProt-Q4 by 5.910x at 50% masking and 2.643x at 80% masking on short contexts. The 80% short-context KL was 0.034814 nats, missing the 0.030 target by 0.0048 nats. The model was withheld from publication.

Layer 2 tomography confirmed a 99.995% top-1% SwiGLU energy concentration with a 6,942x max/median RMS spike, the largest single-layer anomaly observed across all models studied. This confirms that value-brake layer selection responds to real activation structure, but the protection strategy alone was insufficient to clear the KL bar at high masking rates on this model.

Both VB and PCWSC exceeded the +0.05 delta-NLL limit on short contexts (+0.168 and +0.220 respectively), indicating that aggressive low-bit quantization degrades generation quality even when masked-prediction KL appears acceptable.

## H128 Reversal: Hadamard-128 Rotation Degrades PC-WSC Quantization

The hypothesis was that rotating weights and activations by a Hadamard-128 matrix before group-32 INT4 quantization would spread energy across quantization groups and reduce reconstruction error at matched byte cost. This was tested on open-dcoder-0.5B under empirical-Gram PC-WSC with 11 sensitive Value-Brake layers protected in INT8.

| Arm | KL at 20% | KL at 50% | KL at 80% |
|---|---|---|---|
| PCWSC-VB (identity basis) | 0.000248 | 0.001171 | 0.006192 |
| H128-PCWSC-VB (rotated basis) | 0.000573 | 0.003396 | 0.011607 |
| H128 / PC ratio | 2.31x | 2.90x | 1.87x |

The rotation degraded KL by 2.31x, 2.90x and 1.87x at 20%, 50% and 80% masking respectively. PCWSC-VB beat H128-PCWSC-VB on 11 of 12 paired test cells.

The mechanism is clear in hindsight. An orthogonal Hadamard transform preserves total energy (identity 6 below), but group-32 INT4 quantization does not commute with the rotation. The 128-channel mixing smears energy across four adjacent 32-element quantization groups, so each group sees a flatter distribution with a worse max-to-mean ratio.

The per-group scale, calibrated to the group maximum, wastes bits on the flattened distribution. Once the 11 sensitive Value-Brake layers are protected in INT8, the remaining INT4 layers are exactly the ones where group-level energy compaction matters most, and the rotation destroys it.

For activation rows X and rotation H, the exact squared output error with quantization error delta = Q(WH) - WH is tr(delta H^T X^T X H delta^T). The empirical Gram matrix X^T X is not invariant under H, so the error redistribution is not neutral. Per-block rotation choice should be tested against this calibrated error at fixed bytes on a fresh split.

This result falsifies the prediction that Hadamard-128 rotation strictly improves minimax spherical quantization error at matched bytes for all weight distributions. The identity-basis PC-WSC approach remains the better default for group-32 INT4.
