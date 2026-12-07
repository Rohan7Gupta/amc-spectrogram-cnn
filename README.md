# Compact CNN for Radio Modulation Classification

A 60k-parameter CNN that classifies 8 digital modulations from 32 × 64 dB spectrograms.
**81.8% accuracy on a 16,000-example hidden test set.**

Classes: OOK · BPSK · QPSK · 16-QAM · 2-FSK · 4-FSK · GMSK · OFDM

## Problem

- **Input:** 32 × 64 spectrogram (frequency × time) in dB, with a circular frequency axis
- **Channel:** fading, Doppler, carrier/timing offsets, IQ imbalance, AWGN at Es/N0 −4 to 16 dB
- **Data:** 40,000 train / 8,000 val
- **Constraints:** ≤ 75,000 parameters, fixed layer inventory (C1–C5, F1–F2, each used once), no attention or recurrence, preprocessing inside the model

## Architecture

```mermaid
flowchart TD
    X["Raw spectrogram<br/>N × 1 × 32 × 64 dB"] --> V["12 parameter-free views<br/>N × 12 × 32 × 64"]
    V --> C1["C1 Conv 5×5, 12→16<br/>circular pad 2 · BN · LeakyReLU"]
    C1 --> C2["C2 Conv 3×3, 16→32<br/>circular pad 1 · BN · LeakyReLU"]
    C2 --> C3["C3 Conv 3×3, 32→32<br/>circular pad 1 · BN · LeakyReLU · Dropout2d 0.05"]
    C3 --> P1["MaxPool 2×1, frequency only<br/>N × 32 × 16 × 64"]
    P1 --> C4["C4 Conv 3×3 dilation 2, 32→64<br/>circular pad 2 · BN · LeakyReLU"]
    C4 --> C5["C5 Conv 1×1, 64→32<br/>BN · LeakyReLU · Dropout2d 0.05"]
    C5 --> P2["AvgPool 8×1, frequency only<br/>N × 32 × 2 × 64: two bands"]
    P2 --> S["Temporal statistics per channel and band<br/>mean · std · peak · 1st-half mean · 2nd-half mean<br/>N × 320"]
    S --> F1["BN1d · Dropout 0.12<br/>F1 Linear 320→64 · BN · LeakyReLU"]
    F1 --> F2["F2 Linear 64→8"]
    F2 --> Y["8 logits"]
```

**Input views (12):** standardised dB · relative amplitude · absolute level · per-frame centred · per-frame amplitude · per-row centred · inter-frame change · soft activity map · temporal persistence · proxy SNR · ∂/∂f · ∂/∂t

| Layer | Shape | Params |
|---|---|---|
| C1 | Conv 5×5, 12 → 16 | 4,816 |
| C2 | Conv 3×3, 16 → 32 | 4,640 |
| C3 | Conv 3×3, 32 → 32 | 9,248 |
| C4 | Conv 3×3 dilation 2, 32 → 64 | 18,496 |
| C5 | Conv 1×1, 64 → 32 | 2,080 |
| F1 | Linear 320 → 64 | 20,544 |
| F2 | Linear 64 → 8 | 520 |
| **Total** | | **60,344** |

## Training

```mermaid
flowchart TD
    A["Build model · set μ, σ from training data<br/>init EMA copy · per-sample condition weights"] --> B["Epoch: shuffle data"]
    B --> C["Mini-batch of 128"]
    C --> D["Augment<br/>extra noise p=0.9 · circular freq shift ±2 / mirror · time reversal p=0.5"]
    D --> E["Forward pass"]
    E --> F["Condition-weighted cross-entropy"]
    F --> G["Backward · clip grad norm 2.0 · AdamW step"]
    G --> H["EMA update, decay 0.998"]
    H -->|more batches| C
    H -->|epoch done| I["LR schedule step: 3-epoch warmup, then cosine<br/>keep EMA weights if training loss is the lowest so far"]
    I -->|epoch < 80| B
    I -->|after 80 epochs| J["Load best EMA weights"]
    J --> K["Export ONNX · run official checker"]
```

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.99) |
| Peak LR | 5e-3 |
| Schedule | 3-epoch linear warmup → cosine to 2% |
| Weight decay | 0.05 (conv/linear weights only) |
| Epochs / batch size | 80 / 128 |
| Gradient clipping | 2.0 |
| EMA decay | 0.998 |
| Loss | Cross-entropy, condition-balanced sample weights |
| Augmentation | Power-preserving noise (≤12%), spectral mirror, circular freq shift ±2, time reversal |
| Hardware / time | RTX 5090 / ~2.5 min |

## Results

Hidden test set (16,000 examples): **81.78%** overall, 55.35% at Es/N0 ≤ 2 dB.

| Es/N0 | −4 to 0 dB | 0 to 4 dB | 4 to 8 dB | 8 to 12 dB | 12 to 16 dB |
|---|---|---|---|---|---|
| Accuracy | 48.8% | 74.9% | 90.4% | 97.1% | 98.8% |

| OOK | BPSK | QPSK | 16-QAM | 2-FSK | 4-FSK | GMSK | OFDM |
|---|---|---|---|---|---|---|---|
| 92.2% | 81.7% | 67.8% | 64.3% | 88.8% | 93.1% | 89.5% | 76.7% |

![Confusion matrices by SNR band](figures/confusion_matrices.png)

*Confusion matrices are from the final model, which was trained on train + val.*

## Repository

| File | Contents |
|---|---|
| `Team_Transformer.ipynb` | Input views, model, training, evaluation and ONNX export |
| `figures/confusion_matrices.png` | Confusion matrices by SNR band |
| `requirements.txt` | Python dependencies |

## Usage

Put `train.npz` and `val.npz` next to the notebook, then run all cells:

```bash
pip install -r requirements.txt
jupyter notebook Team_Transformer.ipynb
```

The notebook writes `Team_Transformer.onnx`: input `(N, 1, 32, 64)` raw dB, output 8 logits.

## Team

| Member | GitHub |
|---|---|
| Arnav Makarand Yadnopavit | [@ArnavYadnopavit](https://github.com/ArnavYadnopavit) |
| Prajwal Nara | [@naraprajwal](https://github.com/naraprajwal) |
| Rachana S | |
| Rohan Gupta | [@Rohan7Gupta](https://github.com/Rohan7Gupta) |

Built for DNN Challenge 1 of [EE6380 Deep Learning](https://people.iith.ac.in/shashankvatedka/html/courses/2026/EE6380/DL_challenge1.html), IIT Hyderabad, 2026.

---

*This README was created with the help of [Claude](https://claude.ai) (Anthropic).*
