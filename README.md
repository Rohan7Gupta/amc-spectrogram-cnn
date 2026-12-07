# Compact CNN for Automatic Modulation Classification

**DNN Challenge 1 — Team_Transformer** (Arnav Makarand Yadnopavit, Prajwal Nara, Rachana S, Rohan Gupta)

A 60,344-parameter CNN that classifies 8 modulation types — OOK, BPSK, QPSK, 16-QAM, 2-FSK, 4-FSK, GMSK, OFDM — from raw 32 × 64 dB spectrograms (frequency × time). All preprocessing happens inside the model, and it exports to a single ONNX file.

## Results

Trained on the training set only and scored on the validation set:

| Es/N0 | Accuracy |
|---|---|
| −4 to 0 dB | 46.9% |
| 0 to 4 dB | 73.0% |
| 4 to 8 dB | 90.9% |
| 8 to 12 dB | 97.1% |
| 12 to 16 dB | 98.9% |
| **Overall** | **81.6%** |

The submitted model was retrained on train + val, so it has no held-out score. The notebook's printed 83.6% is measured on data that model saw in training.

![Validation confusion matrices](figures/confusion_matrices.png)

## Method

**Input views.** The raw spectrogram is turned into 12 parameter-free channels: standardised dB, relative amplitude, absolute level, per-frame and per-row centring, per-frame amplitude, inter-frame change, a soft activity map, temporal persistence, a proxy SNR, and first differences in frequency and time.

**Architecture.** The frequency axis is circular (row 31 neighbours row 0), so convolutions use circular padding in frequency and zero padding in time.

```
12 views → C1 5×5 → C2 3×3 → C3 3×3 → MaxPool(2,1)
        → C4 3×3 (dilation 2) → C5 1×1 → AvgPool(8,1)      # 2 frequency bands × 64 frames
        → temporal stats: mean, std, peak, 1st-half mean, 2nd-half mean   (320 features)
        → BN → Dropout → F1 (64) → F2 (8 logits)
```

Pooling is frequency-only, which keeps the full 64-frame time resolution. LeakyReLU (0.1) and BatchNorm follow every layer.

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

**Training.**
- Augmentation: mean-power-preserving extra noise, a random circular frequency shift (±2 bins) with spectral mirroring, and time reversal.
- Loss weighting: condition-balanced sample weights over samples-per-symbol, Doppler speed and Rician K.
- Optimisation: AdamW (lr 5e-3, wd 0.05 on weights only), 3-epoch warmup then cosine decay, gradient clipping at 2.0, weight EMA (0.998), 80 epochs at batch 128.

A full run takes about 2.5 minutes on an RTX 5090.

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

## Repository

| File | Contents |
|---|---|
| `Team_Transformer.ipynb` | Model, training, evaluation, ONNX export and the official check |
| `figures/confusion_matrices.png` | Confusion matrices by SNR band |

## Running it

The challenge data (`train.npz`, `val.npz`) and `check_submission.py` were provided by the organisers and are not included here. Put them next to the notebook, then run all cells.

```bash
pip install torch numpy matplotlib onnx onnxscript onnxruntime
jupyter notebook Team_Transformer.ipynb
```

The notebook writes `Team_Transformer.onnx` and runs the checker on it.
