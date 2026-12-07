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

**Training.**
- Augmentation: mean-power-preserving extra noise, a random circular frequency shift (±2 bins) with spectral mirroring, and time reversal.
- Loss weighting: condition-balanced sample weights over samples-per-symbol, Doppler speed and Rician K.
- Optimisation: AdamW (lr 5e-3, wd 0.05 on weights only), 3-epoch warmup then cosine decay, gradient clipping at 2.0, weight EMA (0.998), 80 epochs at batch 128.

A full run takes about 2.5 minutes on an RTX 5090.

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
