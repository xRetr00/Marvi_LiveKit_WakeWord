# Marvi wake-word retraining (LiveKit)

Retrain the custom `marvi` wake-word model so it stops false-firing on silence.
The old model scored ~0.79 on an empty room (same band as a real "marvi"), which
means it never learned that ambient noise ≠ wake word. `marvi.yaml` fixes that by
aggressively penalizing false alarms and using the trainer's built-in negatives —
**no audio recording required.**

## What's already set up in this folder
- `.venv/` — Python **3.11** virtualenv with **CUDA PyTorch (cu124)** + `livekit-wakeword[train]`.
  (Python 3.12 was rejected — the trainer's `numba` pin only supports 3.11.)
- `marvi.yaml` — the tuned training config.

## 0. Activate the venv
```powershell
cd D:\Marvi_LiveKit_WakeWord
.\.venv\Scripts\activate
```

## 1. Verify the GPU is used (RTX 3060)
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# -> True  NVIDIA GeForce RTX 3060
```
If this prints `False`, the training would fall back to CPU — stop and fix torch
before training (see Troubleshooting). The trainer auto-uses CUDA when available.

## 2. Train — it's a 5-step pipeline (not one command)
Run these in order, each takes the config. **Only `setup` uses `--config`;** the
rest take the path as a positional arg.

```powershell
# (a) download deps: Piper TTS voices, RIRs, backgrounds, + ACAV100M negatives.
#     ACAV100M is ~16 GB. Include it — it's the strong "not-marvi" negative set
#     that fixes false positives. If you're tight on disk/bandwidth, add
#     --skip-acav (relies on synthetic backgrounds; still OK with our settings).
livekit-wakeword setup --config marvi.yaml            # or: ... --config marvi.yaml --skip-acav

# (b) generate synthetic positives ("marvi") + adversarial negatives via TTS
livekit-wakeword generate marvi.yaml

# (c) augment (noise/reverb/gain) + extract frozen-pipeline features
livekit-wakeword augment marvi.yaml

# (d) train the classifier — 3-phase adaptive (focal loss -> refine -> fine-tune).
#     Auto-doubles the negative weight between phases if false-alarms/hour still
#     exceed target_fp_per_hour, then averages checkpoints + searches threshold.
livekit-wakeword train marvi.yaml

# (e) export to ONNX for Marvi (add --quantize only for embedded/CPU)
livekit-wakeword export marvi.yaml
```
On a 3060, (b)-(d) are minutes; (a) is dominated by the ACAV100M download.

## 3. Get the model + its optimal threshold
- Trained model + ONNX land under `output/marvi/` (e.g. `marvi.onnx`).
- Open `output/marvi/metrics.json` → read **`optimal_threshold`**. Use THAT at
  inference, not 0.5 and not the old 0.78. A good model separates "marvi" from
  silence by a wide margin.
- Evaluate anytime (DET curve, FPPH, recall):
  ```powershell
  livekit-wakeword eval marvi.yaml            # or: eval marvi.yaml -m output/marvi/marvi.onnx
  ```

## 4. Deploy into Marvi
Edit `~/.hermes/config.yaml` (i.e. `C:\Users\xRetro\.hermes\config.yaml`):
```yaml
voice:
  wake_word:
    provider: livekit
    model: D:/Marvi_LiveKit_WakeWord/output/marvi/marvi.onnx
    threshold: <optimal_threshold from metrics.json>
```
Restart Marvi. The TEN VAD speech gate we already added stacks on top for extra
robustness — once this model is solid you can also relax `voice.wake_word.min_rms`.

## 5. Verify it's fixed
Leave it running in an empty room and watch
`C:\Users\xRetro\AppData\Local\hermes\logs\wakeword-livekit.jsonl`:
- near-zero `"decision":"passed"` on silence,
- real "marvi" scoring clearly above the optimal threshold.

---

## Config notes (`marvi.yaml`)
- `model_size: medium` — the sweet spot. The classifier runs on frozen audio
  embeddings, so it's a small task; `large` tends to **overfit** the synthetic
  positives (making false positives worse) and is slower to run every ~16 ms. Do
  not use `large`.
- `target_fp_per_hour: 0.1`, `max_negative_weight: 2500`, `n_background_samples: 800`
  — the false-positive minimizers. Cranked because we bring no custom recordings.
- The trainer supplies negatives itself: **ACAV100M** (~2000 h general audio) +
  synthetic **background noise** + **adversarial** negatives, and synthetic
  **positives via TTS**.

## Optional: teach it YOUR room (best possible result)
Record a few minutes of your actual environment (empty-room hum, fan/AC, TV,
door, keyboard) as **16 kHz mono WAV**, drop them in `./data/my-room-noise/`, and
uncomment in `marvi.yaml`:
```yaml
augmentation:
  background_paths:
    - ./data/my-room-noise
```
This is the single highest-leverage add-on, but not required.

## Troubleshooting
- `torch.cuda.is_available()` is False → CPU torch got installed. Reinstall the
  CUDA build:
  ```powershell
  uv pip install --python .\.venv\Scripts\python.exe --torch-backend=cu124 torch torchaudio
  ```
- Python version errors on install → must be Python 3.11 (not 3.12/3.13).
- Out of memory (unlikely on 12 GB) → lower `batch_n_per_class` values.
