# TinyOCR

**A 54-class Devanagari character recogniser, written from scratch in NumPy and trained on an Android phone.**

No PyTorch. No TensorFlow. No GPU. Convolution, pooling, softmax cross-entropy and the Adam optimiser are all implemented by hand, and every gradient is verified against numerical differentiation to about `1e-9`.

| | |
|---|---|
| **Parameters** | 274,038 |
| **Classes** | 54 — 11 vowels, 33 consonants, 10 digits |
| **Accuracy (clean renders)** | 100.00% |
| **Accuracy (unseen typeface)** | 95.23% |
| **Inference** | 1.8 ms in NumPy · ~8 ms in the browser |
| **Training** | ~13 minutes, CPU only |
| **Framework** | none |

![The TinyOCR web interface showing a drawn glyph and its top-5 predictions](docs/screenshot.png)

*The browser demo: draw with a finger, upload a photo, or tap a sample. Predictions and timings update live.*

---

## Try it in 60 seconds

The trained weights are already baked into the web app, so **you do not need Python, a GPU, or any training** to try it.

```bash
git clone https://github.com/sanskardevv67-web/tiny-ocr.git
cd tiny-ocr
python3 -m http.server 8000 --directory web
```

Open **http://localhost:8000** and draw a character with your mouse or finger. You can also upload a photo or tap one of the sample glyphs.

The whole app is static — no server-side code, no network calls. The forward pass runs in JavaScript, ported line-for-line from the NumPy model and verified against it (`200/200` identical predictions, max probability difference `1.1e-6`).

---

## What it recognises

![The 54 Devanagari classes](docs/classes.png)

---

## Results

Trained only on *synthetic* renders, then tested on four sets that differ along one controlled axis each:

| Test set | What it isolates | Accuracy |
|---|---|---|
| `test_clean` | shape recognition, no degradation | **100.00%** |
| `test_id` | degraded, same distribution as training | 98.84% |
| `test_weight` | unseen **bold** strokes (600–700) | 97.13% |
| `test_font` | unseen **serif** typeface | 95.23% |

Single-image inference: **1.77 ms** in NumPy (564 characters/second), and
about **8 ms** per character for the JavaScript port running in the browser —
slower than BLAS-backed NumPy, as expected for hand-written loops, but far
more than fast enough for interactive use.

---

## Why this is interesting

The numbers above are not just "high accuracy". Their *structure* is the result:

- **Shape recognition is saturated.** On clean renders the model is perfect on all 2,160 samples. It has fully learned the 54-class inventory.
- **Every remaining error comes from image variation**, not from classification capacity — so the useful next step is a better model *of variation*, not a bigger model.
- **The confusions are linguistically meaningful.** Mistakes cluster into real families: थ→ध, ट→ठ, द→र, य→व. The model fails where human readers fail on degraded text.

That is a finding you can defend in a report. It is also why the project is useful as a research-style portfolio piece rather than a tutorial clone.

---

## Installation

Only needed if you want to train, evaluate, or rebuild the web app.

| Package | Why | Version used |
|---|---|---|
| Python | runtime | 3.10+ (3.14 tested) |
| NumPy | all maths | 2.5.5 |
| OpenCV | image resize / degradation | 5.1.0 |
| Pillow | font rendering | 12.3.0 |

### Android / Termux

```bash
pkg update
pkg install python python-numpy
pkg install x11-repo
pkg install opencv-python
pip install pillow
```

### Debian / Ubuntu

```bash
sudo apt update
sudo apt install python3 python3-numpy python3-opencv python3-pil
```

### macOS

```bash
brew install python
pip3 install numpy opencv-python Pillow
```

### Windows

Use WSL2 and follow the Debian instructions.

### Verify the install

```bash
python3 -c "import numpy, cv2, PIL; print(numpy.__version__, cv2.__version__, PIL.__version__)"
```

---

## Usage

### Web demo

```bash
python3 -m http.server 8000 --directory web    # then open http://localhost:8000
```

Rebuild it after retraining the model:

```bash
python3 tools/export_web.py     # results/weights.npz -> web/model.js
```

### Command line

```bash
# speed on this machine
python3 deploy/infer.py --weights results/weights.npz --benchmark

# recognise one image
python3 deploy/infer.py --weights results/weights.npz --image doc/sample_ga.png --topk 3
```

### Evaluate

```bash
python3 model/evaluate.py --weights results/weights.npz \
    --data data/test_id.npz data/test_font.npz data/test_weight.npz data/test_clean.npz
```

Writes `results/summary.md`, per-set confusion matrices, and a printed error analysis.

### Train from scratch

The easy path — datasets, gradient check, training, evaluation, benchmark in one command (~15 min):

```bash
bash run_all.sh
```

Or step by step:

```bash
python3 tests/gradcheck.py                                   # prove the gradients

python3 data/make_dataset.py --preset train  --per-class 160 --out data/train.npz
python3 data/make_dataset.py --preset train  --per-class 40 --seed 999 --out data/val.npz
python3 data/make_dataset.py --preset id     --per-class 40 --out data/test_id.npz
python3 data/make_dataset.py --preset font   --per-class 40 --out data/test_font.npz
python3 data/make_dataset.py --preset weight --per-class 40 --out data/test_weight.npz

python3 model/train.py --data data/train.npz --val data/val.npz \
    --epochs 20 --batch 64 --lr 1e-3 --out results/weights.npz
```

### Collect real handwriting

Training is synthetic; measuring the gap to real handwriting is the most valuable next experiment.

```bash
python3 data/collect_handwritten.py --list                      # valid labels
python3 data/collect_handwritten.py --image photo.jpg --label ka
python3 data/collect_handwritten.py --stats
python3 model/evaluate.py --weights results/weights.npz --data data/handwritten.npz
```

---

## How it works

### The model

```
input   1 × 32 × 32
conv1   3×3, 1→16      He init, ReLU
pool1   2×2            16 × 16 × 16
conv2   3×3, 16→32     He init, ReLU
pool2   2×2            8 × 8 × 32
flatten 2048
fc1     →128           ReLU
fc2     →54
```

Convolutions use an *im2col* transformation so each layer becomes one BLAS matrix multiply; the adjoint *col2im* operation is derived by hand for backpropagation.

### The data

Glyphs are rendered from Android's variable Noto Sans / Noto Serif Devanagari fonts, then degraded to imitate capture and writing variation: rotation ±12°, scale 0.82–1.15, shear ±0.18, stroke thickness via morphology, Gaussian blur, and sensor noise. Generation costs ~2 ms per sample, so 8,640 training images take about 18 seconds.

### The experiment

Training and test sets differ along **one axis at a time** — typeface, or stroke weight, or degradation — so a drop in accuracy can be attributed to a specific cause. A separate validation set is used for model selection; the test sets are never touched until the final evaluation.

### Verification

`tests/gradcheck.py` compares every analytic gradient with a central finite difference in float64. Maximum absolute error: `5.3e-10` for convolution weights, `6.8e-10` for convolution inputs, `5.7e-11` for pooling. The backward pass is the true gradient of the forward pass — not merely something that converges.

---

## Project structure

```
data/
  make_dataset.py          render fonts + realistic degradation
  collect_handwritten.py   build a real-handwriting evaluation set
model/
  layers.py                Conv2D, ReLU, MaxPool2D, Dense, SoftmaxCE, Adam
  net.py                   SmallCNN + save/load
  train.py                 mini-batch training with validation
  evaluate.py              accuracy, per-class recall, confusion matrix
deploy/
  infer.py                 single-image inference + latency benchmark
web/
  index.html               the demo — static, no build step
  net.js                   forward pass in JavaScript (verified vs NumPy)
  app.js                   canvas drawing, preprocessing, UI
  model.js, samples.js     generated by tools/export_web.py
tools/
  export_web.py            export weights + sample glyphs for the web app
  verify_web.js / .py      prove the JS port matches NumPy
  show_errors.py           visual montages of misclassifications
tests/
  gradcheck.py             analytic vs numerical gradients
report/
  REPORT.md                the full written report
```

---

## Reproducing every number

```bash
bash run_all.sh                 # ~15 minutes on a phone
python3 tools/export_web.py     # refresh the web demo
```

Results land in `results/`. All datasets and checkpoints are regenerated deterministically from seeds.

---

## Limitations

Stated plainly, because they define the next experiment:

- **Base characters only.** This environment's Pillow lacks raqm/HarfBuzz, so complex shaping (conjuncts, vowel matras) cannot be rendered. Word-level recognition is out of scope here.
- **Training is synthetic.** The model learns printed shapes plus a hand-designed degradation model. Performance on real handwriting is a separate, measured number — not an assumption.
- **No language model.** Characters are classified independently; no context is used to correct errors.
- **The degradation model is a hypothesis.** The augmentations encode assumptions about real captures, which is exactly why the handwritten set exists.

---

## License

MIT — see [LICENSE](LICENSE).
