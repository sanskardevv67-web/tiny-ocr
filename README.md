# TinyOCR — a Devanagari character recogniser trained from scratch

A small convolutional network that recognises 54 Devanagari characters
(11 independent vowels, 33 consonants, 10 digits), implemented **from
scratch in NumPy** and trained on a single Android phone.

Nothing here imports PyTorch or TensorFlow. The convolution, pooling,
fully-connected layers, softmax cross-entropy and the Adam optimiser are all
written by hand, with analytic gradients verified against numerical
differentiation (`tests/gradcheck.py`, agreement to ~1e-9).

## Why this exists

Mainstream OCR handles Devanagari poorly, particularly handwriting, and
recognition on cheap hardware is still an open problem. This project asks a
narrow question:

> Can a tiny model, trained only on *synthetic* printed glyphs, generalise to
> stroke weights and typefaces it has never seen — and how large is the gap to
> real handwriting?

That question is answered with an explicit experiment, not a demo.

## Results

| test set | what it isolates | accuracy |
|---|---|---|
| test-clean | shape recognition, no degradation | **100.00%** |
| validation | same distribution as training | 99.40% |
| test-id | degraded, same distribution | 98.84% |
| test-weight | unseen bold strokes (600–700) | 97.13% |
| test-font | unseen serif typeface | 95.23% |

Single-image inference on the phone: **1.77 ms** (564 characters/second).
Full breakdown in `results/summary.md` and `results/eval_full.txt`; visual
error montages in `results/errors_font.png` and `results/errors_weight.png`.

## Quickstart

```bash
cd data
python3 make_dataset.py --preset train  --per-class 160 --out train.npz
python3 make_dataset.py --preset val    --per-class 40 --seed 999 --out val.npz
python3 make_dataset.py --preset id     --per-class 40 --out test_id.npz
python3 make_dataset.py --preset font   --per-class 40 --out test_font.npz
python3 make_dataset.py --preset weight --per-class 40 --out test_weight.npz
python3 make_dataset.py --preset id     --per-class 40 --clean --seed 7 --out test_clean.npz

cd ../model
python3 train.py --data ../data/train.npz --val ../data/val.npz \
                 --epochs 20 --batch 64 --lr 1e-3 --out ../results/weights.npz

python3 evaluate.py --weights ../results/weights.npz \
    --data ../data/test_id.npz ../data/test_font.npz \
           ../data/test_weight.npz ../data/test_clean.npz

python3 ../deploy/infer.py --weights ../results/weights.npz --image glyph.jpg
python3 ../deploy/infer.py --weights ../results/weights.npz --benchmark
```

## Layout

```
data/
  make_dataset.py         render fonts + realistic degradation
  collect_handwritten.py  build the real-handwriting evaluation set
model/
  layers.py               Conv2D, ReLU, MaxPool2D, Dense, SoftmaxCE, Adam
  net.py                  SmallCNN + save/load
  train.py                mini-batch training loop
  evaluate.py             accuracy, per-class recall, confusion matrix
deploy/
  infer.py                single-image inference + phone latency benchmark
tests/
  gradcheck.py            analytic vs numerical gradients (float64)
report/
  REPORT.md               the written report for the application
```

## Model

```
input   1 x 32 x 32
conv1   3x3, 1 -> 16      He init, ReLU
pool1   2x2               16 x 16 x 16
conv2   3x3, 16 -> 32     He init, ReLU
pool2   2x2               8 x 8 x 32
flat    2048
fc1     -> 128            ReLU
fc2     -> 54
```

274,038 parameters. On an 8-core ARM phone: about 40 s per epoch on 8,640
samples (20 epochs ≈ 13 minutes), and 1.77 ms for a single character at
inference.

## Scope and honesty

- **Base characters only.** Termux's Pillow is built without raqm, so complex
  Devanagari shaping (conjuncts, vowel matras) cannot be rendered. Conjuncts
  are therefore future work, not a claim.
- **Training is synthetic.** The model learns printed shapes plus synthetic
  degradation. Performance on real handwriting is a separate, measured number.
- **No pretrained weights, no framework.** This is deliberate: it demonstrates
  that the underlying calculus is understood.

## Requirements

`numpy`, `opencv-python`, `Pillow` — all available in Termux. No GPU needed.
