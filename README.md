# TinyOCR

Two small neural networks that read characters: Devanagari, and Japanese hiragana + katakana. Written from scratch in NumPy, trained on my phone.

274k and 279k parameters, no PyTorch, no TensorFlow, no GPU. The convolutions, pooling, softmax and Adam optimiser are all hand-written, and I checked every gradient against numerical differentiation before trusting any of it.

**Live demo:** https://sanskardevv67-web.github.io/tiny-ocr/

![The TinyOCR web interface](docs/screenshot.png)

## Why I built it

I wanted to know how a CNN actually learns, not how to call `model.fit()`. PyTorch doesn't install on Termux, which at first felt like a problem and turned out to be the useful part: with no framework available I had to derive the backward pass myself.

The question I ended up with was narrower than "can a model read Devanagari". It was: how far does a tiny model trained only on synthetic printed glyphs actually generalise, and where does it break?

Then I trained a second one on a completely different writing system, keeping everything else identical, to see whether the failure changes shape when the script does.

## What it recognises

**Devanagari** — 11 independent vowels, 33 consonants, 10 digits.

![The 54 Devanagari classes](docs/classes.png)

**Kana** — all 46 hiragana and all 46 katakana, 92 classes. No kanji.

![The 92 kana classes](docs/classes-kana.png)

Deliberately excluded, with reasons:

- **Small kana** (ゃ ゅ ょ っ). They differ from their large forms only in size, and the training augmentations rescale every glyph by 0.82–1.15. Including both would feed the network identical-looking images with different labels. That is a data bug, not a hard problem.
- **Dakuten forms** (が, ぱ). A clean +50 class extension; the same code with a longer class list.
- **Kanji**. Different problem, far bigger inventory.

The kana model covers both scripts in one network on purpose. Splitting it into separate hiragana and katakana classifiers would look better on paper and hide the one genuinely interesting failure — see below.

## Results

Everything is trained on synthetic renders, then tested on four sets that each change one thing:

| Test set | What it changes | Devanagari (54) | Kana (92) |
|---|---|---|---|
| clean | nothing | **100.00%** | **99.46%** |
| id | same distribution, degraded | 98.84% | 98.75% |
| weight | bold strokes it never saw | 97.13% | 98.10% |
| font | serif typeface it never saw | 95.23% | **85.79%** |

|  | Devanagari | Kana |
|---|---|---|
| Parameters | 274,038 | 278,940 |
| Training time | ~13 min | ~23 min |
| Inference (NumPy) | 1.77 ms | 1.47 ms |
| Inference (browser) | ~8 ms | ~8 ms |

## What the numbers actually say

Three findings, in order of how much I trust them.

**1. On clean input the kana model is perfect except at one pair.** 91 of 92 classes score 100%. The exception is `へ → ヘ`, which lands at **20/40 — exactly 50.0%**. Hiragana へ and katakana ヘ are drawn as the same shape, so no model can beat a coin flip on them, and this one doesn't. That is a ceiling you can prove, not a training failure.

In the demo you can watch it happen: a single へ comes back 75.1% hiragana, 24.9% katakana, with both entries side by side in the top-5.

![The kana model splitting へ and ヘ](docs/screenshot-kana.png)

**2. Devanagari's errors are phonetic, kana's are geometric.** Devanagari mixes up थ/ध, ट/ठ, द/र, य/व — pairs that share a place of articulation and look alike. Kana mixes up シ/ツ/ソ/ン, which differ only in stroke direction. Same architecture, same training recipe, and the errors organise themselves around the writing system rather than the model.

**3. Kana generalises to an unseen typeface much worse than Devanagari: 85.79% against 95.23%.** This one I initially got wrong. Noto Serif CJK carries 23% less ink than the sans face, so I assumed the drop was thin strokes falling below the model's resolution, and dilated the whole serif test set to match the sans ink coverage before re-testing.

```
serif, untouched    85.79%   ink 11.91%
serif, dilate 2px   81.96%   ink 17.94%    ← worse
serif, dilate 3px   78.37%   ink 22.45%    ← worse
sans reference      ink 15.35%
```

Equalising stroke weight made it *worse*, so stroke weight is not the explanation. The serif shapes themselves are out of distribution: ハ→ヘ 55%, コ→つ 45%, ヒ→と 42.5%. Kana carry little ink to begin with, so a typeface change moves more of the signal than it does in Devanagari. That is the finding; I don't have a fix for it.

## How it works

```
input   1 x 32 x 32
conv1   3x3, 1 -> 16      ReLU
pool1   2x2               16 x 16 x 16
conv2   3x3, 16 -> 32     ReLU
pool2   2x2               8 x 8 x 32
flatten 2048
fc1     -> 128            ReLU
fc2     -> n classes
```

Convolutions are done with im2col so each layer is one matrix multiply, and I wrote the adjoint (col2im) by hand for the backward pass.

**Data.** Glyphs are rendered from the phone's own fonts, then degraded: rotation ±12°, scale, shear, stroke thickness, blur, sensor noise. About 2 ms per sample, so the 14,720-image kana set builds in 25 seconds. A separate validation set is used for model selection; the test sets aren't touched until the final evaluation.

For Devanagari the fonts are variable and the weight axis is real. The CJK collections on this device ship Regular only, so the bold test set is synthesised by dilation, calibrated to 1.43× ink — close to the 1.36× that Devanagari's real 400→700 axis produces, so the two scripts are compared fairly.

**Checking the gradients.** `tests/gradcheck.py` compares every analytic gradient to a central finite difference in float64. Worst absolute error is around 5e-10. I wrote it before training anything, because a network with a wrong backward pass can still produce a nice-looking loss curve.

## What's still broken

- **No handwritten evaluation yet.** Everything here is synthetic. `data/collect_handwritten.py` exists for that and it's the next thing I want to do.
- **Kana does not generalise across typefaces.** 85.79% on an unseen serif face, and equalising stroke weight doesn't fix it.
- **Conjuncts and vowel matras are unsupported.** The Pillow build in Termux has no raqm, so complex shaping can't be rendered at all.
- **The browser version is slower.** About 8 ms per character against 1.47–1.77 ms in NumPy. Fine for a demo; hand-written loops instead of BLAS.
- **No language model.** Characters are classified one at a time, so nothing corrects a mistake using context.

## Install

You only need this if you want to train, evaluate, or rebuild the web app. The demo works without any of it.

| Package | Used for |
|---|---|
| Python 3.10+ | runtime |
| NumPy | all the maths |
| OpenCV | resizing, degradation |
| Pillow | rendering glyphs |

**Android / Termux**

```bash
pkg update
pkg install python python-numpy
pkg install x11-repo
pkg install opencv-python
pip install pillow
```

**Debian / Ubuntu**

```bash
sudo apt install python3 python3-numpy python3-opencv python3-pil
```

**macOS**

```bash
brew install python
pip3 install numpy opencv-python Pillow
```

Windows: use WSL2 and follow the Debian steps.

Check it worked:

```bash
python3 -c "import numpy, cv2, PIL; print(numpy.__version__, cv2.__version__, PIL.__version__)"
```

The fonts are resolved from `/system/fonts`, so training runs on Android as-is. On other platforms, point `data/classes.py` at local Noto Sans, Noto Serif and Noto Sans CJK files.

## Usage

**Web demo.** The weights are baked into `web/model.js` and `web/model-kana.js`, so this needs no Python and no training:

```bash
git clone https://github.com/sanskardevv67-web/tiny-ocr.git
cd tiny-ocr
python3 -m http.server 8000 --directory web
```

Then open http://localhost:8000. Draw with a finger or mouse, upload a photo, or tap a sample. The kana weights load the first time you switch tabs.

Deep links, useful for screenshots and demos:

```
?sample=ga                   preload a glyph by name
?script=kana                 open the kana model
?script=kana&sample=he.hira  the ambiguous pair
?filter=hira                 narrow the gallery (view only)
```

<img src="docs/screenshot-mobile.png" width="320" alt="TinyOCR on a phone">

**Command line**

```bash
python3 deploy/infer.py --weights results/weights.npz --image doc/sample_ga.png --topk 3
python3 deploy/infer.py --script kana --weights results_kana/weights.npz --image photo.jpg --topk 5
python3 deploy/infer.py --weights results/weights.npz --benchmark
```

**Evaluate**

```bash
python3 model/evaluate.py --weights results/weights.npz \
    --data data/test_id.npz data/test_font.npz data/test_weight.npz data/test_clean.npz

python3 model/evaluate.py --script kana --weights results_kana/weights.npz --out results_kana \
    --data data/kana_test_id.npz data/kana_test_font.npz data/kana_test_weight.npz data/kana_test_clean.npz
```

**Train from scratch.** Gradient check, datasets, training, evaluation, benchmark — about 15 minutes for Devanagari, 25 for kana on this phone.

```bash
bash run_all.sh                 # Devanagari
bash run_all.sh --script kana   # hiragana + katakana
```

Or step by step, for one script:

```bash
python3 tests/gradcheck.py

python3 data/make_dataset.py --script kana --preset train  --per-class 160 --out data/kana_train.npz
python3 data/make_dataset.py --script kana --preset train  --per-class 40 --seed 999 --out data/kana_val.npz
python3 data/make_dataset.py --script kana --preset id     --per-class 40 --out data/kana_test_id.npz
python3 data/make_dataset.py --script kana --preset font   --per-class 40 --out data/kana_test_font.npz
python3 data/make_dataset.py --script kana --preset weight --per-class 40 --out data/kana_test_weight.npz

python3 model/train.py --data data/kana_train.npz --val data/kana_val.npz \
    --epochs 20 --batch 64 --lr 1e-3 --out results_kana/weights.npz
```

After retraining, rebuild the web bundle:

```bash
python3 tools/export_web.py                        # Devanagari -> web/model.js
python3 tools/export_web.py --script kana          # kana -> web/model-kana.js
```

**Handwriting.** This is the measurement I still need:

```bash
python3 data/collect_handwritten.py --list
python3 data/collect_handwritten.py --image photo.jpg --label ka
python3 data/collect_handwritten.py --stats
```

## Files

```
data/       dataset generation, class inventories, handwriting collection
model/      layers, network, training, evaluation
deploy/     command-line inference
web/        the browser demo (static, no build step)
tools/      export + verification scripts
tests/      gradient check
report/     the full written report
```

Everything script-specific lives in `data/classes.py`: the class lists, which font faces to use, and what each test preset may vary. The model, training loop and exporter are script-agnostic.

## Verifying the browser port

The JavaScript forward pass is a line-by-line port of the NumPy one, so I check it numerically rather than trusting it:

```bash
python3 tools/export_verify.py 200 /tmp/verify.json
node tools/verify_web.js /tmp/verify.json

python3 tools/export_verify.py 200 /tmp/verify_kana.json data/kana_test_font.npz kana
node tools/verify_web.js /tmp/verify_kana.json model-kana.js TINYOCR_MODEL_KANA
```

200/200 identical predictions on both models, maximum probability difference 1.1e-6.

The browser UI is a static page with no build step. `web/net.js` derives the input size from the tensor it is given, so one forward pass serves both models even though they could differ in class count or resolution.

## License

MIT. See [LICENSE](LICENSE).
