# TinyOCR

A small neural network that reads Devanagari characters. Written from scratch in NumPy, trained on my phone.

274,038 parameters, 54 classes, no PyTorch, no TensorFlow, no GPU. The convolutions, pooling, softmax and Adam optimiser are all hand-written, and I checked the gradients against numerical differentiation before trusting any of it.

**Live demo:** https://sanskardevv67-web.github.io/tiny-ocr/

![The TinyOCR web interface](docs/screenshot.png)

## Why I built it

I wanted to know how a CNN actually learns, not how to call `model.fit()`. PyTorch doesn't install on Termux, which at first felt like a problem and turned out to be the useful part: with no framework available I had to derive the backward pass myself.

The question I ended up with was narrower than "can a model read Devanagari". It was: how far does a tiny model trained only on synthetic printed glyphs actually generalise, and where does it break?

## What it recognises

![The 54 Devanagari classes](docs/classes.png)

11 independent vowels, 33 consonants, 10 digits. Base characters only. Conjuncts are a separate problem and I haven't solved them yet.

## Results

Everything is trained on synthetic renders, then tested on four sets that each change one thing:

| Test set | What it changes | Accuracy |
|---|---|---|
| clean | nothing, no degradation | 100.00% |
| id | same distribution, degraded | 98.84% |
| weight | bold strokes it never saw | 97.13% |
| font | serif typeface it never saw | 95.23% |

The clean number surprised me. The model has fully learned the 54 shapes, so every error in the other rows comes from image variation rather than from a lack of capacity. That changes what the next experiment should be: not a bigger model, but a better model of variation.

The mistakes aren't random either. It mixes up थ/ध, ट/ठ, द/र and य/व, which are the pairs that look alike and happen to share a place of articulation.

## How it works

```
input   1 x 32 x 32
conv1   3x3, 1 -> 16      ReLU
pool1   2x2               16 x 16 x 16
conv2   3x3, 16 -> 32     ReLU
pool2   2x2               8 x 8 x 32
flatten 2048
fc1     -> 128            ReLU
fc2     -> 54
```

Convolutions are done with im2col so each layer is one matrix multiply, and I wrote the adjoint (col2im) by hand for the backward pass.

**Data.** I render glyphs from Android's variable Noto Sans and Noto Serif Devanagari fonts, then degrade them: rotation, shear, stroke thickness, blur, sensor noise. It takes about 2 ms per sample, so the 8,640-image training set builds in 18 seconds. There's a separate validation set for model selection, and the test sets aren't touched until the final evaluation.

**Checking the gradients.** `tests/gradcheck.py` compares every analytic gradient to a central finite difference in float64. Worst absolute error was around 5e-10. I wrote this before training anything, because a network with a wrong backward pass can still produce a nice-looking loss curve.

## What's still broken

- **Conjuncts and vowel matras aren't supported.** The Pillow build in Termux has no raqm, so complex shaping can't be rendered at all.
- **Everything is trained on synthetic data.** I haven't measured it on real handwriting yet. `data/collect_handwritten.py` exists for that and it's the next thing I want to do.
- **The browser version is slower.** About 8 ms per character against 1.77 ms in NumPy. Fine for a demo, and I know exactly why: hand-written loops instead of BLAS.
- **No language model.** Characters are classified one at a time, so there's nothing to correct a mistake using context.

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

## Usage

**Web demo.** The weights are already baked into `web/model.js`, so this needs no Python and no training:

```bash
git clone https://github.com/sanskardevv67-web/tiny-ocr.git
cd tiny-ocr
python3 -m http.server 8000 --directory web
```

Then open http://localhost:8000. Draw with a finger or mouse, upload a photo, or tap one of the sample glyphs. Adding `?sample=ga` to the URL preloads a character, which is handy for screenshots.

<img src="docs/screenshot-mobile.png" width="320" alt="TinyOCR on a phone">

**Command line**

```bash
python3 deploy/infer.py --weights results/weights.npz --benchmark
python3 deploy/infer.py --weights results/weights.npz --image doc/sample_ga.png --topk 3
```

**Evaluate**

```bash
python3 model/evaluate.py --weights results/weights.npz \
    --data data/test_id.npz data/test_font.npz data/test_weight.npz data/test_clean.npz
```

**Train from scratch.** This does everything: gradient check, datasets, training, evaluation, benchmark. About 15 minutes on a phone.

```bash
bash run_all.sh
```

If you'd rather see each step:

```bash
python3 tests/gradcheck.py

python3 data/make_dataset.py --preset train  --per-class 160 --out data/train.npz
python3 data/make_dataset.py --preset train  --per-class 40 --seed 999 --out data/val.npz
python3 data/make_dataset.py --preset id     --per-class 40 --out data/test_id.npz
python3 data/make_dataset.py --preset font   --per-class 40 --out data/test_font.npz
python3 data/make_dataset.py --preset weight --per-class 40 --out data/test_weight.npz

python3 model/train.py --data data/train.npz --val data/val.npz \
    --epochs 20 --batch 64 --lr 1e-3 --out results/weights.npz
```

After retraining, rebuild the web bundle with `python3 tools/export_web.py`.

**Handwriting.** This is the measurement I still need:

```bash
python3 data/collect_handwritten.py --list
python3 data/collect_handwritten.py --image photo.jpg --label ka
python3 data/collect_handwritten.py --stats
python3 model/evaluate.py --weights results/weights.npz --data data/handwritten.npz
```

## Files

```
data/       dataset generation, handwriting collection
model/      layers, network, training, evaluation
deploy/     command-line inference
web/        the browser demo (static, no build step)
tools/      export + verification scripts
tests/      gradient check
report/     the full written report
```

## Verifying the browser port

The JavaScript forward pass is a line-by-line port of the NumPy one, so I check it numerically rather than trusting it:

```bash
python3 tools/export_verify.py 200 /tmp/verify.json
node tools/verify_web.js /tmp/verify.json
```

200/200 identical predictions, max probability difference 1.1e-6.

## License

MIT. See [LICENSE](LICENSE).
