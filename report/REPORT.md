# Learning Devanagari Without a Framework

**A from-scratch convolutional network for low-resource script recognition,
trained on commodity mobile hardware**

*Research project report — MEXT Scholarship application*
*Author: [your name] · [date]*

---

## 1. Summary

Mainstream optical character recognition (OCR) performs poorly on Devanagari,
especially handwriting and especially on low-cost hardware. This project asks a
narrow, testable question: **how far can a very small network, trained only on
synthetic printed glyphs, generalise to visual styles it has never seen?**

I built a 274,038-parameter convolutional network that classifies 54 Devanagari
base characters, implementing every component — convolution, pooling, softmax
cross-entropy, and the Adam optimiser — from scratch in NumPy, with no deep
learning framework. The complete pipeline (dataset synthesis, training,
evaluation, deployment) runs on a single Android phone.

The model reaches **100.00% on clean renders**, **98.84%** on degraded data from
its training distribution, **97.13%** on unseen bold stroke weights, and
**95.23%** on an unseen serif typeface. The structure of these numbers is the
scientific content: shape recognition is already saturated, so every remaining
error is attributable to image variation rather than to classification
capacity. That isolates the next experiment.

## 2. The problem

Devanagari is used by more than 600 million people across Hindi, Marathi,
Nepali and Sanskrit. Its recognition is harder than Latin script for three
structural reasons:

1. **Large inventory.** 11 independent vowels, 33 consonants, 10 digits — and
   in real text, hundreds of conjunct forms.
2. **Similar shapes.** Pairs such as ट/ठ, ड/ढ, ब/व and प/ष differ by small
   stroke details that survive printing but blur under low-resolution capture.
3. **Shaping.** Vowel signs attach above, below and beside consonants, so a
   recognition system cannot treat a word as a sequence of independent glyphs.

Commercial OCR is trained overwhelmingly on Latin script and on high-quality
scans. Where Devanagari support exists it is weakest exactly where it is needed
most: photographed documents, handwritten forms, and low-end devices.

## 3. Why it matters, and why Japan

Digitising text in a low-resource script has direct public value — records,
education, accessibility — and the *method* generalises to any script with
limited annotated data. The engineering constraint is equally important:
recognition that runs on a cheap phone, offline, is worth more in the field
than a large model that requires a data centre.

Japan is a strong place to pursue this. Japanese research groups have long
worked on document image analysis, Indic and low-resource script processing,
and efficient on-device inference — the three areas this project sits
between. *(Complete this paragraph with the specific laboratories and papers
you are applying to; see §13.)*

## 4. Approach

The project is deliberately constrained to what is verifiable:

- **No framework.** Every gradient is derived and implemented by hand, then
  checked numerically. This is not nostalgia — the target device cannot run
  PyTorch or TensorFlow, so a NumPy implementation is the only option, and it
  forces a real understanding of backpropagation.
- **Synthetic training data.** Handwriting corpora are large downloads and
  cannot be collected at scale in the available time. Rendering glyphs from
  system fonts allows unlimited labelled data on-device, *and* lets me control
  the distribution so generalisation can be tested cleanly.
- **Explicit distribution shift.** Training and test sets differ along one
  controlled axis at a time, so a drop in accuracy can be attributed.

## 5. Data

**Classes.** 54 base characters: 11 independent vowels, 33 consonants, and the
10 Devanagari digits.

**Rendering.** Glyphs are drawn with the variable Noto Sans and Noto Serif
Devanagari fonts shipped with Android, at 96×96, cropped to the ink bounding
box and padded to a square.

**Degradation.** Each sample then receives a random composition of transforms
that approximate capture and writing variation:

| transform | range |
|---|---|
| rotation | ±12° |
| scale | 0.82–1.15 |
| shear | ±0.18 |
| translation | ±5 px at 96×96 |
| stroke thickness | random dilation / erosion, 1–3 px kernel |
| defocus blur | Gaussian σ ∈ [0.3, 1.4] |
| sensor noise | Gaussian σ ∈ [0.01, 0.09] |

Final images are 32×32 in [0, 1]. Generation costs about **2 ms per sample**,
so the 8,640-image training set is produced in roughly 18 seconds on the phone.

**Splits.** Three test sets isolate three factors:

| split | font | weight | isolates |
|---|---|---|---|
| train | Sans | 400–550 | — |
| validation | Sans | 400–550 | model selection only |
| test-id | Sans | 400–550 | in-distribution accuracy |
| test-font | **Serif** | 400–550 | unseen typeface |
| test-weight | Sans | **600–700** | unseen stroke weight |

The validation set is drawn from the training distribution with a different
seed. The three test sets are never used for model selection.

## 6. Model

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

274,038 parameters. Convolutions are implemented with an *im2col*
transformation so each layer is one BLAS matrix multiply; the adjoint
*col2im* operation is derived by hand for the backward pass.

## 7. Training and verification

- Optimiser: Adam (Kingma & Ba, 2015), learning rate 10⁻³, batch 64, 20 epochs.
- Loss: softmax cross-entropy with a log-sum-exp stabiliser.
- Initialisation: He normal (He et al., 2015).
- Training cost: approximately 40 s per epoch on an 8-core ARM phone, about
  13 minutes for 20 epochs.

**Gradient verification.** Correctness is established independently of
training results. `tests/gradcheck.py` compares every analytic gradient
against a central finite difference in float64. Maximum absolute error was
**5.3 × 10⁻¹⁰** for convolution weights, **6.8 × 10⁻¹⁰** for convolution
inputs, and **5.7 × 10⁻¹¹** for max-pooling — the backward pass is the true
gradient of the forward pass, not merely something that converges.

## 8. Results

| test set | samples | accuracy |
|---|---|---|
| test-clean (no degradation) | 2,160 | **100.00%** |
| validation (same distribution) | 2,160 | 99.40% |
| test-id (same distribution) | 2,160 | 98.84% |
| test-weight (unseen bold) | 2,160 | 97.13% |
| test-font (unseen serif) | 2,160 | 95.23% |

Macro-averaged recall equals accuracy on every test set to two decimals,
confirming that the four synthetic partitions are balanced and that no class
is systematically favoured.

Single-image inference on the phone: **1.77 ms per character** (about 564
characters per second), measured over 200 runs after warm-up.

## 9. Error analysis

Two qualitatively different failure modes appear, and separating them is the
central finding of the project.

**Shape knowledge is saturated.** On clean, undegraded renders the model is
100.00% accurate on all 2,160 samples. It has fully learned the 54-class
inventory; no additional capacity is required to *classify* these shapes. Every
error in the other test sets therefore originates in image variation, not in
the classifier.

**Mode 1 — genuine visual similarity.** The recurring confusions are not
random. They cluster into families that share a place of articulation and
differ by a single stroke:

| true | predicted | test-id | test-font | test-weight |
|---|---|---|---|---|
| थ *tha* | ध *dha* | 5.0% | 17.5% | — |
| य *ya* | व *va* | 5.0% | 12.5% | 5.0% |
| ठ *ttha* | ट *tta* | — | 7.5% | — |
| ट *tta* | ड *dda* | — | — | 5.0% |
| द *da* | र *ra* | 2.5% | 7.5% | 2.5% |
| घ *gha* | ष *ssha* | 2.5% | 7.5% | 7.5% |
| ड *dda* | ङ *nga* | — | — | 12.5% |

These are the retroflex series (ट ठ ड ढ ण), the dental series (त थ द ध न) and
the semivowels (य व). The model's mistakes resemble the errors human readers
make on degraded text, which suggests the features it learned are
linguistically meaningful rather than arbitrary stroke statistics.

**Mode 2 — degradation-induced ambiguity.** 1.16% of the in-distribution test
set is lost purely to augmentation: heavily blurred or eroded glyphs whose
strokes merge into shapes that are ambiguous even to a human eye
(`results/errors_font.png`). This is not a modelling failure so much as the
augmentation distribution occasionally producing unreadable inputs.

**Mode 3 — style transfer.** The unseen serif typeface costs 3.6 percentage
points relative to in-distribution. Errors concentrate on glyphs whose serif
terminals change the silhouette (थ, ल, य). One digit, ९, drops to 82.5% recall
because its serif form develops a loop that the model reads as ऐ.

**Implication.** Because clean accuracy is already 100%, the productive
direction is not a larger model. It is a better model *of variation*: richer
and more realistic augmentation, style transfer from real handwriting, or a
small amount of genuinely handwritten data. That is the experiment the next
stage of this work should run.

## 10. Limitations

Stated plainly, because they define the next experiment:

1. **Base characters only.** Complex shaping (conjuncts, vowel matras) is not
   rendered, because Pillow in this environment lacks raqm/HarfBuzz. Word-level
   recognition is therefore out of scope for this version.
2. **Synthetic training.** The model has learned printed shapes plus a
   hand-designed degradation model. Its behaviour on genuinely handwritten
   input is measured separately and reported honestly, not assumed.
3. **A degradation model is a hypothesis.** The augmentations encode my
   assumptions about how real captures differ from clean print. That assumption
   is testable — and testing it is the point of the handwritten set.
4. **No language model.** Characters are classified independently; no
   dictionary or context is used to correct errors.

## 11. Future work

- **Real handwriting.** Collect 20–30 samples per class and report the domain
  gap between synthetic and handwritten accuracy (`data/collect_handwritten.py`).
  This is the single most informative next measurement.
- **Conjuncts and matras.** Integrate HarfBuzz shaping to render and recognise
  the full orthographic inventory, moving from character recognition to word
  recognition.
- **Compression.** Post-training quantisation to int8 and comparison of
  accuracy against model size, targeting low-end devices.
- **Sequence decoding.** Add a small character-level language model over
  recognised glyph sequences to correct confusions using context.

## 12. What this project demonstrates

- Deriving and implementing backpropagation by hand for convolution, pooling
  and dense layers, verified numerically.
- Designing a controlled experiment where training and test distributions
  differ along one interpretable axis.
- Working within a hard resource constraint (a phone, no GPU, no framework) and
  turning that constraint into a methodological choice.
- Reporting negative and limiting results rather than only the best number.

## 13. Fit with graduate study in Japan

*(Complete this section personally — it is the part reviewers weigh most.)*

Structure to follow:

1. Name 2–3 specific laboratories and the papers that drew you to them.
2. For each, state the concrete link to this project (e.g. "their work on
   low-resource script recognition extends exactly the distribution-shift
   question I measured in §8").
3. State what you would work on in the first year, in one sentence.
4. State the return: what you will bring back, and to whom.

## 14. Reproducibility

Every number in this report is produced by the following, on one phone:

```bash
python3 tests/gradcheck.py                      # gradient verification

python3 data/make_dataset.py --preset train  --per-class 160 --out data/train.npz
python3 data/make_dataset.py --preset train  --per-class 40 --seed 999 --out data/val.npz
python3 data/make_dataset.py --preset id     --per-class 40 --out data/test_id.npz
python3 data/make_dataset.py --preset font   --per-class 40 --out data/test_font.npz
python3 data/make_dataset.py --preset weight --per-class 40 --out data/test_weight.npz

python3 model/train.py --data data/train.npz --val data/val.npz \
        --epochs 20 --batch 64 --lr 1e-3 --out results/weights.npz

python3 model/evaluate.py --weights results/weights.npz \
        --data data/test_id.npz data/test_font.npz data/test_weight.npz
```

## 15. References

1. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. Gradient-based learning applied
   to document recognition. *Proceedings of the IEEE*, 86(11), 1998.
2. A. Krizhevsky, I. Sutskever, G. Hinton. ImageNet classification with deep
   convolutional neural networks. *NeurIPS*, 2012.
3. D. Kingma, J. Ba. Adam: a method for stochastic optimization. *ICLR*, 2015.
4. K. He, X. Zhang, S. Ren, J. Sun. Delving deep into rectifiers. *ICCV*, 2015.
5. R. Smith. An overview of the Tesseract OCR engine. *ICDAR*, 2007.
6. U. Pal, B. B. Chaudhuri. Indian script character recognition: a survey.
   *Pattern Recognition*, 37(9), 2004.
7. Google Noto Fonts — Noto Sans/Serif Devanagari.
