# OSCC Detection: Oral Cancer Histopathology Classification

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/VGG16-Transfer_Learning-4A148C?style=flat-square" alt="VGG16" />
  <img src="https://img.shields.io/badge/Patent-Provisional_Filed-2E7D32?style=flat-square" alt="Provisional patent filed" />
  <a href="https://github.com/AdityaKushwaha94/oscc-detection/actions/workflows/ci.yml"><img src="https://github.com/AdityaKushwaha94/oscc-detection/actions/workflows/ci.yml/badge.svg" alt="checks" /></a>
  <a href="https://colab.research.google.com/github/AdityaKushwaha94/oscc-detection/blob/main/notebooks/train_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a>
</p>

Training and evaluation pipeline for detecting **oral squamous cell carcinoma (OSCC)** in
histopathology slide images, using VGG16 transfer learning. This repository reimplements the
methodology behind my study on OSCC detection (provisional patent filed). The original study
reported **96% test accuracy**. The numbers this code measures are in [Results](#results),
kept separate from that figure on purpose.

What makes this more than a training script:

- **A data audit that found a real problem.** 42 of the 1224 public images cannot be used
  as shipped: 17 images appear under both labels, and 8 more are plain repeats.
- **Two split protocols**, so the cost of train/test leakage is measured, not assumed.
- **Metrics that fit the task.** Sensitivity and specificity at a threshold chosen on
  validation, with bootstrap 95% intervals. Accuracy alone is misleading here: always
  answering "OSCC" already scores 77%.
- **Grad-CAM, a predict command and a local demo**, all decoding images through the same
  function as training.
- **42 tests and CI**, including a full train-to-report run on synthetic images.

## Results

<!-- results:start -->
No training run is committed yet. Run the notebook or the commands below, then `python src/report.py` fills this table from `results/`.
<!-- results:end -->

## The data audit

The dataset is the oral biopsy image database by Rahman et al. (1224 H&E images at 100x and
400x from 230 patients). `src/split.py` compares every image with every other one and found
25 pairs showing the same picture:

| How the pair matches | Pairs | Same image under both labels |
|---|---|---|
| Byte-identical files (same sha256) | 16 | 14 |
| Re-saved, rotated or re-shot copies (perceptual hash over 8 rotations and mirrors, thumbnail correlation) | 9 | 3 |
| **Total** | **25** | **17** |

For example, `Normal_400x_176.jpg` to `Normal_400x_183.jpg` are byte-identical to
`OSCC_400x_111.jpg` to `OSCC_400x_118.jpg`. Nobody can tell from the files which label is
right, so both copies of all 17 conflicting pairs are dropped (34 files). For the 8 pairs
that repeat under one label, one copy is kept (8 files dropped). That leaves **1182 images:
272 normal, 910 OSCC**. Every dropped file and its twin is listed in
[`splits/excluded.csv`](splits/excluded.csv).

Left in place, these files feed the model contradicting labels, and a random split can put
the same picture in both train and test.

## Two split protocols

The dataset has no patient or slide identifiers, so a true patient-level split is not
possible. The file numbers carry a hint, though: files with consecutive numbers are 1.9 to
3.5 times closer in mean stain colour than random pairs of the same label and magnification
(`python src/split.py --rebuild` prints the figures). Stain colour belongs to the slide, so
file order follows the slides.

| Protocol | How it cuts | What it tests |
|---|---|---|
| `blocked` (default) | Lowest file numbers train, then validation, then test | Slides the model has mostly not seen |
| `random` | Seeded shuffle | The protocol most papers on this dataset use; neighbouring fields of one slide land on both sides |

Both are stratified by label and magnification and give the same sizes: train 830
(192 normal, 638 OSCC), validation 176 (40, 136), test 176 (40, 136). The exact assignment
of every file is committed in [`splits/manifest.csv`](splits/manifest.csv) with its sha256,
so everyone trains and tests on the same images.

## Approach

1. **Backbone**: VGG16 pretrained on ImageNet, top removed. ResNet50 and EfficientNetB0 run
   through the same code for comparison (`--backbone`).
2. **Head**: global average pooling, dropout, a single sigmoid unit (binary: OSCC vs normal).
3. **Phase 1**: freeze the backbone, train the head only.
4. **Phase 2**: unfreeze the last convolutional block and fine-tune at a low learning rate.
   The checkpoint is replaced only if fine-tuning beats the best head-only epoch.
5. **Imbalance**: class weights computed from the training split.
6. **Model selection**: checkpoint and early stopping both watch validation ROC-AUC.
7. **Threshold**: the highest cut that still catches 95% of OSCC images on validation,
   saved next to the checkpoint. The test split never chooses anything.
8. **Evaluation**: accuracy, balanced accuracy, sensitivity, specificity, precision, F1,
   ROC-AUC and PR-AUC on the held-out test split, with bootstrap 95% intervals, split by
   magnification, plus confusion matrix, ROC and precision-recall curves, training curves.
9. **Explanation**: Grad-CAM on the last convolutional layer, taken on the OSCC logit.

## Run it

On a free GPU: open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab
(badge above). It runs everything below, all three backbones and both protocols.

Locally:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download.py     # 3.1 GB into data/raw, every file sha256-checked
python src/split.py        # audit, then data/blocked and data/random
python src/train.py        # phase 1 + phase 2, saves models/best.keras and best.json
python src/evaluate.py     # test metrics and figures into results/best/
python src/gradcam.py      # Grad-CAM panel into results/best/gradcam.png
python src/report.py       # writes the Results table above
```

Compare protocols or backbones:

```bash
python src/train.py --data data/random --model models/vgg16-random.keras
python src/evaluate.py --data data/random --model models/vgg16-random.keras

python src/train.py --backbone resnet50 --model models/resnet50-blocked.keras
python src/evaluate.py --model models/resnet50-blocked.keras
```

Use a trained model:

```bash
python src/predict.py path/to/slide.jpg --cam-dir out/    # probability, call, Grad-CAM overlay

pip install -r requirements-demo.txt
python src/app.py                                          # local demo in the browser
```

Your own images work too: any folder with `train/ val/ test/`, each holding `normal/` and
`oscc/`, passed as `--data`.

Checks:

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

## Limitations

- **No patient identifiers.** The blocked split relies on file order following the slides.
  The evidence supports that, but leakage between splits cannot be ruled out.
- **Label noise beyond what the audit catches.** The audit finds repeated pictures. If a
  slide was filed under both labels with different fields photographed, those images are
  still in the data.
- **One centre, one microscope.** No external validation set. Expect a drop on slides from
  another lab or stain protocol.
- **Small test split.** 176 images, 40 of them normal. Specificity moves by 2.5 points per
  image, which is why every metric is reported with an interval.
- **Whole images at 224 x 224.** A 2048 x 1536 field is reduced about 9 times per side, so
  cell-level detail is lost.
- **Research code. Not a medical device and not a diagnosis.**

## Repository layout

```
src/download.py     fetch the public dataset, verify every sha256
src/split.py        duplicate audit, blocked and random splits, links into data/
src/data.py         the one image decoder, dataset loaders, augmentation
src/backbones.py    what differs between VGG16, ResNet50, EfficientNetB0
src/train.py        two-phase transfer learning, class weights, threshold selection
src/metrics.py      metrics, threshold rule, bootstrap intervals
src/evaluate.py     held-out test metrics and figures
src/gradcam.py      Grad-CAM heatmaps and the example panel
src/predict.py      classify single images
src/app.py          local Gradio demo
src/report.py       results table in this README
splits/             committed split manifest and the list of excluded files
notebooks/          Colab notebook for the full run
tests/              unit tests and an end-to-end run on synthetic images
```

Images and trained models are not committed; `data/` and `models/` are gitignored.

## Dataset

T. Y. Rahman, L. B. Mahanta, A. K. Das, J. D. Sarma. *Histopathological imaging database for
oral cancer analysis.* Mendeley Data, version 2.
[doi:10.17632/ftmp4cvtmb.2](https://doi.org/10.17632/ftmp4cvtmb.2). Licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository redistributes no
images; it lists file names and hashes, and drops 42 files as described above.
