# Hyperspectral Image Classification with Classical Machine Learning

This project classifies pixels of hyperspectral image (HSI) cubes into a
target region (white mask area) and background, using classical machine-learning models
(Logistic Regression, Linear SVM, Random Forest) in Python with NumPy,
OpenCV and scikit-learn.

It was developed as part of a practical university lab in Biomedical Engineering.

> **Not a medical device.** This is a course/portfolio project. It must not be
> used for diagnosis, treatment or any clinical decision.

## What the pipeline does

1. Reads each `.dat` cube (480 × 640 pixels, 100 bands; bands 8–99 are kept → 92 features per pixel).
2. Reads the matching binary mask: white = target region (white mask area) (**label 0, the positive class**), black = background (label 1).
3. Stores one `.npz` per image with `X`, `y`, the pixel `positions` and the `image_shape`.
4. **Main evaluation: leave-one-image-out.** Train on the other image(s), test on the held-out image,
   so no image contributes pixels to both train and test. With two images this means both directions
   (A → B and B → A). A guard raises an error if an image ever ends up on both sides.
5. **For comparison only:** the original random pixel split (90 / 10). It puts neighbouring,
   almost identical pixels of the same image into train and test, so its scores are optimistic.
6. Reports, for the target class: precision, sensitivity, specificity, F1, PR-AUC, ROC-AUC,
   balanced accuracy, accuracy and the confusion matrix (TP/FP/FN/TN), next to an
   **"always background" baseline**. Accuracy alone is misleading here: ~95.9 % of pixels are background.
7. Optionally draws TP / FP / FN maps on a pseudo-RGB image of each test image.

## Repository structure

    .
    ├── hsi_classification.py    # conversion, evaluation, metrics, maps (main script)
    ├── hsi_reader.py            # small standalone reader for .dat cubes
    ├── tests/
    │   ├── test_hsi_reader.py   # reader tests on synthetic .dat files
    │   └── test_evaluation.py   # split / metric / conversion tests on synthetic data
    ├── .github/workflows/tests.yml
    ├── requirements.txt
    ├── LICENSE
    └── README.md

`data/`, `data_npz/` and `results/` are created locally and are git-ignored.

## Data

The hyperspectral data is **not included** (file size and course data-sharing restrictions).
The code expects, for every image `<name>`:

    data/
      <name>.dat          # big-endian: 3 int32 header values (640, 480, 100) + float32 cube
      <name>_mask.png     # 480 × 640, white = target, black = background

The results below were produced with two images of the same scene, taken about two minutes apart:
`2021_04_15_09_22_02_SpecCube` and `2021_04_15_09_23_54_SpecCube`
(14 370 and 10 769 target pixels out of 307 200 each).

## Installation

    git clone https://github.com/parastoomehrabzadeh-creator/Hyperspectral-Image-Classification-with-Classical-Machine-Learning.git
    cd Hyperspectral-Image-Classification-with-Classical-Machine-Learning
    python -m venv .venv
    .venv\Scripts\activate            # Windows
    # source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt

Tested with Python 3.14.5 on Windows 10 (versions pinned in `requirements.txt`).

## Usage

Convert the cubes and run the full evaluation (with TP/FP/FN maps):

    python hsi_classification.py --convert --maps

If `data_npz/` already exists, drop `--convert`. Useful options:

| Option | Meaning |
|---|---|
| `--data-dir`, `--npz-dir`, `--results` | input / output paths (defaults `data`, `data_npz`, `results/model_results.csv`) |
| `--skip-random-split` | skip the leaky random-pixel comparison |
| `--max-train-samples N` | stratified subsample of N training pixels per split (faster, less memory) |
| `--maps` | save `results/maps/*.png` (needs `.npz` files made with `--convert`) |
| `--save-predictions` | save per-pixel predictions to `results/predictions/*.npz` |
| `--random-state` | seed for the split, subsampling and models (default 42) |

Run the unit tests (synthetic data only, no real data needed):

    python -m unittest discover -s tests -v

**Runtime and memory.** The full dataset is 614 400 pixels × 92 float32 features (≈ 226 MB).
On an 8-core laptop the full run (both cross-image directions plus the random split) took
about 10.5 minutes; Random Forest (200 trees) takes most of it. Use `--max-train-samples` to make it faster.

## Results

Positive class = target region (white mask area), label 0. Produced with
`python hsi_classification.py --maps --save-predictions` (seed 42, all training pixels,
same two images as above). "n/a" = the model predicts no target pixel, so precision is undefined.
Specificity, ROC-AUC and accuracy are also in `results/model_results.csv`.

| Split (train → test) | Model | target / test pixels | TP | FP | FN | TN | Precision | Sensitivity | F1 | PR-AUC | Balanced acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 09_23_54 → 09_22_02 | Always background (baseline) | 14370 / 307200 | 0 | 0 | 14370 | 292830 | n/a | 0.000 | 0.000 | 0.047 | 0.500 |
| 09_23_54 → 09_22_02 | Logistic Regression | 14370 / 307200 | 14370 | 22541 | 0 | 270289 | 0.389 | 1.000 | 0.560 | 0.490 | 0.962 |
| 09_23_54 → 09_22_02 | Linear SVM | 14370 / 307200 | 14370 | 23300 | 0 | 269530 | 0.381 | 1.000 | 0.552 | 0.488 | 0.960 |
| 09_23_54 → 09_22_02 | Random Forest | 14370 / 307200 | 9050 | 6026 | 5320 | 286804 | 0.600 | 0.630 | 0.615 | 0.571 | 0.805 |
| 09_22_02 → 09_23_54 | Always background (baseline) | 10769 / 307200 | 0 | 0 | 10769 | 296431 | n/a | 0.000 | 0.000 | 0.035 | 0.500 |
| 09_22_02 → 09_23_54 | Logistic Regression | 10769 / 307200 | 10245 | 17429 | 524 | 279002 | 0.370 | 0.951 | 0.533 | 0.416 | 0.946 |
| 09_22_02 → 09_23_54 | Linear SVM | 10769 / 307200 | 10339 | 21179 | 430 | 275252 | 0.328 | 0.960 | 0.489 | 0.417 | 0.944 |
| 09_22_02 → 09_23_54 | Random Forest | 10769 / 307200 | 8404 | 9628 | 2365 | 286803 | 0.466 | 0.780 | 0.584 | 0.499 | 0.874 |
| random pixels (leaky) | Always background (baseline) | 2514 / 61440 | 0 | 0 | 2514 | 58926 | n/a | 0.000 | 0.000 | 0.041 | 0.500 |
| random pixels (leaky) | Logistic Regression | 2514 / 61440 | 2497 | 4346 | 17 | 54580 | 0.365 | 0.993 | 0.534 | 0.467 | 0.960 |
| random pixels (leaky) | Linear SVM | 2514 / 61440 | 2497 | 4555 | 17 | 54371 | 0.354 | 0.993 | 0.522 | 0.464 | 0.958 |
| random pixels (leaky) | Random Forest | 2514 / 61440 | 2420 | 2149 | 94 | 56777 | 0.530 | 0.963 | 0.683 | 0.703 | 0.963 |

How to read this:

- The "always background" baseline already reaches 95–96 % accuracy (in the CSV), which is why accuracy is not used to compare models.
- **The cross-image drop is large for Random Forest:** from the leaky random split to testing on the other image,
  F1 goes from 0.683 to 0.615 / 0.584, sensitivity from 0.963 to 0.630 / 0.780 and PR-AUC from 0.703 to 0.571 / 0.499.
- **The F1 of the linear models stays almost the same:** Logistic Regression 0.534 → 0.560 / 0.533,
  Linear SVM 0.522 → 0.552 / 0.489 (a change of at most 0.04). They find almost all target pixels in every split,
  but 61–67 % of the pixels they call "target" are labelled background (precision 0.33–0.39).
- No model is best on every metric: Random Forest has the highest precision and F1 in each split here, the linear models
  the highest sensitivity. With two images of one scene, this ranking should not be generalised.

## Limitations

- **Only two images**, of the **same scene**, taken about **two minutes apart**. Testing on the other image removes pixel-level
  leakage, but the two images are still very similar. These results say **nothing about performance on a new patient**,
  another scene, another camera or another day.
- **Labels may be incomplete (possible, not proven).** On the TP/FP/FN maps, most false positives lie directly next to the labelled
  polygon, along what looks like a continuation of the same visible structure that the white mask area covers only partly. For Random Forest,
  70 % (09_22_02) and 72 % (09_23_54) of false-positive pixels are within 20 pixels of the labelled region, and for Logistic Regression
  56 % and 54 %. If parts of that structure were left unlabelled (black), some "false positives" may be correct, and precision
  would be underestimated. This was judged from the images only and has not been confirmed against an expert annotation.
- One fixed seed and one hyper-parameter setting; no confidence intervals (with two images they would not be meaningful).
- Pixels are treated as independent samples; neighbouring pixels are strongly correlated, so the pixel counts overstate
  the amount of independent evidence.

## License

MIT, see [LICENSE](LICENSE). The data is not covered by this license and is not distributed here.

## Author

Biomedical Engineering Master's student with interests in medical imaging, hyperspectral imaging, computer vision, machine learning, and medical device development.
