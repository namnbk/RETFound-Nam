# In-Domain and Cross-Domain Classification Experiments (v3: 3-class CNV / DRUSEN / NORMAL, NEH_UT and Kermany OCT2017)

This experiment follows the design of `EXPERIMENTS_IN_CROSS_DOMAIN_CLASSIFICATION_2.md`, but replaces the OCT2017 / OCTDL pair with **NEH_UT** (Sotoudeh-Paima et al., 2021, labeled retinal OCT dataset) and **Kermany OCT2017**, and uses all three classes they share (CNV, DRUSEN, NORMAL) instead of a binary task.

**Status (2026-12-03):** both datasets are prepared. All four **linear-probe** models are trained and all four LP evaluations are done. For **fine-tune**, the NEH_UT model is trained and has in-domain test metrics from the training script, but the Kermany fine-tune model was still training (epoch 1 of 50 at 10:28) and no fine-tune cross-domain evaluation has been run yet. Fine-tune cells marked "pending" will be filled once the run finishes and `cross_domain_eval.py` has been run on them.

## 1. Method

- **Model:** RETFound DINOv2 (ViT-Large, about 303M parameters), initialised from `RETFound_dinov2_meh`, with a 3-class head (CNV, DRUSEN, NORMAL).
- **Two adaptation strategies:**
  - **Fine-tune:** all weights are trained.
  - **Linear probe (LP):** only the classification head is trained.
- **Training setup (planned, identical for all training runs, same as v2):** 50 epochs, batch size 24, 224x224 input, AdamW with base LR 5e-3 and layer decay 0.65, standard timm training augmentation, seed 0, one run each. The checkpoint with the best validation score (mean of macro-F1, AUC and kappa) is kept. Training uses the dataset's `train` split and selects the checkpoint on its `val` split. The test split is never used for training or model selection.
- **Evaluation:** each trained model is evaluated on its own dataset (in-domain) and on the other dataset (cross-domain), with no retraining.
- **Image preprocessing and cropping (same code for every dataset, at training-time validation and at cross-domain inference):** all images go through `util.datasets.build_transform`, which runs online in memory each time an image is loaded. No resizing or cropping is baked into the files on disk.
  - **Training:** timm `create_transform` with random-resized-crop and the standard augmentation, output 224x224, ImageNet mean/std normalisation.
  - **Validation, test and cross-domain evaluation:** bicubic `Resize(256)` on the **short side**, then `CenterCrop(224)`, then ImageNet mean/std normalisation. The aspect ratio is kept during the resize, so the crop is a central square.
  - **Effect on NEH_UT images:** the native size is 768x496. The resize gives about 396x256, and the 224x224 center crop keeps 224 of 396 columns (about 56.5% of the width) and 224 of 256 rows (87.5% of the height). About 43% of the width (about 86 px of the resized image on each side) and 12.5% of the height are therefore never seen at evaluation time, and about half of the image area is kept. In training, the random crop sees different regions, so the edges are used there.
  - This is the unmodified RETFound transform (`util/datasets.py` has only upstream commits in git history). No squashing to 224x224 is used in this experiment.
- **Four train/test pairs, each for fine-tune and LP (8 results total):**

| # | Train on (train + val) | Evaluate on | Type |
|---|---|---|---|
| 1 | NEH_UT | NEH_UT test | in-domain |
| 2 | NEH_UT | Kermany OCT2017 test (CNV, DRUSEN, NORMAL only) | cross-domain |
| 3 | Kermany OCT2017 (CNV, DRUSEN, NORMAL only) | Kermany OCT2017 test | in-domain |
| 4 | Kermany OCT2017 (CNV, DRUSEN, NORMAL only) | whole NEH_UT (train + val + test) | cross-domain |

In pair 4 the whole NEH_UT set is used because the Kermany model never saw any NEH_UT images, so there is no leakage.

## 2. Datasets

Both datasets are stored as ImageFolder folders with `train/`, `val/` and `test/` splits. The class order is the same in both (sorted folder names: CNV = index 0, DRUSEN = index 1, NORMAL = index 2).

### 2.1 NEH_UT (this experiment's `neh_ut/` folder)

| Item | Value |
|---|---|
| Source | Labeled Retinal OCT Dataset for Classification of Normal, Drusen, and CNV Cases (Sotoudeh-Paima, Hajizadeh, Soltanian-Zadeh), `NEH_UT_2021RetinalOCTDataset` plus `data_information.csv` |
| Raw content | 16,822 B-scans in the CSV, from 441 patients (120 NORMAL, 160 DRUSEN, 161 CNV). Each B-scan has its own label. The patient-level class (CNV, DRUSEN or NORMAL) is a separate column. |
| Classes used | CNV, DRUSEN, NORMAL |
| Label scheme | Worst-case (the paper's option 2): only B-scans whose own label equals the patient's class are kept. For example, the normal-looking or drusen-like B-scans of a CNV patient are dropped. |
| Images after filtering | 12,641 (CSV rows for the same file listed twice were dropped, 12 rows; the paper states 12,649 without removing them) |
| Split | One patient-level split, 70/10/20, stratified by patient class, seed 42. All B-scans and both eyes of a patient are in the same split. Split patient lists are in `neh_ut/splits.json`, and the per-image table is in `neh_ut/manifest.csv`. |

| Split | Patients | CNV | DRUSEN | NORMAL | Total images |
|---|---|---|---|---|---|
| Train | 309 | 2,232 | 2,638 | 3,981 | 8,851 |
| Val | 44 | 285 | 425 | 639 | 1,349 |
| Test | 88 | 717 | 677 | 1,047 | 2,441 |
| **Total** | **441** | **3,234** | **3,740** | **5,667** | **12,641** |

- **Patient key:** patient IDs repeat across the three class folders (161 distinct IDs for 441 patients), so a patient is identified by (patient class, patient ID). The script asserts that no patient appears in more than one split.
- **No leakage check against Kermany was done.** The two datasets come from different sources.

### 2.2 Kermany OCT2017 (3-class view)

| Item | Value |
|---|---|
| Source | Kermany et al., OCT2017 (4 classes: CNV, DME, DRUSEN, NORMAL; 84,484 images) |
| Folder (re-split) | `C:\Users\OCT3\Documents\Nam\AI Diagnosis\Kermany et al_\OCT2017\oct2017_resplit` (all 4 classes). The original, unmodified folder is `...\OCT2017\OCT2017`. |
| Folder used for training | `kermany3/` in the project: links to the CNV, DRUSEN and NORMAL class folders of `oct2017_resplit` (made by `make_class_subset.py`). DME is left out because NEH_UT has no DME. |
| Classes used | CNV, DRUSEN, NORMAL |
| Image format | JPEG, as in the original dataset. No conversion was applied. |

**Why the original split was replaced.** The authors' split has only 1,000 test images (about 1% of the data) and it leaks patients: for example 527 of 797 CNV patients and 1,564 of 3,437 NORMAL patients have images in more than one of train, val and test. It was therefore re-split at the patient level with `resplit_kermany.py`:

- File names are `<CLASS>-<patient id>-<image index>.jpeg`, so the patient is the middle number. Patients are grouped by the numeric id alone, across classes (896 ids occur under more than one class, and they are kept together in one split to rule out leakage).
- Whole patients are assigned to train, val or test with a greedy assignment so that every class is about 70/10/20 by image count (seed 42). The script asserts that no patient id occurs in two splits, and this was re-checked on the 3-class view.
- Files in the new folder are hard links to the originals (no extra disk space). 879 different images share a file name across the original splits, so the later one got an `__<original split>` suffix and none were lost.

| Split | CNV | DRUSEN | NORMAL | Total images |
|---|---|---|---|---|
| Train | 26,218 | 6,206 | 18,595 | 51,019 |
| Val | 3,746 | 887 | 2,657 | 7,290 |
| Test | 7,491 | 1,773 | 5,313 | 14,577 |
| **Total** | **37,455** | **8,866** | **26,565** | **72,886** |

The patient count of the 3-class view was not computed separately (the 4-class re-split has 4,657 patient ids: 3,271 train, 458 val, 928 test).

## 3. How NEH_UT was prepared for training

Done by `prepare_neh_ut.py` (standard library plus Pillow).

1. **Source image formats were mixed.** The CSV lists 13,262 `.tif` and 3,560 `.jpg` files, and some patient folders hold the images directly while others use `OD/` and `OS/` subfolders. In a sample of about 420 images (every 40th CSV row), all were 3-channel RGB at 768x496, in both `.tif` and `.jpg`. Not every image was inspected.
2. **Conversion.** Every kept image is opened with Pillow, converted to RGB (`.convert("RGB")`) and saved as a PNG. All training images therefore share one format (RGB PNG) and the native 768x496 size. No resizing, cropping, denoising or intensity normalisation is applied at this stage (the default `--resize 0`).
3. **Folder layout.** `neh_ut/{train,val,test}/{CNV,DRUSEN,NORMAL}/`, with file names `<PatientClass>_p<PatientID>_<Eye>_<source file stem>.png`, which stay unique and traceable to the CSV.
4. **Cleaning.** Duplicate CSV rows (the same file listed twice) are dropped, then worst-case filtering and the patient-level split are applied as described in section 2.1.
5. **Preprocessing used by the dataset authors (for reference, not copied).** Their released code resizes the whole image to 224x224 (no crop), uses per-image mean/std normalisation and runs 5-fold patient-level cross-validation. Their repo has no denoising or retina segmentation step. This experiment keeps RETFound's own transform and a single split instead.

## 4. Scripts, run order and where results are stored

**Scripts**

| Script | Role |
|---|---|
| `prepare_neh_ut.py` | Builds `neh_ut/` from the raw NEH_UT dataset (worst-case labels, patient-level split, RGB PNG). |
| `resplit_kermany.py` | Builds `oct2017_resplit/` (patient-level re-split of Kermany OCT2017). |
| `make_class_subset.py` | Builds `kermany3/` (CNV, DRUSEN, NORMAL only) as links, without copying images. |
| `run_cross_domain.sh` | Driver. Run with `EXPERIMENT=neh3 SETS="neh_ut kermany3"`. Runs everything below in order, for linear probe and then fine-tune. Skips training if a checkpoint already exists. |
| `main_finetune.py` (with `engine_finetune.py`, `models_vit.py`, `util/datasets.py`) | Trains one model (fine-tune or LP) and writes its in-domain validation/test metrics. |
| `cross_domain_eval.py` | Evaluates one checkpoint on one or more splits of one dataset (`--classes CNV DRUSEN NORMAL`). Computes all metrics with bootstrap confidence intervals and saves per-image predictions. |
| `summarize_cross_domain.py` | Collects every evaluation into `summary.csv` and `summary.md`. |

**Order of execution** (`EXPERIMENT=neh3 SETS="neh_ut kermany3" bash run_cross_domain.sh`)

1. For each adaptation (LP first, then fine-tune):
   1. Train on NEH_UT, then train on Kermany (`main_finetune.py`, 4 training runs in total).
   2. Evaluate: NEH_UT model on NEH_UT test, then on Kermany test. Kermany model on Kermany test, then on the whole NEH_UT set (`cross_domain_eval.py`, 8 evaluations in total).
2. Summarise all evaluations (`summarize_cross_domain.py`).

Shortcuts: `SKIP_TRAIN=1` evaluates only, and `ADAPTATIONS="lp"` runs a subset.

**Where results are stored**

| What | Location |
|---|---|
| Trained models, training logs, in-domain validation/test metrics | `output_dir/retfound_dinov2_{neh_ut,kermany3}_3cls_{lp,finetune}/` (the `.pth` checkpoints are gitignored) |
| TensorBoard logs | `output_logs/retfound_dinov2_{neh_ut,kermany3}_3cls_{lp,finetune}/` |
| One folder per evaluation, with `metrics.json` (all metrics, CIs, confusion matrix) and `predictions.csv` (per-image probabilities) | `output_dir/cross_domain_3cls/<train task>__on__<test set>/` |
| Combined results table | `output_dir/cross_domain_3cls/summary.md` and `summary.csv` (written at the end of the run; not yet present) |
| Full console log of the run | `output_dir/cross_domain_3cls/run.log` |

**Model weight files used in this experiment**

All four weight files have the same file name, `checkpoint-best.pth` (about 1.21 GB each, the best-validation-score epoch). They are told apart only by the run folder they sit in, under `output_dir/`:

| Weight file | Run folder | Trained on | Adaptation | Best epoch |
|---|---|---|---|---|
| `checkpoint-best.pth` | `retfound_dinov2_neh_ut_3cls_lp` | NEH_UT | Linear probe | 48 |
| `checkpoint-best.pth` | `retfound_dinov2_neh_ut_3cls_finetune` | NEH_UT | Fine-tune | not recorded here |
| `checkpoint-best.pth` | `retfound_dinov2_kermany3_3cls_lp` | Kermany (3 classes) | Linear probe | 29 |
| `checkpoint-best.pth` | `retfound_dinov2_kermany3_3cls_finetune` | Kermany (3 classes) | Fine-tune | still training |

Each file stores the model weights, the best epoch number and the training arguments. `cross_domain_eval.py` reads the training arguments from it to rebuild the model. The files are gitignored (`output_dir/**/*.pth`), so they exist only on this machine.

## 5. How each metric is measured

There are three classes, so there is no single positive class. A prediction is the class with the highest softmax probability (argmax). Each class is scored one-vs-rest, where "positive" means that class and "negative" means the other two. With TP, FN, FP and TN counted that way for each class:

| Metric | Definition |
|---|---|
| **Accuracy** | Correct predictions / all images. It follows the class mix of the test set, so it is dominated by the largest class (CNV in Kermany test, NORMAL in NEH_UT). |
| **Balanced accuracy** | Mean of the three per-class sensitivities. Every class counts equally. |
| **AUC (macro one-vs-rest)** | For each class, the area under the ROC curve built from that class's probability against all other images, averaged over the three classes. It measures ranking, independent of the argmax rule. 1.0 is perfect and 0.5 is chance. |
| **Macro F1** | Mean of the three per-class F1 scores. |
| **Macro precision** | Mean of the three per-class precisions. |
| **Cohen's kappa, MCC** | Chance-corrected agreement over all three classes. |
| **Per-class sensitivity** | TP / (TP + FN) for that class. Of the images that really are in the class, the fraction found. |
| **Per-class specificity** | TN / (TN + FP). Of the images not in the class, the fraction correctly kept out. |
| **Per-class precision** | TP / (TP + FP). Of the images predicted as the class, the fraction that really are. |
| **Per-class F1, AUC** | F1 and one-vs-rest ROC AUC for that class. |

The evaluator also records macro average precision and the full 3x3 confusion matrix (rows = true class, columns = predicted class, order CNV, DRUSEN, NORMAL). Every metric has a 95% confidence interval from 1,000 bootstrap resamples of the test images; the intervals are in `metrics.json` and `summary.csv`. These intervals resample images, not patients, so they are narrower than patient-level uncertainty would be, especially for NEH_UT where many B-scans come from the same patient.

## 6. Results

`n` is the number of images used for **inference** (evaluation). `Train / val` is the number of images used to train the model and to select its best checkpoint. Class counts are in the order CNV / DRUSEN / NORMAL.

### 6.1 Linear probe (all four evaluations done)

| Train → Test | Train / val images | n (CNV/DRUSEN/NORMAL) | Accuracy | Balanced acc. | AUC (macro) | Macro F1 | Kappa |
|---|---|---|---|---|---|---|---|
| NEH_UT → NEH_UT test | 8,851 / 1,349 | 2,441 (717/677/1,047) | 0.695 | 0.657 | 0.845 | 0.663 | 0.517 |
| NEH_UT → Kermany test | 8,851 / 1,349 | 14,577 (7,491/1,773/5,313) | **0.614** | 0.645 | 0.855 | 0.582 | 0.434 |
| Kermany → Kermany test | 51,019 / 7,290 | 14,577 (7,491/1,773/5,313) | 0.857 | 0.735 | 0.936 | 0.745 | 0.751 |
| Kermany → whole NEH_UT | 51,019 / 7,290 | 12,641 (3,234/3,740/5,667) | **0.608** | 0.567 | 0.824 | 0.477 | 0.367 |

95% bootstrap confidence intervals:

| Train → Test | Accuracy | AUC (macro) | Macro F1 |
|---|---|---|---|
| NEH_UT → NEH_UT test | 0.695 [0.676–0.712] | 0.845 [0.832–0.857] | 0.663 [0.642–0.681] |
| NEH_UT → Kermany test | 0.614 [0.605–0.621] | 0.855 [0.849–0.860] | 0.582 [0.575–0.590] |
| Kermany → Kermany test | 0.857 [0.851–0.863] | 0.936 [0.932–0.939] | 0.745 [0.736–0.755] |
| Kermany → whole NEH_UT | 0.608 [0.600–0.617] | 0.824 [0.819–0.830] | 0.477 [0.471–0.483] |

Per-class results, linear probe (sensitivity / specificity / precision / AUC):

| Train → Test | CNV | DRUSEN | NORMAL |
|---|---|---|---|
| NEH_UT → NEH_UT test | 0.689 / 0.962 / 0.884 / 0.936 | 0.375 / 0.877 / 0.539 / 0.732 | 0.905 / 0.668 / 0.672 / 0.867 |
| NEH_UT → Kermany test | 0.501 / 0.968 / 0.943 / 0.903 | 0.685 / 0.681 / 0.229 / 0.759 | 0.749 / 0.857 / 0.751 / 0.903 |
| Kermany → Kermany test | 0.914 / 0.903 / 0.909 / 0.969 | 0.343 / 0.969 / 0.602 / 0.863 | 0.948 / 0.893 / 0.835 / 0.976 |
| Kermany → whole NEH_UT | 0.790 / 0.806 / 0.583 / 0.887 | 0.013 / 0.998 / 0.731 / 0.751 | 0.897 / 0.554 / 0.621 / 0.834 |

Confusion matrices, linear probe (rows = true, columns = predicted, order CNV, DRUSEN, NORMAL):

| Train → Test | CNV | DRUSEN | NORMAL |
|---|---|---|---|
| NEH_UT → NEH_UT test | 494 / 127 / 96 | 56 / 254 / 367 | 9 / 90 / 948 |
| NEH_UT → Kermany test | 3,750 / 2,879 / 862 | 100 / 1,214 / 459 | 127 / 1,207 / 3,979 |
| Kermany → Kermany test | 6,847 / 318 / 326 | 496 / 609 / 668 | 193 / 85 / 5,035 |
| Kermany → whole NEH_UT | 2,555 / 10 / 669 | 1,253 / 49 / 2,438 | 574 / 8 / 5,085 |

Each cell lists the predictions for one true class, in the order CNV / DRUSEN / NORMAL.

### 6.2 Fine-tune

Only one cell is available so far. Its numbers come from the test metrics that `main_finetune.py` wrote at the end of training (`metrics_test.csv`, the same 2,441-image NEH_UT test split), not from `cross_domain_eval.py`, so they have no confidence intervals and per-class numbers. They will be replaced by the evaluator's values once available.

| Train → Test | Train / val images | n | Accuracy | AUC | F1 | Precision | Recall | Kappa |
|---|---|---|---|---|---|---|---|---|
| NEH_UT → NEH_UT test | 8,851 / 1,349 | 2,441 | 0.933 | 0.981 | 0.929 | 0.937 | 0.924 | 0.896 |
| NEH_UT → Kermany test | 8,851 / 1,349 | 14,577 | pending | pending | pending | pending | pending | pending |
| Kermany → Kermany test | 51,019 / 7,290 | 14,577 | pending | pending | pending | pending | pending | pending |
| Kermany → whole NEH_UT | 51,019 / 7,290 | 12,641 | pending | pending | pending | pending | pending | pending |

For comparison, the LP model on the same NEH_UT test split has accuracy 0.695, AUC 0.845 and kappa 0.517 (trainer's own numbers: 0.694, 0.845, 0.516).

## 7. Main observations and caveats

Only the linear-probe results are complete, so these observations are limited to LP, plus the single fine-tune cell.

**Main observations (linear probe)**

- **Both models lose accuracy when moved to the other dataset.** The NEH_UT model drops from 0.695 on its own test set to 0.614 on Kermany test (the two test sets have different class mixes, so these accuracies are not directly comparable). The Kermany model drops from 0.857 in-domain to 0.608 on NEH_UT, a larger fall. Macro F1 drops from 0.745 to 0.477.
- **DRUSEN is the weakest class everywhere.** In-domain, DRUSEN sensitivity is only 0.375 (NEH_UT) and 0.343 (Kermany). In NEH_UT, 367 of 677 DRUSEN test images (54%) are called NORMAL. The Kermany model almost never predicts DRUSEN on NEH_UT (sensitivity 0.013, and 2,438 of 3,740 DRUSEN images are called NORMAL, 1,253 CNV).
- **The NEH_UT → Kermany failure is concentrated in CNV.** CNV sensitivity falls to 0.501 while its specificity stays at 0.968: 2,879 of the 7,491 Kermany CNV images (38%) are called DRUSEN. Because CNV is about half of Kermany test, this drives the accuracy down, while balanced accuracy (0.645) is almost unchanged from NEH_UT in-domain (0.657).
- **Ranking degrades less than the argmax decisions.** The cross-domain macro AUC (0.855 and 0.824) is higher than the accuracies would suggest, and per-class AUCs for CNV and NORMAL stay at 0.89–0.90 in NEH_UT → Kermany. That is the same pattern as in v2: the features still separate the classes, but the 0.5/argmax decision boundary is miscalibrated for the new domain. The saved `predictions.csv` files allow a re-thresholding analysis without re-running inference.
- **Fine-tuning looks much better in-domain on NEH_UT** (accuracy 0.933 vs 0.695, AUC 0.981 vs 0.845), based on the trainer's metrics. Whether it also transfers better is not known yet.

**Caveats**

- Each result comes from a single run (seed 0).
- The bootstrap confidence intervals resample images, not patients. B-scans of the same patient are highly correlated, so the true uncertainty is larger, particularly for NEH_UT (88 test patients).
- Kermany test and NEH_UT have very different class mixes (CNV is 51% of Kermany test and 26% of NEH_UT), so accuracy is not comparable across test sets. Balanced accuracy, macro F1 and per-class numbers are safer.
- Kermany → NEH_UT uses the whole NEH_UT set (train + val + test), which the Kermany model never saw, so there is no leakage. The NEH_UT → Kermany evaluation uses the new patient-level Kermany test split. NEH_UT training data come from a different source, so there is no overlap between the two.
- The experiment cannot separate device shift from other dataset differences (population, labeling, label scheme, image size and cropping, training-set size). The Kermany model trains on 51k images against 8.9k for NEH_UT.
- Evaluation uses the standard RETFound center crop, which discards about 43% of the width of the 768x496 NEH_UT images (see section 1). This affects every NEH_UT result here, and a squash-to-224 variant was not tried.
- The LP checkpoints were chosen at epoch 48 (NEH_UT) and epoch 29 (Kermany) out of 50, using the validation split of the same dataset. The NEH_UT LP model still improved late in training, so it may be undertrained.
