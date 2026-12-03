# In-Domain and Cross-Domain Classification Experiments (v3: 3-class CNV / DRUSEN / NORMAL, NEH_UT and Kermany OCT2017)

This experiment follows the design of `EXPERIMENTS_IN_CROSS_DOMAIN_CLASSIFICATION_2.md`, but replaces the OCT2017 / OCTDL pair with **NEH_UT** (Sotoudeh-Paima et al., 2021, labeled retinal OCT dataset) and **Kermany OCT2017**, and uses all three classes they share (CNV, DRUSEN, NORMAL) instead of a binary task.

**Status: dataset preparation for NEH_UT is done. No model has been trained or evaluated yet.** Sections marked TBD are left for later editing.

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

TBD. Folder, source and image counts per split are left for a later edit.

## 3. How NEH_UT was prepared for training

Done by `prepare_neh_ut.py` (standard library plus Pillow).

1. **Source image formats were mixed.** The CSV lists 13,262 `.tif` and 3,560 `.jpg` files, and some patient folders hold the images directly while others use `OD/` and `OS/` subfolders. In a sample of about 420 images (every 40th CSV row), all were 3-channel RGB at 768x496, in both `.tif` and `.jpg`. Not every image was inspected.
2. **Conversion.** Every kept image is opened with Pillow, converted to RGB (`.convert("RGB")`) and saved as a PNG. All training images therefore share one format (RGB PNG) and the native 768x496 size. No resizing, cropping, denoising or intensity normalisation is applied at this stage (the default `--resize 0`).
3. **Folder layout.** `neh_ut/{train,val,test}/{CNV,DRUSEN,NORMAL}/`, with file names `<PatientClass>_p<PatientID>_<Eye>_<source file stem>.png`, which stay unique and traceable to the CSV.
4. **Cleaning.** Duplicate CSV rows (the same file listed twice) are dropped, then worst-case filtering and the patient-level split are applied as described in section 2.1.
5. **Preprocessing used by the dataset authors (for reference, not copied).** Their released code resizes the whole image to 224x224 (no crop), uses per-image mean/std normalisation and runs 5-fold patient-level cross-validation. Their repo has no denoising or retina segmentation step. This experiment keeps RETFound's own transform and a single split instead.

## 4. Scripts, run order and where results are stored

TBD.

## 5. How each metric is measured

TBD.

## 6. Results

TBD.

## 7. Main observations and caveats

TBD.
