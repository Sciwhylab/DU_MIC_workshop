# Delhi University MIC Workshop: Feature Embeddings & Notebooks

This repository contains the pre-extracted embeddings, companion metadata tables, zero-shot text prototypes, raw inspection samples, and Google Colab notebooks for the **Online workshop on Deep Learning for Medical Image Computing (MIC)**, focused on Mammography and Histopathology (WSI patches).

All GPU feature extraction was performed offline so participants can run the complete hands-on evaluation pipeline on a standard **Google Colab T-4 GPU runtime** without requiring local GPUs.

---

## Quick Start in Google Colab

Open the starter notebook directly from GitHub in Google Colab:

https://colab.research.google.com/github/Sciwhylab/DU_MIC_workshop/blob/main/DU_MIC_Workshop_live.ipynb


During execution, the first code cell verifies the working directory, clones the repository, and installs lightweight DICOM decompression packages (`pydicom`, `pylibjpeg`, `pylibjpeg-libjpeg`). No Google Drive permissions or org write access are required—simply run the cells on your own ephemeral runtime and save any edits via **File → Save a copy in Drive** or to your own GitHub fork.

---

## Cohorts & Foundation Models

### Held-Out Evaluation Datasets
* **BreakHis 100X (Histopathology Patches):** 1,334 H&E breast biopsy patches across **41 unique patients** (`0` = Benign [644], `1` = Malignant [690]), grouped by slide/patient ID parsed from filenames. Source: P&D Laboratory, Brazil (Kaggle).
* **IMDB 2.0 (Indian Mammography Database 2.0):** 1,866 screening and diagnostic mammograms across **598 unique patients** (`0` = BI-RADS 1/2 [1,040], `1` = BI-RADS 4/5 [826]), with `domain_tag` subgroups capturing breast density and acquisition type (`dense|2D-Mammo`, `not_dense|2D-Mammo`, `dense|C-view`, `not_dense|C-view`). Source: IBIA (`MAMOS_1000000050`), Dr. B.R.A. IRCH, AIIMS New Delhi.

### Pretrained Encoders
| Role | Model | Backbone / Space | Pretraining Domain |
| :--- | :--- | :--- | :--- |
| **WSI Specialist** | `owkin/phikon-v2` | DINOv2 ViT-L/16 (`1024`-dim) | PANCAN-XL (456M H&E tiles) |
| **Mammography Specialist** | `batmanLab/Mammo-FM` | EfficientNet-B5 (`2048`-dim) + CLIP (`512`-dim) | 821,326 mammograms (4 US institutions) |
| **Generalist Medical VLM** | `google/medsiglip-448` | SigLIP-SO400M (`1152`-dim, `448×448`) | Multi-modality medical image-text pairs |

---

## Repository Structure

```text
<DU_MIC_workshop>/
├── README.md
├── DU_MIC_Workshop_live.ipynb                 # Notebook for live Colab execution
├── DU_MIC_Workshop_completed.ipynb                 # Completed notebook for reference
├── samples/                                   # Raw DICOM & RGB samples for visual inspection
│   ├── pt_023_02.dcm
│   ├── pt_041_02.dcm
│   ├── 023_02.png
│   ├── 041_02.png
│   ├── breakhis_100x_benign.png
│   └── breakhis_100x_malignant.png
└── features/                                  # Pre-extracted embeddings, CSVs & text prototypes
    ├── breakhis_metadata.csv
    ├── imdb2_metadata.csv
    ├── breakhis_phikonv2.parquet
    ├── breakhis_medsiglip.parquet
    ├── imdb2_mammofm.parquet
    ├── imdb2_mammofm_clip.parquet
    ├── imdb2_medsiglip.parquet
    ├── mammofm_text_embeddings.npz
    ├── medsiglip_breakhis_text_embeddings.npz
    └── medsiglip_imdb2_text_embeddings.npz
```

### Standardized File Schemas
* **Metadata CSVs (`breakhis_metadata.csv`, `imdb2_metadata.csv`):** `sample_id`, `patient_id`, `label`, and `domain_tag`.
* **Feature Parquet files (`.parquet`):** The four metadata columns above followed by `float32` embedding columns (`f_0` to `f_N`) for fast CPU loading in Colab.
* **Text prototype archives (`.npz`):** Stored clinical prompt lists and $L_2$-normalized `pos_prototype` / `neg_prototype` vectors used for cosine-similarity zero-shot scoring ($s_i = u_i^\top v_{\text{pos}} - u_i^\top v_{\text{neg}}$).

---

## Hands-On Workflow

1. **Raw Data Inspection:** Compare 12–16-bit mammography DICOM headers and pixel arrays against rendered PNGs using broken y-axis probability density histograms, alongside RGB channel histograms for BreakHis 100X H&E patches.
2. **Data Leakage Audit & Linear Probing:** Contrast ungrouped `StratifiedKFold` against patient-grouped `StratifiedGroupKFold` (`LogisticRegression`, $C = 0.1$, per-fold `StandardScaler`) to quantify patient-level leakage inflation.
3. **PyTorch MLP Probe:** Train a regularized, 5-fold leak-free (`hidden_dims=(64, 16)`, `dropout=0.4`, `weight_decay=1e-1`, `lr=1e-4`, `grad_clip=1.0`, best-checkpoint restoration) and evaluate ROC-AUC and F1.
4. **Zero-Shot vs. Supervised Benchmark:** Compare zero-shot clinical text-prototype scores against 5-fold linear and MLP probes across modalities and clinical subgroups.

---

## Summary Benchmark Results

### 1. Data Leakage Audit (`StratifiedKFold` vs. `StratifiedGroupKFold` Linear Probe)
| Dataset | Model | Leaky AUC | Leak-Free AUC | AUC Inflation | Leaky F1 | Leak-Free F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BreakHis 100X | Phikon-v2 (Specialist) | 0.9984 | 0.9444 | +0.0540 | 0.9855 | 0.8763 |
| BreakHis 100X | MedSigLIP-448 (Generalist) | 0.9979 | 0.9167 | +0.0812 | 0.9767 | 0.8413 |
| IMDB 2.0 | Mammo-FM (Specialist) | 0.8657 | 0.8095 | +0.0563 | 0.7539 | 0.7145 |
| IMDB 2.0 | MedSigLIP-448 (Generalist) | 0.8007 | 0.7542 | +0.0465 | 0.6823 | 0.6598 |

### 2. Zero-Shot vs. 5-Fold Leak-Free Supervised Probes (ROC-AUC)
| Dataset | Model | Prototype Cosine | Zero-Shot AUC | Linear Probe AUC | PyTorch MLP AUC | MLP vs. ZS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| IMDB 2.0 | Mammo-FM (Specialist) | 0.9654 | 0.7361 | 0.8095 | 0.8206 | +0.0845 |
| IMDB 2.0 | MedSigLIP-448 (Generalist) | 0.9673 | 0.6471 | 0.7542 | 0.7686 | +0.1215 |
| BreakHis 100X | Phikon-v2 (Specialist) | — | — | 0.9444 | 0.9326 | — |
| BreakHis 100X | MedSigLIP-448 (Generalist) | 0.8802 | 0.6744 | 0.9167 | 0.8885 | +0.2142 |

---

## Troubleshooting & Notes

* **No Local Setup Needed:** All packages (`numpy`, `pandas`, `pyarrow`, `Pillow`, `scikit-learn`, `matplotlib`, `seaborn`, `torch`) are preinstalled on Google Colab; only `pydicom` and JPEG plugins are installed in Cell 1.
* **Connectivity Issues:** If campus or ISP DNS interferes with GitHub or Colab access, enable Secure DNS in your browser (using a public resolver such as `1.1.1.1` or `8.8.8.8`) or refer to the offline executed notebook if included in the repository.
* **Dataset & Model Licenses:** Refer to the original dataset sources (**BreakHis** and **IBIA IMDB 2.0 `MAMOS_1000000050`**) and model cards (`owkin/phikon-v2`, `batmanLab/Mammo-FM`, `google/medsiglip-448`) for citation and non-commercial/research usage terms.

## Citations
1. Phikon v2 - Filiot, A., Jacob, P., Mac Kain, A., & Saillard, C. (2024). Phikon-v2, a large and public feature extractor for biomarker prediction. arXiv preprint arXiv:2409.09173.
2. Mammo-FM - Ghosh, S., Joshi, V. P., Syed, R., Budhraja, P., Kassem, A., Morrison, K. C., ... & Batmanghelich, K. (2025). Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting. arXiv preprint arXiv:2512.00198.
3. MedSigLIP-448 - Sellergren, A., Kazemzadeh, S., Mahvar, F., Kiraly, A., Traverse, M., Kohlberger, T., ... & Yang, L. (2026). An open vision-language model for diverse medical applications. Nature medicine, 1-10.
