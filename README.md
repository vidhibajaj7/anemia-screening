Anemia Screening from Eyelid Photos

A non-invasive clinical pre-screening tool that estimates the likelihood of anemia and continuous hemoglobin (Hb) levels from a digital photo of the inner lower eyelid (palpebral conjunctiva).

The system implements an image quality gate, isolates the conjunctiva using an autonomous U-Net, normalizes illumination with Shades-of-Gray color constancy, predicts continuous hemoglobin and anemia likelihood, and enforces a safety abstention rule ("recommends laboratory blood test") on low-confidence or substandard captures.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)
![License: Academic/Non-Commercial](https://img.shields.io/badge/License-Academic_Research-green.svg)

Medical Disclaimer

Important: This application is an educational research prototype and clinical pre-screening aid, not a certified diagnostic device. Estimates should never replace a laboratory Complete Blood Count (CBC) or clinical consultation with a healthcare provider.

Why This Project?

Anemia affects over 1.6 billion people worldwide, with disproportionate prevalence among women and preschool-aged children in developing regions. Conventional screening requires an invasive venous blood draw, cold-chain transport, and laboratory infrastructure.

Because the palpebral conjunctiva is devoid of melanocytes and separated from the underlying microvasculature by a thin, transparent mucosal epithelial layer, its color directly reflects circulating erythrocyte concentration and hemoglobin oxygenation. This project automates conjunctival pallor assessment using standard smartphone optics, providing front-line community health workers with a fast, non-invasive triage tool to determine who requires confirmatory venous blood testing.

## Pipeline Architecture

```text
[ Smartphone / Camera Capture ]
              |
              v
[ 1. Standardized Quality Gate ]
  (512px Laplacian sharpness, brightness, specular glare)
              |
     Pass / Fail --> Fail: Abstain ("Retake under better lighting/focus")
              |
              v
[ 2. U-Net Segmenter ]
  (ResNet-18 backbone, Val IoU 0.657, Dice 0.793)
              |
              v
[ 3. Boundary Erosion & Crop ]
  (8% outer trim, suppresses sclera/skin edges)
              |
              v
[ 4. Color Normalization ]
  (Shades-of-Gray Minkowski-norm illumination constancy)
              |
      +-------+---------------------------+
      |                                   |
      v                                   v
[ Classical Feature Engine ]      [ Multi-Task ResNet-18 ]
 - 18 biomarkers (RGB, HSV,        - Joint anemia classification
   CIELAB a*, Erythema Index)      - Continuous Hb regression (g/dL)
 - Random Forest (primary)         - Interior-masked Grad-CAM
      |                                   |
      +-------+---------------------------+
              |
              v
[ 5. Decision & Abstention Gate ]
  (WHO sex/age cutoffs + validation confidence margin)
              |
              v
[ Output: Low Risk | Anemia Likely | Inconclusive (blood test advised) ]
```

Key Features:

Standardized Quality Gate: Evaluates photos at a fixed 512px width before model scaling. Rejects blurry frames (Laplacian variance < 18.0), underexposed/overexposed lighting (luminance < 40 or > 225), and specular flash reflections (glare fraction > 8%).

U-Net Conjunctival Segmentation: Utilizes a ResNet-18 encoder trained over 25 epochs to isolate the palpebral conjunctiva (0.657 Validation IoU, 0.793 Dice score).

Edge-Suppressed Grad-CAM: Employs morphological erosion and mucosal background padding to eliminate border artifacts, ensuring network activation focuses on internal vascular beds rather than sclera-conjunctiva edges.

Biomarker Extraction (18 Features): Extracts quantitative color statistics across RGB, HSV, and CIELAB color spaces—highlighting CIELAB a* redness, Erythema Index (log10 R - log10 G), and R/G reflectance ratios.

Clinical Abstention Logic: Automatically withholds predictions and requests a laboratory venous Complete Blood Count (CBC) when quality fails or model score falls within the margin of uncertainty (+/- 8% around decision threshold).

Demographic WHO Calibration: Features built-in cutoffs for adult males (< 13.0 g/dL), adult non-pregnant females (< 12.0 g/dL), and pediatric cohorts under 5 years (< 11.0 g/dL).

| Dataset | Cohort Population | Sample Size | Primary Use in Pipeline |
|---|---|---|---|
| Eyes-Defy-Anemia | Adults (Italy & India cohorts) | 217 valid images | Patient-stratified train/val/test splits, U-Net masks, classification and Hb regression |
| CP-AnemiC | Children aged 6-59 months (Ghana) | 710 images | Cross-population demographic validation and benchmark evaluation |

Performance & Ablation Results

Evaluated on held-out patient splits with threshold tuning calibrated on the validation set (>= 85% target sensitivity):

Within-Dataset Benchmark (Eyes-Defy-Anemia Held-Out Test Set)

| Model | Input Representation | AUROC | Sensitivity | Specificity | Hb MAE (g/dL) |
|---|---|---|---|---|---|
| Random Forest (primary) | 18 handcrafted color features | 0.895 | 0.750 | 0.800 | 1.308 |
| Multi-Task ResNet-18 | Raw cropped image pixels | 0.660 | 0.375 | 0.800 | 1.994 |
| U-Net segmentation | ResNet-18 encoder (25 epochs) | n/a | n/a | n/a | n/a (Val IoU 0.657, Dice 0.793) |

Engineering Findings

Why Feature Engineering Outperformed Deep Learning (0.895 vs. 0.660 AUROC): On small biomedical cohorts (n = 217), an 11-million parameter convolutional network overfits to subtle ambient spatial cues and camera sensor noise. Handcrafted physiological biomarkers (Shades-of-Gray normalized CIELAB a*, R/G ratio, and Erythema index) directly encode the biophysical reflectance properties of hemoglobin.

Grad-CAM Edge-Artifact Mitigation: Unmasked bounding-box crops caused convolutional gradients to pool on high-contrast transition boundaries (sclera borders and skin edges). Applying an 8% bounding box margin trim, morphological erosion (cv2.erode), and mean mucosal replacement successfully redirected model attention to interior mucosal capillary beds.

## Repository Structure

```text
anemia-screening/
├── app.py                               # Streamlit clinical screening application
├── src/
│   └── anemia/
│       ├── models/                      # U-Net segmenter & Multi-Task ResNet definitions
│       ├── preprocessing/               # Blur gate, color constancy & feature extraction
│       ├── training/                    # Training pipelines: baseline, segmentation, CNN
│       └── utils/                       # Split generators and evaluation metrics
├── data/
│   ├── splits/                          # Leak-free master metadata and split CSVs
│   └── raw/                             # Raw image directories (git-ignored)
├── outputs/
│   ├── checkpoints/                     # Trained weights (.pth, .joblib) (git-ignored)
│   └── figures/                         # Grad-CAM overlays and error visualizations
├── scripts/
│   ├── make_splits.py                   # Patient-level stratified split generator
│   └── calibrate_quality_and_labels.py  # Quality audit and blur distribution script
├── tests/                               # Unit tests (leakage checks, metric accuracy)
├── pyproject.toml                       # Project dependency configuration
└── README.md
```


## Getting Started

### 1. Clone and set up the environment

```bash
git clone https://github.com/vidhibajaj7/anemia-screening.git
cd anemia-screening

# Create the virtual environment
python -m venv .venv

# Activate it (Windows)
.venv\Scripts\activate

# Activate it (Linux/macOS)
source .venv/bin/activate

# Install dependencies in editable mode
pip install -e .
```

### 2. Run the reproducibility scripts

```bash
# Generate patient-level leak-free splits
python scripts/make_splits.py

# Train and evaluate the Random Forest baseline
python -m anemia.training.train_cls

# Audit dataset blur distributions
python scripts/calibrate_quality_and_labels.py
```

### 3. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open the interface in your browser at http://localhost:8501.

Study Limitations:

Cohort Sample Scale: Models were evaluated on 217 patient records from the Eyes-Defy-Anemia Italian and Indian cohorts. Field performance under uncontrolled lighting or on non-calibrated smartphone sensors may exhibit domain shift.

Abstention Over False Confidence: Small-sample classifiers tend to yield uncalibrated probability tails. Model outputs are softened using temperature scaling (T = 1.5) and paired with an empirical uncertainty margin (+/- 8%).

Pre-Screening Scope: Conjunctival pallor can be affected by local ocular conditions (such as conjunctivitis or allergic inflammation) and systemic states unrelated to iron deficiency. This tool is designed solely to guide clinical triage, not deliver definitive diagnoses.


Privacy Policy: Photos provided via upload or real-time camera capture are processed strictly in volatile memory (RAM) during runtime inference and are never saved, cached, or written to permanent storage.

## Citation and Acknowledgements

If you use this codebase or study methodology, please cite the original dataset contributors.

**Eyes-Defy-Anemia**

```bibtex
@article{dimauro2018eyesdefy,
  title     = {A New Method and a Non-Invasive Device to Estimate Anemia Based on Digital Images of the Conjunctiva},
  author    = {Dimauro, Giovanni and Caivano, Danilo and Girardi, Francesco},
  journal   = {IEEE Access},
  volume    = {6},
  pages     = {46968--46975},
  year      = {2018},
  publisher = {IEEE}
}
```

**CP-AnemiC**

```bibtex
@article{appiahene2023cpanemic,
  title     = {CP-AnemiC: A conjunctival pallor dataset and benchmark for anemia detection in children},
  author    = {Appiahene, P. and Chaturvedi, K. and Asare, J. W. and Donkoh, E. T. and Prasad, M.},
  journal   = {Medicine in Novel Technology and Devices},
  volume    = {18},
  pages     = {100244},
  year      = {2023},
  doi       = {10.1016/j.medntd.2023.100244}
}
```

Datasets are used for academic, non-commercial purposes under their respective terms and are not redistributed in this repository.