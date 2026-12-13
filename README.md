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

Pipeline Architecture

[ Smartphone / Camera Capture ]
                │
                ▼
  [ 1. Standardized Quality Gate ] (512px Laplacian Sharpness, Brightness, Specular Glare)
                │
         Pass / Fail ──► Fail: Abstain ("Retake Under Better Lighting/Focus")
                │
                ▼
  [ 2. Autonomous U-Net Segmenter ] (ResNet-18 Backbone, Val IoU: 0.657, Dice: 0.793)
                │
                ▼
  [ 3. Boundary Erosion & Crop ] (8% Outer Trim, Suppressing Sclera/Skin Edges)
                │
                ▼
  [ 4. Color Normalization ] (Shades-of-Gray Minkowski-Norm Illumination Constancy)
                │
       ┌────────┴──────────────────────────────┐
       │                                       │
       ▼                                       ▼
[ Classical Feature Engine ]        [ Multi-Task Deep ResNet-18 ]
  • 18 Biomarkers (RGB, HSV,          • Joint Anemia Classification
    CIELAB a*, Erythema Index)        • Continuous Hb Regression (g/dL)
  • Random Forest (Primary)           • Interior-Masked Grad-CAM Focus
       │                                       │
       └────────┬──────────────────────────────┘
                │
                ▼
  [ 5. Decision & Abstention Gate ] (WHO Sex/Age Cutoffs + Validation Confidence Margin)
                │
                ▼
[ Clinical Output: Low Risk | Anemia Likely | Inconclusive (Blood Test Advised) ]


Key Features

Standardized Quality Gate: Evaluates photos at a fixed 512px width before model scaling. Rejects blurry frames (Laplacian variance < 18.0), underexposed/overexposed lighting (luminance < 40 or > 225), and specular flash reflections (glare fraction > 8%).

U-Net Conjunctival Segmentation: Utilizes a ResNet-18 encoder trained over 25 epochs to isolate the palpebral conjunctiva (0.657 Validation IoU, 0.793 Dice score).

Edge-Suppressed Grad-CAM: Employs morphological erosion and mucosal background padding to eliminate border artifacts, ensuring network activation focuses on internal vascular beds rather than sclera-conjunctiva edges.

Biomarker Extraction (18 Features): Extracts quantitative color statistics across RGB, HSV, and CIELAB color spaces—highlighting CIELAB a* redness, Erythema Index (log10 R - log10 G), and R/G reflectance ratios.

Clinical Abstention Logic: Automatically withholds predictions and requests a laboratory venous Complete Blood Count (CBC) when quality fails or model score falls within the margin of uncertainty (+/- 8% around decision threshold).

Demographic WHO Calibration: Features built-in cutoffs for adult males (< 13.0 g/dL), adult non-pregnant females (< 12.0 g/dL), and pediatric cohorts under 5 years (< 11.0 g/dL).

Datasets

Dataset

Cohort Population

Sample Size

Primary Use in Pipeline

Eyes-Defy-Anemia

Adults (Italy & India Cohorts)

217 valid images

Patient-stratified train/val/test splits, U-Net masks, classification & Hb regression

CP-AnemiC

Children aged 6–59 months (Ghana)

710 images

Cross-population demographic validation and benchmark evaluation

Leak-Free Splitting: Splits are strictly partitioned at the patient_id level with perceptual hashing (imagehash.phash) deduplication to eliminate intra-patient leakage.

Annotation Standards:

CP-AnemiC uses Hb < 11.0 g/dL (WHO pediatric threshold).

Eyes-Defy-Anemia uses sex-stratified WHO cutoffs (< 12.0 g/dL for females, < 13.0 g/dL for males).

Performance & Ablation Results

Evaluated on held-out patient splits with threshold tuning calibrated on the validation set (>= 85% target sensitivity):

Within-Dataset Benchmark (Eyes-Defy-Anemia Held-Out Test Set)

Model Architecture

Input Representation

Anemia Screening (AUROC)

Sensitivity

Specificity

Hemoglobin MAE (g/dL)

Random Forest (Primary)

18 Handcrafted Color Features

0.895

0.750

0.800

1.308 g/dL

Multi-Task ResNet-18

Raw Cropped Image Pixels

0.660

0.375

0.800

1.994 g/dL

U-Net Segmentation

ResNet-18 Encoder (25 epochs)

—

—

—

0.657 Val IoU (0.793 Dice)

Engineering Findings

Why Feature Engineering Outperformed Deep Learning (0.895 vs. 0.660 AUROC): On small biomedical cohorts (n = 217), an 11-million parameter convolutional network overfits to subtle ambient spatial cues and camera sensor noise. Handcrafted physiological biomarkers (Shades-of-Gray normalized CIELAB a*, R/G ratio, and Erythema index) directly encode the biophysical reflectance properties of hemoglobin.

Grad-CAM Edge-Artifact Mitigation: Unmasked bounding-box crops caused convolutional gradients to pool on high-contrast transition boundaries (sclera borders and skin edges). Applying an 8% bounding box margin trim, morphological erosion (cv2.erode), and mean mucosal replacement successfully redirected model attention to interior mucosal capillary beds.

Repository Structure

anemia-screening/
├── app.py                            # Streamlit clinical screening application
├── src/
│   └── anemia/
│       ├── models/                   # U-Net segmenter & Multi-Task ResNet definitions
│       ├── preprocessing/            # Standardized blur gate, color constancy & feature extraction
│       ├── training/                 # Training pipelines for baseline, segmentation, and CNN
│       └── utils/                    # Split generators and evaluation metrics
├── data/
│   ├── splits/                       # Leak-free master metadata and split CSVs
│   └── raw/                          # Raw image directories (git-ignored)
├── outputs/
│   ├── checkpoints/                  # Trained weights (.pth, .joblib) (git-ignored)
│   └── figures/                      # Grad-CAM overlays and error visualizations
├── scripts/
│   ├── make_splits.py                # Patient-level stratified split generator
│   └── calibrate_quality_and_labels.py # Quality audit and blur distribution script
├── tests/                            # Unit tests (leakage checks, metric accuracy)
├── pyproject.toml                    # Project dependency configuration
└── README.md


Getting Started:

1. Clone & Set Up Environment

git clone https://github.com/vidhibajaj7/anemia-screening.git
cd anemia-screening

# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies in editable mode
pip install -e .


2. Run Reproducibility Scripts

# 1. Generate patient-level leak-free splits
python scripts/make_splits.py

# 2. Train and evaluate the Random Forest baseline
python -m anemia.training.train_cls

# 3. Audit dataset blur distributions
python scripts/calibrate_quality_and_labels.py


3. Launch the Streamlit Dashboard

streamlit run app.py


Access the interface in your browser at http://localhost:8501.

Study Limitations:

Cohort Sample Scale: Models were evaluated on 217 patient records from the Eyes-Defy-Anemia Italian and Indian cohorts. Field performance under uncontrolled lighting or on non-calibrated smartphone sensors may exhibit domain shift.

Abstention Over False Confidence: Small-sample classifiers tend to yield uncalibrated probability tails. Model outputs are softened using temperature scaling (T = 1.5) and paired with an empirical uncertainty margin (+/- 8%).

Pre-Screening Scope: Conjunctival pallor can be affected by local ocular conditions (such as conjunctivitis or allergic inflammation) and systemic states unrelated to iron deficiency. This tool is designed solely to guide clinical triage, not deliver definitive diagnoses.


Privacy Policy: Photos provided via upload or real-time camera capture are processed strictly in volatile memory (RAM) during runtime inference and are never saved, cached, or written to permanent storage.

Citation and Acknowledgements:

@article{dimauro2018eyesdefy,
  title={A New Method and a Non-Invasive Device to Estimate Anemia Based on Digital Images of the Conjunctiva},
  author={Dimauro, Giovanni and Caivano, Danilo and Girardi, Francesco},
  journal={IEEE Access},
  volume={6},
  pages={46968--46975},
  year={2018},
  publisher={IEEE}
}

@article{appiahene2023cpanemic,
  title={Detection of iron deficiency anemia by medical images: a comparative study of machine learning algorithms},
  author={Appiahene, Peter and Asare, Joseph Wireko and Donkoh, Emmanuel Tetteh and Dimauro, Giovanni and Maglietta, Rosalia},
  journal={BioData Mining},
  volume={16},
  number={1},
  pages={2},
  year={2023},
  publisher={Springer}
}