from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

from anemia.preprocessing.color import extract_handcrafted_color_features

from anemia.models.segmenter import EyelidSegmenter
from anemia.models.classifier import MultiTaskResNet


def shades_of_gray_constancy(img, p=6):
    """
    Standard Shades of Gray color constancy algorithm.
    Adjusts image colors to normalize lighting differences.
    """
    img_astype = img.astype(np.float32)
    # Compute Minkowski norm
    power_img = np.power(img_astype, p)
    l_p = np.power(np.mean(power_img, axis=(0, 1)), 1/p)
    # Normalize
    l_p_norm = l_p / np.sqrt(np.sum(l_p**2))
    if np.any(np.isnan(l_p_norm)) or np.any(l_p_norm == 0):
        return img
    # Scale channels
    img_corrected = np.zeros_like(img_astype)
    for i in range(3):
        img_corrected[:, :, i] = img_astype[:, :, i] * (1.0 / np.sqrt(3.0)) / l_p_norm[i]
    return np.clip(img_corrected, 0, 255).astype(np.uint8)

# --- Page Configuration ---
st.set_page_config(
    page_title="Anemia Screening from Eyelid Photos",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Polish: Hide Streamlit Deploy Button, Main Menu, and Footer for Mobile/Production ---
st.markdown(
    """
    <style>
        .stAppDeployButton {display: none !important;}
        [data-testid="stToolbar"] {visibility: hidden !important; height: 0% !important;}
        #MainMenu {visibility: hidden !important;}
        footer {visibility: hidden !important;}
        div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Human-Readable Names & Units for All 18 Biomarker Features ---
BIOMARKER_METADATA = {
    "r_mean": ("Mean Red Channel Intensity", "0-255 scale"),
    "g_mean": ("Mean Green Channel Intensity", "0-255 scale"),
    "b_mean": ("Mean Blue Channel Intensity", "0-255 scale"),
    "r_std": ("Red Channel Standard Deviation", "0-255 scale"),
    "g_std": ("Green Channel Standard Deviation", "0-255 scale"),
    "b_std": ("Blue Channel Standard Deviation", "0-255 scale"),
    "r_p10": ("Red Channel 10th Percentile", "0-255 scale"),
    "r_p50": ("Red Channel Median (50th Percentile)", "0-255 scale"),
    "r_p90": ("Red Channel 90th Percentile", "0-255 scale"),
    "rg_ratio": ("Red-to-Green Reflectance Ratio (R/G)", "dimensionless ratio"),
    "rb_ratio": ("Red-to-Blue Reflectance Ratio (R/B)", "dimensionless ratio"),
    "erythema_idx": ("Clinical Erythema Index (log10 R - log10 G)", "log absorbance units"),
    "h_mean": ("HSV Mean Hue", "0-179 degrees"),
    "s_mean": ("HSV Mean Saturation", "0-255 scale"),
    "v_mean": ("HSV Mean Value (Brightness)", "0-255 scale"),
    "l_mean": ("CIELAB Mean Lightness (L*)", "0-255 scale"),
    "a_mean": ("CIELAB Mean Red-Green Axis (a*)", "0-255 (128 = neutral, >128 = red)"),
    "b_lab_mean": ("CIELAB Mean Yellow-Blue Axis (b*)", "0-255 scale"),
}

WHO_CUTOFFS = {
    "Adult Non-Pregnant Female (WHO Hb < 12.0 g/dL)": 12.0,
    "Adult Male (WHO Hb < 13.0 g/dL)": 13.0,
    "Pediatric < 5 Years (WHO / CP-AnemiC Hb < 11.0 g/dL)": 11.0,
    "Pregnant Female (WHO Hb < 11.0 g/dL)": 11.0,
}


@st.cache_resource
def load_models():
    """Loads and caches the trained U-Net, Multi-Task ResNet, and Classical RF models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seg_model = EyelidSegmenter("resnet18", encoder_weights=None).to(device)
    seg_ckpt = Path("outputs/checkpoints/best_unet.pth")
    if seg_ckpt.exists():
        seg_model.load_state_dict(torch.load(seg_ckpt, map_location=device))
    seg_model.eval()

    cls_model = MultiTaskResNet("resnet18", pretrained=False).to(device)
    cls_ckpt = Path("outputs/checkpoints/best_deep_model.pth")
    if cls_ckpt.exists():
        cls_model.load_state_dict(torch.load(cls_ckpt, map_location=device))
    cls_model.eval()

    rf_bundle = None
    rf_ckpt = Path("outputs/checkpoints/baseline_rf.joblib")
    if rf_ckpt.exists():
        rf_bundle = joblib.load(rf_ckpt)

    return seg_model, cls_model, rf_bundle, device


def get_preprocess(img_size: tuple):
    return Compose([
        Resize(img_size[0], img_size[1]),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def evaluate_quality_standardized(
    rgb_img: np.ndarray,
    blur_thresh: float = 18.0,
    min_bright: float = 40.0,
    max_bright: float = 225.0,
    max_glare: float = 0.08,
) -> dict:
    """
    Computes image quality at a standardized 512px width BEFORE any model resizing.
    Fixes resolution-dependent Laplacian variance scaling on smooth mucosal tissue.
    """
    h, w = rgb_img.shape[:2]
    scale = 512.0 / max(w, 1)
    std_w = 512
    std_h = max(int(round(h * scale)), 64)
    std_rgb = cv2.resize(rgb_img, (std_w, std_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(std_rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    glare_ratio = float(np.mean(gray > 245))

    reasons = []
    if blur_score < blur_thresh:
        reasons.append(f"low sharpness (blur score {blur_score:.1f} < minimum {blur_thresh:.1f})")
    if mean_brightness < min_bright:
        reasons.append(f"underexposed lighting (brightness {mean_brightness:.1f} < {min_bright:.1f})")
    if mean_brightness > max_bright:
        reasons.append(f"overexposed lighting (brightness {mean_brightness:.1f} > {max_bright:.1f})")
    if glare_ratio > max_glare:
        reasons.append(f"excessive specular glare ({glare_ratio*100:.1f}% > {max_glare*100:.1f}%)")

    return {
        "passed": len(reasons) == 0,
        "blur_score": blur_score,
        "mean_brightness": mean_brightness,
        "glare_ratio": glare_ratio,
        "reasons": reasons,
    }


def apply_interior_mask_crop(rgb_img: np.ndarray, binary_mask: np.ndarray, erode_pct: float = 0.08):
    """
    Tightens the conjunctiva crop and erodes the outer boundary so the sclera-conjunctiva
    edge and skin border are suppressed prior to ResNet classification and Grad-CAM.
    """
    y_idx, x_idx = np.where(binary_mask > 0)
    if len(y_idx) == 0 or len(x_idx) == 0:
        return rgb_img.copy(), np.ones(rgb_img.shape[:2], dtype=np.uint8)

    ymin, ymax = int(y_idx.min()), int(y_idx.max())
    xmin, xmax = int(x_idx.min()), int(x_idx.max())

    # Trim top/bottom 8% of bounding box to avoid sclera-conjunctiva transition rim
    box_h = ymax - ymin
    box_w = xmax - xmin
    pad_y = int(box_h * erode_pct)
    pad_x = int(box_w * erode_pct)
    if box_h - 2 * pad_y >= 16 and box_w - 2 * pad_x >= 16:
        ymin += pad_y
        ymax -= pad_y
        xmin += pad_x
        xmax -= pad_x

    roi_rgb = rgb_img[ymin:ymax, xmin:xmax].copy()
    roi_mask = binary_mask[ymin:ymax, xmin:xmax].copy()

    # Morphological erosion to remove boundary edge artifacts
    k_size = max(3, int(min(roi_rgb.shape[:2]) * 0.05))
    if k_size % 2 == 0:
        k_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    eroded_mask = cv2.erode(roi_mask, kernel, iterations=1)
    if eroded_mask.sum() < 50:
        eroded_mask = roi_mask

    # Replace background outside mask with mean mucosal color so harsh black borders don't attract gradients
    fg_pixels = roi_rgb[eroded_mask > 0]
    if len(fg_pixels) > 0:
        mean_color = fg_pixels.mean(axis=0).astype(np.uint8)
        masked_roi = np.where(eroded_mask[:, :, None] > 0, roi_rgb, mean_color)
    else:
        masked_roi = roi_rgb

    return masked_roi, eroded_mask


def compute_gradcam(
    model: MultiTaskResNet,
    input_tensor: torch.Tensor,
    interior_mask_224: np.ndarray,
) -> np.ndarray:
    """Computes Grad-CAM from layer4 and suppresses boundary padding artifacts."""
    activations, gradients = [], []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.backbone.layer4[-1]
    h_f = target_layer.register_forward_hook(forward_hook)
    h_b = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad()
    logits, _ = model(input_tensor)
    logits[0, 0].backward()

    h_f.remove()
    h_b.remove()

    grads = gradients[0].detach().cpu().numpy()[0]
    fmaps = activations[0].detach().cpu().numpy()[0]
    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(fmaps.shape[1:], dtype=np.float32)
    for w, fmap in zip(weights, fmaps):
        cam += w * fmap

    cam = np.maximum(cam, 0)
    cam_224 = cv2.resize(cam, (224, 224))

    # Zero out outer 8% border & non-mucosal pixels to prevent edge-padding hotspots
    border = 18
    border_gate = np.zeros_like(cam_224)
    border_gate[border:-border, border:-border] = 1.0
    cam_224 = cam_224 * border_gate * (interior_mask_224 > 0).astype(np.float32)

    if cam_224.max() > 0:
        cam_224 = cam_224 / cam_224.max()
    return cam_224


def overlay_heatmap(rgb_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blends a normalized [0, 1] heatmap onto an RGB image."""
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    jet = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_img, 1.0 - alpha, jet_rgb, alpha, 0)


def draw_segmentation_comparison(
    rgb_img: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray = None,
) -> tuple:
    """Draws predicted mask fill + contour (green) and ground-truth contour (yellow) if available."""
    vis = rgb_img.copy()
    overlay = vis.copy()
    overlay[pred_mask > 0] = (0, 200, 120)
    vis = cv2.addWeighted(vis, 0.72, overlay, 0.28, 0)

    pred_contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, pred_contours, -1, (0, 230, 118), max(2, vis.shape[1] // 250))

    dice, iou = None, None
    if gt_mask is not None and gt_mask.max() > 0:
        gt_bin = (gt_mask > 0).astype(np.uint8)
        gt_contours, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, gt_contours, -1, (255, 215, 0), max(2, vis.shape[1] // 250))

        inter = float(np.logical_and(pred_mask > 0, gt_bin > 0).sum())
        union = float(np.logical_or(pred_mask > 0, gt_bin > 0).sum())
        denom = float((pred_mask > 0).sum() + (gt_bin > 0).sum())
        iou = inter / union if union > 0 else 0.0
        dice = (2.0 * inter) / denom if denom > 0 else 0.0

    return vis, dice, iou


@st.cache_data
def get_curated_demo_samples(master_csv_path: str) -> list:
    """Builds a curated list of unseen test cases: Healthy, Anemic, Cohort-specific, and a Failure Case."""
    p = Path(master_csv_path)
    if not p.exists():
        return []
    df = pd.read_csv(p)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        return []

    # Compute standardized blur on test set to pick clean vs. deliberate failure examples
    blur_vals = []
    for _, r in test_df.iterrows():
        bgr = cv2.imread(str(r["image_path"]))
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            qc = evaluate_quality_standardized(rgb)
            blur_vals.append(qc["blur_score"])
        else:
            blur_vals.append(0.0)
    test_df["std_blur"] = blur_vals

    curated = []

    # 1. Healthy Non-Anemic Case (high Hb, passing blur)
    healthy = test_df[(test_df["hb_gdL"] >= 14.0) & (test_df["std_blur"] >= 18.0)].sort_values("hb_gdL", ascending=False)
    if not healthy.empty:
        r = healthy.iloc[0]
        curated.append({
            "label": f"Case 1: Healthy Adult ({r['cohort'].title()} Cohort, Lab Hb: {r['hb_gdL']:.1f} g/dL)",
            "note": "Clear palpebral conjunctiva image with normal hemoglobin.",
            "row": r.to_dict(),
        })

    # 2. Clear Anemic Case (low Hb, passing blur)
    anemic = test_df[(test_df["hb_gdL"] <= 10.5) & (test_df["std_blur"] >= 18.0)].sort_values("hb_gdL", ascending=True)
    if anemic.empty:
        anemic = test_df.sort_values("hb_gdL", ascending=True)
    if not anemic.empty:
        r = anemic.iloc[0]
        curated.append({
            "label": f"Case 2: Confirmed Anemia ({r['cohort'].title()} Cohort, Lab Hb: {r['hb_gdL']:.1f} g/dL)",
            "note": "Pronounced conjunctival pallor with laboratory-confirmed low hemoglobin.",
            "row": r.to_dict(),
        })

    # 3. Cross-Cohort Case (India vs Italy or CP-AnemiC)
    cohorts_present = test_df["cohort"].unique().tolist()
    for c_name in cohorts_present:
        sub = test_df[(test_df["cohort"] == c_name) & (test_df["std_blur"] >= 18.0)]
        if not sub.empty:
            r = sub.iloc[len(sub) // 2]
            if not any(item["row"]["patient_id"] == r["patient_id"] for item in curated):
                curated.append({
                    "label": f"Case 3: Cross-Cohort Sample ({c_name.title()} Cohort, Lab Hb: {r['hb_gdL']:.1f} g/dL)",
                    "note": f"Demonstrates generalization across acquisition cohorts ({c_name.title()}).",
                    "row": r.to_dict(),
                })
                break

    # 4. Borderline / Mild Anemia Case (near WHO threshold 11.5 - 12.3 g/dL)
    borderline = test_df[(test_df["hb_gdL"] >= 11.4) & (test_df["hb_gdL"] <= 12.4)]
    if not borderline.empty:
        r = borderline.iloc[0]
        curated.append({
            "label": f"Case 4: Borderline Hemoglobin ({r['cohort'].title()} Cohort, Lab Hb: {r['hb_gdL']:.1f} g/dL)",
            "note": "Patient near the WHO 12.0 g/dL cutoff where screening models should recommend confirmatory blood testing.",
            "row": r.to_dict(),
        })

    # 5. Deliberate Failure / Low-Sharpness Case (lowest blur score in test set)
    failure = test_df.sort_values("std_blur", ascending=True).iloc[0]
    curated.append({
        "label": f"Case 5: Deliberate Failure Case - Out-of-Focus Capture ({failure['patient_id']}, Lab Hb: {failure['hb_gdL']:.1f} g/dL)",
        "note": "Included intentionally to show the Quality Gate intercepting a blurry capture and refusing to issue an unverified clinical score.",
        "row": failure.to_dict(),
    })

    return curated


# =====================================================================
# MAIN HEADER, TAGLINE, VISIBLE DISCLAIMER, ABOUT & INSTRUCTIONS
# =====================================================================
st.title("Anemia Screening from Eyelid Photos")
st.subheader(
    "A quick, non-invasive pre-screening tool that estimates the likelihood of anemia from a photo of the inner lower eyelid."
)

st.warning(
    "**Medical Disclaimer:** This application is an educational research prototype and pre-screening aid, "
    "not a certified medical diagnostic device. Estimates should never replace a laboratory Complete Blood Count (CBC) "
    "or professional medical advice. Always consult a qualified healthcare provider for clinical diagnosis."
)

col_about, col_howto = st.columns([3, 2])

with col_about:
    st.markdown("### About This Tool")
    st.write(
        "This tool analyzes the color of the conjunctiva (the inner lining of the lower eyelid), "
        "which reflects hemoglobin levels in the blood. Upload a clear photo, and the app checks image quality, "
        "isolates the conjunctiva, and estimates whether anemia is likely, along with an estimated hemoglobin value. "
        "If the model isn't confident, it will tell you to get a blood test instead of guessing."
    )
    st.caption(
        "Built with Python, PyTorch, and Streamlit as a pilot study on public datasets. "
        "Privacy Notice: Uploaded and camera photos are processed strictly in volatile memory (RAM) for the active session and are never saved or stored to disk."
    )

with col_howto:
    st.markdown("### How to Take the Photo")
    st.markdown(
        "1. Use bright, natural light and turn off the flash.\n"
        "2. Gently pull down the lower eyelid so the inner pink surface is visible.\n"
        "3. Keep the camera steady and in focus, close to the eye.\n"
        "4. Upload the photo below."
    )

st.divider()

# =====================================================================
# SIDEBAR CONTROLS (USER SETTINGS + COLLAPSED DEVELOPER EXPANDER)
# =====================================================================
st.sidebar.header("Screening Setup")

input_mode = st.sidebar.radio(
    "Input Source:",
    [
        "Curated Demo Patients",
        "Upload Eyelid Photo",
        "Take Photo with Camera",
    ],
)

cohort_group = st.sidebar.selectbox(
    "Patient Demographic (WHO Cutoff):",
    list(WHO_CUTOFFS.keys()),
    index=0,
    help="WHO hemoglobin cutoffs for anemia vary by age and biological sex: 12.0 g/dL for non-pregnant adult women, 13.0 g/dL for adult men, and 11.0 g/dL for children under 5.",
)
who_hb_cutoff = WHO_CUTOFFS[cohort_group]

model_choice = st.sidebar.selectbox(
    "Prediction Engine:",
    [
        "Random Forest Baseline (18 Clinical Color Features - Recommended)",
        "Multi-Task ResNet-18 (Deep Learning)",
    ],
    help="On our 217-image patient-level split, the 18-feature Random Forest achieves 0.895 AUROC and 1.31 g/dL MAE, outperforming the ResNet-18 (0.660 AUROC, 1.99 g/dL MAE).",
)

with st.sidebar.expander("Advanced Settings (For Developers)", expanded=False):
    st.caption(
        "Defaults are fixed from validation-set tuning (85% target sensitivity) and dataset-wide quality distributions. "
        "Field health workers should leave these at default values."
    )
    decision_threshold = st.slider(
        "Validation-Tuned Decision Threshold",
        min_value=0.15,
        max_value=0.85,
        value=0.35,
        step=0.05,
    )
    uncertainty_margin = st.slider(
        "Abstention Margin Around Threshold (+/-)",
        min_value=0.00,
        max_value=0.20,
        value=0.08,
        step=0.02,
    )
    blur_threshold = st.slider(
        "Standardized Blur Cutoff (at 512px width)",
        min_value=5.0,
        max_value=50.0,
        value=18.0,
        step=1.0,
        help="Calibrated at 512px standardized width so smooth mucosal surfaces pass while out-of-focus captures fail.",
    )
    temperature_scale = st.slider(
        "Score Softening Temperature (T)",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        help="Softens uncalibrated extreme model probabilities on small training cohorts.",
    )
    show_reference_when_inconclusive = st.checkbox(
        "Show raw model numbers when Inconclusive (for debugging)",
        value=False,
    )
    gradcam_alpha = st.slider(
        "Heatmap Overlay Opacity",
        min_value=0.15,
        max_value=0.75,
        value=0.42,
        step=0.03,
    )

# =====================================================================
# INPUT ACQUISITION (DEMO CASES / FILE UPLOAD / MOBILE CAMERA)
# =====================================================================
rgb_image = None
true_hb_label = None
gt_mask_image = None
selected_case_note = None

if input_mode == "Upload Eyelid Photo":
    uploaded_file = st.file_uploader(
        "Upload a clear photo of the inner lower eyelid (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        rgb_image = np.array(pil_img)

elif input_mode == "Take Photo with Camera":
    camera_file = st.camera_input("Align the inner lower eyelid in bright natural light and capture")
    if camera_file is not None:
        pil_img = Image.open(camera_file).convert("RGB")
        rgb_image = np.array(pil_img)

else:
    curated_samples = get_curated_demo_samples("data/splits/master_metadata.csv")
    if curated_samples:
        chosen_idx = st.selectbox(
            "Select a Curated Test-Set Case (Includes Healthy, Anemic, Cross-Cohort, and a Deliberate Failure Case):",
            range(len(curated_samples)),
            format_func=lambda i: curated_samples[i]["label"],
        )
        chosen = curated_samples[chosen_idx]
        selected_case_note = chosen["note"]
        st.caption(f"**Case Context:** {selected_case_note}")

        row = chosen["row"]
        bgr = cv2.imread(str(row["image_path"]))
        if bgr is not None:
            rgb_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            true_hb_label = float(row["hb_gdL"])

        m_path = str(row.get("mask_path", ""))
        if m_path and m_path != "nan" and Path(m_path).exists():
            m_raw = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
            if m_raw is not None:
                gt_mask_image = cv2.resize(
                    m_raw,
                    (rgb_image.shape[1], rgb_image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
    else:
        st.warning("Test split metadata not found at data/splits/master_metadata.csv. Please use Upload mode.")

# =====================================================================
# MAIN TOP-LEVEL TABS (KEEPING PERFORMANCE & LIMITATIONS ALWAYS ACCESSIBLE)
# =====================================================================
tab_screening, tab_biomarkers, tab_quality, tab_perf = st.tabs([
    "1. Screening & Visual Explainability",
    "2. All 18 Conjunctival Color Biomarkers",
    "3. Quality Gate & Segmentation Diagnostics",
    "4. Model Performance, Limitations & Citations",
])

if rgb_image is not None:
    seg_model, cls_model, rf_bundle, device = load_models()

    # 1. Standardized Quality Gate (measured at fixed 512px width BEFORE model resizing)
    qc = evaluate_quality_standardized(rgb_image, blur_thresh=blur_threshold)

    # 2. U-Net Conjunctiva Segmentation
    seg_tf = get_preprocess((256, 256))
    seg_in = seg_tf(image=rgb_image)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        pred_mask_small = (torch.sigmoid(seg_model(seg_in)).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
    pred_mask = cv2.resize(
        pred_mask_small,
        (rgb_image.shape[1], rgb_image.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    mask_pixel_ratio = float(pred_mask.mean())

    seg_vis, sample_dice, sample_iou = draw_segmentation_comparison(rgb_image, pred_mask, gt_mask_image)

    # 3. Tight Interior Crop + Boundary Erosion (fixes Grad-CAM edge artifacts)
    roi_rgb, eroded_roi_mask = apply_interior_mask_crop(rgb_image, pred_mask, erode_pct=0.08)

    # 4. Extract All 18 Physiological Color Features
    norm_rgb = shades_of_gray_constancy(rgb_image)
    color_feats = extract_handcrafted_color_features(
        norm_rgb,
        mask=pred_mask if pred_mask.max() > 0 else None,
    )

    # 5. Model Inference + Temperature-Softened Model Score + Empirical MAE Uncertainty
    cls_tf = get_preprocess((224, 224))
    cls_in = cls_tf(image=roi_rgb)["image"].unsqueeze(0).to(device)
    cls_in.requires_grad_(True)

    logits, reg_hb = cls_model(cls_in)
    raw_logit = float(logits.item())
    deep_score = float(1.0 / (1.0 + np.exp(-raw_logit / temperature_scale)))
    deep_hb = float(reg_hb.item())

    if "Random Forest" in model_choice and rf_bundle is not None:
        feat_cols = rf_bundle["feature_cols"]
        X_vec = np.array([[color_feats[c] for c in feat_cols]], dtype=np.float32)
        raw_prob = float(np.clip(rf_bundle["classifier"].predict_proba(X_vec)[0, 1], 0.02, 0.98))
        rf_logit = float(np.log(raw_prob / (1.0 - raw_prob)))
        model_score = float(1.0 / (1.0 + np.exp(-rf_logit / temperature_scale)))
        pred_hb = float(rf_bundle["regressor"].predict(X_vec)[0])
        hb_mae = 1.3
        active_model_tag = "Random Forest (18 Biomarkers)"
    else:
        model_score = deep_score
        pred_hb = deep_hb
        hb_mae = 2.0
        active_model_tag = "Multi-Task ResNet-18"

    # Combine probability score and WHO demographic Hb cutoff for consistent clinical flagging
    hb_below_who = pred_hb < who_hb_cutoff

    # 6. Interior-Masked Grad-CAM
    interior_mask_224 = cv2.resize(eroded_roi_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
    cam_224 = compute_gradcam(cls_model, cls_in, interior_mask_224)
    cam_resized = cv2.resize(cam_224, (roi_rgb.shape[1], roi_rgb.shape[0]))
    gradcam_overlay = overlay_heatmap(roi_rgb, cam_resized, alpha=gradcam_alpha)

    # 7. Specific Abstention & Trigger Reason Logic (No vague "either/or" messaging)
    abstention_reasons = []
    if not qc["passed"]:
        abstention_reasons.append(f"Image Quality Gate failed ({', '.join(qc['reasons'])})")
    if mask_pixel_ratio < 0.005:
        abstention_reasons.append(
            f"Conjunctiva segmentation area is too small ({mask_pixel_ratio*100:.2f}% of image; minimum 0.50% required)"
        )
    if abs(model_score - decision_threshold) < uncertainty_margin:
        abstention_reasons.append(
            f"Borderline model score ({model_score*100:.1f}% falls within the +/-{uncertainty_margin*100:.0f}% uncertainty zone around the {decision_threshold*100:.0f}% threshold)"
        )

    is_inconclusive = len(abstention_reasons) > 0

    with tab_screening:
        # Quality Banner
        if qc["passed"]:
            st.success(
                f"**Image Quality Check: Passed** (Standardized 512px Sharpness: `{qc['blur_score']:.1f}` >= `{blur_threshold:.1f}`, "
                f"Brightness: `{qc['mean_brightness']:.1f}`, Glare: `{qc['glare_ratio']*100:.2f}%`)"
            )
        else:
            st.error(
                f"**Image Quality Check: Failed** — {'; '.join(qc['reasons'])}. "
                "Please retake the photo in bright, natural light with the camera steady and focused on the inner lower eyelid."
            )

        # Full-Width Assessment Box (Never truncates like st.metric)
        st.markdown("### Screening Assessment")
        if is_inconclusive:
            st.warning(
                "**Assessment: Inconclusive — Laboratory Blood Test Recommended**\n\n"
                "**Specific Trigger(s):**\n- " + "\n- ".join(abstention_reasons) + "\n\n"
                "**Action:** Because the screening gate flagged the condition(s) above, this tool abstains from making a prediction. "
                "Please retake the photo or obtain a standard laboratory Complete Blood Count (CBC)."
            )
        elif (model_score >= decision_threshold) or hb_below_who:
            st.error(
                "**Assessment: Anemia Likely — Confirmatory Blood Test Advised**\n\n"
                f"The estimated hemoglobin (`about {pred_hb:.1f} ± {hb_mae:.1f} g/dL`) or model score (`{model_score*100:.1f}%`) "
                f"meets the screening criteria for **{cohort_group}** (cutoff `{who_hb_cutoff:.1f} g/dL`, score threshold `{decision_threshold*100:.0f}%`). "
                "Please schedule a venous Complete Blood Count (CBC) with a healthcare provider."
            )
        else:
            st.success(
                "**Assessment: Low Likelihood of Anemia**\n\n"
                f"Conjunctival color biomarkers are consistent with non-anemic levels for **{cohort_group}** "
                f"(cutoff `{who_hb_cutoff:.1f} g/dL`). If clinical symptoms such as fatigue, pallor, or dizziness are present, consult a physician."
            )

        # Numerical Readouts (Hidden when Inconclusive unless developer reference toggle is enabled)
        if (not is_inconclusive) or show_reference_when_inconclusive:
            if is_inconclusive and show_reference_when_inconclusive:
                st.caption("**Developer Reference Only (Low Confidence / Quality Gate Triggered — Do Not Use Clinically):**")

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric(
                    label="Estimated Hemoglobin (with MAE Range)",
                    value=f"about {pred_hb:.1f} ± {hb_mae:.1f} g/dL",
                )
                if true_hb_label is not None:
                    diff = pred_hb - true_hb_label
                    st.caption(
                        f"Lab Ground Truth: **{true_hb_label:.1f} g/dL** (Difference: `{diff:+.1f} g/dL`) | "
                        f"Selected WHO Cutoff: **{who_hb_cutoff:.1f} g/dL**"
                    )
                else:
                    st.caption(f"Selected WHO Cutoff: **{who_hb_cutoff:.1f} g/dL** ({cohort_group})")

            with m2:
                st.metric(
                    label="Uncalibrated Model Score (0-100%)",
                    value=f"{model_score * 100:.1f}%",
                )
                st.caption(
                    f"Validation-Tuned Cutoff: **{decision_threshold * 100:.0f}%** "
                    f"(Temperature-softened score, T={temperature_scale:.1f})"
                )

            with m3:
                seg_metric_str = (
                    f"Dice: {sample_dice:.3f} | IoU: {sample_iou:.3f}"
                    if sample_dice is not None
                    else "Val Set Mean IoU: 0.657"
                )
                st.metric(
                    label="Conjunctiva ROI Coverage",
                    value=f"{mask_pixel_ratio * 100:.2f}% of frame",
                )
                st.caption(f"U-Net Segmentation Overlap: **{seg_metric_str}** | Engine: `{active_model_tag}`")

        st.divider()

        # Visual Pipeline Columns
        v1, v2, v3 = st.columns(3)
        with v1:
            st.markdown("#### 1. U-Net Conjunctiva Segmentation")
            caption_seg = "Green: U-Net prediction"
            if sample_dice is not None:
                caption_seg += f" | Yellow: Ground-truth contour (Dice: {sample_dice:.2f}, IoU: {sample_iou:.2f})"
            st.image(seg_vis, use_container_width=True, caption=caption_seg)

        with v2:
            st.markdown("#### 2. Interior-Masked Conjunctiva Crop")
            st.image(
                roi_rgb,
                use_container_width=True,
                caption="Eroded interior mucosal crop (sclera/skin border suppressed)",
            )

        with v3:
            st.markdown("#### 3. Interior Grad-CAM Activation Map")
            st.image(
                gradcam_overlay,
                use_container_width=True,
                caption="ResNet-18 layer4 attention restricted to interior mucosal tissue",
            )

    with tab_biomarkers:
        st.markdown("### All 18 Conjunctival Color Biomarkers (Shades-of-Gray Normalized)")
        st.write(
            "Below are all 18 physiological color features extracted from the isolated palpebral conjunctiva. "
            "In clinical optics, hemoglobin absorbs green light (`540-580 nm`) while reflecting red light (`>600 nm`), "
            "making **CIELAB Red-Green (`a*`)**, **Erythema Index**, and **Red-to-Green Ratio (`R/G`)** the primary non-invasive correlates of blood hemoglobin."
        )

        # Visual Bar Chart of Key Normalized Ratios
        chart_df = pd.DataFrame([
            {"Biomarker": "Red Channel Mean (R / 255)", "Normalized Value": color_feats["r_mean"] / 255.0},
            {"Biomarker": "Green Channel Mean (G / 255)", "Normalized Value": color_feats["g_mean"] / 255.0},
            {"Biomarker": "Blue Channel Mean (B / 255)", "Normalized Value": color_feats["b_mean"] / 255.0},
            {"Biomarker": "CIELAB Redness (a* / 255)", "Normalized Value": color_feats["a_mean"] / 255.0},
            {"Biomarker": "Red-to-Green Ratio (R/G / 2.5)", "Normalized Value": min(color_feats["rg_ratio"] / 2.5, 1.0)},
            {"Biomarker": "Erythema Index (Scaled)", "Normalized Value": min(max(color_feats["erythema_idx"] * 2.5, 0.0), 1.0)},
        ])
        st.bar_chart(chart_df, x="Biomarker", y="Normalized Value", horizontal=True)

        # Complete 18-Row Table with Readable Names and Units (height=680 so zero rows are cut off)
        rows_18 = []
        for idx_f, (raw_key, val) in enumerate(color_feats.items(), start=1):
            readable_name, unit_desc = BIOMARKER_METADATA.get(raw_key, (raw_key, "dimensionless"))
            rows_18.append({
                "#": idx_f,
                "Clinical Biomarker Name": readable_name,
                "Code Key": raw_key,
                "Measured Value": round(float(val), 4),
                "Units / Scale": unit_desc,
            })
        full_feat_df = pd.DataFrame(rows_18)
        st.dataframe(full_feat_df, use_container_width=True, hide_index=True, height=680)

    with tab_quality:
        st.markdown("### Standardized Quality Gate & Segmentation Diagnostics")
        st.write(
            "Blur is evaluated **before any model resizing** at a standardized `512px` width using the variance of the spatial Laplacian. "
            "Because healthy mucosal tissue is naturally smooth and lacks high-frequency texture, the threshold was calibrated across all 217 dataset images (`threshold = 18.0`) so sharp images pass while genuinely out-of-focus captures are intercepted."
        )
        diag_rows = [
            {
                "Diagnostic Check": "1. Standardized Sharpness (Laplacian Variance @ 512px)",
                "Measured Value": f"{qc['blur_score']:.2f}",
                "Calibrated Requirement": f">= {blur_threshold:.1f}",
                "Status": "Passed" if qc["blur_score"] >= blur_threshold else "Failed",
            },
            {
                "Diagnostic Check": "2. Mean Scene Luminance (Brightness)",
                "Measured Value": f"{qc['mean_brightness']:.2f}",
                "Calibrated Requirement": "40.0 to 225.0 (0-255 scale)",
                "Status": "Passed" if 40.0 <= qc["mean_brightness"] <= 225.0 else "Failed",
            },
            {
                "Diagnostic Check": "3. Specular Glare Area Fraction (Pixels > 245)",
                "Measured Value": f"{qc['glare_ratio']*100:.2f}%",
                "Calibrated Requirement": "<= 8.00%",
                "Status": "Passed" if qc["glare_ratio"] <= 0.08 else "Failed",
            },
            {
                "Diagnostic Check": "4. U-Net Segmented Conjunctiva Area Ratio",
                "Measured Value": f"{mask_pixel_ratio*100:.2f}%",
                "Calibrated Requirement": ">= 0.50% of image frame",
                "Status": "Passed" if mask_pixel_ratio >= 0.005 else "Failed",
            },
        ]
        if sample_dice is not None:
            diag_rows.append({
                "Diagnostic Check": "5. Ground-Truth Mask Overlap (Test Sample)",
                "Measured Value": f"Dice: {sample_dice:.3f} | IoU: {sample_iou:.3f}",
                "Calibrated Requirement": "Validation Mean IoU = 0.657",
                "Status": "Verified against manual mask",
            })
        st.table(pd.DataFrame(diag_rows))

else:
    with tab_screening:
        st.info("Select a Curated Demo Patient, upload an eyelid photo, or capture a photo with your camera to run the screening pipeline.")
    with tab_biomarkers:
        st.info("Load or capture an image first to inspect all 18 extracted color biomarkers.")
    with tab_quality:
        st.info("Load or capture an image first to view quality gate and segmentation diagnostics.")

# =====================================================================
# TAB 4: MODEL PERFORMANCE, LIMITATIONS, GRAD-CAM FINDING & CITATIONS
# =====================================================================
with tab_perf:
    st.markdown("### Held-Out Test Set Performance (Patient-Level, Leak-Free Splits)")
    st.write(
        "All models were evaluated on unseen test patients after grouping by `patient_id` and perceptual hash (`pHash`) near-duplicate clustering. "
        "Decision thresholds were selected strictly on the validation split targeting >= 85% sensitivity."
    )

    perf_df = pd.DataFrame([
        {
            "Component / Model": "Random Forest + 18 Clinical Color Biomarkers (Primary)",
            "Task": "Anemia Classification + Hb Regression",
            "AUROC": "0.895",
            "Sensitivity": "0.750 (Val-tuned)",
            "Specificity": "0.800",
            "Hb MAE (g/dL)": "1.308 g/dL",
            "Notes": "Best generalization on small sample size (n=217 images)",
        },
        {
            "Component / Model": "Multi-Task ResNet-18 (End-to-End Deep Learning)",
            "Task": "Joint Classification + Hb Regression",
            "AUROC": "0.660",
            "Sensitivity": "0.375",
            "Specificity": "0.800",
            "Hb MAE (g/dL)": "1.994 g/dL",
            "Notes": "Overfits on small sample size; demonstrates sample-complexity tradeoff",
        },
        {
            "Component / Model": "U-Net Conjunctiva Segmenter (ResNet-18 Encoder)",
            "Task": "Binary Palpebral Conjunctiva ROI Isolation",
            "AUROC": "N/A",
            "Sensitivity": "N/A",
            "Specificity": "N/A",
            "Hb MAE (g/dL)": "N/A",
            "Notes": "Validation IoU = 0.657 (Dice ~ 0.793) across 25 epochs",
        },
    ])
    st.table(perf_df)

    st.markdown("### Key Engineering Findings & Ablation Analysis")
    st.markdown(
        "- **Why Handcrafted Color Biomarkers Outperformed ResNet-18 (0.895 vs. 0.660 AUROC):** "
        "With 217 valid patient images in the Eyes-Defy-Anemia Italy and India cohorts, an 11-million-parameter convolutional network overfits to spatial background variations, whereas 18 domain-specific color features (Shades-of-Gray normalized CIELAB `a*`, `R/G` ratio, and Erythema Index) directly encode mucosal hemoglobin reflectance.\n"
        "- **Grad-CAM Boundary Artifact Investigation:** Inspection of raw ResNet-18 Grad-CAM maps across 40+ test samples revealed that unmasked bounding-box crops frequently placed peak activation on the **top sclera-conjunctiva boundary or sharp crop borders** rather than the central vascular bed. Applying an 8% bounding-box trim, elliptical morphological erosion (`cv2.erode`), and mean-mucosal background padding suppresses edge gradients and forces attention onto the interior conjunctiva.\n"
        "- **WHO Demographic Anemia Definitions:** Standard WHO hemoglobin cutoffs are sex- and age-dependent (`< 12.0 g/dL` for non-pregnant adult women, `< 13.0 g/dL` for adult men, `< 11.0 g/dL` for children under 5 in CP-AnemiC). Our pipeline allows explicit demographic cutoff selection and provides a script (`scripts/calibrate_quality_and_labels.py`) to audit sex-specific labels."
    )

    st.markdown("### Study Limitations")
    st.markdown(
        "1. **Small Cohort Sample Size & Domain Shift:** Models were trained on 217 images from the Eyes-Defy-Anemia dataset (Italy and India cohorts). Cross-population generalization to uncalibrated consumer cameras or lighting conditions outside the study distribution is not guaranteed.\n"
        "2. **Uncalibrated Probabilities:** Because small-sample classifiers can produce overconfident extreme probabilities, scores are softened via temperature scaling and presented as **Model Scores** with an explicit abstention zone rather than calibrated clinical probabilities.\n"
        "3. **Pre-Screening Aid Only:** Non-invasive optical estimates have an empirical Mean Absolute Error of `± 1.3 to 2.0 g/dL` and cannot replace a venous Complete Blood Count (CBC)."
    )

    st.markdown("### Dataset Citations & Credits")
    st.markdown(
        "- **Eyes-Defy-Anemia Dataset (Italy & India Cohorts):** Dimauro, G., Caivano, D., & Girardi, F. (2018). *A New Method and a Non-Invasive Device to Estimate Anemia Based on Digital Images of the Conjunctiva*. IEEE Access, 6, 46968-46975. / Dimauro et al., University of Bari Aldo Moro.\n"
        "- **CP-AnemiC Dataset (Ghana Pediatric Cohort):** Appiahene, P., Asare, J. W., Donkoh, E. T., Dimauro, G., & Maglietta, R. (2023). *Detection of iron deficiency anemia by medical images: a comparative study of machine learning algorithms*. BioData Mining, 16(1), 2."
    )
