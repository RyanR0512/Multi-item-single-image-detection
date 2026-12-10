import datetime
import hashlib
import io
import os
import shutil
import tempfile
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

import detection

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Flux AI Detector",
    page_icon=":mag:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp { background-color: #0d0d0d; color: #f0ede6; }

    .hero-header { text-align: center; padding: 2.5rem 1rem 1.5rem; }
    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.6rem; font-weight: 700;
        color: #f0ede6; margin: 0;
    }
    .hero-title span { color: #f5c542; }
    .hero-sub { font-size: 1rem; color: #888; margin-top: 0.4rem; font-weight: 300; }

    .card-title {
        font-family: 'Space Mono', monospace; font-size: 0.75rem;
        letter-spacing: 2px; text-transform: uppercase; color: #f5c542; margin-bottom: 1rem;
    }

    .whole-card {
        border: 1px solid #2a2a2a; border-radius: 8px; background: #111;
        padding: 1rem; margin-bottom: 1rem;
    }
    .whole-card.ai { border-left: 3px solid #ff4444; }
    .whole-card.real { border-left: 3px solid #44cc88; }
    .whole-top { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
    .whole-label { font-family: 'Space Mono', monospace; font-size: 0.9rem; font-weight: 700; color: #f0ede6; }
    .whole-score { font-family: 'Space Mono', monospace; color: #777; font-size: 0.8rem; margin-top: 0.35rem; }

    .det-row {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 0.5rem;
        border: 1px solid #2a2a2a; background: #111; gap: 1rem;
    }
    .det-row.ai { border-left: 3px solid #ff4444; }
    .det-row.real { border-left: 3px solid #44cc88; }
    .det-label { font-family: 'Space Mono', monospace; font-size: 0.85rem; font-weight: 700; color: #f0ede6; }
    .det-badge { font-family: 'Space Mono', monospace; font-size: 0.7rem; padding: 3px 10px; border-radius: 20px; font-weight: 700; letter-spacing: 1px; white-space: nowrap; }
    .badge-ai { background: rgba(255,68,68,0.15); color: #ff6666; border: 1px solid #ff4444; }
    .badge-real { background: rgba(68,204,136,0.15); color: #44cc88; border: 1px solid #44cc88; }
    .det-scores { font-size: 0.75rem; color: #666; font-family: 'Space Mono', monospace; }

    .score-bar-wrap {
        width: 100%; height: 6px; background: #2a2a2a; border-radius: 3px;
        overflow: hidden; margin-top: 0.75rem;
    }
    .mini-score-bar {
        width: 80px; height: 4px; background: #2a2a2a; border-radius: 2px;
        overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 8px;
    }
    .score-bar-fill-ai { height: 100%; background: #ff4444; border-radius: 3px; }
    .score-bar-fill-real { height: 100%; background: #44cc88; border-radius: 3px; }

    .stat-grid { display: flex; gap: 0.75rem; margin-bottom: 1rem; }
    .stat-box { flex: 1; background: #111; border: 1px solid #2a2a2a; border-radius: 8px; padding: 1rem; text-align: center; }
    .stat-num { font-family: 'Space Mono', monospace; font-size: 2rem; font-weight: 700; color: #f5c542; line-height: 1; }
    .stat-label { font-size: 0.7rem; color: #666; letter-spacing: 1.5px; text-transform: uppercase; margin-top: 0.3rem; }
    .stat-box.ai-box .stat-num { color: #ff4444; }
    .stat-box.real-box .stat-num { color: #44cc88; }

    .upload-hint { text-align: center; color: #555; font-size: 0.85rem; padding: 1rem 0; font-family: 'Space Mono', monospace; }
    .divider { border: none; border-top: 1px solid #2a2a2a; margin: 1rem 0; }

    .stButton > button {
        background: #f5c542 !important; color: #0d0d0d !important;
        border: none !important; border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important; font-weight: 700 !important;
        font-size: 0.85rem !important; letter-spacing: 1px !important;
        padding: 0.6rem 2rem !important; width: 100%; transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85 !important; }
    [data-testid="stFileUploader"] { background: #1a1a1a !important; border: 1px dashed #333 !important; border-radius: 12px !important; }
    .stProgress > div > div { background: #f5c542 !important; }
    section[data-testid="stSidebar"] { background: #111 !important; border-right: 1px solid #2a2a2a !important; }
    .stAlert { border-radius: 8px !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# CACHED MODEL LOADERS
# ============================================================


@st.cache_resource(show_spinner=False)
def get_yolo_model():
    bar = st.progress(0, text="Downloading YOLO11 model...")

    def cb(frac, mb):
        bar.progress(frac, text=f"Downloading YOLO11... {mb:.1f} MB")

    model = detection.load_yolo_model(progress_callback=cb)
    bar.empty()
    return model


@st.cache_resource(show_spinner=False)
def get_ai_model():
    bar = st.progress(0, text="Downloading Flux Classifier...")

    def cb(frac, mb):
        bar.progress(frac, text=f"Downloading Classifier... {mb:.1f} MB")

    model = detection.load_ai_detector(progress_callback=cb)
    bar.empty()
    return model


def crop_area(det):
    """Pixel area of a detection's crop (0 if the crop is missing)."""
    crop = det.get("crop_img")
    return crop.width * crop.height if crop is not None else 0


def size_text(det):
    """e.g. '412x388 px (159,856 px2)' or 'n/a' if there is no crop."""
    crop = det.get("crop_img")
    if crop is None:
        return "n/a"
    return f"{crop.width}x{crop.height} px ({crop.width * crop.height:,} px²)"


def render_ai_summary(title, result):
    ai_like = result.get("ai_like", False)
    score = result.get("score", 0.0)
    row_cls = "ai" if ai_like else "real"
    badge_cls = "badge-ai" if ai_like else "badge-real"
    badge_txt = "AI-GENERATED" if ai_like else "REAL"
    bar_cls = "score-bar-fill-ai" if ai_like else "score-bar-fill-real"
    bar_pct = max(0, min(100, int(score * 100)))

    st.markdown(
        f"""
        <div class="whole-card {row_cls}">
            <div class="whole-top">
                <div>
                    <div class="whole-label">{title}</div>
                    <div class="whole-score">AI score: {score:.2f}</div>
                </div>
                <span class="det-badge {badge_cls}">{badge_txt}</span>
            </div>
            <div class="score-bar-wrap">
                <div class="{bar_cls}" style="width:{bar_pct}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# LABELING MODE (works like the console labeling script)
# ============================================================
APP_MODE_DETECT = "Detect (single image)"
APP_MODE_LABEL = "Label crops (evaluation)"
CLASS_NAMES = ["Real", "AI"]  # 0 = Real, 1 = AI
DEFAULT_CONF_THRESHOLD = 0.50  # the setting used by the console labeling script


@st.cache_data(show_spinner=False)
def _sha256_prefix(path, mtime):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def model_file_info(path):
    """Size, hash prefix and modified time of a downloaded model file."""
    if not os.path.exists(path):
        return "not downloaded yet"
    info = os.stat(path)
    when = datetime.datetime.fromtimestamp(info.st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{info.st_size / 1e6:.1f} MB | sha256 {_sha256_prefix(path, info.st_mtime)} | {when}"


def lab_reset():
    old_dir = st.session_state.get("lab_dir")
    if old_dir:
        shutil.rmtree(old_dir, ignore_errors=True)
    st.session_state.lab_dir = None        # per-session output folder, made on demand
    st.session_state.lab_started = False
    st.session_state.lab_finished = False
    st.session_state.lab_files = []        # list of (filename, bytes)
    st.session_state.lab_img_idx = 0
    st.session_state.lab_crop_idx = 0
    st.session_state.lab_current = None    # processed result for the current image
    st.session_state.lab_records = []
    st.session_state.lab_no_crop = []
    st.session_state.lab_conf = DEFAULT_CONF_THRESHOLD
    st.session_state.lab_sort = False


def lab_dir():
    # One folder per browser session, so people using the deployed app never share files.
    if not st.session_state.get("lab_dir"):
        st.session_state.lab_dir = tempfile.mkdtemp(prefix="labeler_")
    return st.session_state.lab_dir


def safe_name(text):
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(text))


def lab_process_image(filename, data, conf_threshold, sort_by_size):
    """Detect and classify one image, saving its crops the way the console script does."""
    yolo_model = get_yolo_model()
    ai_model = get_ai_model()
    img_pil = Image.open(io.BytesIO(data)).convert("RGB")

    detections, annotated_img, _zip_buf, full_image_ai = detection.run_detection(
        img_pil,
        yolo_model,
        ai_model,
        conf_threshold=conf_threshold,
    )

    out_dir = lab_dir()
    base = safe_name(os.path.splitext(filename)[0])
    annotated_img.save(os.path.join(out_dir, f"annotated_{base}.jpg"))

    crops = []
    for det in detections:
        crop = det.get("crop_img")
        if crop is None:
            continue

        pred_label = 1 if det.get("ai_like", False) else 0
        pred_name = CLASS_NAMES[pred_label]
        ai_score = det.get("ai_score", 0.0)

        crop_name = (
            f"{base}_crop_{det['index'] + 1}_{safe_name(det['class_name'])}"
            f"_pred_{pred_name}_score_{ai_score:.2f}.jpg"
        )
        crop_path = os.path.join(out_dir, crop_name)
        crop.save(crop_path)

        crops.append({
            "crop": crop,
            "crop_name": crop_name,
            "object_class": det["class_name"],
            "yolo_confidence": det["score"],
            "ai_score": ai_score,
            "predicted_label": pred_name,
            "predicted_label_num": pred_label,
            "crop_w": crop.width,
            "crop_h": crop.height,
            "crop_area": crop.width * crop.height,
        })

    if sort_by_size:
        crops.sort(key=lambda c: (-c["crop_area"], -c["yolo_confidence"]))

    return {
        "filename": filename,
        "annotated": annotated_img,
        "full_ai_score": full_image_ai.get("score", 0.0),
        "crops": crops,
    }


def lab_ensure_current():
    """Process the current image if needed; skip images that yield no usable crops."""
    files = st.session_state.lab_files
    while st.session_state.lab_current is None and st.session_state.lab_img_idx < len(files):
        name, data = files[st.session_state.lab_img_idx]
        with st.spinner(f"Processing {name}..."):
            result = lab_process_image(
                name, data, st.session_state.lab_conf, st.session_state.lab_sort
            )
        if result["crops"]:
            st.session_state.lab_current = result
            st.session_state.lab_crop_idx = 0
        else:
            st.session_state.lab_no_crop.append(name)
            st.session_state.lab_img_idx += 1

    if st.session_state.lab_current is None:
        st.session_state.lab_finished = True


# ---- button callbacks (run before the next rerun) ----
def lab_advance():
    cur = st.session_state.lab_current
    st.session_state.lab_crop_idx += 1
    if st.session_state.lab_crop_idx >= len(cur["crops"]):
        st.session_state.lab_img_idx += 1
        st.session_state.lab_crop_idx = 0
        st.session_state.lab_current = None


def lab_save_label(true_label_num):
    cur = st.session_state.lab_current
    item = cur["crops"][st.session_state.lab_crop_idx]
    st.session_state.lab_records.append({
        "source_image": cur["filename"],
        "crop_path": item["crop_name"],
        "object_class": item["object_class"],
        "yolo_confidence": item["yolo_confidence"],
        "ai_score": item["ai_score"],
        "full_image_ai_score": cur["full_ai_score"],
        "predicted_label": item["predicted_label"],
        "true_label": CLASS_NAMES[true_label_num],
        "correct": item["predicted_label_num"] == true_label_num,
        "crop_w": item["crop_w"],
        "crop_h": item["crop_h"],
        "crop_area": item["crop_area"],
    })
    lab_advance()


def lab_skip():
    lab_advance()


def lab_finish():
    st.session_state.lab_finished = True


def run_labeler(conf_threshold, sort_by_size):
    if "lab_started" not in st.session_state:
        lab_reset()

    st.markdown('<div class="card-title">Label Crops</div>', unsafe_allow_html=True)
    st.write(
        "Upload images, then label each detected crop as Real or AI. Images are processed "
        "one at a time as you reach them, and results match the console labeling script."
    )

    # ---------- upload + start ----------
    uploaded = st.file_uploader(
        "Upload one or more images",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="lab_uploader",
    )
    if not st.session_state.lab_started:
        if st.button("START LABELING SESSION", disabled=not uploaded):
            lab_reset()
            st.session_state.lab_files = [(f.name, f.getvalue()) for f in uploaded]
            st.session_state.lab_conf = conf_threshold
            st.session_state.lab_sort = sort_by_size
            st.session_state.lab_started = True
            st.rerun()
        if not uploaded:
            st.info("Upload images above, then press Start Labeling Session.")
        return

    # ---------- labeling ----------
    if not st.session_state.lab_finished:
        try:
            lab_ensure_current()
        except Exception as e:
            st.error(f"Error during detection: {e}")
            return

    if not st.session_state.lab_finished:
        files = st.session_state.lab_files
        cur = st.session_state.lab_current
        item = cur["crops"][st.session_state.lab_crop_idx]

        st.progress(
            st.session_state.lab_img_idx / len(files),
            text=f"Image {st.session_state.lab_img_idx + 1} of {len(files)}: {cur['filename']}",
        )
        st.subheader(f"Crop {st.session_state.lab_crop_idx + 1} of {len(cur['crops'])}")
        st.write(f"**Whole-image AI score:** {cur['full_ai_score']:.2f}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="card-title">Full Annotated Image</div>', unsafe_allow_html=True)
            st.image(cur["annotated"], use_container_width=True)
        with col2:
            st.markdown('<div class="card-title">Current Crop</div>', unsafe_allow_html=True)
            st.image(
                item["crop"],
                caption=f"{item['crop_w']}x{item['crop_h']} px ({item['crop_area']:,} px²)",
                use_container_width=True,
            )

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.write(f"**Source image:** {cur['filename']}")
        st.write(f"**Detected object:** {item['object_class']}")
        st.write(f"**YOLO confidence:** {item['yolo_confidence']:.2f}")
        st.write(f"**AI score:** {item['ai_score']:.2f}")
        st.write(f"**Model prediction:** {item['predicted_label']}")

        b_ai, b_real, b_skip, b_done = st.columns(4)
        with b_ai:
            st.button("LABEL AS AI", on_click=lab_save_label, args=(1,), use_container_width=True)
        with b_real:
            st.button("LABEL AS REAL", on_click=lab_save_label, args=(0,), use_container_width=True)
        with b_skip:
            st.button("SKIP CROP", on_click=lab_skip, use_container_width=True)
        with b_done:
            st.button("FINISH & SHOW RESULTS", on_click=lab_finish, use_container_width=True)
        return

    # ---------- results ----------
    st.success("Labeling complete.")
    if st.session_state.lab_no_crop:
        st.info("Images with no usable detections: " + ", ".join(st.session_state.lab_no_crop))

    records = st.session_state.lab_records
    if not records:
        st.warning("No labeled crops were saved.")
        return

    df = pd.DataFrame(records)
    st.markdown('<div class="card-title">Crop-Level Results</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True)

    y_true = [CLASS_NAMES.index(x) for x in df["true_label"]]
    y_pred = [CLASS_NAMES.index(x) for x in df["predicted_label"]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(
        cmap="Reds", values_format="d", ax=ax
    )
    ax.set_title("Crop-Level Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    st.pyplot(fig)

    st.markdown('<div class="card-title">Classification Report</div>', unsafe_allow_html=True)
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    st.dataframe(pd.DataFrame(report).transpose())

    # Write the same files the console script writes, then offer them for download.
    out_dir = lab_dir()
    csv_text = df.to_csv(index=False)
    with open(os.path.join(out_dir, "crop_level_results.csv"), "w", newline="", encoding="utf-8") as f:
        f.write(csv_text)
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(out_dir, "crop_confusion_matrix.png"), "wb") as f:
        f.write(png_buf.getvalue())

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(out_dir)):
            z.write(os.path.join(out_dir, name), arcname=name)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("DOWNLOAD RESULTS CSV", csv_text, "crop_level_results.csv",
                           "text/csv", use_container_width=True)
    with d2:
        st.download_button("DOWNLOAD CONFUSION MATRIX PNG", png_buf.getvalue(),
                           "crop_confusion_matrix.png", "image/png", use_container_width=True)
    with d3:
        st.download_button("DOWNLOAD ALL (CROPS + CSV + PNG)", zip_buf.getvalue(),
                           "labeling_session.zip", "application/zip", use_container_width=True)

# ============================================================
# HERO HEADER
# ============================================================
st.markdown(
    """
<div class="hero-header">
    <div class="hero-title">Flux<span>AI</span> Detector</div>
    <div class="hero-sub">YOLO11 Object Detection + Whole-Image AI Analysis</div>
</div>
""",
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR
# ============================================================
sort_by_size = False
with st.sidebar:
    st.markdown('<div class="card-title">Mode</div>', unsafe_allow_html=True)
    app_mode = st.radio(
        "Mode",
        [APP_MODE_DETECT, APP_MODE_LABEL],
        label_visibility="collapsed",
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Settings</div>', unsafe_allow_html=True)
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONF_THRESHOLD,
        step=0.05,
        help="Minimum YOLO detection confidence to include a result.",
    )
    if app_mode == APP_MODE_LABEL:
        sort_by_size = st.checkbox(
            "Sort crops within each image: largest first",
            value=False,
            help="Ties are broken by YOLO confidence. Off = YOLO order, like the console script.",
        )
        if st.session_state.get("lab_started"):
            st.caption(
                f"Session: YOLO threshold {st.session_state.lab_conf:.2f}, "
                f"sorted by size: {'yes' if st.session_state.lab_sort else 'no'}"
            )
        if st.button("RESET LABELING SESSION"):
            lab_reset()
            st.rerun()
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">About</div>', unsafe_allow_html=True)
    st.markdown(
        """
    <div style="color:#666; font-size:0.8rem; line-height:1.6;">
    Upload an image to run two checks:<br><br>
    1. A whole-image AI classification pass.<br>
    2. YOLO11 object detection, followed by AI classification on each detected crop.<br><br>
    Red = likely AI-generated<br>
    Green = likely real<br><br>
    Switch to <b>Label crops</b> to score the model against your own Real/AI labels.
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown(
        f'<div style="color:#555; font-size:0.7rem; font-family:monospace; line-height:1.5;">'
        f"Classifier file: {model_file_info(detection.AI_MODEL_PATH)}<br>"
        f"YOLO file: {model_file_info(detection.YOLO_MODEL_PATH)}</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    device_label = "GPU (CUDA)" if detection.DEVICE == "cuda" else "CPU"
    st.markdown(
        f'<div style="color:#555; font-size:0.75rem; font-family:monospace;">Running on: {device_label}</div>',
        unsafe_allow_html=True,
    )

if app_mode == APP_MODE_LABEL:
    run_labeler(conf_threshold, sort_by_size)
    st.stop()

# ============================================================
# MAIN COLUMNS
# ============================================================
col_left, col_right = st.columns([1, 1.35], gap="large")

with col_left:
    st.markdown('<div class="card-title">Upload Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop or browse an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        img_pil = Image.open(uploaded_file).convert("RGB")
        st.image(img_pil, caption="Original Image", use_container_width=True)
        run_btn = st.button("RUN DETECTION")
    else:
        st.markdown(
            '<div class="upload-hint">Upload an image to get started</div>',
            unsafe_allow_html=True,
        )
        run_btn = False

with col_right:
    if uploaded_file and run_btn:
        try:
            with st.spinner("Loading models..."):
                yolo_model = get_yolo_model()
                ai_model = get_ai_model()

            with st.spinner("Running detection pipeline..."):
                detections, annotated_img, zip_buf, full_image_ai = detection.run_detection(
                    img_pil,
                    yolo_model,
                    ai_model,
                    conf_threshold=conf_threshold,
                )

            st.session_state["detections"] = detections
            st.session_state["annotated_img"] = annotated_img
            st.session_state["zip_buf"] = zip_buf
            st.session_state["full_image_ai"] = full_image_ai

        except Exception as e:
            st.error(f"Error during detection: {e}")

    if "detections" in st.session_state and st.session_state["detections"] is not None:
        # Sort: largest crops first, ties broken by highest YOLO confidence
        detections = sorted(
            st.session_state["detections"],
            key=lambda d: (-crop_area(d), -d["score"]),
        )
        annotated_img = st.session_state["annotated_img"]
        zip_buf = st.session_state["zip_buf"]
        full_image_ai = st.session_state.get(
            "full_image_ai",
            {"score": 0.0, "ai_like": False},
        )

        st.markdown('<div class="card-title">Whole Image Analysis</div>', unsafe_allow_html=True)
        render_ai_summary("Full image verdict", full_image_ai)

        st.markdown('<div class="card-title">Annotated Result</div>', unsafe_allow_html=True)
        st.image(annotated_img, use_container_width=True)

        n_total = len(detections)
        n_ai = sum(1 for d in detections if d.get("ai_like", False))
        n_real = n_total - n_ai

        st.markdown(
            f"""
        <div class="stat-grid">
            <div class="stat-box">
                <div class="stat-num">{n_total}</div>
                <div class="stat-label">Detected</div>
            </div>
            <div class="stat-box ai-box">
                <div class="stat-num">{n_ai}</div>
                <div class="stat-label">AI Crops</div>
            </div>
            <div class="stat-box real-box">
                <div class="stat-num">{n_real}</div>
                <div class="stat-label">Real Crops</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="card-title">Detection Breakdown (largest crop first)</div>', unsafe_allow_html=True)

        if not detections:
            st.info("No objects detected above the confidence threshold. Try lowering it in the sidebar.")
        else:
            for rank, det in enumerate(detections, start=1):
                ai_like = det.get("ai_like", False)
                ai_score = det.get("ai_score", 0.0)
                yolo_conf = det["score"]
                row_cls = "ai" if ai_like else "real"
                badge_cls = "badge-ai" if ai_like else "badge-real"
                badge_txt = "AI-GENERATED" if ai_like else "REAL"
                bar_cls = "score-bar-fill-ai" if ai_like else "score-bar-fill-real"
                bar_pct = max(0, min(100, int(ai_score * 100)))

                st.markdown(
                    f"""
                <div class="det-row {row_cls}">
                    <div>
                        <div class="det-label">{rank}. #{det['index'] + 1} {det['class_name']}</div>
                        <div class="det-scores">SIZE: {size_text(det)}</div>
                        <div class="det-scores">
                            YOLO: {yolo_conf:.2f} &nbsp;|&nbsp; AI score: {ai_score:.2f}
                            <span class="mini-score-bar">
                                <div class="{bar_cls}" style="width:{bar_pct}%"></div>
                            </span>
                        </div>
                    </div>
                    <span class="det-badge {badge_cls}">{badge_txt}</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            crops = [d for d in detections if d.get("crop_img") is not None]
            if crops:
                st.markdown('<hr class="divider">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">Cropped Detections (largest crop first)</div>', unsafe_allow_html=True)
                cols = st.columns(min(len(crops), 4))
                for i, det in enumerate(crops):
                    crop_rank = i + 1
                    color_label = "AI" if det["ai_like"] else "Real"
                    with cols[i % 4]:
                        st.image(
                            det["crop_img"],
                            caption=(
                                f"**{crop_rank}.** #{det['index'] + 1} {det['class_name']}  \n"
                                f"{size_text(det)}  \n"
                                f"{color_label} ({det['ai_score']:.2f}) | YOLO {det['score']:.2f}"
                            ),
                            use_container_width=True,
                        )

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.download_button(
                label="Download Crops ZIP",
                data=zip_buf,
                file_name="cropped_detections.zip",
                mime="application/zip",
                use_container_width=True,
            )

    elif not uploaded_file:
        st.markdown(
            """
        <div style="height:200px; display:flex; align-items:center; justify-content:center;
                    color:#333; font-family:monospace; font-size:0.85rem;">
            results will appear here
        </div>
        """,
            unsafe_allow_html=True,
        )
