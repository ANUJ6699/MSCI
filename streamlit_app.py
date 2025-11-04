import os
import tempfile
import numpy as np
import streamlit as st  # type: ignore
import torch
import requests  # type: ignore

from model import MultiModalCNN
from preprocess import (
    extract_prnu,
    extract_edges,
    extract_cfa_residual,
    extract_lens_shading_map,
)


MODEL_PATH = os.path.join("camera_model_cnn.pth")
TARGET_SIZE = 224


@st.cache_resource(show_spinner=False)
def load_model_and_classes(device: str):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {MODEL_PATH}. Upload or download the model first."
        )
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint.get("class_names")
    if class_names is None:
        raise ValueError("Checkpoint missing class_names. Retrain with the updated train.py.")
    model = MultiModalCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.to(device)
    model.eval()
    return model, class_names


def save_upload_to_temp(upload) -> str:
    # Persist uploaded file to a temporary path so existing preprocess functions can read it
    suffix = os.path.splitext(upload.name)[-1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getbuffer())
        tmp_path = tmp.name
    return tmp_path


def predict_image(model: MultiModalCNN, image_path: str, device: str):
    prnu = extract_prnu(image_path, TARGET_SIZE).transpose(2, 0, 1)[None]
    edges = extract_edges(image_path, TARGET_SIZE).transpose(2, 0, 1)[None]
    cfa = extract_cfa_residual(image_path, TARGET_SIZE).transpose(2, 0, 1)[None]
    lens = extract_lens_shading_map(image_path, TARGET_SIZE).transpose(2, 0, 1)[None]

    with torch.no_grad():
        logits = model(
            torch.tensor(prnu, dtype=torch.float32, device=device),
            torch.tensor(edges, dtype=torch.float32, device=device),
            torch.tensor(cfa, dtype=torch.float32, device=device),
            torch.tensor(lens, dtype=torch.float32, device=device),
        )
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
    return pred_idx, probs


def main():
    st.set_page_config(page_title="Camera Identification", page_icon="📷", layout="centered")
    st.title("📷 Multi-Modal Camera Identification")
    st.caption("PRNU + Edges + CFA Residual + Lens Shading | PyTorch + Streamlit")

    # Sidebar: device, model check/download
    st.sidebar.header("Settings")
    device_options = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    device = st.sidebar.selectbox("Device", device_options, index=0)

    st.sidebar.subheader("Model checkpoint")
    if not os.path.exists(MODEL_PATH):
        st.sidebar.warning("Checkpoint not found. Upload or download below.")
    uploaded_ckpt = st.sidebar.file_uploader("Upload .pth checkpoint", type=["pth"], accept_multiple_files=False)
    if uploaded_ckpt is not None:
        with open(MODEL_PATH, "wb") as f:
            f.write(uploaded_ckpt.getbuffer())
        st.sidebar.success("Checkpoint uploaded.")

    with st.sidebar.expander("Download from URL"):
        url = st.text_input("Checkpoint URL")
        if st.button("Download") and url:
            try:
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                with open(MODEL_PATH, "wb") as f:
                    f.write(r.content)
                st.success("Downloaded checkpoint.")
            except Exception as e:
                st.error(f"Download failed: {e}")

    # Load model
    try:
        model, class_names = load_model_and_classes(device)
    except Exception as e:
        st.info("Awaiting a valid checkpoint to proceed.")
        st.stop()

    # Uploader: single or multiple
    mode = st.radio("Prediction mode", ["Single image", "Batch (multiple images)"])
    multiple = mode.startswith("Batch")
    uploads = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png", "JPG", "PNG"], accept_multiple_files=multiple)

    if uploads:
        if not isinstance(uploads, list):
            uploads = [uploads]

        results = []
        for upload in uploads:
            tmp_path = save_upload_to_temp(upload)
            with st.spinner(f"Predicting {upload.name}..."):
                pred_idx, probs = predict_image(model, tmp_path, device)
            pred_label = class_names[pred_idx]
            topk = min(5, len(class_names))
            top_idx = np.argsort(probs)[::-1][:topk]
            results.append({
                "file": upload.name,
                "pred": pred_label,
                **{f"{class_names[i]}": float(probs[i]) for i in top_idx}
            })
            # Cleanup temp file
            try:
                os.remove(tmp_path)
            except Exception:
                pass

        st.subheader("Results")
        st.dataframe(results, use_container_width=True)

        if not multiple and len(uploads) == 1:
            # For single mode, show image and feature maps
            upload = uploads[0]
            st.image(upload, caption="Uploaded image", use_column_width=True)
            tmp_path = save_upload_to_temp(upload)
            with st.expander("Show feature maps (normalized)"):
                prnu_v = extract_prnu(tmp_path, TARGET_SIZE)
                edges_v = extract_edges(tmp_path, TARGET_SIZE)
                cfa_v = extract_cfa_residual(tmp_path, TARGET_SIZE)
                lens_v = extract_lens_shading_map(tmp_path, TARGET_SIZE)

                def to_uint8(img):
                    x = img.astype(np.float32)
                    if x.ndim == 2:
                        x = (x - x.min()) / (x.max() - x.min() + 1e-6)
                        x = (x * 255.0).astype(np.uint8)
                        x = np.stack([x, x, x], axis=2)
                    else:
                        x = (x - x.min()) / (x.max() - x.min() + 1e-6)
                        x = (x * 255.0).astype(np.uint8)
                    return x

                c1, c2 = st.columns(2)
                c1.image(to_uint8(prnu_v), caption="PRNU")
                c2.image(to_uint8(edges_v.squeeze()), caption="Edges")
                c1.image(to_uint8(cfa_v.squeeze()), caption="CFA Residual")
                c2.image(to_uint8(lens_v.squeeze()), caption="Lens Shading")

            try:
                os.remove(tmp_path)
            except Exception:
                pass

    st.sidebar.header("About")
    st.sidebar.markdown(
        "This demo identifies the source camera model by fusing sensor noise and optical artifacts."
    )


if __name__ == "__main__":
    main()


