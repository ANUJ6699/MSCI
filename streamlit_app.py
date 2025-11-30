import os
import tempfile
import numpy as np
import streamlit as st
import torch

from model import MultiModalCNN
from preprocess import extract_prnu, extract_edges, extract_cfa_residual, extract_lens_shading_map

MODEL_PATH = "camera_model_cnn.pth"
TARGET_SIZE = 224

@st.cache_resource
def load_model(device):
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = checkpoint.get("class_names", [])
    model = MultiModalCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.to(device)
    model.eval()
    return model, class_names

def predict(model, image_path, device):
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

# Page setup
st.set_page_config(page_title="Camera Identification", page_icon="📷", layout="centered")
st.title("📷 Camera Identification System")
st.markdown("Upload an image to identify the source camera model")

# Check if model exists
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file '{MODEL_PATH}' not found")
    st.info("Please train the model first by running: `python train.py`")
    st.stop()

# Check file size
file_size = os.path.getsize(MODEL_PATH)
if file_size < 1000:
    st.error(f"❌ Model file is too small ({file_size} bytes) - likely corrupted")
    st.warning("**Solution:** Delete the corrupted file and retrain:")
    st.code(f"del {MODEL_PATH}\npython train.py", language="bash")
    st.stop()

# Device info
device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.header("Settings")
st.sidebar.write(f"**Device:** {device.upper()}")
st.sidebar.write(f"**Model size:** {file_size / (1024*1024):.2f} MB")

# Load model
try:
    model, class_names = load_model(device)
    st.sidebar.success(f"✅ Model loaded")
    st.sidebar.write(f"**Camera classes:** {len(class_names)}")
    if class_names:
        st.sidebar.write("**Classes:**")
        for name in class_names[:5]:  # Show first 5
            st.sidebar.write(f"  • {name}")
        if len(class_names) > 5:
            st.sidebar.write(f"  ... and {len(class_names) - 5} more")
except Exception as e:
    st.error(f"❌ Error loading model")
    st.error(f"**Error:** {str(e)}")
    
    st.warning("**The checkpoint file appears to be corrupted.**")
    
    with st.expander("🔧 How to fix this"):
        st.markdown("""
        **Step 1:** Delete the corrupted checkpoint file
        ```bash
        del camera_model_cnn.pth
        ```
        
        **Step 2:** Retrain the model
        ```bash
        python train.py
        ```
        
        **Step 3:** Wait for training to complete (this may take a while)
        
        **Step 4:** Refresh this page
        """)
    
    st.info("💡 Make sure you have images in the `dataset/` folder organized by camera model before training.")
    st.stop()

# Upload section
st.header("Upload Image")
uploaded_file = st.file_uploader(
    "Choose an image file", 
    type=["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"],
    help="Supported formats: JPG, JPEG, PNG"
)

if uploaded_file is not None:
    # Save to temp file
    suffix = os.path.splitext(uploaded_file.name)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    
    # Display image
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    
    # Predict
    with st.spinner("🔍 Analyzing image features..."):
        pred_idx, probs = predict(model, tmp_path, device)
    
    # Results
    pred_label = class_names[pred_idx]
    confidence = probs[pred_idx]
    
    with col2:
        st.subheader("Prediction Result")
        st.markdown(f"### 🎯 {pred_label}")
        st.metric("Confidence", f"{confidence:.1%}")
        
        # Progress bar
        st.progress(float(confidence))
    
    # Top predictions
    st.subheader("Top Predictions")
    top5_idx = np.argsort(probs)[::-1][:min(5, len(class_names))]
    
    for rank, idx in enumerate(top5_idx, 1):
        prob = probs[idx]
        is_top = idx == pred_idx
        
        if is_top:
            st.markdown(f"**{rank}. {class_names[idx]}** - {prob:.1%} ✅")
        else:
            st.markdown(f"{rank}. {class_names[idx]} - {prob:.1%}")
    
    # Cleanup
    try:
        os.remove(tmp_path)
    except:
        pass

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.markdown(
    """
    This system identifies camera models using:
    - **PRNU** (Photo-Response Non-Uniformity)
    - **Edge features**
    - **CFA residual** patterns
    - **Lens shading** artifacts
    """
)

