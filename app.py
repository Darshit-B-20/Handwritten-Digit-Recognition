import streamlit as st
import numpy as np
import joblib
from PIL import Image, ImageFilter
from streamlit_drawable_canvas import st_canvas
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .prediction-box {
        background-color: #1c1f26;
        border: 1px solid #00d4ff;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-top: 15px;
    }
    .prediction-number {
        font-size: 64px;
        font-weight: bold;
        color: #00d4ff;
        margin: 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("digit_model.pkl")

model = load_model()

st.title("✍️ Handwritten Digit Recognition")
st.write("Neural Network (MLPClassifier) trained on **70,000 real MNIST (28×28) images**")

def preprocess_image(pil_img):
    img = pil_img.convert("L")
    img_np = np.array(img)

    # Invert if bright background (e.g., paper photo)
    if np.mean(img_np) > 127:
        img_np = 255 - img_np

    # Remove faint paper shadows/grey borders
    img_np = np.where(img_np < 80, 0, img_np).astype(np.uint8)

    # Trim outer 4% border to remove screenshot/photo edge lines
    h_orig, w_orig = img_np.shape
    bh = max(1, int(h_orig * 0.04))
    bw = max(1, int(w_orig * 0.04))
    img_np = img_np[bh:h_orig - bh, bw:w_orig - bw]

    # Thicken and smooth strokes to match MNIST style
    img_pil = Image.fromarray(img_np).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(radius=1.0))
    img_np = np.array(img_pil)

    # Crop tight around digit
    coords = np.argwhere(img_np > 40)
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        cropped = img_np[y0:y1, x0:x1]
    else:
        cropped = img_np

    # Scale longest side to 20px
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Paste onto 28x28 canvas
    canvas_28 = Image.new("L", (28, 28), 0)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas_28.paste(resized, (x_off, y_off))

    arr = np.array(canvas_28, dtype=np.float32)

    # Center by Center-of-Mass
    total = arr.sum()
    if total > 0:
        y_indices, x_indices = np.indices((28, 28))
        cy = (y_indices * arr).sum() / total
        cx = (x_indices * arr).sum() / total
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        arr = np.roll(arr, shift=(shift_y, shift_x), axis=(0, 1))

    # Normalize to 0-1
    if arr.max() > 0:
        arr = arr / arr.max()

    preview = Image.fromarray((arr * 255).astype(np.uint8))
    return arr, preview

def predict_smooth(img_28):
    variants = [img_28]
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        variants.append(np.roll(img_28, shift=(dy, dx), axis=(0, 1)))

    pil_28 = Image.fromarray((img_28 * 255).astype(np.uint8))
    for angle in (-8, 8):
        rot = pil_28.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        variants.append(np.array(rot, dtype=np.float32) / 255.0)

    X_batch = np.array([v.reshape(-1) for v in variants])
    probs = model.predict_proba(X_batch).mean(axis=0)
    pred = int(np.argmax(probs))
    return pred, probs

def show_prediction(img_28):
    pred, probs = predict_smooth(img_28)
    confidence = probs[pred] * 100

    st.markdown(f"""
        <div class="prediction-box">
            <p style="color:#a0a6b2; margin-bottom:5px;">Predicted Digit</p>
            <p class="prediction-number">{pred}</p>
            <p style="color:#ffffff; margin-top:5px;">Confidence: <b>{confidence:.2f}%</b></p>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("Prediction Probabilities (0–9)")
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    colors = ["#00d4ff" if i == pred else "#2e3440" for i in range(10)]
    ax.bar(range(10), probs * 100, color=colors)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit", color="white")
    ax.set_ylabel("Probability (%)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#2e3440")
    st.pyplot(fig)

tab1, tab2 = st.tabs(["🎨 Draw a Digit", "📁 Upload Image"])

with tab1:
    st.write("Draw any digit (0–9) in the black box below:")
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=260,
        width=260,
        drawing_mode="freedraw",
        return_image_data=True,
        key="canvas",
    )
    if st.button("Predict Drawn Digit", type="primary"):
        if canvas_result.image_data is not None:
            img_data = canvas_result.image_data[:, :, :3].astype(np.uint8)
            pil_img = Image.fromarray(img_data)
            if np.array(pil_img).max() < 20:
                st.warning("Pehle canvas par koi digit draw karo!")
            else:
                img_28, preview = preprocess_image(pil_img)
                st.image(preview.resize((112, 112), Image.Resampling.NEAREST), caption="Model Input (28x28 Centered)")
                show_prediction(img_28)

with tab2:
    uploaded_file = st.file_uploader("Upload a handwritten digit image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)
        st.image(pil_img, caption="Uploaded Image", width=200)
        if st.button("Predict Uploaded Digit", type="primary"):
            img_28, preview = preprocess_image(pil_img)
            st.image(preview.resize((112, 112), Image.Resampling.NEAREST), caption="Model Input (28x28 Centered)")
            show_prediction(img_28)