import streamlit as st
st.set_page_config(page_title="Fine-Sketch Vintage Art", page_icon="📜", layout="centered")

import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import json
from pathlib import Path
from streamlit_drawable_canvas import st_canvas
import pandas as pd

# Define the vintage color palette
BG_COLOR = "#fcf8f3"          
MAIN_ACCENT = "#8B4513"       
HEADER_GRADIENT_START = "#c9ac8c" 
HEADER_GRADIENT_END = "#a89078"   
HIGHLIGHT_ACCENT = "#A52A2A"  

st.markdown(f"""
    <style>
    /* Global Background and Body Style: Light Aged Paper Look */
    body {{ background-color: {BG_COLOR}; }}
    header, .stApp > header {{ display: none; }}
    
    * {{
        font-family: 'Georgia', serif;
    }}

    /* Main Header: Engraved Plaque Look */
    .main-header {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        /* Muted Vintage Gradient */
        background: linear-gradient(90deg, {HEADER_GRADIENT_START}, {HEADER_GRADIENT_END}); 
        color: {BG_COLOR}; /* Cream/Aged white text */
        padding: 1rem 1rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: 2px;
        box-shadow: 0px 3px 8px rgba(0,0,0,0.3);
        z-index: 999;
        border-bottom: 4px solid {MAIN_ACCENT}; /* Stronger defining line */
        text-shadow: 1px 1px 1px rgba(0,0,0,0.4); 
        text-transform: uppercase;
    }}

    /* Main Content Container: Aged Document Frame (Brighter) */
    .main-container {{
        margin-top: 6.5rem;
        background-color: #fffdf9; /* Slightly brighter white for content */
        padding: 3rem;
        border-radius: 8px; /* Slightly softer corners */
        box-shadow: 0 5px 20px rgba(0,0,0,0.15);
        max-width: 900px;
        margin-left: auto;
        margin-right: auto;
        border: 1px solid {HEADER_GRADIENT_END}; 
        color: red;
    }}

    /* Subtext/Instructions */
    .subtext {{
        color: {MAIN_ACCENT}; 
        text-align: center;
        margin-bottom: 2rem;
        font-size: 1.1rem;
        font-style: italic;
    }}

    /* Prediction Box: Stamped Result (Lighter) */
    .predict-box {{
        background: #fdf6f2; /* Very light Dusty Rose base */
        border-left: 6px solid {HIGHLIGHT_ACCENT}; /* Dusty Rose/Brick Red */
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.8rem;
        box-shadow: 1px 1px 4px rgba(0,0,0,0.1); 
        border: 1px solid #d4c6b8;
    }}

    /* Prediction Title */
    .predict-title {{
        font-size: 1.4rem;
        font-weight: 700;
        color: {MAIN_ACCENT}; /* Deep Sepia */
        letter-spacing: 0.5px;
        text-transform: capitalize;
    }}

    /* Confidence Text */
    .confidence {{
        font-size: 1.05rem;
        color: {HIGHLIGHT_ACCENT}; /* Dusty Rose */
        font-weight: 600;
        margin-top: 0.5rem;
    }}
    
    /* === Instruction Sidebar: Lighter Paper Look === */
    .sidebar .sidebar-content {{
        background: #fdfdf5 !important; /* Very light sepia */
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        border: 1px solid {HEADER_GRADIENT_START};
    }}

    .sidebar-content h3 {{
        color: {MAIN_ACCENT}; 
        font-weight: 700;
        margin-bottom: 1rem;
        text-transform: uppercase;
        border-bottom: 1px solid {HEADER_GRADIENT_END};
        padding-bottom: 5px;
    }}

    .sidebar-content ol {{
        margin-left: 0.5rem;
        font-size: 1rem;
        line-height: 1.7;
        color: #333;
    }}

    .sidebar-content strong {{
        color: {HIGHLIGHT_ACCENT}; /* Dusty Rose emphasis */
        font-weight: 700;
    }}


    /* === Predict Button: Old Stamped Button (Brighter) === */
    .stButton>button {{
        width: 100%;
        border-radius: 5px;
        font-weight: 700;
        height: 3.2em; 
        font-size: 1.05rem;
        /* Muted Green/Moss Color for a change */
        background: #6B8E23; /* Olive Drab/Moss Green */
        color: {BG_COLOR}; /* Cream text */
        border: 3px outset #4a641a; 
        box-shadow: 0 3px 6px rgba(0,0,0,0.3);
        transition: all 0.1s ease-in-out;
    }}

    .stButton>button:hover {{
        background: #4a641a !important; 
        color: white !important;
        border: 3px inset #6B8E23 !important;
        box-shadow: 0 0 10px rgba(0,0,0,0.4);
        transform: translateY(1px); 
    }}

    /* Categories List: Old Index Card (Lighter) */
    .category-list {{
        background: #fffef8;
        border: 1px dashed {HEADER_GRADIENT_START}; 
        border-radius: 5px;
        padding: 12px;
        font-size: 0.95rem;
        color: {MAIN_ACCENT}; 
        line-height: 1.7;
        max-height: 300px;
        overflow-y: auto;
    }}

    /* Customizing section titles to fit the theme */
    .stApp h3 {{
        color: {MAIN_ACCENT}; 
        font-weight: 600;
        border-bottom: 1px solid {HEADER_GRADIENT_END};
        padding-bottom: 5px;
        margin-bottom: 15px;
    }}
    
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📜 FINE-SKETCH VINTAGE ART</div>', unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    model_path = Path("quickdraw_model.keras")
    if not model_path.exists():
        st.error("❌ quickdraw_model.keras not found!")
        st.stop()
    with st.spinner('Loading Antique Sketch Recognizer...'):
        return tf.keras.models.load_model(model_path)

model = load_model()

# LOAD LABELS
CATEGORIES_PATH = Path("categories.json")
LABELS = []
if CATEGORIES_PATH.exists():
    try:
        with open(CATEGORIES_PATH, "r") as f:
            LABELS = json.load(f)
    except Exception as e:
        st.error(f"Error loading categories.json: {e}")
        LABELS = []

# PREPROCESSING
def preprocess(img, size=(28,28)):
    img = ImageOps.grayscale(img)
    np_img = np.array(img)
    if np.mean(np_img) > 127:
        img = ImageOps.invert(img)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    w,h = img.size
    m = max(w,h)
    new_img = Image.new('L',(m,m),0)
    new_img.paste(img, ((m-w)//2,(m-h)//2))
    img = new_img.resize(size, Image.LANCZOS)
    arr = np.array(img).astype('float32')/255.0
    arr = np.expand_dims(arr, axis=(0,-1))
    return arr

# MAIN CONTENT

# 🌿 Add vintage introduction text
st.markdown(f"""
<div style="
    text-align: center; 
    color: {MAIN_ACCENT};
    font-family: 'Georgia', serif;
">
    <h2 style="
        font-size: 2rem; 
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: {MAIN_ACCENT};
    ">
        ✒️ Welcome, Artisan of the Digital Age
    </h2>
    <hr style="
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, {MAIN_ACCENT}, transparent);
        margin: 2rem auto;
        width: 60%;
    ">

</div>
""", unsafe_allow_html=True)

st.markdown(f'<p class="subtext">Present your Fine-Sketch upon this canvas, and the AI will analyze your handiwork. 🖋️</p>', unsafe_allow_html=True)

canvas_col, predict_col = st.columns([1, 1])

with canvas_col:
    st.markdown("### ✍️ THE ARTIST'S CANVAS")
    canvas = st_canvas(
        fill_color="#FFFFFF",
        stroke_width=10,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas"
    )

with predict_col:
    st.markdown("### 🧐 AI CLASSIFICATION")
    # Initial state for the prediction box
    st.markdown(f"""
        <div class='predict-box'>
             <div class='predict-title'>Awaiting the Ink...</div>
             <div class='confidence'>Press the 'RENDER VERDICT' button.</div>
        </div>
    """, unsafe_allow_html=True)
    
    chart_placeholder = st.empty()


# PREDICT BUTTON
if st.button("⚜️ RENDER VERDICT"):
    if canvas.image_data is not None:
        img = Image.fromarray((canvas.image_data[:,:,:3]).astype('uint8'))
        arr = preprocess(img)
        
        with st.spinner('Consulting the old volumes...'):
            preds = model.predict(arr)[0]
        top3_idx = preds.argsort()[-3:][::-1]

        labels = [LABELS[i] if i < len(LABELS) else f"Class #{i}" for i in top3_idx]
        confidences = [float(preds[i]) for i in top3_idx]

        top_label, top_conf = labels[0].replace("_", " ").title(), confidences[0] * 100

        # Display top prediction in the styled box
        st.markdown(f"""
        <div class='predict-box'>
            <div class='predict-title'>🏅 Top Classification: {top_label}</div>
            <div class='confidence'>Confidence Score: {top_conf:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Display all top 3 in a chart
        df = pd.DataFrame({
            "Label": [l.replace("_", " ").title() for l in labels],
            "Confidence": confidences
        })
        chart_placeholder.bar_chart(df.set_index("Label"))
        
    else:
        st.warning("Please make a drawing with your quill before requesting a verdict!")

st.markdown('</div>', unsafe_allow_html=True)

# SIDEBAR
st.sidebar.markdown("## 📜 INSTRUCTIONS") # Vintage Title
st.sidebar.markdown("""
<div class='sidebar-content'>
    <h3>The Process</h3>
    <ol>
        <li>Utilize the canvas to draft a simple object.</li>
        <li>Your ink sketch is then miniaturized for the AI's learned analysis.</li>
        <li>Press RENDER VERDICT to receive the AI's most likely classifications.</li>
        <li>Observe the top three probable results in the chart provided.</li>
    </ol>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("") # Spacer

if LABELS:
    st.sidebar.markdown("## 🔎 RECOGNIZABLE SUBJECTS") # Vintage Title
    category_text = "<div class='category-list'>" + ", ".join([l.replace("_", " ").title() for l in LABELS]) + "</div>"
    st.sidebar.markdown(category_text, unsafe_allow_html=True)
else:
    st.sidebar.warning("No categories found. Awaiting the index of subjects.")

st.caption("🧠 Powered by TensorFlow · Drawn with the spirit of **Vintage Art** ~~@Ayush_Chrade")