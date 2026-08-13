"""
🌍 Soil Prediction for Construction
Main Streamlit Application
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from PIL import Image
import io
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.soil_ml import (
    SOIL_TYPES, load_model, predict_soil,
    extract_all_features, build_training_dataset,
    generate_synthetic_soil_image
)

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SoilSense AI | Construction Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

:root {
    --earth-dark: #1a1208;
    --earth-brown: #3d2b1f;
    --earth-clay: #8b5e3c;
    --earth-tan: #c4a882;
    --earth-sand: #e8d5b7;
    --earth-light: #f5ede0;
    --accent-green: #4a7c59;
    --accent-orange: #d46a2a;
    --accent-red: #c0392b;
    --text-primary: #1a1208;
    --text-secondary: #5c4a35;
}

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #f5ede0 0%, #e8d5b7 50%, #f0e4cc 100%);
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1208 0%, #2d1e10 60%, #3d2b1f 100%) !important;
    border-right: 3px solid #8b5e3c;
}

[data-testid="stSidebar"] * {
    color: #e8d5b7 !important;
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stFileUploader label,
[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p {
    color: #e8d5b7 !important;
}

.main-header {
    background: linear-gradient(135deg, #1a1208, #3d2b1f);
    color: #e8d5b7;
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    border-left: 6px solid #8b5e3c;
    box-shadow: 0 8px 32px rgba(26,18,8,0.2);
}

.main-header h1 {
    font-size: 2.8rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -1px;
    color: #e8d5b7;
}

.main-header p {
    color: #c4a882;
    font-size: 1.1rem;
    margin: 0.5rem 0 0;
}

.soil-card {
    background: white;
    border-radius: 12px;
    padding: 1.5rem;
    border: 2px solid #e8d5b7;
    box-shadow: 0 4px 16px rgba(61,43,31,0.08);
    margin-bottom: 1rem;
}

.result-card {
    background: linear-gradient(135deg, #1a1208, #2d1e10);
    color: #e8d5b7;
    border-radius: 16px;
    padding: 2rem;
    border: 2px solid #8b5e3c;
    box-shadow: 0 8px 32px rgba(26,18,8,0.3);
}

.metric-box {
    background: rgba(255,255,255,0.07);
    border: 1px solid #8b5e3c;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}

.rating-excellent { color: #2ecc71; font-weight: 700; font-size: 1.2rem; }
.rating-good { color: #27ae60; font-weight: 700; font-size: 1.2rem; }
.rating-moderate { color: #f39c12; font-weight: 700; font-size: 1.2rem; }
.rating-fair { color: #e67e22; font-weight: 700; font-size: 1.2rem; }
.rating-poor { color: #e74c3c; font-weight: 700; font-size: 1.2rem; }
.rating-very-poor { color: #c0392b; font-weight: 700; font-size: 1.2rem; }

.risk-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.info-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(232,213,183,0.2);
}

.stProgress .st-bo { background: #8b5e3c; }
.stProgress .st-bp { background: #c4a882; }

.upload-zone {
    border: 3px dashed #8b5e3c;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    background: rgba(255,255,255,0.6);
    transition: all 0.3s ease;
}

div[data-testid="stFileUploader"] {
    border: 2px dashed #8b5e3c;
    border-radius: 12px;
    padding: 1rem;
    background: rgba(255,255,255,0.5);
}

.stButton > button {
    background: linear-gradient(135deg, #3d2b1f, #8b5e3c) !important;
    color: #e8d5b7 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #8b5e3c, #c4a882) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(61,43,31,0.3) !important;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    color: #5c4a35;
}

.stTabs [aria-selected="true"] {
    color: #3d2b1f !important;
    border-bottom: 3px solid #8b5e3c !important;
}
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ─────────────────────────────────────────────────────────

def get_rating_class(rating):
    mapping = {
        "Excellent": "rating-excellent",
        "Good": "rating-good",
        "Moderate": "rating-moderate",
        "Fair": "rating-fair",
        "Poor": "rating-poor",
        "Very Poor": "rating-very-poor",
    }
    return mapping.get(rating, "rating-moderate")


def get_risk_color(risk):
    mapping = {
        "Very Low": "#27ae60",
        "Low": "#2ecc71",
        "Medium": "#f39c12",
        "Medium-High": "#e67e22",
        "High": "#e74c3c",
        "Very High": "#c0392b",
    }
    return mapping.get(risk, "#f39c12")


def plot_probability_chart(prob_dict):
    sorted_items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, v in sorted_items]
    values = [v * 100 for k, v in sorted_items]

    colors = ['#3d2b1f', '#8b5e3c', '#c4a882', '#b8a898', '#9e9e8e', '#6b8f71']

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#f5ede0')
    ax.set_facecolor('#f5ede0')

    bars = ax.barh(labels, values, color=colors[:len(labels)], height=0.6, edgecolor='white', linewidth=1.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', fontsize=10, color='#3d2b1f',
                fontfamily='monospace', fontweight='bold')

    ax.set_xlabel('Confidence (%)', color='#3d2b1f', fontsize=10)
    ax.set_title('Soil Classification Probabilities', color='#1a1208',
                  fontsize=13, fontweight='bold', pad=15)
    ax.tick_params(colors='#3d2b1f', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#c4a882')
    ax.spines['bottom'].set_color('#c4a882')
    ax.set_xlim(0, 110)

    plt.tight_layout()
    return fig


def plot_soil_comparison():
    """Bar chart comparing bearing capacity of all soil types."""
    soils = list(SOIL_TYPES.keys())
    capacities_min = [50, 100, 150, 75, 200, 10]
    capacities_max = [100, 200, 250, 150, 600, 50]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#f5ede0')
    ax.set_facecolor('#f5ede0')

    x = np.arange(len(soils))
    width = 0.35

    bars1 = ax.bar(x - width/2, capacities_min, width, label='Min kPa',
                    color='#c4a882', edgecolor='white', linewidth=1.2)
    bars2 = ax.bar(x + width/2, capacities_max, width, label='Max kPa',
                    color='#3d2b1f', edgecolor='white', linewidth=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(' Soil', '') for s in soils],
                        rotation=20, ha='right', color='#3d2b1f', fontsize=9)
    ax.set_ylabel('Bearing Capacity (kPa)', color='#3d2b1f')
    ax.set_title('Bearing Capacity by Soil Type', color='#1a1208',
                  fontsize=13, fontweight='bold')
    ax.legend(facecolor='#f5ede0', edgecolor='#c4a882', labelcolor='#3d2b1f')
    ax.tick_params(colors='#3d2b1f')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#c4a882')
    ax.spines['bottom'].set_color('#c4a882')

    plt.tight_layout()
    return fig


def plot_risk_radar(soil_name):
    """Radar chart showing soil risk factors."""
    categories = ['Bearing\nCapacity', 'Drainage', 'Stability', 'Settlement\nRisk', 'Moisture\nSensitivity']

    scores = {
        "Clay Soil":   [0.3, 0.2, 0.3, 0.8, 0.9],
        "Sandy Soil":  [0.6, 0.8, 0.6, 0.5, 0.2],
        "Loamy Soil":  [0.7, 0.7, 0.8, 0.3, 0.5],
        "Silty Soil":  [0.5, 0.4, 0.5, 0.6, 0.7],
        "Gravel Soil": [0.9, 0.95, 0.9, 0.1, 0.1],
        "Peaty Soil":  [0.1, 0.1, 0.1, 0.95, 0.95],
    }

    vals = scores.get(soil_name, [0.5] * 5)
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    vals_plot = vals + vals[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#f5ede0')
    ax.set_facecolor('#faf0e0')

    ax.plot(angles, vals_plot, color='#8b5e3c', linewidth=2)
    ax.fill(angles, vals_plot, color='#c4a882', alpha=0.3)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color='#3d2b1f', fontsize=8)
    ax.set_yticklabels([])
    ax.set_title(f'{soil_name}\nProperty Profile', color='#1a1208',
                  fontsize=11, fontweight='bold', pad=20)
    ax.grid(color='#c4a882', linewidth=0.5)

    return fig


def analyze_image_visually(pil_image):
    """Create a visual analysis of the uploaded image."""
    img_array = np.array(pil_image.convert("RGB").resize((128, 128)))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    fig.patch.set_facecolor('#f5ede0')

    # Original
    axes[0].imshow(img_array)
    axes[0].set_title('Original Image', color='#1a1208', fontweight='bold')
    axes[0].axis('off')

    # Color histogram
    colors = ['#e74c3c', '#27ae60', '#2980b9']
    channel_names = ['Red', 'Green', 'Blue']
    for i, (color, name) in enumerate(zip(colors, channel_names)):
        hist = np.histogram(img_array[:, :, i], bins=32, range=(0, 256))[0]
        axes[1].plot(hist, color=color, label=name, linewidth=1.5)
    axes[1].set_facecolor('#f5ede0')
    axes[1].set_title('Color Distribution', color='#1a1208', fontweight='bold')
    axes[1].legend(fontsize=8)
    axes[1].tick_params(colors='#3d2b1f', labelsize=7)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    # Grayscale intensity heatmap
    gray = np.mean(img_array, axis=2)
    im = axes[2].imshow(gray, cmap='copper')
    axes[2].set_title('Texture Intensity Map', color='#1a1208', fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    return fig


# ─── Session State ────────────────────────────────────────────────────────────

if "model" not in st.session_state:
    st.session_state.model = None
if "results" not in st.session_state:
    st.session_state.results = []
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌍 SoilSense AI")
    st.markdown("*Construction Intelligence Platform*")
    st.divider()

    st.markdown("### ⚙️ Model Setup")

    model_path = "models/soil_model.pkl"

    if st.button("🚀 Train / Load Model", use_container_width=True):
        with st.spinner("Training ML model on synthetic soil data..."):
            st.session_state.model = load_model(model_path)
            st.session_state.model_trained = True
        st.success("✅ Model ready!")

    if st.session_state.model_trained and st.session_state.model:
        m = st.session_state.model
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.07);border:1px solid #8b5e3c;border-radius:8px;padding:0.8rem;margin-top:0.5rem;">
        <p style="margin:0;font-size:0.85rem;">📊 <b>Type:</b> {m['model_type']}<br>
        🎯 <b>Accuracy:</b> {m['accuracy']:.1%}<br>
        🏷️ <b>Classes:</b> {m['n_classes']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 📁 Upload Soil Images")
    uploaded_files = st.file_uploader(
        "Upload one or more soil images",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        help="Upload clear top-down soil photos for best results"
    )

    st.divider()
    st.markdown("### 🧪 Demo Soil Type")
    demo_soil = st.selectbox("Simulate a soil sample:", ["None"] + list(SOIL_TYPES.keys()))

    if demo_soil != "None" and st.button("Generate Demo Sample"):
        demo_img = generate_synthetic_soil_image(demo_soil, seed=42)
        st.session_state.demo_image = demo_img
        st.session_state.demo_label = demo_soil
        st.success(f"Generated: {demo_soil}")

    st.divider()
    st.markdown("""
    <div style="font-size:0.75rem;color:#c4a882;line-height:1.6;">
    <b>🔬 Features Used:</b><br>
    • RGB/HSV/LAB Color Analysis<br>
    • Texture (LBP, Sobel, Laplacian)<br>
    • Statistical Moments<br>
    • Random Forest Classifier<br>
    • Gradient Boosting (ensemble)
    </div>
    """, unsafe_allow_html=True)


# ─── Main Content ─────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🌍 SoilSense AI</h1>
    <p>Construction Soil Intelligence Platform — Upload Images, Get Instant Geotechnical Insights</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔬 Analyze Soil", "📊 Soil Database", "📈 Comparison", "ℹ️ How It Works"])


# ─── Tab 1: Analyze Soil ──────────────────────────────────────────────────────

with tab1:
    if not st.session_state.model_trained:
        st.info("👈 **First**, click **Train / Load Model** in the sidebar to activate the AI engine.", icon="⚠️")

    images_to_analyze = []

    if uploaded_files:
        for f in uploaded_files:
            images_to_analyze.append(("upload", f.name, Image.open(f)))

    if "demo_image" in st.session_state and st.session_state.get("demo_label"):
        images_to_analyze.append(("demo", st.session_state.demo_label, st.session_state.demo_image))

    if not images_to_analyze:
        st.markdown("""
        <div style="border:3px dashed #8b5e3c;border-radius:16px;padding:3rem;text-align:center;
                    background:rgba(255,255,255,0.5);margin:1rem 0;">
            <div style="font-size:4rem;">🌱</div>
            <h3 style="color:#3d2b1f;margin:1rem 0 0.5rem;">Upload Soil Images</h3>
            <p style="color:#5c4a35;">Use the sidebar to upload soil photos or generate a demo sample.<br>
            Supports JPG, PNG, BMP, WebP formats.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for source, name, pil_img in images_to_analyze:
            st.markdown(f"---")
            st.markdown(f"### 📷 Sample: `{name}`")

            col_img, col_res = st.columns([1, 2])

            with col_img:
                st.image(pil_img, caption=name, use_container_width=True)

                # Image visual analysis
                with st.expander("🔎 Image Analysis"):
                    fig_vis = analyze_image_visually(pil_img)
                    st.pyplot(fig_vis)
                    plt.close()

            with col_res:
                if not st.session_state.model_trained:
                    st.warning("Train the model first to see predictions.")
                    continue

                with st.spinner("🔬 Analyzing soil composition..."):
                    time.sleep(0.5)
                    pred_label, prob_dict = predict_soil(pil_img, st.session_state.model)

                info = SOIL_TYPES[pred_label]
                confidence = prob_dict.get(pred_label, 0) * 100
                risk_color = get_risk_color(info["risk"])
                rating_class = get_rating_class(info["construction_rating"])

                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size:0.85rem;color:#c4a882;letter-spacing:1px;text-transform:uppercase;">Predicted Soil Type</div>
                    <div style="font-size:2rem;font-weight:700;color:#e8d5b7;margin:0.3rem 0;">{pred_label}</div>
                    <div style="font-size:0.9rem;color:#c4a882;margin-bottom:1rem;">{info['description']}</div>
                    
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;margin-bottom:1rem;">
                        <div class="metric-box">
                            <div style="font-size:0.75rem;color:#c4a882;">Confidence</div>
                            <div style="font-size:1.4rem;font-weight:700;color:#e8d5b7;">{confidence:.1f}%</div>
                        </div>
                        <div class="metric-box">
                            <div style="font-size:0.75rem;color:#c4a882;">Bearing Capacity</div>
                            <div style="font-size:1.1rem;font-weight:700;color:#e8d5b7;">{info['bearing_capacity']}</div>
                        </div>
                    </div>

                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;">
                        <div class="metric-box">
                            <div style="font-size:0.75rem;color:#c4a882;">Construction Rating</div>
                            <div style="font-size:1rem;font-weight:700;color:#e8d5b7;">{info['construction_rating']}</div>
                        </div>
                        <div class="metric-box">
                            <div style="font-size:0.75rem;color:#c4a882;">Risk Level</div>
                            <div style="font-size:1rem;font-weight:700;color:{risk_color};">{info['risk']}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Recommendation
                st.markdown(f"""
                <div class="soil-card" style="margin-top:1rem;">
                    <div style="font-weight:700;color:#3d2b1f;margin-bottom:0.5rem;">🏗️ Engineering Recommendation</div>
                    <p style="color:#5c4a35;margin:0;line-height:1.6;">{info['recommendation']}</p>
                </div>
                """, unsafe_allow_html=True)

                # Extra properties
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"""
                    <div class="soil-card">
                        <div style="font-weight:700;color:#3d2b1f;margin-bottom:0.3rem;">💧 Water Sensitivity</div>
                        <p style="color:#5c4a35;margin:0;">{info['water_sensitivity']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col_b:
                    st.markdown(f"""
                    <div class="soil-card">
                        <div style="font-weight:700;color:#3d2b1f;margin-bottom:0.3rem;">⚡ Settlement Risk</div>
                        <p style="color:#5c4a35;margin:0;">{info['settlement_risk']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Probability chart
                fig_prob = plot_probability_chart(prob_dict)
                st.pyplot(fig_prob)
                plt.close()

                # Radar chart
                col_rad1, col_rad2 = st.columns([1, 1])
                with col_rad1:
                    fig_rad = plot_risk_radar(pred_label)
                    st.pyplot(fig_rad)
                    plt.close()
                with col_rad2:
                    st.markdown(f"""
                    <div class="soil-card" style="height:100%;display:flex;flex-direction:column;justify-content:center;">
                        <div style="font-weight:700;color:#3d2b1f;margin-bottom:0.5rem;">🏢 Suitable Uses</div>
                        <p style="color:#5c4a35;margin:0;line-height:1.6;">{info['uses']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Log result
                st.session_state.results.append({
                    "Sample": name,
                    "Predicted Soil": pred_label,
                    "Confidence": f"{confidence:.1f}%",
                    "Rating": info["construction_rating"],
                    "Risk": info["risk"],
                    "Bearing Capacity": info["bearing_capacity"],
                })

        # Download results
        if st.session_state.results:
            df_results = pd.DataFrame(st.session_state.results).drop_duplicates()
            csv = df_results.to_csv(index=False)
            st.download_button(
                "📥 Download Analysis Report (CSV)",
                data=csv,
                file_name="soil_analysis_report.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ─── Tab 2: Soil Database ─────────────────────────────────────────────────────

with tab2:
    st.markdown("## 📚 Soil Type Reference Database")
    st.markdown("*Comprehensive guide to all 6 soil classifications used by SoilSense AI*")

    for soil_name, info in SOIL_TYPES.items():
        with st.expander(f"🟤 {soil_name} — {info['construction_rating']} | Risk: {info['risk']}"):
            col1, col2, col3 = st.columns([2, 1, 1])

            with col1:
                st.markdown(f"**Description:** {info['description']}")
                st.markdown(f"**Recommendation:** {info['recommendation']}")
                st.markdown(f"**Suitable Uses:** {info['uses']}")

            with col2:
                risk_color = get_risk_color(info["risk"])
                st.markdown(f"""
                <div style="text-align:center;">
                    <div style="font-size:0.8rem;color:#5c4a35;">Bearing Capacity</div>
                    <div style="font-size:1.5rem;font-weight:700;color:#3d2b1f;">{info['bearing_capacity']}</div>
                    <hr>
                    <div style="font-size:0.8rem;color:#5c4a35;">Construction Rating</div>
                    <div style="font-size:1.2rem;font-weight:700;color:#3d2b1f;">{info['construction_rating']}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div style="text-align:center;">
                    <div style="font-size:0.8rem;color:#5c4a35;">Risk Level</div>
                    <div style="font-size:1.2rem;font-weight:700;color:{risk_color};">{info['risk']}</div>
                    <hr>
                    <div style="font-size:0.8rem;color:#5c4a35;">Water Sensitivity</div>
                    <div style="font-size:1rem;font-weight:600;color:#3d2b1f;">{info['water_sensitivity']}</div>
                    <hr>
                    <div style="font-size:0.8rem;color:#5c4a35;">Settlement Risk</div>
                    <div style="font-size:1rem;font-weight:600;color:#3d2b1f;">{info['settlement_risk']}</div>
                </div>
                """, unsafe_allow_html=True)

            # Radar chart
            fig_r = plot_risk_radar(soil_name)
            st.pyplot(fig_r)
            plt.close()

        # Show synthetic example image
        demo_img = generate_synthetic_soil_image(soil_name, seed=7)
        st.image(demo_img, caption=f"Synthetic {soil_name} sample", width=200)


# ─── Tab 3: Comparison ────────────────────────────────────────────────────────

with tab3:
    st.markdown("## 📈 Soil Type Comparison")

    fig_comp = plot_soil_comparison()
    st.pyplot(fig_comp)
    plt.close()

    st.divider()

    # Summary table
    st.markdown("### 📋 Quick Reference Table")
    table_data = []
    for name, info in SOIL_TYPES.items():
        table_data.append({
            "Soil Type": name,
            "Construction Rating": info["construction_rating"],
            "Bearing Capacity": info["bearing_capacity"],
            "Risk Level": info["risk"],
            "Water Sensitivity": info["water_sensitivity"],
            "Settlement Risk": info["settlement_risk"],
        })

    df_table = pd.DataFrame(table_data)
    st.dataframe(df_table, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### 🎨 Soil Color Reference")
    cols = st.columns(6)
    for i, (name, info) in enumerate(SOIL_TYPES.items()):
        with cols[i]:
            st.markdown(f"""
            <div style="background:{info['color']};height:80px;border-radius:10px;
                        border:2px solid #8b5e3c;margin-bottom:0.5rem;"></div>
            <div style="font-size:0.8rem;font-weight:600;color:#3d2b1f;text-align:center;">
                {name.replace(' Soil','')}
            </div>
            """, unsafe_allow_html=True)


# ─── Tab 4: How It Works ──────────────────────────────────────────────────────

with tab4:
    st.markdown("## ⚙️ How SoilSense AI Works")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🔬 Feature Extraction Pipeline

        **1. Color Features**
        - RGB, HSV, and LAB color space analysis
        - 16-bin color histograms per channel
        - Mean, std, and percentile statistics

        **2. Texture Features**
        - Sobel edge detection (gradient magnitude)
        - Laplacian for edge sharpness
        - Local Binary Pattern (LBP) approximation
        - Variance and contrast measures

        **3. Statistical Features**
        - Skewness and kurtosis
        - Shannon entropy
        - Contrast range
        - Median and percentile values

        **Total Features: ~100+ per image**
        """)

    with col2:
        st.markdown("""
        ### 🤖 Machine Learning Models

        **Random Forest Classifier**
        - 200 decision trees
        - Max depth: 15
        - Handles non-linear patterns
        - Robust to outliers

        **Gradient Boosting Classifier**
        - 100 estimators
        - Boosting for hard samples
        - High precision on edge cases

        **Pipeline:**
        - StandardScaler normalization
        - Best model auto-selected by accuracy
        - Cross-validated on synthetic dataset

        **Training Data:**
        - 150 synthetic samples per class
        - 6 soil classes = 900 total samples
        - Augmented with noise + texture variation
        """)

    st.divider()

    st.markdown("### 📐 Soil Classification Criteria")
    st.markdown("""
    | Property | Clay | Sandy | Loamy | Silty | Gravel | Peaty |
    |---|---|---|---|---|---|---|
    | Particle Size | < 0.002mm | 0.05–2mm | Mixed | 0.002–0.05mm | 2–64mm | Organic |
    | Plasticity | High | None | Moderate | Low–Med | None | High |
    | Drainage | Poor | Excellent | Good | Moderate | Excellent | Poor |
    | Compressibility | High | Low | Low | Moderate | Very Low | Very High |
    """)
