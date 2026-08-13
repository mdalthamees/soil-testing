# 🌍 SoilSense AI — Soil Prediction for Construction

A complete ML-powered web application that classifies soil types from images and provides geotechnical construction recommendations.

---

## 🚀 Features

- **Upload soil images** (JPG, PNG, BMP, WebP)
- **AI classification** into 6 soil types using Random Forest + Gradient Boosting
- **Color, texture & statistical feature extraction** using OpenCV
- **Construction ratings & bearing capacity** estimates
- **Probability charts & radar plots** for visual insights
- **Soil database** with engineering properties
- **CSV report download**
- **Demo mode** with synthetic samples

---

## 🏗️ Soil Types Classified

| Soil | Rating | Bearing Capacity |
|------|--------|-----------------|
| Clay | Poor | 50–100 kPa |
| Sandy | Moderate | 100–200 kPa |
| Loamy | Good | 150–250 kPa |
| Silty | Fair | 75–150 kPa |
| Gravel | Excellent | 200–600 kPa |
| Peaty | Very Poor | < 50 kPa |

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

## ▶️ Run

```bash
streamlit run app.py
```

---

## 🗂️ Project Structure

```
soil_prediction/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md
│
├── utils/
│   ├── __init__.py
│   └── soil_ml.py          # Feature extraction + ML model
│
└── models/
    └── soil_model.pkl      # Saved model (auto-generated)
```

---

## 🔬 ML Pipeline

1. **Feature Extraction**
   - Color: RGB, HSV, LAB histograms + statistics (~60 features)
   - Texture: Sobel, Laplacian, LBP approximation (~17 features)
   - Statistical: Skewness, Kurtosis, Entropy (~9 features)

2. **Model Training**
   - 150 synthetic samples per class (900 total)
   - StandardScaler normalization
   - Random Forest (200 trees) + Gradient Boosting (100 estimators)
   - Best model auto-selected by test accuracy

3. **Inference**
   - Upload image → extract features → scale → predict → probabilities

---

## 📌 Notes

- The model trains on synthetic soil images generated programmatically.
- For production use, replace with a real labeled soil image dataset.
- Image quality affects prediction accuracy — use clear, well-lit soil photos.
