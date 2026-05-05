"""
Soil Feature Extraction and ML Model Module
Extracts color, texture, and statistical features from soil images
"""

import numpy as np
import cv2
from PIL import Image
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')


# ─── Soil Type Definitions ───────────────────────────────────────────────────

SOIL_TYPES = {
    "Clay Soil": {
        "description": "High plasticity soil with fine particles. Poor drainage.",
        "construction_rating": "Poor",
        "bearing_capacity": "50–100 kPa",
        "recommendation": "Requires deep foundations (piles). Add lime stabilization or geotextile reinforcement. Avoid heavy loads.",
        "color": "#C4A882",
        "risk": "High",
        "uses": "Not ideal for direct construction. Suitable with improvement techniques.",
        "water_sensitivity": "Very High",
        "settlement_risk": "High",
    },
    "Sandy Soil": {
        "description": "Coarse-grained, free-draining soil with low cohesion.",
        "construction_rating": "Moderate",
        "bearing_capacity": "100–200 kPa",
        "recommendation": "Suitable for light structures. Compact thoroughly. Use spread footings. Avoid near water tables.",
        "color": "#D4B896",
        "risk": "Medium",
        "uses": "Good for drainage layers, road base. Lightweight buildings.",
        "water_sensitivity": "Low",
        "settlement_risk": "Medium",
    },
    "Loamy Soil": {
        "description": "Balanced mix of sand, silt, and clay. Good structure.",
        "construction_rating": "Good",
        "bearing_capacity": "150–250 kPa",
        "recommendation": "Good foundation soil. Standard strip or raft foundations work well. Minimal improvement needed.",
        "color": "#8B6914",
        "risk": "Low",
        "uses": "Excellent for most construction types including residential and commercial.",
        "water_sensitivity": "Moderate",
        "settlement_risk": "Low",
    },
    "Silty Soil": {
        "description": "Fine-grained soil, prone to frost heave and erosion.",
        "construction_rating": "Fair",
        "bearing_capacity": "75–150 kPa",
        "recommendation": "Stabilize with cement or lime. Use drainage systems. Avoid saturation. Pad foundations recommended.",
        "color": "#B8A898",
        "risk": "Medium-High",
        "uses": "Suitable with improvements. Common in river valleys.",
        "water_sensitivity": "High",
        "settlement_risk": "Medium-High",
    },
    "Gravel Soil": {
        "description": "Coarse, well-draining material with high bearing capacity.",
        "construction_rating": "Excellent",
        "bearing_capacity": "200–600 kPa",
        "recommendation": "Ideal for construction. Shallow foundations sufficient. Excellent for heavy structures.",
        "color": "#9E9E8E",
        "risk": "Very Low",
        "uses": "Heavy structures, bridges, highways, multi-story buildings.",
        "water_sensitivity": "Very Low",
        "settlement_risk": "Very Low",
    },
    "Peaty Soil": {
        "description": "Organic-rich, highly compressible. Very poor for construction.",
        "construction_rating": "Very Poor",
        "bearing_capacity": "< 50 kPa",
        "recommendation": "Avoid construction if possible. Excavate and replace with engineered fill. Pile foundations to bedrock required.",
        "color": "#3D2B1F",
        "risk": "Very High",
        "uses": "Not suitable for construction without major remediation.",
        "water_sensitivity": "Extremely High",
        "settlement_risk": "Very High",
    },
}


# ─── Feature Extraction ───────────────────────────────────────────────────────

def extract_color_features(img_array):
    """Extract color histogram and mean/std features from RGB and HSV."""
    rgb = img_array
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)

    features = []

    for channel_img in [rgb, hsv, lab]:
        for i in range(3):
            ch = channel_img[:, :, i]
            features.extend([
                np.mean(ch),
                np.std(ch),
                np.percentile(ch, 25),
                np.percentile(ch, 75),
            ])

    # Color histograms
    for i in range(3):
        hist = np.histogram(rgb[:, :, i], bins=16, range=(0, 256))[0]
        hist = hist / (hist.sum() + 1e-8)
        features.extend(hist.tolist())

    return features


def extract_texture_features(img_array):
    """Extract texture features using gradient and statistical measures."""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.uint8)

    # Gradient features
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)

    # Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    features = []
    for arr in [magnitude, laplacian, gray]:
        features.extend([
            np.mean(arr),
            np.std(arr),
            np.var(arr),
            np.percentile(arr, 10),
            np.percentile(arr, 90),
        ])

    # Local Binary Pattern approximation
    rows, cols = gray.shape
    lbp_values = []
    for r in range(1, min(rows - 1, 50)):
        for c in range(1, min(cols - 1, 50)):
            center = gray[r, c]
            neighbors = [
                gray[r-1, c-1], gray[r-1, c], gray[r-1, c+1],
                gray[r, c+1], gray[r+1, c+1], gray[r+1, c],
                gray[r+1, c-1], gray[r, c-1]
            ]
            lbp = sum([(n >= center) * (2**i) for i, n in enumerate(neighbors)])
            lbp_values.append(lbp)

    lbp_arr = np.array(lbp_values)
    features.extend([np.mean(lbp_arr), np.std(lbp_arr)])

    return features


def extract_statistical_features(img_array):
    """Extract statistical moments and other global features."""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(float)
    flat = gray.flatten()

    mean = np.mean(flat)
    std = np.std(flat)
    skewness = np.mean(((flat - mean) / (std + 1e-8)) ** 3)
    kurtosis = np.mean(((flat - mean) / (std + 1e-8)) ** 4) - 3

    # Entropy
    hist = np.histogram(flat, bins=256, range=(0, 256))[0]
    hist_norm = hist / (hist.sum() + 1e-8)
    entropy = -np.sum(hist_norm * np.log2(hist_norm + 1e-8))

    # Contrast
    contrast = np.max(flat) - np.min(flat)

    return [mean, std, skewness, kurtosis, entropy, contrast,
            np.median(flat), np.percentile(flat, 5), np.percentile(flat, 95)]


def extract_all_features(pil_image):
    """Combine all features from a PIL Image."""
    img = pil_image.convert("RGB").resize((128, 128))
    img_array = np.array(img)

    color_feats = extract_color_features(img_array)
    texture_feats = extract_texture_features(img_array)
    stat_feats = extract_statistical_features(img_array)

    return np.array(color_feats + texture_feats + stat_feats)


# ─── Synthetic Data Generation ────────────────────────────────────────────────

def generate_synthetic_soil_image(soil_type, seed=None):
    """Generate a synthetic soil-like image for training."""
    if seed is not None:
        np.random.seed(seed)

    soil_profiles = {
        "Clay Soil":    {"base": [180, 140, 110], "noise": 20, "texture": 0.3},
        "Sandy Soil":   {"base": [210, 180, 140], "noise": 35, "texture": 0.6},
        "Loamy Soil":   {"base": [130, 100, 70],  "noise": 25, "texture": 0.5},
        "Silty Soil":   {"base": [190, 175, 160], "noise": 15, "texture": 0.2},
        "Gravel Soil":  {"base": [150, 145, 135], "noise": 45, "texture": 0.8},
        "Peaty Soil":   {"base": [60, 40, 30],    "noise": 18, "texture": 0.4},
    }

    profile = soil_profiles[soil_type]
    base = profile["base"]
    noise_level = profile["noise"]
    texture = profile["texture"]

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    for c in range(3):
        channel = np.full((128, 128), base[c], dtype=float)
        channel += np.random.normal(0, noise_level, (128, 128))
        if texture > 0.5:
            # Add grain/speckle for sandy/gravel
            speckles = np.random.choice([0, 1], (128, 128), p=[1 - texture, texture])
            channel += speckles * np.random.normal(0, noise_level * 2, (128, 128))
        channel = np.clip(channel, 0, 255).astype(np.uint8)
        img[:, :, c] = channel

    return Image.fromarray(img)


def build_training_dataset(n_per_class=150):
    """Build synthetic training dataset."""
    X, y = [], []
    soil_names = list(SOIL_TYPES.keys())

    for soil in soil_names:
        for i in range(n_per_class):
            img = generate_synthetic_soil_image(soil, seed=i * 100 + soil_names.index(soil))
            feats = extract_all_features(img)
            X.append(feats)
            y.append(soil)

    return np.array(X), np.array(y)


# ─── Model Training ───────────────────────────────────────────────────────────

def train_model(model_path="models/soil_model.pkl"):
    """Train and save the soil classification model."""
    print("🌱 Generating training data...")
    X, y = build_training_dataset(n_per_class=150)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test_s))

    gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    gb.fit(X_train_s, y_train)
    gb_acc = accuracy_score(y_test, gb.predict(X_test_s))

    best_model = rf if rf_acc >= gb_acc else gb
    best_acc = max(rf_acc, gb_acc)

    model_bundle = {
        "model": best_model,
        "scaler": scaler,
        "label_encoder": le,
        "accuracy": best_acc,
        "feature_importances": getattr(best_model, 'feature_importances_', None),
        "model_type": type(best_model).__name__,
        "n_classes": len(le.classes_),
        "classes": list(le.classes_),
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model_bundle, model_path)
    print(f"✅ Model saved. Accuracy: {best_acc:.2%}")
    return model_bundle


def load_model(model_path="models/soil_model.pkl"):
    """Load the saved model bundle."""
    if not os.path.exists(model_path):
        return train_model(model_path)
    return joblib.load(model_path)


def predict_soil(pil_image, model_bundle):
    """Predict soil type and return probabilities."""
    feats = extract_all_features(pil_image).reshape(1, -1)
    feats_scaled = model_bundle["scaler"].transform(feats)

    model = model_bundle["model"]
    le = model_bundle["label_encoder"]

    pred_enc = model.predict(feats_scaled)[0]
    pred_label = le.inverse_transform([pred_enc])[0]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feats_scaled)[0]
        prob_dict = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs)}
    else:
        prob_dict = {pred_label: 1.0}

    return pred_label, prob_dict
