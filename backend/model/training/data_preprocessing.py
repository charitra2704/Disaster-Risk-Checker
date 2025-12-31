import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import joblib
import os

# Ensure models directory exists
os.makedirs('models', exist_ok=True)

# ------------------- Load dataset -------------------
df = pd.read_csv('../data/urban_flood.csv')

# Drop rows with missing critical features
df = df.dropna(subset=[
    'latitude', 'longitude', 'elevation_m', 'drainage_density_km_per_km2',
    'storm_drain_proximity_m', 'historical_rainfall_intensity_mm_hr', 'risk_labels'
])

# ------------------- Duplicate rare classes -------------------
counts = df['risk_labels'].value_counts()
for label, count in counts.items():
    if count <= 5:  # threshold for rarity (tunable)
        needed = 6 - count  # duplicate until at least 6 samples
        rare_rows = df[df['risk_labels'] == label]
        df = pd.concat([df, rare_rows.sample(needed, replace=True)], ignore_index=True)

# ------------------- Encode target -------------------
le = LabelEncoder()
y_encoded = le.fit_transform(df['risk_labels'])
num_classes = len(le.classes_)

# ------------------- Features -------------------
X = df[['latitude', 'longitude', 'elevation_m', 'drainage_density_km_per_km2',
        'storm_drain_proximity_m', 'historical_rainfall_intensity_mm_hr']].values
y = y_encoded

# ------------------- Feature Scaling -------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------- Train/Test Split -------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ------------------- Class Weights for DL -------------------
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_dict = dict(enumerate(class_weights))

# ------------------- Save Scaler and Encoder -------------------
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le, 'models/label_encoder.pkl')

# ------------------- Info -------------------
print(f"Preprocessing done. Number of classes: {num_classes}")
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"Class distribution after duplication:\n{pd.Series(y_train).value_counts()}")
