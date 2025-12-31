import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    BaggingClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, RandomForestClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib
import os

# Ensure models directory exists
os.makedirs('models/ml', exist_ok=True)

# ------------------- Load dataset -------------------
df = pd.read_csv('../data/urban_flood.csv')
df = df.dropna(subset=[
    'latitude', 'longitude', 'elevation_m', 'drainage_density_km_per_km2',
    'storm_drain_proximity_m', 'historical_rainfall_intensity_mm_hr', 'risk_labels'
])

# Replace rare classes with 'Other'
counts = df['risk_labels'].value_counts()
rare_labels = counts[counts == 1].index
df['risk_labels'] = df['risk_labels'].replace(rare_labels, 'Other')

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(df['risk_labels'])
num_classes = len(le.classes_)

X = df[['latitude', 'longitude', 'elevation_m', 'drainage_density_km_per_km2',
        'storm_drain_proximity_m', 'historical_rainfall_intensity_mm_hr']].values
y = y_encoded

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE with k_neighbors=1 to prevent errors on small sample classes
smote = SMOTE(random_state=42, k_neighbors=1)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ------------------- Define Base Models -------------------
log_reg = LogisticRegression(max_iter=1000, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
svc = SVC(probability=True, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)

# Bagging with LogisticRegression (as before)
bagging_model = BaggingClassifier(
    estimator=log_reg,
    n_estimators=10,
    random_state=42
)

# Bagging with RandomForest (new variant)
bagging_rf = BaggingClassifier(
    estimator=rf,
    n_estimators=10,
    random_state=42
)

# Boosting
boosting_model = GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
)

# Voting
voting_model = VotingClassifier(
    estimators=[
        ('logreg', log_reg),
        ('rf', rf),
        ('svc', svc)
    ],
    voting='soft'
)

# Stacking
stacking_model = StackingClassifier(
    estimators=[
        ('logreg', log_reg),
        ('rf', rf),
        ('svc', svc),
        ('knn', knn)
    ],
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    passthrough=True
)

# Combine models as before
bagging_boosting = VotingClassifier(
    estimators=[
        ('bagging', bagging_model),
        ('boosting', boosting_model)
    ],
    voting='soft'
)

bagging_voting = VotingClassifier(
    estimators=[
        ('bagging', bagging_model),
        ('vote', voting_model)
    ],
    voting='soft'
)

boosting_voting = VotingClassifier(
    estimators=[
        ('boosting', boosting_model),
        ('vote', voting_model)
    ],
    voting='soft'
)

bag_boost_vote = VotingClassifier(
    estimators=[
        ('bagging', bagging_model),
        ('boosting', boosting_model),
        ('vote', voting_model)
    ],
    voting='soft'
)

# ------------------- Model Dictionary -------------------
ml_models = {
    'bagging_logreg': bagging_model,
    'bagging_rf': bagging_rf,
    'boosting': boosting_model,
    'voting': voting_model,
    'stacking': stacking_model,
    'bagging_boosting': bagging_boosting,
    'bagging_voting': bagging_voting,
    'boosting_voting': boosting_voting,
    'bag_boost_vote': bag_boost_vote
}

# ------------------- Train and evaluate -------------------
labels = np.arange(num_classes)  # All class indices

for name, model in ml_models.items():
    print(f"\nTraining {name} model...")
    model.fit(X_train_bal, y_train_bal)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    
    print(f"{name} Classification Report:")
    print(classification_report(
        y_test, preds,
        labels=labels,
        target_names=le.classes_,
        zero_division=0
    ))
    
    # Save model
    joblib.dump(model, f"models/ml/{name}_model.pkl")

# Save preprocessing objects
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le, 'models/label_encoder.pkl')

print("\nAll ML models (including stacking) trained and saved successfully!")
