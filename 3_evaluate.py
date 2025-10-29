"""Load saved model and evaluate with test split (same split seed as training).
"""
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

data_file = os.path.join(os.path.dirname(__file__), "..", "data", "bikeshare_maintenance.csv")
data_file = os.path.normpath(data_file)
df = pd.read_csv(data_file)

X = df[['distance_km', 'avg_speed_kmh', 'vibration', 'battery_level', 'temp_c', 'humidity', 'days_since_maint', 'usage_count']]
y = df['needs_maintenance']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = joblib.load(os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl"))
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None

print("Classification report:")
print(classification_report(y_test, pred))
if proba is not None:
    print("ROC AUC:", roc_auc_score(y_test, proba))