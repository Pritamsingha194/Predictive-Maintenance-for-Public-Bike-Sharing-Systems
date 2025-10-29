"""Train a simple RandomForest model for maintenance prediction.
Saves model to models/model.pkl
"""
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

data_file = os.path.join(os.path.dirname(__file__), "..", "data", "bikeshare_maintenance.csv")
data_file = os.path.normpath(data_file)
df = pd.read_csv(data_file)

# feature engineering - basic
X = df[['distance_km', 'avg_speed_kmh', 'vibration', 'battery_level', 'temp_c', 'humidity', 'days_since_maint', 'usage_count']]
y = df['needs_maintenance']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(classification_report(y_test, pred))

# save model
out_dir = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(out_dir, exist_ok=True)
joblib.dump(model, os.path.join(out_dir, "model.pkl"))
print("Model saved to models/model.pkl")