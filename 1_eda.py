"""Exploratory Data Analysis for the bikeshare dataset.
Generates basic statistics and simple plots (saved to data/plots/).
Run after generating or placing dataset at data/bikeshare_maintenance.csv
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

data_file = os.path.join(os.path.dirname(__file__), "..", "data", "bikeshare_maintenance.csv")
data_file = os.path.normpath(data_file)
df = pd.read_csv(data_file, parse_dates=["date"])
print("Dataset loaded:", df.shape)
print(df.describe())

out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "plots")
os.makedirs(out_dir, exist_ok=True)

# Plot distribution of target
plt.figure()
df['needs_maintenance'].value_counts().plot(kind='bar')
plt.title('Needs maintenance distribution')
plt.savefig(os.path.join(out_dir, 'target_distribution.png'))
plt.close()

# Some feature histograms
for col in ['distance_km', 'avg_speed_kmh', 'vibration', 'battery_level', 'days_since_maint']:
    plt.figure()
    df[col].hist(bins=30)
    plt.title(f'Distribution: {col}')
    plt.savefig(os.path.join(out_dir, f'{col}_hist.png'))
    plt.close()

print(f"Plots saved to {out_dir}")