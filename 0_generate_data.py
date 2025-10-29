"""Generate a synthetic dataset for bike-sharing predictive maintenance.

Output: data/bikeshare_maintenance.csv
"""
import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
out_dir = os.path.normpath(out_dir)
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, "bikeshare_maintenance.csv")

random.seed(42)
np.random.seed(42)
n_bikes = 150
n_days = 180

rows = []
start = datetime(2024, 1, 1)
for bike_id in range(1, n_bikes + 1):
    last_maint = np.random.randint(0, 60)
    for day in range(n_days):
        d = start + timedelta(days=day)
        usage_count = int(max(0, np.random.poisson(8)))
        # telemetry-like features
        distance = max(0.0, random.gauss(12, 6))  # km
        avg_speed = max(3.0, random.gauss(15, 4))  # km/h
        vibration = abs(random.gauss(0.5, 0.2)) + (0.02 * last_maint)
        battery_level = max(2, 100 - (day - last_maint) * random.uniform(0.1, 0.6))
        temp = random.uniform(5, 35)
        humidity = random.uniform(20, 90)
        days_since_maint = day - last_maint
        # simple rule to create a target (needs maintenance)
        needs_maintenance = 1 if (vibration > 1.0 or battery_level < 15 or days_since_maint > 45) else 0
        rows.append({
            "bike_id": bike_id,
            "date": d.strftime("%Y-%m-%d"),
            "distance_km": round(distance,2),
            "avg_speed_kmh": round(avg_speed,2),
            "vibration": round(vibration,3),
            "battery_level": round(battery_level,1),
            "temp_c": round(temp,1),
            "humidity": round(humidity,1),
            "days_since_maint": int(days_since_maint),
            "usage_count": usage_count,
            "needs_maintenance": int(needs_maintenance)
        })
        # occasionally reset last maintenance
        if random.random() < 0.01:
            last_maint = day

df = pd.DataFrame(rows)
df.to_csv(out_file, index=False)
print(f"Synthetic dataset created at: {out_file} (rows={len(df)})")