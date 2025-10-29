# Predictive Maintenance for Public Bike-Sharing Systems

**Project structure**  
- `data/` - contains synthetic sample dataset `bikeshare_maintenance.csv`
- `src/0_generate_data.py` - generate synthetic dataset (already included)
- `src/1_eda.py` - exploratory data analysis script
- `src/2_train_model.py` - training script (produces `models/model.pkl`)
- `src/3_evaluate.py` - evaluation script
- `app/predict_api.py` - simple Flask REST API for predictions
- `requirements.txt` - Python dependencies
- `.vscode/launch.json` - VS Code run configuration
- `LICENSE` - MIT

## Quick start (in your local machine / VS Code)
1. Clone/unzip project.
2. Create & activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   .\.venv\Scripts\activate  # Windows (PowerShell)
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Generate synthetic data (already created in `data/` but you can re-generate):
   ```bash
   python src/0_generate_data.py
   ```
5. Explore data:
   ```bash
   python src/1_eda.py
   ```
6. Train model:
   ```bash
   python src/2_train_model.py
   ```
   This will create `models/model.pkl`.
7. Evaluate:
   ```bash
   python src/3_evaluate.py
   ```
8. Run API server (after training/model exists):
   ```bash
   python app/predict_api.py
   ```
   The API exposes `/predict` which accepts JSON features and returns a predicted maintenance need (0/1) and probability.

## Notes
- The dataset included is synthetic and intended for demonstration and learning.
- Replace with real bikeshare telemetry and maintenance logs for production use.
- Scripts are documented with comments; adapt features, models, and hyperparameters as needed.