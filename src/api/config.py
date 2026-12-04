import os

FEATURES_PATH = os.getenv("FEATURES_PATH", "data/processed/features.parquet")
MODEL_PATH = os.getenv("MODEL_PATH", "models/light_regressor.joblib")  # <-- НОВЫЙ ПУТЬ
IMPORTANCE_PATH = os.getenv("IMPORTANCE_PATH", "models/importance.json")
