import pytest
import pandas as pd
import numpy as np
import joblib
import json
import os
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

@pytest.fixture(scope="session")
def api_env(tmp_path_factory):
    """Создает временные файлы (витрину, модель, важность) для тестов."""
    temp_dir = tmp_path_factory.mktemp("test_data")
    
    # 1. Создаем маленькую витрину (100 строк)
    np.random.seed(42)
    df = pd.DataFrame({
        'origin_freq': np.random.rand(100),
        'typecode_freq': np.random.rand(100),
        'month': np.random.randint(1, 13, 100),
        'day_of_week': np.random.randint(0, 7, 100),
        'callsign_len': np.random.randint(3, 8, 100),
        'latitude_1': np.random.uniform(-90, 90, 100),
        'longitude_1': np.random.uniform(-180, 180, 100),
        'target': np.random.uniform(0, 1000, 100)
    })
    features_path = temp_dir / "features.parquet"
    df.to_parquet(features_path)
    
    # 2. Обучаем маленькую модель (линейную)
    X = df.drop(columns=['target'])
    y = df['target']
    model = LinearRegression()
    model.fit(X, y)
    
    model_path = temp_dir / "regressor.joblib"
    joblib.dump(model, model_path)
    
    # 3. Создаем файл важности
    importance_path = temp_dir / "importance.json"
    with open(importance_path, 'w') as f:
        json.dump({"month": 0.5, "latitude_1": 0.3}, f)
        
    # 4. Устанавливаем переменные окружения для тестов
    os.environ["FEATURES_PATH"] = str(features_path)
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ["IMPORTANCE_PATH"] = str(importance_path)
    
    return temp_dir