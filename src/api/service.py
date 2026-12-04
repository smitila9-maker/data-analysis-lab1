import json
import joblib
import pandas as pd
import numpy as np
import logging

from src.api import config

logger = logging.getLogger(__name__)

# Глобальные переменные для хранения загруженных данных
_model = None
_features_df = None
_importance = None


def load():
    """Загружает модель, витрину и важность признаков при старте сервера."""
    global _model, _features_df, _importance

    logger.info("Загрузка данных сервиса...")

    # 1. Загружаем витрину (нужна для статистики и агрегатов)
    try:
        _features_df = pd.read_parquet(config.FEATURES_PATH)
        logger.info(f"Витрина загружена. Строк: {len(_features_df)}")
    except Exception as e:
        logger.error(f"Ошибка загрузки витрины: {e}")
        _features_df = None

    # 2. Загружаем модель (если файла нет, сервис не падает, а просто пишет в лог)
    try:
        _model = joblib.load(config.MODEL_PATH)
        logger.info("Модель загружена успешно.")
    except Exception as e:
        logger.warning(f"Модель не загружена (файл не найден или ошибка): {e}")
        _model = None

    # 3. Загружаем важность признаков
    try:
        with open(config.IMPORTANCE_PATH, "r", encoding="utf-8") as f:
            _importance = json.load(f)
        logger.info("Важность признаков загружена.")
    except Exception as e:
        logger.warning(f"Важность признаков не загружена: {e}")
        _importance = {}


def model_ready() -> bool:
    """Проверяет, загружена ли модель."""
    return _model is not None


def health():
    """Возвращает статус сервиса."""
    return {
        "status": "ok",
        "model_loaded": model_ready(),
        "rows_count": len(_features_df) if _features_df is not None else 0,
        "version": "1.0",
    }


def predict(item_data: dict):
    """Делает предсказание на основе 7 входных полей."""
    if not model_ready():
        raise RuntimeError("Модель не загружена")

    import pandas as pd

    # В окне пользователь вводит 7 полей. Модель ждет 7 колонок.
    input_df = pd.DataFrame(
        [
            {
                "origin_freq": 0.05,  # Заглушка (средняя частота)
                "typecode_freq": 0.10,  # Заглушка
                "month": item_data["month"],
                "day_of_week": item_data["day_of_week"],
                "callsign_len": item_data["callsign_len"],
                "latitude_1": item_data["latitude_1"],
                "longitude_1": item_data["longitude_1"],
            }
        ]
    )

    # Делаем предсказание
    pred = float(_model.predict(input_df)[0])
    return {"prediction": pred, "model_version": "light_v1"}


def get_group_stats(group_name: str):
    """Статистика по группе (аэропорту)."""
    if _features_df is None:
        raise ValueError("Витрина не загружена")

    # Так как в витрине нет колонки origin, мы возвращаем общую статистику
    # (для демонстрации работы метода)
    return {
        "group": group_name,
        "count": len(_features_df),
        "median_target": float(_features_df["target"].median())
        if "target" in _features_df
        else 0.0,
        "mean_target": float(_features_df["target"].mean())
        if "target" in _features_df
        else 0.0,
        "missing_share": 0.0,
    }


def get_top_features(limit: int = 10):
    """Возвращает топ признаков из файла важности."""
    if not _importance:
        return []

    # Сортируем по убыванию важности
    sorted_imp = sorted(_importance.items(), key=lambda x: x[1], reverse=True)
    return [{"feature": k, "importance": v} for k, v in sorted_imp[:limit]]
