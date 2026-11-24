import pandas as pd
import numpy as np
import json
import os
import joblib
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_absolute_error, f1_score
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor


def train_regression(df, feature_cols, target_col="altitude_1"):
    """Обучает регрессию: Baseline, Линейная, Дерево."""
    # Подготовка данных
    X = df[feature_cols].fillna(0)  # Простое заполнение пропусков нулями
    y = df[target_col].fillna(0)

    # Разделение на train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    # 1. Baseline (среднее значение)
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    results["Baseline"] = {
        "cv": cross_val_score(
            baseline, X_train, y_train, cv=3, scoring="neg_mean_absolute_error"
        ).mean()
        * -1,
        "test": mean_absolute_error(y_test, baseline.predict(X_test)),
    }

    # 2. Линейная регрессия (в Pipeline со StandardScaler)
    linear = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    linear.fit(X_train, y_train)
    results["Линейная"] = {
        "cv": cross_val_score(
            linear, X_train, y_train, cv=3, scoring="neg_mean_absolute_error"
        ).mean()
        * -1,
        "test": mean_absolute_error(y_test, linear.predict(X_test)),
    }

    # 3. Дерево решений
    tree = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", DecisionTreeRegressor(max_depth=5, random_state=42)),
        ]
    )
    tree.fit(X_train, y_train)
    results["Дерево"] = {
        "cv": cross_val_score(
            tree, X_train, y_train, cv=3, scoring="neg_mean_absolute_error"
        ).mean()
        * -1,
        "test": mean_absolute_error(y_test, tree.predict(X_test)),
    }

    return results


def train_classification(df, feature_cols, target_col="altitude_1"):
    """Обучает классификацию (высокий рейс или нет)."""
    # Создаем бинарную цель: 1 - если высота > 1000, иначе 0
    df = df.copy()
    df["is_high"] = (df[target_col] > 1000).astype(int)

    X = df[feature_cols].fillna(0)
    y = df["is_high"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    # 1. Baseline (самый частый класс)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    results["Baseline"] = {
        "cv": cross_val_score(
            baseline, X_train, y_train, cv=3, scoring="f1_macro"
        ).mean(),
        "test": f1_score(y_test, baseline.predict(X_test), average="macro"),
    }

    # 2. Логистическая регрессия
    linear = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    linear.fit(X_train, y_train)
    results["Линейная"] = {
        "cv": cross_val_score(
            linear, X_train, y_train, cv=3, scoring="f1_macro"
        ).mean(),
        "test": f1_score(y_test, linear.predict(X_test), average="macro"),
    }

    # 3. Дерево решений
    tree = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]
    )
    tree.fit(X_train, y_train)
    results["Дерево"] = {
        "cv": cross_val_score(tree, X_train, y_train, cv=3, scoring="f1_macro").mean(),
        "test": f1_score(y_test, tree.predict(X_test), average="macro"),
    }

    return results


def plot_overfitting(X_train, y_train, X_test, y_test):
    """Обучает деревья разной глубины и строит кривые обучения."""
    depths = [1, 2, 4, 8, 16, None]
    train_mae = []
    test_mae = []

    print("Обучение деревьев разной глубины...")
    for depth in depths:
        # Создаем и обучаем дерево
        tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
        tree.fit(X_train, y_train)

        # Считаем MAE на train и test
        tr_mae = mean_absolute_error(y_train, tree.predict(X_train))
        te_mae = mean_absolute_error(y_test, tree.predict(X_test))

        train_mae.append(tr_mae)
        test_mae.append(te_mae)
        print(f"Глубина {depth}: Train MAE = {tr_mae:.2f}, Test MAE = {te_mae:.2f}")

    # Строим график
    fig, ax = plt.subplots(figsize=(10, 6))
    x_labels = [str(d) if d else "Без огр." for d in depths]

    ax.plot(x_labels, train_mae, marker="o", label="Обучающая часть", color="blue")
    ax.plot(x_labels, test_mae, marker="s", label="Тестовая часть", color="red")

    ax.set_xlabel("Глубина дерева")
    ax.set_ylabel("MAE (ошибка)")
    ax.set_title("Переобучение дерева решений")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("../plots/18_overfitting.png", dpi=150)
    plt.show()

    return depths, train_mae, test_mae


def save_models_and_importance(
    X_train, y_train, X_test, y_test, feature_cols, output_dir="models"
):
    """Обучает лучшие модели, сохраняет их и считает важность признаков."""
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Обучаем лучшую модель регрессии (Линейную, так как MAE был ниже) ---
    print("Обучение финальной модели регрессии...")
    regressor = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    regressor.fit(X_train, y_train)

    # Считаем перестановочную важность (на тестовой выборке)
    print("Считаем важность признаков (это может занять минуту)...")
    # Для ускорения можно ограничить количество повторов (n_repeats)
    result = permutation_importance(
        regressor, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
    )

    # Сортируем признаки по убыванию важности
    sorted_idx = result.importances_mean.argsort()[::-1]
    importance_dict = {}
    for i in sorted_idx[:10]:  # Берем топ-10
        feature_name = feature_cols[i]
        importance_dict[feature_name] = float(result.importances_mean[i])

    # Сохраняем важность в JSON
    with open(f"{output_dir}/importance.json", "w") as f:
        json.dump(importance_dict, f, indent=4)
    print(f"Важность сохранена в {output_dir}/importance.json")

    # Сохраняем модель
    joblib.dump(regressor, f"{output_dir}/regressor.joblib")
    print(f"Модель регрессии сохранена в {output_dir}/regressor.joblib")

    # --- 2. Обучаем лучшую модель классификации (Логистическую) ---
    print("\nОбучение финальной модели классификации...")
    y_train_clf = (y_train > 1000).astype(int)
    y_test_clf = (y_test > 1000).astype(int)

    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    classifier.fit(X_train, y_train_clf)

    # Сохраняем классификатор
    joblib.dump(classifier, f"{output_dir}/classifier.joblib")
    print(f"Модель классификации сохранена в {output_dir}/classifier.joblib")

    # Выводим топ-5 для таблицы
    print("\n--- Топ-5 важных признаков (для таблицы 12) ---")
    for rank, (name, val) in enumerate(list(importance_dict.items())[:5], 1):
        print(f"{rank}. {name}: {val:.4f}")

    return importance_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/processed/features.parquet")
    args = parser.parse_args()

    print(f"Чтение {args.input}...")
    features = pd.read_parquet(args.input).sample(n=50000, random_state=42)

    # Исключаем утечки
    exclude = ["target", "altitude_1", "altitude_deviation"]
    feature_cols = [c for c in features.columns if c not in exclude]

    X = features[feature_cols].fillna(0)
    y = features["target"].fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    save_models_and_importance(X_train, y_train, X_test, y_test, feature_cols)
