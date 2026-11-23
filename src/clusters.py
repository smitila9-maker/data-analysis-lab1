import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import seaborn as sns


def prepare_data(df, cols_to_scale):
    """Стандартизирует признаки (вычитает среднее, делит на отклонение)."""
    print("Стандартизация признаков...")
    scaler = StandardScaler()
    # Берем только нужные колонки и убираем NaN
    X = df[cols_to_scale].dropna()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, X.index


def elbow_silhouette(X_scaled, k_range=range(2, 11)):
    """Считает инерцию и силуэт для разных k (метод локтя)."""
    print("Перебор k от 2 до 10 (это может занять пару минут)...")
    inertia = []
    silhouette = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)

        # Силуэт считается долго на больших данных, поэтому берем подвыборку
        # (если данных много)
        if len(X_scaled) > 50000:
            idx = np.random.choice(len(X_scaled), 50000, replace=False)
            score = silhouette_score(X_scaled[idx], kmeans.labels_[idx])
        else:
            score = silhouette_score(X_scaled, kmeans.labels_)
        silhouette.append(score)
        print(f"k={k}: инерция={kmeans.inertia_:.0f}, силуэт={score:.3f}")

    # Строим графики
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(k_range, inertia, "bo-")
    ax1.set_xlabel("Число кластеров (k)")
    ax1.set_ylabel("Инерция")
    ax1.set_title("Метод локтя")

    ax2.plot(k_range, silhouette, "ro-")
    ax2.set_xlabel("Число кластеров (k)")
    ax2.set_ylabel("Силуэт")
    ax2.set_title("Силуэт")

    plt.tight_layout()
    plt.savefig("../plots/15_clusters_k.png", dpi=150)
    plt.show()

    return inertia, silhouette


def run_dbscan(X_scaled, eps=0.5, min_samples=5):
    """Запускает DBSCAN и возвращает долю шума."""
    print(f"Запуск DBSCAN (eps={eps}, min_samples={min_samples})...")
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X_scaled)

    # Считаем долю шума (метка -1)
    noise_share = (labels == -1).sum() / len(labels)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    print(f"DBSCAN: кластеров = {n_clusters}, доля шума = {noise_share * 100:.2f}%")
    return labels, noise_share


def fit_kmeans_and_pca(X_scaled, n_clusters=4):
    """Обучает KMeans, строит PCA и график."""
    print(f"Обучение KMeans с k={n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # PCA для визуализации (2 компоненты)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # Доля объясненной дисперсии
    explained_var = pca.explained_variance_ratio_
    print(
        f"Объясненная дисперсия PCA: {explained_var[0]:.2%} + {explained_var[1]:.2%} = {sum(explained_var):.2%}"
    )

    # График
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", alpha=0.5, s=10
    )
    ax.set_title(f"PCA проекция кластеров (k={n_clusters})")
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%})")
    plt.colorbar(scatter, label="Кластер")
    plt.tight_layout()
    plt.savefig("../plots/16_clusters_pca.png", dpi=150)
    plt.show()

    return labels, pca


def describe_clusters(df, labels, target_col="altitude_1"):
    """Считает статистики по кластерам (размер, медиана цели, отличительные признаки)."""
    df_temp = df.copy()
    df_temp["cluster"] = labels

    # 1. Размер и медиана цели
    cluster_stats = df_temp.groupby("cluster").agg(
        size=("cluster", "size"), median_target=(target_col, "median")
    )
    cluster_stats["size_pct"] = (cluster_stats["size"] / len(df_temp)) * 100

    # 2. Отличительные признаки (сравниваем среднее в кластере со средним по всем)
    # Возьмем только числовые колонки
    num_cols = df_temp.select_dtypes(include=[np.number]).columns.drop(
        "cluster", errors="ignore"
    )

    for col in num_cols:
        cluster_mean = df_temp.groupby("cluster")[col].mean()
        overall_mean = df_temp[col].mean()
        # Записываем, где выше/ниже среднего (разница > 10%)
        cluster_stats[f"{col}_diff"] = (cluster_mean / overall_mean - 1) * 100

    return cluster_stats


def plot_contingency(df, labels, group_col):
    """Строит таблицу сопряженности (кластер vs группа)."""
    df_temp = df.copy()
    df_temp["cluster"] = labels

    # Таблица сопряженности (доли)
    ct = pd.crosstab(df_temp["cluster"], df_temp[group_col], normalize="index")

    # Тепловая карта
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(ct, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title(f"Сопряженность: Кластер vs {group_col}")
    ax.set_ylabel("Кластер")
    ax.set_xlabel(group_col)
    plt.tight_layout()
    plt.savefig("../plots/17_contingency.png", dpi=150)
    plt.show()

    return ct
