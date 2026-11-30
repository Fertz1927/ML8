#!/usr/bin/env python3
"""Analisis reproducible de la Tarea 8: clustering y clasificacion de objetos del Sistema Solar.

Entrada esperada: sol_objects.ods en el mismo directorio que este script.
Dependencias: numpy, scipy, scikit-learn, matplotlib.
No requiere pandas ni una libreria externa para leer ODS (usa el XML interno del archivo).
"""
from __future__ import annotations

import csv
import math
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "sol_objects.ods"
OUTPUT_DIR = BASE_DIR / "Tarea8_Resultados"
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

# Fuente de referencia para corregir los tres ejemplos señalados en la guia.
# JPL Solar System Dynamics, Planetary Satellite Physical Parameters:
# https://ssd.jpl.nasa.gov/sats/phys_par/
JPL_RADIUS_KM = {"Moon": 1737.4, "Phobos": 11.08, "Deimos": 6.2}

NS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
}


def parse_number(value: str) -> float:
    """Convierte texto numerico, incluyendo coma decimal, a float."""
    return float(str(value).strip().replace(" ", "").replace(",", "."))


def read_ods(path: Path) -> tuple[list[str], list[dict]]:
    """Lee la primera hoja de un ODS a partir de content.xml."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontro {path.name}. Coloca el archivo ODS junto a este script."
        )
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("content.xml"))

    table = root.find(".//table:table", NS)
    if table is None:
        raise ValueError("El archivo ODS no contiene una hoja de calculo legible.")

    rows = []
    for row in table.findall("table:table-row", NS):
        values = []
        for cell in row.findall("table:table-cell", NS):
            repetitions = int(
                cell.get(f"{{{NS['table']}}}number-columns-repeated", "1")
            )
            value = (
                cell.get(f"{{{NS['office']}}}value")
                or cell.get(f"{{{NS['office']}}}string-value")
                or " ".join(
                    paragraph.text or ""
                    for paragraph in cell.findall(".//text:p", NS)
                )
            )
            values.extend([value] * repetitions)
        if values:
            rows.append(values[:6])

    if not rows:
        raise ValueError("No se encontraron filas en la hoja ODS.")

    header = [str(v).strip() for v in rows[0]]
    required = [
        "eName", "semimajorAxis", "eccentricity", "meanRadius", "mass_kg", "orbit_type"
    ]
    if header[:6] != required:
        raise ValueError(f"Columnas inesperadas: {header[:6]}")

    records = []
    for row in rows[1:]:
        if len(row) < 6 or not str(row[0]).strip():
            continue
        if any(str(value).strip() == "" for value in row[:6]):
            continue
        records.append(
            {
                "eName": str(row[0]).strip(),
                "semimajorAxis_km": parse_number(row[1]),
                "eccentricity_raw": parse_number(row[2]),
                "meanRadius_raw_km": parse_number(row[3]),
                "mass_kg": parse_number(row[4]),
                "orbit_type": int(parse_number(row[5])),
            }
        )
    return header, records


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_median(values):
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(clean)) if clean else None


def main() -> None:
    _, raw_records = read_ods(INPUT_FILE)
    raw_class_counts = Counter(d["orbit_type"] for d in raw_records)
    raw_radius_33 = sum(d["meanRadius_raw_km"] == 33 for d in raw_records)
    raw_e_ge_1 = sum(d["eccentricity_raw"] >= 1 for d in raw_records)
    invalid_axis = [d for d in raw_records if d["semimajorAxis_km"] <= 0]

    # El logaritmo de a requiere a > 0. Se excluyen los tres casos en que a=0:
    # dos registros de cometas y el Sol, para los cuales el semieje no es utilizable.
    records = [d.copy() for d in raw_records if d["semimajorAxis_km"] > 0]

    for d in records:
        e0 = d["eccentricity_raw"]
        d["eccentricity_corrected"] = e0 / 1000.0 if e0 >= 1 else e0
        d["meanRadius_used_km"] = (
            np.nan if d["meanRadius_raw_km"] == 33 else d["meanRadius_raw_km"]
        )
        d["meanRadius_method"] = "original"
        if d["meanRadius_raw_km"] == 33:
            d["meanRadius_method"] = "KNN_imputed"
        if d["eName"] in JPL_RADIUS_KM and d["meanRadius_raw_km"] == 33:
            d["meanRadius_used_km"] = JPL_RADIUS_KM[d["eName"]]
            d["meanRadius_method"] = "JPL_SSD"

    # Transformacion log10 de variables positivas de varios ordenes de magnitud.
    # La excentricidad se corrige, pero no se transforma logaritmicamente.
    X_log = np.asarray(
        [
            [
                np.log10(d["semimajorAxis_km"]),
                d["eccentricity_corrected"],
                (
                    np.nan
                    if np.isnan(d["meanRadius_used_km"])
                    else np.log10(d["meanRadius_used_km"])
                ),
                np.log10(d["mass_kg"]),
            ]
            for d in records
        ],
        dtype=float,
    )
    y = np.asarray([d["orbit_type"] for d in records], dtype=int)
    names = [d["eName"] for d in records]

    # Estandarizar antes de KNN para que las escalas no distorsionen vecinos;
    # imputar los 78 radios restantes; volver a estandarizar la matriz completa.
    preprocess = Pipeline(
        [
            ("scale_for_imputation", StandardScaler()),
            ("impute_radius", KNNImputer(n_neighbors=5, weights="distance")),
            ("scale_after_imputation", StandardScaler()),
        ]
    )
    X = preprocess.fit_transform(X_log)

    # Recuperar radios estimados, para exportar la tabla preparada.
    scaler_before = preprocess.named_steps["scale_for_imputation"]
    scaled_missing = scaler_before.transform(X_log)
    imputed_scaled = preprocess.named_steps["impute_radius"].transform(scaled_missing)
    radius_log_imputed = (
        imputed_scaled[:, 2] * scaler_before.scale_[2] + scaler_before.mean_[2]
    )
    for i, d in enumerate(records):
        if d["meanRadius_method"] == "KNN_imputed":
            d["meanRadius_used_km"] = float(10 ** radius_log_imputed[i])

    # K-Means: metodo del codo y silueta para k=2..10.
    k_rows = []
    kmeans_models = {}
    for k in range(2, 11):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=50)
        labels = model.fit_predict(X)
        sil = float(silhouette_score(X, labels))
        ari = float(adjusted_rand_score(y, labels))
        kmeans_models[k] = (model, labels)
        k_rows.append(
            {"k": k, "inertia": float(model.inertia_), "silhouette": sil, "ARI_vs_orbit_type": ari}
        )
    best_k = max(k_rows, key=lambda row: row["silhouette"])["k"]
    kmeans_model, kmeans_labels = kmeans_models[best_k]
    kmeans_ari = float(adjusted_rand_score(y, kmeans_labels))
    kmeans_silhouette = float(silhouette_score(X, kmeans_labels))
    write_csv(OUTPUT_DIR / "metricas_kmeans.csv", k_rows)

    # Clustering jerarquico de Ward y etiquetas para el mismo numero de grupos.
    ward_linkage = linkage(X, method="ward", metric="euclidean")
    ward_labels = fcluster(ward_linkage, t=best_k, criterion="maxclust") - 1
    ward_ari = float(adjusted_rand_score(y, ward_labels))
    ward_silhouette = float(silhouette_score(X, ward_labels))

    # Clasificacion supervisada: conjunto de prueba estratificado, 25%.
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    lda_pipeline = Pipeline(
        [
            ("scale_for_imputation", StandardScaler()),
            ("impute_radius", KNNImputer(n_neighbors=5, weights="distance")),
            ("scale_after_imputation", StandardScaler()),
            ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]
    )
    lda_pipeline.fit(X_log[train_idx], y[train_idx])
    lda_pred = lda_pipeline.predict(X_log[test_idx])

    svm_pipeline = Pipeline(
        [
            ("scale_for_imputation", StandardScaler()),
            ("impute_radius", KNNImputer(n_neighbors=5, weights="distance")),
            ("scale_after_imputation", StandardScaler()),
            ("classifier", SVC(kernel="rbf", class_weight="balanced")),
        ]
    )
    grid = GridSearchCV(
        svm_pipeline,
        {
            "classifier__C": [0.1, 1, 10, 100],
            "classifier__gamma": ["scale", 0.01, 0.1, 1],
        },
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="balanced_accuracy",
        n_jobs=-1,
    )
    grid.fit(X_log[train_idx], y[train_idx])
    svm_pred = grid.predict(X_log[test_idx])

    metrics = []
    for model_name, pred in [("LDA", lda_pred), ("SVM_RBF", svm_pred)]:
        metrics.append(
            {
                "modelo": model_name,
                "accuracy": float(accuracy_score(y[test_idx], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
                "f1_macro": float(f1_score(y[test_idx], pred, average="macro")),
                "test_n": int(len(test_idx)),
                "test_class_0": int(np.sum(y[test_idx] == 0)),
                "test_class_1": int(np.sum(y[test_idx] == 1)),
            }
        )
    write_csv(OUTPUT_DIR / "metricas_clasificacion.csv", metrics)
    lda_cm = confusion_matrix(y[test_idx], lda_pred, labels=[0, 1])
    svm_cm = confusion_matrix(y[test_idx], svm_pred, labels=[0, 1])

    # Validacion aproximada de la imputacion: ocultar un 25% de radios conocidos
    # y estimarlos a partir de semieje, excentricidad y masa.
    observed_radius = np.asarray([not np.isnan(row[2]) for row in X_log])
    X_radius_predictors = X_log[observed_radius][:, [0, 1, 3]]
    y_log_radius = X_log[observed_radius][:, 2]
    imp_train, imp_test = train_test_split(
        np.arange(len(y_log_radius)), test_size=0.25, random_state=RANDOM_STATE
    )
    radius_regressor = Pipeline(
        [
            ("scale", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=5, weights="distance")),
        ]
    )
    radius_regressor.fit(X_radius_predictors[imp_train], y_log_radius[imp_train])
    radius_pred = radius_regressor.predict(X_radius_predictors[imp_test])
    imputation_mae = float(mean_absolute_error(y_log_radius[imp_test], radius_pred))
    imputation_rmse = float(mean_squared_error(y_log_radius[imp_test], radius_pred) ** 0.5)
    imputation_r2 = float(r2_score(y_log_radius[imp_test], radius_pred))
    imputation_factor = float(10 ** imputation_mae)

    # Demostracion del efecto de no transformar ni estandarizar.
    X_raw = np.asarray(
        [
            [
                d["semimajorAxis_km"],
                d["eccentricity_raw"],
                d["meanRadius_raw_km"],
                d["mass_kg"],
            ]
            for d in records
        ],
        dtype=float,
    )
    raw_kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    raw_labels = raw_kmeans.fit_predict(X_raw)
    raw_variance = np.var(X_raw, axis=0)
    raw_variance_share = raw_variance / raw_variance.sum()
    raw_cluster_sizes = Counter(raw_labels)

    # Perfiles de clusters.
    cluster_profiles = []
    for cluster_id in sorted(set(kmeans_labels)):
        idx = np.where(kmeans_labels == cluster_id)[0]
        subset = [records[i] for i in idx]
        cluster_profiles.append(
            {
                "cluster_kmeans": int(cluster_id),
                "n": int(len(idx)),
                "orbit_type_0": int(np.sum(y[idx] == 0)),
                "orbit_type_1": int(np.sum(y[idx] == 1)),
                "mediana_semimajorAxis_km": safe_median([d["semimajorAxis_km"] for d in subset]),
                "mediana_eccentricity": safe_median([d["eccentricity_corrected"] for d in subset]),
                "mediana_meanRadius_observado_km": safe_median(
                    [d["meanRadius_used_km"] for d in subset if d["meanRadius_method"] != "KNN_imputed"]
                ),
                "mediana_mass_kg": safe_median([d["mass_kg"] for d in subset]),
                "radios_imputados_KNN": int(sum(d["meanRadius_method"] == "KNN_imputed" for d in subset)),
                "ejemplos": "; ".join(d["eName"] for d in subset[:12]),
            }
        )
    write_csv(OUTPUT_DIR / "perfiles_clusters_kmeans.csv", cluster_profiles)

    # Exportar tabla con datos corregidos/imputados y resultados.
    test_lookup = {int(i): pos for pos, i in enumerate(test_idx)}
    prepared_rows = []
    for i, d in enumerate(records):
        prepared_rows.append(
            {
                "eName": d["eName"],
                "semimajorAxis_km": d["semimajorAxis_km"],
                "eccentricity_original": d["eccentricity_raw"],
                "eccentricity_corregida": d["eccentricity_corrected"],
                "meanRadius_original_km": d["meanRadius_raw_km"],
                "meanRadius_utilizada_km": d["meanRadius_used_km"],
                "metodo_meanRadius": d["meanRadius_method"],
                "mass_kg": d["mass_kg"],
                "orbit_type": d["orbit_type"],
                "cluster_kmeans": int(kmeans_labels[i]),
                "cluster_jerarquico_ward": int(ward_labels[i]),
                "conjunto_prueba": bool(i in test_lookup),
                "prediccion_LDA_prueba": (
                    int(lda_pred[test_lookup[i]]) if i in test_lookup else ""
                ),
                "prediccion_SVM_RBF_prueba": (
                    int(svm_pred[test_lookup[i]]) if i in test_lookup else ""
                ),
            }
        )
    write_csv(OUTPUT_DIR / "sol_objects_resultados.csv", prepared_rows)

    # Resumen numerico y CSV de auditoria.
    audit = [
        {"indicador": "filas_validas_originales", "valor": len(raw_records)},
        {"indicador": "filas_excluidas_semimajorAxis_cero", "valor": len(invalid_axis)},
        {"indicador": "filas_modeladas", "valor": len(records)},
        {"indicador": "orbit_type_0_modelado", "valor": int(np.sum(y == 0))},
        {"indicador": "orbit_type_1_modelado", "valor": int(np.sum(y == 1))},
        {"indicador": "meanRadius_33_original", "valor": raw_radius_33},
        {"indicador": "meanRadius_corregidos_con_JPL", "valor": len(JPL_RADIUS_KM)},
        {"indicador": "meanRadius_estimados_KNN", "valor": int(sum(d["meanRadius_method"] == "KNN_imputed" for d in records))},
        {"indicador": "excentricidades_divididas_por_1000", "valor": raw_e_ge_1},
        {"indicador": "orbit_type_0_original", "valor": raw_class_counts[0]},
        {"indicador": "orbit_type_1_original", "valor": raw_class_counts[1]},
        {"indicador": "imputacion_MAE_log10", "valor": imputation_mae},
        {"indicador": "imputacion_RMSE_log10", "valor": imputation_rmse},
        {"indicador": "imputacion_R2", "valor": imputation_r2},
        {"indicador": "factor_multiplicativo_MAE_imputacion", "valor": imputation_factor},
        {"indicador": "ARI_KMeans_vs_orbit_type", "valor": kmeans_ari},
        {"indicador": "silhouette_KMeans", "valor": kmeans_silhouette},
        {"indicador": "ARI_Ward_vs_orbit_type", "valor": ward_ari},
        {"indicador": "silhouette_Ward", "valor": ward_silhouette},
        {"indicador": "ARI_KMeans_sin_escalamiento_vs_orbit_type", "valor": float(adjusted_rand_score(y, raw_labels))},
        {"indicador": "ARI_KMeans_sin_escalamiento_vs_KMeans_escalado", "valor": float(adjusted_rand_score(kmeans_labels, raw_labels))},
        {"indicador": "Ward_altura_2_a_1_clusters", "valor": float(ward_linkage[-1, 2])},
        {"indicador": "Ward_altura_3_a_2_clusters", "valor": float(ward_linkage[-2, 2])},
        {"indicador": "Ward_altura_4_a_3_clusters", "valor": float(ward_linkage[-3, 2])},
    ]
    for feature, share in zip(
        ["semimajorAxis", "eccentricity", "meanRadius", "mass_kg"], raw_variance_share
    ):
        audit.append({"indicador": f"proporcion_varianza_raw_{feature}", "valor": float(share)})
    write_csv(OUTPUT_DIR / "auditoria_y_metricas.csv", audit)

    # Graficos: Elbow, silueta, dendrogramas, PCA y matrices de confusion.
    k_values = [r["k"] for r in k_rows]
    inertias = [r["inertia"] for r in k_rows]
    silhouettes = [r["silhouette"] for r in k_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, inertias, marker="o")
    ax.axvline(best_k, linestyle="--", label=f"k elegido = {best_k}")
    ax.set(title="Metodo del codo (K-Means)", xlabel="Numero de clusters (k)", ylabel="Inercia (WCSS)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_metodo_del_codo.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, silhouettes, marker="o")
    ax.axvline(best_k, linestyle="--", label=f"k elegido = {best_k}")
    ax.set(title="Coeficiente de silueta", xlabel="Numero de clusters (k)", ylabel="Silueta media")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_silueta.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(30, 11))
    dendrogram(
        ward_linkage,
        labels=names,
        leaf_rotation=90,
        leaf_font_size=4,
        color_threshold=ward_linkage[-(best_k - 1), 2],
        ax=ax,
    )
    ax.set(title="Dendrograma jerarquico completo — Ward", xlabel="Cuerpo celeste", ylabel="Distancia de enlace")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_dendrograma_completo.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 8))
    dendrogram(
        ward_linkage,
        labels=names,
        truncate_mode="lastp",
        p=35,
        show_leaf_counts=True,
        leaf_rotation=70,
        leaf_font_size=8,
        ax=ax,
    )
    ax.set(title="Dendrograma Ward truncado (ultimas 35 ramas)", xlabel="Ramas / cuerpos celestes", ylabel="Distancia de enlace")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_dendrograma_truncado.png", dpi=180)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    for cluster_id in sorted(set(kmeans_labels)):
        mask = kmeans_labels == cluster_id
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f"Cluster {cluster_id}", alpha=0.75, s=32)
    ax.set(
        title="K-Means: proyeccion PCA de los cuatro clusters",
        xlabel=f"Componente principal 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)",
        ylabel=f"Componente principal 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_pca_clusters_kmeans.png", dpi=180)
    plt.close(fig)

    for model_name, cm in [("LDA", lda_cm), ("SVM_RBF", svm_cm)]:
        fig, ax = plt.subplots(figsize=(6, 5))
        display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        display.plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(f"Matriz de confusion — {model_name}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"06_matriz_confusion_{model_name}.png", dpi=180)
        plt.close(fig)

    # Barras de contribucion de variables a la primera division jerarquica (k=2).
    ward_2 = fcluster(ward_linkage, t=2, criterion="maxclust") - 1
    cluster_ids = sorted(set(ward_2))
    means = [X[ward_2 == cid].mean(axis=0) for cid in cluster_ids]
    squared_diff = (means[0] - means[1]) ** 2
    contribution = squared_diff / squared_diff.sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(["log10(a)", "e corregida", "log10(radio)", "log10(masa)"], contribution)
    ax.set(title="Contribucion relativa a la primera division Ward", ylabel="Proporcion de diferencia cuadratica")
    ax.set_ylim(0, max(contribution) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "07_contribucion_variables_Ward.png", dpi=180)
    plt.close(fig)

    print("\n=== RESUMEN DE LA EJECUCION ===")
    print(f"Registros completos de entrada: {len(raw_records)}")
    print(f"Registros modelados: {len(records)}; excluidos por semimajorAxis <= 0: {len(invalid_axis)}")
    print(f"Clases modeladas: {dict(Counter(y))}")
    print(f"Radios == 33 originales: {raw_radius_33}; corregidos JPL: {len(JPL_RADIUS_KM)}; imputados KNN: {sum(d['meanRadius_method']=='KNN_imputed' for d in records)}")
    print(f"Excentricidades >= 1 corregidas: {raw_e_ge_1}")
    print(f"K-Means: k={best_k}, silhouette={kmeans_silhouette:.4f}, ARI={kmeans_ari:.4f}")
    print(f"Ward: k={best_k}, silhouette={ward_silhouette:.4f}, ARI={ward_ari:.4f}")
    print(f"LDA: accuracy={metrics[0]['accuracy']:.4f}, balanced_accuracy={metrics[0]['balanced_accuracy']:.4f}, CM={lda_cm.tolist()}")
    print(f"SVM RBF: accuracy={metrics[1]['accuracy']:.4f}, balanced_accuracy={metrics[1]['balanced_accuracy']:.4f}, CM={svm_cm.tolist()}, params={grid.best_params_}")
    print(f"Validacion imputacion: MAE log10={imputation_mae:.3f}, factor aprox.={imputation_factor:.2f}x, R2={imputation_r2:.3f}")
    print(f"K-Means sin escala: tamanos={dict(raw_cluster_sizes)}, ARI={adjusted_rand_score(y, raw_labels):.4f}")
    print(f"Resultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
