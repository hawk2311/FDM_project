# import time
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.datasets import fetch_openml
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.impute import SimpleImputer
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# # Dateinamen ggf. anpassen, in dem deine Klasse liegt:
# from KNNClassifier import KNNClassifier


# # ---------------------------------------------------------------------------
# # Konfiguration
# # ---------------------------------------------------------------------------
# RANDOM_STATE = 42

# # Subset-Größe für MNIST, damit dein Python-KNN in wenigen Sekunden fertig ist
# MNIST_TRAIN_SIZE = 2000
# MNIST_TEST_SIZE = 500


# # ---------------------------------------------------------------------------
# # Daten laden & vorverarbeiten
# # ---------------------------------------------------------------------------
# def load_titanic():
#     """
#     Lädt das Titanic-Dataset (OpenML) und bereitet es für ML-Modelle vor.
#     Falls du die Kaggle-CSV lokal hast, kannst du hier auch pd.read_csv('train.csv') nutzen.
#     """
#     print("Lade Titanic Dataset...")
#     titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
#     df = titanic.frame.copy()

#     # Typische relevante Features auswählen
#     features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
#     X = df[features].copy()
#     y = df["survived"].astype(int).to_numpy()

#     # Kategorische Spalten kodieren
#     X["sex"] = X["sex"].map({"male": 0, "female": 1})
#     X = pd.get_dummies(X, columns=["embarked"], drop_first=True)

#     # Fehlende Werte mit dem Median auffüllen
#     imputer = SimpleImputer(strategy="median")
#     X = imputer.fit_transform(X)

#     # Aufteilen in Training (TR) und Test (TE)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
#     )

#     # Skalieren (sehr wichtig für distanzbasierte Verfahren wie KNN!)
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.transform(X_test)

#     return X_train, X_test, y_train, y_test


# def load_mnist(train_size=MNIST_TRAIN_SIZE, test_size=MNIST_TEST_SIZE):
#     """Lädt das MNIST-Dataset (OpenML) und skaliert Pixelwerte auf [0, 1]."""
#     print(f"Lade MNIST Dataset (Subset: {train_size} Train / {test_size} Test)...")
#     mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
#     X = mnist.data.astype(np.float32) / 255.0
#     y = mnist.target.astype(int)

#     # Aufteilen in stratifiziertes Train-/Test-Subset
#     X_train, X_test, y_train, y_test = train_test_split(
#         X,
#         y,
#         train_size=train_size,
#         test_size=test_size,
#         random_state=RANDOM_STATE,
#         stratify=y,
#     )
#     return X_train, X_test, y_train, y_test


# # ---------------------------------------------------------------------------
# # Evaluation & Confusion Matrix
# # ---------------------------------------------------------------------------
# def evaluate_model(name, model, X_train, X_test, y_train, y_test, dataset_name, labels):
#     """Trainiert das Modell, misst Laufzeiten + Accuracy und speichert die Confusion Matrix."""
#     # Trainingszeit messen
#     start_train = time.perf_counter()
#     model.fit(X_train, y_train)
#     train_time = time.perf_counter() - start_train

#     # Vorhersagezeit messen
#     start_pred = time.perf_counter()
#     y_pred = model.predict(X_test)
#     pred_time = time.perf_counter() - start_pred

#     # Accuracy berechnen
#     acc = accuracy_score(y_test, y_pred)

#     # Confusion Matrix erstellen und speichern
#     cm = confusion_matrix(y_test, y_pred, labels=labels)
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
#     fig, ax = plt.subplots(figsize=(6, 5) if len(labels) <= 3 else (8, 7))
#     disp.plot(ax=ax, cmap="Blues", colorbar=False)
#     ax.set_title(f"{dataset_name} – {name}\nAccuracy: {acc:.4f}")
#     plt.tight_layout()

#     filename = f"cm_{dataset_name}_{name}.png".lower().replace(" ", "_")
#     fig.savefig(filename, dpi=150)
#     plt.close(fig)

#     print(
#         f"[{dataset_name}] {name:20s} | Acc: {acc:.4f} | "
#         f"Train: {train_time:.4f}s | Pred: {pred_time:.4f}s | Saved: {filename}"
#     )

#     return {
#         "Dataset": dataset_name,
#         "Classifier": name,
#         "Accuracy": acc,
#         "Train Time (s)": train_time,
#         "Predict Time (s)": pred_time,
#     }


# def run_experiments():
#     results = []

#     datasets = [
#         ("Titanic", load_titanic(), [0, 1], 5),   # k=5 als geeigneter Hyperparameter
#         ("MNIST", load_mnist(), list(range(10)), 3),  # k=3 für MNIST
#     ]

#     for dataset_name, (X_train, X_test, y_train, y_test), labels, k in datasets:
#         print(f"\n=== Starte Experimente für {dataset_name} ===")

#         classifiers = [
#             ("Custom KNN", KNNClassifier(k=k)),
#             ("Sklearn KNN", KNeighborsClassifier(n_neighbors=k)),
#             ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
#         ]

#         for clf_name, clf in classifiers:
#             res = evaluate_model(
#                 clf_name, clf, X_train, X_test, y_train, y_test, dataset_name, labels
#             )
#             results.append(res)

#     # Übersichtliche Vergleichstabelle ausgeben
#     summary_df = pd.DataFrame(results)
#     print("\n=== Zusammenfassung aller Ergebnisse ===")
#     print(summary_df.to_string(index=False))

#     # Optional auch als CSV speichern
#     summary_df.to_csv("knn_comparison_results.csv", index=False)
#     print("\nErgebnisse gespeichert in 'knn_comparison_results.csv'.")


# if __name__ == "__main__":
#     run_experiments()


import time
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Dateinamen ggf. anpassen, in dem deine Klasse liegt:
from KNNClassifier import KNNClassifier


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
N_RUNS = 3                 # Anzahl verschiedener Train/Test-Splits für Mittelwert ± Std
BASE_SEED = 42             # Seeds sind 42, 43, 44, ...
TEST_SIZE = 0.2            # 80% Training / 20% Test für Titanic

# Subset-Größe für MNIST, damit dein Python-KNN in vertretbarer Zeit fertig ist
MNIST_TRAIN_SIZE = 2000
MNIST_TEST_SIZE = 500

# Hyperparameter-Suchraum (Grid Search)
KNN_K_GRID = [1, 3, 5, 7, 9, 11]
RF_PARAM_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [None, 10],
}


# ---------------------------------------------------------------------------
# Daten laden & Rohdaten-Infos sammeln
# ---------------------------------------------------------------------------
def load_titanic_raw():
    """Lädt Titanic-Daten und gibt Feature-Matrix, Labels, Feature-Namen und Meta-Infos zurück."""
    print("Lade Titanic Dataset...")
    titanic = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = titanic.frame.copy()

    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X = df[features].copy()
    y = df["survived"].astype(int).to_numpy()

    missing_before = int(X.isna().sum().sum())

    X["sex"] = X["sex"].map({"male": 0, "female": 1})
    X = pd.get_dummies(X, columns=["embarked"], drop_first=True)
    feature_names = list(X.columns)

    meta = {
        "name": "Titanic Survival",
        "n_samples_total": len(y),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "missing_values_imputed": missing_before,
        "class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "needs_scaling": True,
        "needs_imputation": True,
        "split_description": f"Stratified Train/Test-Split ({int((1-TEST_SIZE)*100)}%/{int(TEST_SIZE*100)}%)",
    }
    return X.to_numpy(dtype=np.float64), y, meta


def load_mnist_raw():
    """Lädt MNIST-Daten (normalisiert auf [0, 1]) und gibt Meta-Infos zurück."""
    print("Lade MNIST Dataset...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(int)

    meta = {
        "name": "MNIST",
        "n_samples_total": len(y),
        "n_features": X.shape[1],
        "feature_names": [f"px_{i}" for i in range(X.shape[1])],
        "missing_values_imputed": 0,
        "class_distribution": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "needs_scaling": False,
        "needs_imputation": False,
        "split_description": (
            f"Stratified Subset ({MNIST_TRAIN_SIZE} Train / {MNIST_TEST_SIZE} Test "
            f"aus {len(y)} Samples)"
        ),
    }
    return X, y, meta


def make_split(X, y, meta, seed):
    """Erstellt einen stratifizierten Split und führt Imputation/Scaling nur auf Train gefittet durch."""
    if meta["name"] == "MNIST":
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            train_size=MNIST_TRAIN_SIZE,
            test_size=MNIST_TEST_SIZE,
            random_state=seed,
            stratify=y,
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
        )

    if meta["needs_imputation"]:
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

    if meta["needs_scaling"]:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Hyperparameter-Optimierung (Cross-Validation auf dem ersten Trainingssplit)
# ---------------------------------------------------------------------------
def optimize_hyperparameters(dataset_name, X_train, y_train, seed):
    """Sucht optimale Hyperparameter per 5-Fold GridSearchCV und speichert einen Plot."""
    print(f"Optimiere Hyperparameter für {dataset_name} (5-Fold CV)...")

    # 1. KNN Tuning
    knn_grid = GridSearchCV(
        KNeighborsClassifier(),
        param_grid={"n_neighbors": KNN_K_GRID},
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    knn_grid.fit(X_train, y_train)
    best_k = knn_grid.best_params_["n_neighbors"]
    mean_scores = knn_grid.cv_results_["mean_test_score"]

    # Tuning-Kurve plotten
    plt.figure(figsize=(6, 4))
    plt.plot(KNN_K_GRID, mean_scores, marker="o", linewidth=2)
    plt.axvline(best_k, color="red", linestyle="--", label=f"Bestes k = {best_k}")
    plt.title(f"{dataset_name}: KNN Hyperparameter-Tuning (5-Fold CV)")
    plt.xlabel("Anzahl Nachbarn (k)")
    plt.ylabel("Mean CV Accuracy")
    plt.xticks(KNN_K_GRID)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"tuning_knn_{dataset_name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()

    # 2. Random Forest Tuning
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=seed),
        param_grid=RF_PARAM_GRID,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf_params = rf_grid.best_params_

    return {
        "best_k": best_k,
        "knn_cv_scores": dict(zip(KNN_K_GRID, np.round(mean_scores, 4))),
        "knn_best_cv_acc": float(knn_grid.best_score_),
        "best_rf_params": best_rf_params,
        "rf_best_cv_acc": float(rf_grid.best_score_),
    }


# ---------------------------------------------------------------------------
# Visualisierungen für den Bericht
# ---------------------------------------------------------------------------
def save_confusion_matrix(y_test, y_pred, labels, dataset_name, clf_name, acc):
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5) if len(labels) <= 3 else (8, 7))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{dataset_name} – {clf_name}\nAccuracy: {acc:.4f}")
    plt.tight_layout()
    filename = f"cm_{dataset_name}_{clf_name}.png".lower().replace(" ", "_")
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    return filename


def save_rf_visualizations(rf_model, feature_names, dataset_name):
    """Erstellt Feature-Importance-Plot und zeichnet einen kleinen Entscheidungsbaum."""
    # Feature Importances (bei Titanic sehr anschaulich)
    if dataset_name == "Titanic Survival":
        importances = rf_model.feature_importances_
        idx = np.argsort(importances)
        plt.figure(figsize=(7, 4.5))
        plt.barh([feature_names[i] for i in idx], importances[idx])
        plt.title(f"{dataset_name}: Random Forest Feature Importances")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig("rf_feature_importances_titanic.png", dpi=150)
        plt.close()

        # Einen einzelnen Baum (max. Tiefe 3 zur Lesbarkeit) visualisieren
        plt.figure(figsize=(14, 7))
        plot_tree(
            rf_model.estimators_[0],
            feature_names=feature_names,
            class_names=["Died (0)", "Survived (1)"],
            filled=True,
            max_depth=3,
            fontsize=8,
        )
        plt.title("Beispiel-Entscheidungsbaum aus Random Forest (Titanic, Tiefe ≤ 3)")
        plt.tight_layout()
        plt.savefig("rf_tree_titanic.png", dpi=150)
        plt.close()


# ---------------------------------------------------------------------------
# Hauptablauf
# ---------------------------------------------------------------------------
def run_experiments():
    all_runs = []
    report_lines = [
        "=== SYSTEM- & EXPERIMENT-UMGEBUNG ===",
        f"Python-Version: {platform.python_version()}",
        f"Betriebssystem: {platform.platform()}",
        f"Anzahl Durchläufe pro Dataset (N_RUNS): {N_RUNS}",
        f"Seeds: {[BASE_SEED + i for i in range(N_RUNS)]}",
        f"KNN Grid: {KNN_K_GRID}",
        f"RF Grid: {RF_PARAM_GRID}",
        "",
    ]

    datasets = [
        (load_titanic_raw(), [0, 1]),
        (load_mnist_raw(), list(range(10))),
    ]

    for (X, y, meta), labels in datasets:
        d_name = meta["name"]
        print(f"\n================ {d_name} ================")

        # Hyperparameter auf Split 0 (Seed = BASE_SEED) optimieren
        X_tr0, X_te0, y_tr0, y_te0 = make_split(X, y, meta, seed=BASE_SEED)
        tuning = optimize_hyperparameters(d_name, X_tr0, y_tr0, seed=BASE_SEED)

        report_lines += [
            f"=== DATASET: {d_name} ===",
            f"Gesamt-Samples: {meta['n_samples_total']}",
            f"Features: {meta['n_features']} | Fehlende Werte (imputiert): {meta['missing_values_imputed']}",
            f"Klassenverteilung (gesamt): {meta['class_distribution']}",
            f"Split: {meta['split_description']} (Train: {len(y_tr0)}, Test: {len(y_te0)})",
            f"Optimiertes k (5-Fold CV): {tuning['best_k']} (CV-Acc: {tuning['knn_best_cv_acc']:.4f})",
            f"Alle KNN CV-Scores: {tuning['knn_cv_scores']}",
            f"Optimierte RF-Parameter: {tuning['best_rf_params']} (CV-Acc: {tuning['rf_best_cv_acc']:.4f})",
            "",
        ]

        # Mehrere Runs über verschiedene Train/Test-Splits ausführen
        for run_idx in range(N_RUNS):
            seed = BASE_SEED + run_idx
            X_train, X_test, y_train, y_test = make_split(X, y, meta, seed=seed)

            classifiers = [
                ("Custom KNN", KNNClassifier(k=tuning["best_k"])),
                ("Sklearn KNN", KNeighborsClassifier(n_neighbors=tuning["best_k"])),
                (
                    "Random Forest",
                    RandomForestClassifier(**tuning["best_rf_params"], random_state=seed),
                ),
            ]

            for clf_name, clf in classifiers:
                t0 = time.perf_counter()
                clf.fit(X_train, y_train)
                train_time = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = clf.predict(X_test)
                pred_time = time.perf_counter() - t1

                acc = accuracy_score(y_test, y_pred)

                # Plots nur für den ersten Durchlauf speichern, damit es übersichtlich bleibt
                if run_idx == 0:
                    save_confusion_matrix(y_test, y_pred, labels, d_name, clf_name, acc)
                    if clf_name == "Random Forest":
                        save_rf_visualizations(clf, meta["feature_names"], d_name)

                print(
                    f"Run {run_idx+1}/{N_RUNS} | {d_name} | {clf_name:14s} | "
                    f"Acc: {acc:.4f} | Train: {train_time:.4f}s | Pred: {pred_time:.4f}s"
                )

                all_runs.append({
                    "Dataset": d_name,
                    "Classifier": clf_name,
                    "Run": run_idx + 1,
                    "Seed": seed,
                    "Accuracy": acc,
                    "Train Time (s)": train_time,
                    "Predict Time (s)": pred_time,
                })

    # Rohdaten speichern
    runs_df = pd.DataFrame(all_runs)
    runs_df.to_csv("all_runs_raw.csv", index=False)

    # Aggregierte Übersicht (Mittelwert & Standardabweichung)
    summary = (
        runs_df.groupby(["Dataset", "Classifier"], sort=False)[
            ["Accuracy", "Train Time (s)", "Predict Time (s)"]
        ]
        .agg(["mean", "std"])
    )
    summary.to_csv("summary_mean_std.csv")

    report_lines.append("=== ZUSAMMENFASSUNG (MITTELWERT ± STD) ===")
    report_lines.append(summary.to_string())

    # Speedup Sklearn KNN vs. Custom KNN berechnen (für die Discussion)
    report_lines.append("\n=== SPEEDUP (Custom KNN Pred Time / Sklearn KNN Pred Time) ===")
    for d_name in runs_df["Dataset"].unique():
        sub = runs_df[runs_df["Dataset"] == d_name]
        c_pred = sub[sub["Classifier"] == "Custom KNN"]["Predict Time (s)"].mean()
        s_pred = sub[sub["Classifier"] == "Sklearn KNN"]["Predict Time (s)"].mean()
        speedup = c_pred / s_pred if s_pred > 0 else float("inf")
        report_lines.append(f"{d_name}: Sklearn KNN ist ca. {speedup:.1f}x schneller bei der Vorhersage.")

    report_text = "\n".join(report_lines)
    with open("report_data.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + report_text)
    print("\nAlle Dateien wurden gespeichert: report_data.txt, all_runs_raw.csv, summary_mean_std.csv und die PNG-Grafiken.")


if __name__ == "__main__":
    run_experiments()