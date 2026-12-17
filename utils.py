"""
utils.py
Fungsi-fungsi pendukung: load data, preprocessing, pembuatan model,
dan evaluasi metrik. Dipisah dari app.py agar kode lebih rapi.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "data" / "student-por.csv"
PASS_GRADE = 10  # G3 >= 10 dianggap LULUS
LABELS = {0: "Tidak Lulus", 1: "Lulus"}
MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Decision Tree",
    "K-Nearest Neighbors",
]

# Keterangan singkat kolom (dalam Bahasa Indonesia)
COLUMN_INFO = {
    "school": "Sekolah (GP / MS)",
    "sex": "Jenis kelamin (F / M)",
    "age": "Umur siswa (15-22)",
    "address": "Tempat tinggal (U = kota, R = desa)",
    "famsize": "Ukuran keluarga (LE3 <=3, GT3 >3)",
    "Pstatus": "Status orang tua (T = bersama, A = terpisah)",
    "Medu": "Pendidikan ibu (0-4)",
    "Fedu": "Pendidikan ayah (0-4)",
    "Mjob": "Pekerjaan ibu",
    "Fjob": "Pekerjaan ayah",
    "reason": "Alasan memilih sekolah",
    "guardian": "Wali siswa",
    "traveltime": "Waktu tempuh ke sekolah (1-4)",
    "studytime": "Waktu belajar mingguan (1-4)",
    "failures": "Jumlah kegagalan kelas sebelumnya",
    "schoolsup": "Bimbingan tambahan dari sekolah",
    "famsup": "Dukungan belajar dari keluarga",
    "paid": "Les berbayar pada mata pelajaran ini",
    "activities": "Kegiatan ekstrakurikuler",
    "nursery": "Pernah masuk TK/PAUD",
    "higher": "Ingin melanjutkan ke pendidikan tinggi",
    "internet": "Punya akses internet di rumah",
    "romantic": "Sedang menjalin hubungan romantis",
    "famrel": "Kualitas hubungan keluarga (1-5)",
    "freetime": "Waktu luang setelah sekolah (1-5)",
    "goout": "Frekuensi keluar bersama teman (1-5)",
    "Dalc": "Konsumsi alkohol hari kerja (1-5)",
    "Walc": "Konsumsi alkohol akhir pekan (1-5)",
    "health": "Kondisi kesehatan (1-5)",
    "absences": "Jumlah absen",
    "G1": "Nilai periode 1 (0-20)",
    "G2": "Nilai periode 2 (0-20)",
    "G3": "Nilai akhir (0-20) -> dasar target",
}


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Baca dataset dan buat kolom target 'Status' (Lulus / Tidak Lulus)."""
    df = pd.read_csv(DATA_PATH, sep=";")
    for col in ["absences", "G1", "G2", "G3"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Status"] = np.where(df["G3"] >= PASS_GRADE, "Lulus", "Tidak Lulus")
    return df


def get_xy(df: pd.DataFrame, include_grades: bool):
    """Pisahkan fitur (X) dan target (y). y = 1 jika G3 >= PASS_GRADE."""
    drop_cols = ["G3", "Status"]
    if not include_grades:
        drop_cols += ["G1", "G2"]
    X = df.drop(columns=drop_cols)
    y = (df["G3"] >= PASS_GRADE).astype(int)
    return X, y


# --------------------------------------------------------------------------
# MODEL
# --------------------------------------------------------------------------
def _make_model(name: str, seed: int):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=seed)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=7)
    raise ValueError(f"Model tidak dikenal: {name}")


def build_pipeline(name: str, X: pd.DataFrame, seed: int = 42) -> Pipeline:
    """Preprocessing (scaling + one-hot) digabung dengan model dalam satu Pipeline."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        sparse_threshold=0,  # hasil selalu dense
    )
    return Pipeline([("prep", prep), ("model", _make_model(name, seed))])


def train_and_evaluate(
    df: pd.DataFrame,
    model_name: str,
    include_grades: bool,
    test_size: float = 0.2,
    seed: int = 42,
    with_importance: bool = True,
) -> dict:
    """Latih model, lalu hitung semua metrik evaluasi."""
    X, y = get_xy(df, include_grades)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    pipe = build_pipeline(model_name, X, seed)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    result = {
        "pipeline": pipe,
        "columns": X.columns.tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        },
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]),
        "report": pd.DataFrame(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=[LABELS[0], LABELS[1]],
                output_dict=True,
                zero_division=0,
            )
        ).T,
        "roc": (fpr, tpr),
        "importance": None,
    }

    if with_importance:
        imp = permutation_importance(
            pipe, X_test, y_test, scoring="f1", n_repeats=5, random_state=seed
        )
        result["importance"] = (
            pd.DataFrame({"Fitur": X.columns, "Pentingnya": imp.importances_mean})
            .sort_values("Pentingnya", ascending=False)
            .reset_index(drop=True)
        )
    return result


def compare_models(df: pd.DataFrame, include_grades: bool, test_size: float, seed: int) -> pd.DataFrame:
    """Latih semua model lalu kembalikan tabel perbandingan metrik."""
    rows = []
    for name in MODEL_NAMES:
        res = train_and_evaluate(df, name, include_grades, test_size, seed, with_importance=False)
        rows.append({"Model": name, **res["metrics"]})
    return pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
