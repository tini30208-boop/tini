"""
Prediksi Kelulusan Siswa (Student Performance - Portugis)
Aplikasi web Streamlit: EDA -> Preprocessing -> Modeling -> Metrik -> Prediksi
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import utils

# ---------------------------------------------------------------------------
# IDENTITAS (ISI SESUAI DATA KAMU)
# ---------------------------------------------------------------------------
STUDENT_INFO = {
    "Nama": "ISI NAMA KAMU",
    "NIM": "ISI NIM KAMU",
    "Kode Kelas": "ISI KODE KELAS",
    "Dataset": "Student Performance (Mata Pelajaran Portugis) - UCI",
}

st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon="🎓", layout="wide")
sns.set_theme(style="whitegrid")
PALETTE = {"Lulus": "#2a9d8f", "Tidak Lulus": "#e76f51"}


# ---------------------------------------------------------------------------
# CACHE
# ---------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return utils.load_data()


@st.cache_resource(show_spinner="Melatih model...")
def get_result(model_name, include_grades, test_size, seed):
    return utils.train_and_evaluate(get_data(), model_name, include_grades, test_size, seed)


@st.cache_data(show_spinner="Membandingkan semua model...")
def get_comparison(include_grades, test_size, seed):
    return utils.compare_models(get_data(), include_grades, test_size, seed)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


df = get_data()

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Beranda", "EDA", "Preprocessing", "Modeling & Metrik", "Prediksi"],
)
st.sidebar.markdown("---")
st.sidebar.caption("**Identitas**")
for k, v in STUDENT_INFO.items():
    st.sidebar.caption(f"{k}: {v}")

# ===========================================================================
# BERANDA
# ===========================================================================
if page == "Beranda":
    st.title("🎓 Prediksi Kelulusan Siswa")
    st.markdown(
        "Aplikasi ini menganalisis dataset **Student Performance** (mata pelajaran Bahasa "
        "Portugis, UCI Machine Learning Repository) dan membangun model klasifikasi untuk "
        "memprediksi apakah seorang siswa **Lulus** atau **Tidak Lulus**."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Siswa", f"{len(df):,}")
    c2.metric("Jumlah Fitur", df.shape[1] - 2)
    c3.metric("Lulus", f"{(df['Status'] == 'Lulus').mean():.1%}")
    c4.metric("Tidak Lulus", f"{(df['Status'] == 'Tidak Lulus').mean():.1%}")

    st.subheader("Definisi Target")
    st.info(
        f"Siswa dinyatakan **Lulus** jika nilai akhir **G3 ≥ {utils.PASS_GRADE}** "
        f"(skala 0-20), selain itu **Tidak Lulus**."
    )

    st.subheader("Alur Aplikasi")
    st.markdown(
        """
1. **EDA** - memahami struktur, kualitas, dan pola data.
2. **Preprocessing** - scaling fitur numerik dan one-hot encoding fitur kategorik.
3. **Modeling & Metrik** - melatih 4 model dan mengevaluasi (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).
4. **Prediksi** - mencoba prediksi untuk data siswa baru.
        """
    )

    st.subheader("Kamus Data")
    info = pd.DataFrame(
        {"Kolom": list(utils.COLUMN_INFO.keys()), "Keterangan": list(utils.COLUMN_INFO.values())}
    )
    st.dataframe(info, hide_index=True)

# ===========================================================================
# EDA
# ===========================================================================
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Ringkasan Data", "Distribusi", "Hubungan dengan Status", "Korelasi"]
    )

    # ---- Tab 1: Ringkasan -------------------------------------------------
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris", df.shape[0])
        c2.metric("Kolom", df.shape[1])
        c3.metric("Missing Value", int(df.isna().sum().sum()))
        c4.metric("Duplikat", int(df.duplicated().sum()))

        st.subheader("Data Awal")
        n = st.slider("Jumlah baris ditampilkan", 5, 50, 10)
        st.dataframe(df.head(n))

        st.subheader("Tipe Data & Missing Value")
        info = pd.DataFrame(
            {
                "Tipe Data": df.dtypes.astype(str),
                "Missing": df.isna().sum(),
                "Nilai Unik": df.nunique(),
            }
        )
        st.dataframe(info)

        st.subheader("Statistik Deskriptif (Numerik)")
        st.dataframe(df.describe().T.round(2))

        st.subheader("Statistik Deskriptif (Kategorik)")
        st.dataframe(df.select_dtypes(exclude="number").describe().T)

    # ---- Tab 2: Distribusi ------------------------------------------------
    with tab2:
        st.subheader("Distribusi Nilai Akhir (G3)")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(df["G3"], bins=20, kde=True, color="#457b9d", ax=ax)
        ax.axvline(utils.PASS_GRADE, color="red", linestyle="--", label=f"Batas lulus = {utils.PASS_GRADE}")
        ax.legend()
        show_fig(fig)

        st.subheader("Proporsi Kelas Target")
        counts = df["Status"].value_counts()
        c1, c2 = st.columns([1, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE, legend=False, ax=ax)
            ax.set_ylabel("Jumlah siswa")
            ax.set_xlabel("")
            show_fig(fig)
        with c2:
            st.dataframe(
                pd.DataFrame({"Jumlah": counts, "Persentase": (counts / counts.sum() * 100).round(1)}),
            )
            st.warning(
                "Kelas **tidak seimbang** (Lulus jauh lebih banyak). Karena itu accuracy saja "
                "tidak cukup; perhatikan juga precision, recall, F1, dan ROC-AUC."
            )

        st.subheader("Distribusi Variabel Numerik")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        col = st.selectbox("Pilih variabel numerik", num_cols, index=num_cols.index("absences"))
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(df[col], kde=True, color="#e9c46a", ax=ax)
        show_fig(fig)

    # ---- Tab 3: Hubungan dengan Status ------------------------------------
    with tab3:
        st.subheader("Variabel Numerik vs Status")
        num_cols = [c for c in df.select_dtypes(include="number").columns if c != "G3"]
        col = st.selectbox("Pilih variabel numerik", num_cols, index=num_cols.index("studytime"), key="num_vs")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.boxplot(data=df, x="Status", y=col, hue="Status", palette=PALETTE, order=["Lulus", "Tidak Lulus"], legend=False, ax=ax)
        show_fig(fig)
        st.dataframe(df.groupby("Status")[col].describe().round(2))

        st.subheader("Variabel Kategorik vs Status")
        cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c != "Status"]
        col = st.selectbox("Pilih variabel kategorik", cat_cols, index=cat_cols.index("higher"), key="cat_vs")
        rate = (
            df.assign(Lulus=(df["Status"] == "Lulus").astype(int))
            .groupby(col)["Lulus"]
            .mean()
            .mul(100)
            .sort_values()
        )
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.barplot(x=rate.index, y=rate.values, color="#2a9d8f", ax=ax)
        ax.set_ylabel("% Lulus")
        ax.set_ylim(0, 100)
        show_fig(fig)

    # ---- Tab 4: Korelasi --------------------------------------------------
    with tab4:
        st.subheader("Heatmap Korelasi (Numerik)")
        corr = df.select_dtypes(include="number").corr()
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
        show_fig(fig)

        st.subheader("Korelasi terhadap G3")
        top = corr["G3"].drop("G3").sort_values(key=abs, ascending=False).head(10)
        st.dataframe(top.round(3).rename("Korelasi dengan G3"))
        st.info(
            "**G1** dan **G2** berkorelasi sangat kuat dengan **G3**. Jika dipakai sebagai fitur, "
            "model akan sangat akurat, tetapi itu karena nilai sebelumnya hampir menentukan nilai "
            "akhir. Di halaman *Modeling* kamu bisa membandingkan dengan dan tanpa G1/G2."
        )

# ===========================================================================
# PREPROCESSING
# ===========================================================================
elif page == "Preprocessing":
    st.title("⚙️ Preprocessing Data")
    include_grades = st.checkbox("Sertakan G1 & G2 sebagai fitur", value=True)
    X, y = utils.get_xy(df, include_grades)
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    st.markdown(
        """
**Tahapan yang dilakukan:**
1. **Cek kualitas data** - tidak ada missing value dan duplikat, jadi tidak perlu imputasi.
2. **Pembuatan target** - `Lulus = 1` jika G3 ≥ 10, selain itu `0`. Kolom G3 dibuang dari fitur (mencegah kebocoran data).
3. **Scaling** - fitur numerik distandarkan dengan `StandardScaler`.
4. **Encoding** - fitur kategorik diubah dengan `OneHotEncoder`.
5. **Split data** - train/test dengan `stratify` agar proporsi kelas terjaga.
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur Numerik", len(num_cols))
    c2.metric("Fitur Kategorik", len(cat_cols))
    c3.metric("Total Fitur Awal", X.shape[1])

    with st.expander("Lihat daftar fitur"):
        st.write("**Numerik:**", ", ".join(num_cols))
        st.write("**Kategorik:**", ", ".join(cat_cols))

    pipe = utils.build_pipeline("Logistic Regression", X)
    Xt = pipe.named_steps["prep"].fit_transform(X)
    st.subheader("Hasil Transformasi")
    c1, c2 = st.columns(2)
    c1.metric("Bentuk data sebelum", f"{X.shape[0]} x {X.shape[1]}")
    c2.metric("Bentuk data sesudah", f"{Xt.shape[0]} x {Xt.shape[1]}")
    names = pipe.named_steps["prep"].get_feature_names_out()
    st.dataframe(pd.DataFrame(Xt[:5], columns=names).round(2))

    st.subheader("Pembagian Data")
    test_size = st.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
    n_test = int(round(len(X) * test_size))
    st.write(f"Data latih: **{len(X) - n_test}** baris | Data uji: **{n_test}** baris")

# ===========================================================================
# MODELING & METRIK
# ===========================================================================
elif page == "Modeling & Metrik":
    st.title("🤖 Modeling & Evaluasi Metrik")

    c1, c2, c3, c4 = st.columns(4)
    model_name = c1.selectbox("Model", utils.MODEL_NAMES, index=1)
    include_grades = c2.checkbox("Sertakan G1 & G2", value=True)
    test_size = c3.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
    seed = c4.number_input("Random state", 0, 9999, 42)

    if not include_grades:
        st.info("Tanpa G1 & G2, tugas menjadi jauh lebih sulit - ini mencerminkan prediksi dari faktor sosial/perilaku saja.")

    res = get_result(model_name, include_grades, test_size, int(seed))

    st.subheader(f"Hasil: {model_name}")
    cols = st.columns(5)
    for col, (name, val) in zip(cols, res["metrics"].items()):
        col.metric(name, f"{val:.3f}")
    st.caption(f"Data latih: {res['n_train']} | Data uji: {res['n_test']} | Kelas positif = Lulus")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[utils.LABELS[0], utils.LABELS[1]],
            yticklabels=[utils.LABELS[0], utils.LABELS[1]],
            ax=ax,
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        show_fig(fig)
    with right:
        st.markdown("**Kurva ROC**")
        fpr, tpr = res["roc"]
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        ax.plot(fpr, tpr, color="#1d3557", label=f"AUC = {res['metrics']['ROC-AUC']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        show_fig(fig)

    st.markdown("**Classification Report**")
    st.dataframe(res["report"].round(3))

    st.markdown("**Fitur Paling Berpengaruh** (permutation importance, skor F1)")
    imp = res["importance"].head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=imp, y="Fitur", x="Pentingnya", color="#457b9d", ax=ax)
    show_fig(fig)

    st.subheader("Perbandingan Semua Model")
    comp = get_comparison(include_grades, test_size, int(seed))
    st.dataframe(comp.round(3), hide_index=True)
    best = comp.iloc[0]
    st.success(f"Model terbaik berdasarkan F1-Score: **{best['Model']}** (F1 = {best['F1-Score']:.3f})")
    fig, ax = plt.subplots(figsize=(9, 4))
    comp.melt(id_vars="Model", var_name="Metrik", value_name="Skor").pipe(
        lambda d: sns.barplot(data=d, x="Metrik", y="Skor", hue="Model", ax=ax)
    )
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", ncol=4, fontsize=8)
    show_fig(fig)

# ===========================================================================
# PREDIKSI
# ===========================================================================
elif page == "Prediksi":
    st.title("🔮 Prediksi Kelulusan Siswa Baru")

    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", utils.MODEL_NAMES, index=1)
    include_grades = c2.checkbox("Gunakan G1 & G2 (nilai periode 1 dan 2)", value=True)
    res = get_result(model_name, include_grades, 0.2, 42)
    X, _ = utils.get_xy(df, include_grades)

    st.markdown("Isi data siswa di bawah ini lalu klik **Prediksi**.")
    with st.form("form_prediksi"):
        values = {}
        cols = st.columns(3)
        for i, col in enumerate(X.columns):
            target = cols[i % 3]
            label = f"{col} - {utils.COLUMN_INFO.get(col, '')}"
            if pd.api.types.is_numeric_dtype(X[col]):
                lo, hi = int(X[col].min()), int(X[col].max())
                values[col] = target.slider(label, lo, hi, int(X[col].median()))
            else:
                opts = sorted(X[col].unique().tolist())
                values[col] = target.selectbox(label, opts, index=opts.index(X[col].mode()[0]))
        submitted = st.form_submit_button("Prediksi")

    if submitted:
        row = pd.DataFrame([values])[res["columns"]]
        pipe = res["pipeline"]
        pred = int(pipe.predict(row)[0])
        proba = float(pipe.predict_proba(row)[0][1])
        if pred == 1:
            st.success(f"✅ Prediksi: **LULUS** (probabilitas lulus {proba:.1%})")
        else:
            st.error(f"⚠️ Prediksi: **TIDAK LULUS** (probabilitas lulus {proba:.1%})")
        st.progress(proba)
        st.caption("Hasil ini hanya prediksi statistik dari data historis, bukan keputusan akhir.")

st.markdown("---")
st.caption("UAS Streamlit - Prediksi Kelulusan Siswa | Dataset: UCI Student Performance")
