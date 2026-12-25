import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Breast Cancer Data Mining App",
    page_icon="🩺",
    layout="wide"
)

sns.set_theme(style="whitegrid")


# ==============================================================================
# FUNGSI LOAD & PREPROCESSING DATA (DENGAN CACHE)
# ==============================================================================
@st.cache_data
def load_and_clean_data(file_source):
    df_raw = pd.read_csv(file_source)
    raw_shape = df_raw.shape
    duplicates = df_raw.duplicated().sum()
    missing_cols = df_raw.isnull().sum()[df_raw.isnull().sum() > 0]

    df = df_raw.copy()
    if 'id' in df.columns:
        df = df.set_index('id')
    df = df.drop(columns=['Unnamed: 32'], errors='ignore')

    if not pd.api.types.is_numeric_dtype(df['diagnosis']):
        df['diagnosis'] = df['diagnosis'].astype(str).str.strip().map({'M': 1, 'B': 0})

    return df_raw, df, raw_shape, duplicates, missing_cols

@st.cache_resource
def train_models(df, test_size=0.2, random_state=42):
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=random_state)
    }

    trained_models = {}
    evaluation_results = []
    reports = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model

        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        evaluation_results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision (M)': precision_score(y_test, y_pred),
            'Recall (M)': recall_score(y_test, y_pred),
            'F1-Score (M)': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        })
        reports[name] = classification_report(
            y_test, y_pred, target_names=['Benign (0)', 'Malignant (1)'], output_dict=True
        )

    df_summary = pd.DataFrame(evaluation_results).sort_values(by='Accuracy', ascending=False)
    return X, X_train, X_test, y_train, y_test, scaler, X_test_scaled, trained_models, df_summary, reports


# ==============================================================================
# SIDEBAR - NAVIGASI & UPLOAD DATA
# ==============================================================================
st.sidebar.title("🩺 Navigasi & Konfigurasi")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset (opsional)", type=["csv"])

if uploaded_file is not None:
    data_source = uploaded_file
else:
    data_source = "data.csv"

try:
    df_raw, df, raw_shape, duplicates, missing_cols = load_and_clean_data(data_source)
except FileNotFoundError:
    st.error("File `data.csv` tidak ditemukan di direktori ini. Silakan upload file CSV melalui sidebar atau letakkan `data.csv` di folder yang sama dengan `app.py`.")
    st.stop()

test_size = st.sidebar.slider("Proporsi Data Test (%)", min_value=10, max_value=40, value=20, step=5) / 100.0
random_state = st.sidebar.number_input("Random State", value=42, step=1)

X, X_train, X_test, y_train, y_test, scaler, X_test_scaled, trained_models, df_summary, reports = train_models(
    df, test_size=test_size, random_state=int(random_state)
)

menu = st.sidebar.radio(
    "Pilih Tahapan:",
    [
        "1. Overview & Cleaning",
        "2. Evaluasi & Perbandingan Model",
        "3. Feature Importance",
        "4. Prediksi Pasien Baru"
    ]
)

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🔬 Breast Cancer Wisconsin — Data Mining Dashboard")
st.markdown("Klasifikasi biner tumor payudara (**Benign / Jinak** vs **Malignant / Ganas**) menggunakan **Logistic Regression**, **Random Forest**, dan **SVM (RBF)**.")
st.divider()

# ==============================================================================
# HALAMAN 1: OVERVIEW & CLEANING
# ==============================================================================
if menu == "1. Overview & Cleaning":
    st.header("1. Data Cleaning & Preprocessing")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dimensi Awal", f"{raw_shape[0]} x {raw_shape[1]}")
    col2.metric("Dimensi Bersih", f"{df.shape[0]} x {df.shape[1]}")
    col3.metric("Baris Duplikat", int(duplicates))
    col4.metric("Kolom Missing", len(missing_cols))

    st.subheader("Distribusi Kelas Target (`diagnosis`)")
    col_chart, col_info = st.columns([2, 1])

    with col_chart:
        counts = df['diagnosis'].value_counts().rename(index={0: 'Benign (0)', 1: 'Malignant (1)'})
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=['#2ecc71', '#e74c3c'], legend=False, ax=ax)
        ax.set_ylabel("Jumlah Pasien")
        ax.set_title("Distribusi Benign vs Malignant")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
        st.pyplot(fig)

    with col_info:
        st.markdown("**Langkah Cleaning yang Diterapkan:**")
        st.markdown("""
        - Menjadikan kolom `id` sebagai index DataFrame.
        - Menghapus kolom kosong `Unnamed: 32`.
        - Encoding target `diagnosis`: `M → 1`, `B → 0`.
        - Scaling fitur numerik dengan `StandardScaler` (*fit* hanya pada `X_train` untuk mencegah *data leakage*).
        """)
        if len(missing_cols) > 0:
            st.warning(f"Kolom dengan missing values terdeteksi:\n\n{missing_cols.to_dict()}")

    st.subheader("Preview Dataset Bersih")
    st.dataframe(df.head(10), use_container_width=True)

# ==============================================================================
# HALAMAN 2: EVALUASI & PERBANDINGAN MODEL
# ==============================================================================
elif menu == "2. Evaluasi & Perbandingan Model":
    st.header("2. Evaluasi & Perbandingan Model")

    st.subheader("Ringkasan Performa Model")
    st.dataframe(
        df_summary.style.format({
            'Accuracy': '{:.4f}',
            'Precision (M)': '{:.4f}',
            'Recall (M)': '{:.4f}',
            'F1-Score (M)': '{:.4f}',
            'ROC-AUC': '{:.4f}'
        }).highlight_max(axis=0, subset=['Accuracy', 'Precision (M)', 'Recall (M)', 'F1-Score (M)', 'ROC-AUC'], color='#d4efdf'),
        use_container_width=True
    )

    st.subheader("Confusion Matrix")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, model) in zip(axes, trained_models.items()):
        y_pred = model.predict(X_test_scaled)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign (0)', 'Malignant (1)'])
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f'Confusion Matrix\n{name}')
        ax.grid(False)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Detail Classification Report")
    selected_model = st.selectbox("Pilih model untuk melihat detail report:", list(trained_models.keys()))
    report_df = pd.DataFrame(reports[selected_model]).transpose()
    st.dataframe(report_df.style.format('{:.3f}'), use_container_width=True)

# ==============================================================================
# HALAMAN 3: FEATURE IMPORTANCE
# ==============================================================================
elif menu == "3. Feature Importance":
    st.header("3. Fitur Sel Tumor Paling Berpengaruh (Random Forest)")
    top_n = st.slider("Tampilkan Top-N Fitur:", min_value=5, max_value=30, value=10)

    rf_model = trained_models['Random Forest']
    feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.4)))
    sns.barplot(
        x=feat_imp.head(top_n),
        y=feat_imp.head(top_n).index,
        hue=feat_imp.head(top_n).index,
        palette='viridis',
        legend=False,
        ax=ax
    )
    ax.set_title(f'Top {top_n} Fitur Sel Tumor Paling Berpengaruh')
    ax.set_xlabel('Feature Importance Score')
    ax.set_ylabel('Fitur')
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("Lihat Tabel Skor Semua Fitur"):
        st.dataframe(feat_imp.reset_index().rename(columns={'index': 'Fitur', 0: 'Importance'}), use_container_width=True)

# ==============================================================================
# HALAMAN 4: PREDIKSI PASIEN BARU
# ==============================================================================
elif menu == "4. Prediksi Pasien Baru":
    st.header("4. Prediksi / Inference Data Pasien")

    model_choice = st.selectbox("Pilih Algoritma Prediksi:", list(trained_models.keys()), index=2)
    input_mode = st.radio("Metode Input:", ["Pilih dari Data Test", "Input Manual"], horizontal=True)

    if input_mode == "Pilih dari Data Test":
        sample_idx = st.selectbox("Pilih ID Pasien dari X_test:", X_test.index.tolist())
        sample_df = X_test.loc[[sample_idx]]
        actual_label = "Malignant (Ganas)" if y_test.loc[sample_idx] == 1 else "Benign (Jinak)"

        st.dataframe(sample_df, use_container_width=True)

        if st.button("Jalankan Prediksi", type="primary"):
            model = trained_models[model_choice]
            sample_scaled = scaler.transform(sample_df[X.columns])
            pred = model.predict(sample_scaled)[0]
            prob = model.predict_proba(sample_scaled)[0]

            pred_label = "Malignant (Ganas)" if pred == 1 else "Benign (Jinak)"
            col_res1, col_res2, col_res3 = st.columns(3)
            col_res1.metric("Hasil Prediksi", pred_label)
            col_res2.metric("Label Sebenarnya", actual_label)
            col_res3.metric("Probabilitas Malignant", f"{prob[1]*100:.2f}%")

            if pred == 1:
                st.error(f"Pasien **{sample_idx}** diprediksi **Malignant (Ganas)** — Benign: {prob[0]*100:.2f}% | Malignant: {prob[1]*100:.2f}%")
            else:
                st.success(f"Pasien **{sample_idx}** diprediksi **Benign (Jinak)** — Benign: {prob[0]*100:.2f}% | Malignant: {prob[1]*100:.2f}%")

    else:
        st.markdown("Masukkan nilai fitur sel tumor (default diisi dengan nilai rata-rata dataset):")
        input_data = {}
        cols = st.columns(3)
        for idx, col_name in enumerate(X.columns):
            with cols[idx % 3]:
                input_data[col_name] = st.number_input(
                    col_name,
                    value=float(X[col_name].mean()),
                    format="%.4f"
                )

        if st.button("Prediksi Input Manual", type="primary"):
            sample_df = pd.DataFrame([input_data])
            model = trained_models[model_choice]
            sample_scaled = scaler.transform(sample_df[X.columns])
            pred = model.predict(sample_scaled)[0]
            prob = model.predict_proba(sample_scaled)[0]

            if pred == 1:
                st.error(f"Hasil Prediksi ({model_choice}): **Malignant (Ganas)** — Benign: {prob[0]*100:.2f}% | Malignant: {prob[1]*100:.2f}%")
            else:
                st.success(f"Hasil Prediksi ({model_choice}): **Benign (Jinak)** — Benign: {prob[0]*100:.2f}% | Malignant: {prob[1]*100:.2f}%")