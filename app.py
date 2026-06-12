import streamlit as st
import pandas as pd
import joblib
import os
import glob


st.markdown("""
<style>


/* Header */
.main-title {
    text-align: center;
    padding: 1rem;
    border-radius: 18px;
    background: linear-gradient(135deg, #1e3a8a, #2563eb);
    color: white;
    margin-bottom: 1rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}


.main-title h1{
    margin:0;
    font-size:2.3rem;
}

.main-title p{
    margin-top:8px;
    opacity:0.9;
}

/* Button */
.stButton > button {
    border-radius:12px;
    height:55px;
    font-size:18px;
    font-weight:600;
}

/* Metric Card */
.result-card {
    background: linear-gradient(135deg, #ffffff, #f8fafc);
    padding: 20px;
    border-radius: 16px;
    border-left: 6px solid #2563eb;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
}

/* Expander */
.streamlit-expanderHeader {
    font-weight:600;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius:15px;
    overflow:hidden;
}

</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)


FEATURE_NAMES = [
    "age", "job", "marital", "education", "default",
    "balance", "housing", "loan", "contact", "day",
    "month", "duration", "campaign", "pdays", "previous", "poutcome"
]

# Mapping nilai kategorikal → integer (sesuai LabelEncoder di notebook)
CATEGORICAL_OPTIONS = {
    "job": {
        "admin": 0, "blue-collar": 1, "entrepreneur": 2, "housemaid": 3,
        "management": 4, "retired": 5, "self-employed": 6, "services": 7,
        "student": 8, "technician": 9, "unemployed": 10, "unknown": 11
    },
    "marital": {"divorced": 0, "married": 1, "single": 2},
    "education": {"primary": 0, "secondary": 1, "tertiary": 2, "unknown": 3},
    "default": {"no": 0, "yes": 1},
    "housing": {"no": 0, "yes": 1},
    "loan": {"no": 0, "yes": 1},
    "contact": {"cellular": 0, "telephone": 1, "unknown": 2},
    "month": {
        "apr": 0, "aug": 1, "dec": 2, "feb": 3, "jan": 4, "jul": 5,
        "jun": 6, "mar": 7, "may": 8, "nov": 9, "oct": 10, "sep": 11
    },
    "poutcome": {"failure": 0, "other": 1, "success": 2, "unknown": 3},
}


NUMERIC_RANGES = {
    "age":      (18, 95, 35),
    "balance":  (-8019, 102127, 1000),
    "day":      (1, 31, 15),
    "duration": (0, 4918, 200),
    "campaign": (1, 63, 2),
    "pdays":    (-1, 871, -1),
    "previous": (0, 275, 0),
}


MODEL_INFO = {
    "Neural Network (NN)": {
        "no_hpo": "model_nn.joblib",
        "hpo": "model_nn_hpo.joblib",
        "scaler": "scaler.joblib",
        "icon": "🧠",
        "desc": "MLPClassifier"
    },

    "Support Vector Machine (SVM)": {
        "no_hpo": "model_svm.joblib",
        "hpo": "model_svm_hpo.joblib",
        "scaler": "scaler.joblib",
        "icon": "📐",
        "desc": "SVC"
    },

    "K-Nearest Neighbors (KNN)": {
        "no_hpo": "model_knn.joblib",
        "hpo": "model_knn_hpo.joblib",
        "scaler": "scaler.joblib",
        "icon": "📍",
        "desc": "KNN"
    },

    "Decision Tree (DT)": {
        "no_hpo": "model_dt.joblib",
        "hpo": "model_dt_hpo.joblib",
        "scaler": None,
        "icon": "🌳",
        "desc": "Decision Tree"
    }
}
MODEL_FOLDER = "model"


def get_available_models():
    """Return dict of available model files in the model/ folder."""
    available = {}
    for model_name, info in MODEL_INFO.items():
        for variant in ["no_hpo", "hpo"]:
            path = os.path.join(MODEL_FOLDER, info[variant])
            if os.path.exists(path):
                key = f"{model_name} ({'Tanpa HPO' if variant == 'no_hpo' else 'Dengan HPO'})"
                available[key] = path
    return available


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


def predict_label(prediction):
    if prediction == 0:
        return "No"
    elif prediction == 1:
        return "Yes "
    return str(prediction)



st.markdown("""
<div class="main-title">
    <h1>🏦 Bank Marketing Prediction</h1>
    <p>
        Prediksi kemungkinan nasabah berlangganan deposito berjangka
        menggunakan model Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.header("⚙️ Konfigurasi Model")

    # Pilih algoritma
    algo_choice = st.selectbox(
        "Pilih Algoritma",
        list(MODEL_INFO.keys()),
        format_func=lambda x: f"{MODEL_INFO[x]['icon']} {x}"
    )

    hpo_choice = st.radio(
        "Versi Model",
        ["Tanpa HPO", "Dengan HPO"],
        help="HPO = Hyperparameter Optimization (GridSearchCV / RandomizedSearchCV)"
    )

    variant_key = "no_hpo" if hpo_choice == "Tanpa HPO" else "hpo"
    model_filename = MODEL_INFO[algo_choice][variant_key]
    model_path = os.path.join(MODEL_FOLDER, model_filename)

    st.markdown("---")
    st.markdown(f"**File model:** `{model_filename}`")
    st.markdown(f"**Deskripsi:** {MODEL_INFO[algo_choice]['desc']}")

    if os.path.exists(model_path):
        try:
            model = load_model(model_path)
            st.success("✅ Model berhasil dimuat!")
        except Exception as e:
            st.error(f"❌ Gagal memuat model: {e}")
            st.stop()
    else:
        st.warning(
            f"⚠️ File `{model_filename}` tidak ditemukan di folder `model/`.\n\n"
        )

        available = get_available_models()
        if available:
            st.markdown("**Model yang tersedia:**")
            fallback_choice = st.selectbox("Gunakan model lain:", list(available.keys()))
            model_path = available[fallback_choice]
            try:
                model = load_model(model_path)
                st.success(f"✅ Menggunakan: {fallback_choice}")
            except Exception as e:
                st.error(f"❌ {e}")
                st.stop()
        else:
            st.error("Tidak ada file model sama sekali di folder `model/`.")
            st.stop()
            
scaler = None

if algo_choice != "Decision Tree (DT)":

    scaler_file = (
        MODEL_INFO[algo_choice]["scaler"]
        if hpo_choice == "Tanpa HPO"
        else MODEL_INFO[algo_choice]["scaler"]
    )

    scaler = joblib.load(
        os.path.join(MODEL_FOLDER, scaler_file)
    )

colA, colB, colC = st.columns(3)

with colA:
    st.metric("Jumlah Fitur", "16")

with colB:
    st.metric("Algoritma", algo_choice)

with colC:
    st.metric("Versi Model", hpo_choice)

tab1, tab2 = st.tabs([
    "📝 Input Manual",
    "📂 Upload CSV"
])

with tab1:
    st.header("📋 Input Data Nasabah")

    input_data = {}

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Data Pribadi")
        input_data["age"] = st.number_input(
            "Age (Usia)", min_value=18, max_value=95, value=35
        )
        input_data["job"] = st.selectbox(
            "Job (Pekerjaan)",
            list(CATEGORICAL_OPTIONS["job"].keys())
        )
        input_data["marital"] = st.selectbox(
            "Marital (Status Pernikahan)",
            list(CATEGORICAL_OPTIONS["marital"].keys())
        )
        input_data["education"] = st.selectbox(
            "Education (Pendidikan)",
            list(CATEGORICAL_OPTIONS["education"].keys())
        )
        input_data["default"] = st.selectbox(
            "Default (Kredit Macet?)",
            list(CATEGORICAL_OPTIONS["default"].keys())
        )
        input_data["balance"] = st.number_input(
            "Balance (Saldo Tahunan, €)", min_value=-8019, max_value=102127, value=1000
        )
    with col2:
        st.subheader("Data Pinjaman & Kontak")
        input_data["housing"] = st.selectbox(
            "Housing (Pinjaman Rumah?)",
            list(CATEGORICAL_OPTIONS["housing"].keys())
        )
        input_data["loan"] = st.selectbox(
            "Loan (Pinjaman Pribadi?)",
            list(CATEGORICAL_OPTIONS["loan"].keys())
        )
        input_data["contact"] = st.selectbox(
            "Contact (Jenis Komunikasi)",
            list(CATEGORICAL_OPTIONS["contact"].keys())
        )
        input_data["day"] = st.number_input(
            "Day (Hari Kontak)", min_value=1, max_value=31, value=15
        )
        input_data["month"] = st.selectbox(
            "Month (Bulan Kontak)",
            list(CATEGORICAL_OPTIONS["month"].keys())
        )
        input_data["duration"] = st.number_input(
            "Duration (Durasi Panggilan, detik)", min_value=0, max_value=4918, value=200
        )

    with col3:
        st.subheader("Data Kampanye")
        input_data["campaign"] = st.number_input(
            "Campaign (Jumlah Kontak Kampanye Ini)", min_value=1, max_value=63, value=2
        )
        input_data["pdays"] = st.number_input(
            "Pdays (Hari Sejak Kontak Terakhir, -1 = belum pernah)",
            min_value=-1, max_value=871, value=-1
        )
        input_data["previous"] = st.number_input(
            "Previous (Jumlah Kontak Sebelum Kampanye)", min_value=0, max_value=275, value=0
        )
        input_data["poutcome"] = st.selectbox(
            "Poutcome (Hasil Kampanye Sebelumnya)",
            list(CATEGORICAL_OPTIONS["poutcome"].keys())
        )

    encoded_data = {}
    for feat in FEATURE_NAMES:
        if feat in CATEGORICAL_OPTIONS:
            encoded_data[feat] = CATEGORICAL_OPTIONS[feat][input_data[feat]]
        else:
            encoded_data[feat] = input_data[feat]

    input_df = pd.DataFrame([encoded_data])[FEATURE_NAMES]

    with st.expander("🔍 Lihat Data yang Dimasukkan (setelah encoding)", expanded=False):
        # Tampilkan raw (string) dan encoded side by side
        raw_df = pd.DataFrame([input_data])[FEATURE_NAMES]
        st.markdown("**Data Asli (string):**")
        st.dataframe(raw_df, use_container_width=True)
        st.markdown("**Data Setelah Label Encoding:**")
        st.dataframe(input_df, use_container_width=True)



    print(type(model))

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        predict_btn = st.button("🔮 Prediksi", type="primary", use_container_width=True)

    if predict_btn:
        try:
            predict_data = input_df.copy()

            if scaler is not None:
                predict_data = scaler.transform(predict_data)

            prediction = model.predict(predict_data)[0]
            label = predict_label(prediction)

            st.markdown("""
            <h3>📊 Hasil Prediksi</h3>
            </div>
            """, unsafe_allow_html=True)

            if prediction == 1:
                st.success(f"{label}")
            else:
                st.error(f"{label}")

            st.markdown(
                f"Model yang digunakan: **{MODEL_INFO[algo_choice]['icon']} {algo_choice}** — {hpo_choice}"
            )

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(predict_data)[0]

                if hasattr(model, "classes_"):
                    class_labels = [predict_label(c) for c in model.classes_]
                else:
                    class_labels = [f"Class {i}" for i in range(len(proba))]

                proba_df = pd.DataFrame({
                    "Kelas": class_labels,
                    "Probabilitas": [f"{p * 100:.2f}%" for p in proba],
                    "Nilai": proba
                })

                st.subheader("📈 Probabilitas Prediksi")
                st.dataframe(proba_df[["Kelas", "Probabilitas"]], use_container_width=True)

                chart_data = pd.DataFrame({
                    "Probabilitas": proba
                }, index=class_labels)
                st.bar_chart(chart_data)

            else:
                st.info("ℹ️ Model ini tidak memiliki fungsi `predict_proba`, probabilitas tidak ditampilkan.")

        except Exception as e:
            st.error(f"❌ Terjadi error saat prediksi: {e}")

with tab2:
    st.header("📂 Upload CSV untuk Prediksi Massal")

    template_df = pd.DataFrame(columns=FEATURE_NAMES)

    st.download_button(
        "📄 Download Template CSV",
        template_df.to_csv(index=False),
        "template_bank_marketing.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload file CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            csv_df = pd.read_csv(uploaded_file)

            st.subheader("Preview Data")
            st.dataframe(csv_df.head(), use_container_width=True)

            if st.button("🚀 Prediksi CSV", type="primary", use_container_width=True):

                predict_df = csv_df.copy()

                # Encoding kolom kategorikal
                for col, mapping in CATEGORICAL_OPTIONS.items():
                    if col in predict_df.columns:
                        predict_df[col] = predict_df[col].map(mapping)
                        
                with st.expander("🔍 Lihat Data Setelah Label Encoding", expanded=False):
                    st.dataframe(
                        predict_df,
                        use_container_width=True
                    )

                # Pastikan urutan kolom sesuai training
                predict_df = predict_df[FEATURE_NAMES]
                
                if scaler is not None:
                    predict_df = scaler.transform(predict_df)

                predictions = model.predict(predict_df)

                result_df = csv_df.copy()
                result_df["prediction"] = [
                    "Yes" if p == 1 else "No"
                    for p in predictions
                ]

                st.success("✅ Prediksi selesai")

                st.dataframe(
                    result_df,
                    use_container_width=True
                )
                
                summary = pd.DataFrame({
                    "Jumlah": [
                        (predictions == 0).sum(),
                        (predictions == 1).sum()
                    ]
                }, index=["No", "Yes"])

                st.bar_chart(summary)

                csv_result = result_df.to_csv(index=False)

                st.download_button(
                    label="📥 Download Hasil Prediksi",
                    data=csv_result,
                    file_name="hasil_prediksi.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"❌ Error membaca CSV: {e}")
            