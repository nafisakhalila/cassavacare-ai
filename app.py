import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="CassavaCare AI", page_icon="🌿", layout="wide")

BASE = Path(__file__).parent
MODELS = BASE / "models"
RESULTS = BASE / "results"
CONTOH = BASE / "assets" / "contoh"

FILE_MODEL = {"MobileNetV2": "mobilenetv2_model.keras", "CNN": "cnn_model.keras"}
PENYAKIT = {
    "CBB": "Cassava Bacterial Blight (hawar bakteri)",
    "CBSD": "Cassava Brown Streak Disease (garis cokelat)",
    "CGM": "Cassava Green Mottle (bercak hijau)",
    "CMD": "Cassava Mosaic Disease (mosaik)",
    "Healthy": "Daun sehat",
}


@st.cache_resource
def muat_model(nama):
    return tf.keras.models.load_model(MODELS / FILE_MODEL[nama], compile=False)


@st.cache_data
def muat_kelas():
    with open(MODELS / "class_names.json") as f:
        return json.load(f)


def prediksi(model, gambar):
    gambar = ImageOps.exif_transpose(gambar).convert("RGB").resize((224, 224))
    x = np.expand_dims(np.asarray(gambar, dtype=np.float32), axis=0)
    return model.predict(x, verbose=0)[0]


st.title("🌿 CassavaCare AI")
st.caption("Klasifikasi penyakit daun singkong menggunakan CNN dan MobileNetV2")

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi", "📊 Perbandingan Model", "ℹ️ Tentang"])
kelas = muat_kelas()

with tab1:
    kiri, kanan = st.columns(2)
    with kiri:
        pilihan = st.radio("Pilih model", list(FILE_MODEL), horizontal=True)
        berkas = st.file_uploader("Unggah foto daun singkong", type=["jpg", "jpeg", "png"])
        contoh = sorted(CONTOH.glob("*.jpg")) if CONTOH.exists() else []
        pilih_contoh = None
        if contoh:
            pilih_contoh = st.selectbox("Atau pilih gambar contoh", ["-"] + [c.name for c in contoh])

        gambar = None
        if berkas is not None:
            gambar = Image.open(berkas)
        elif pilih_contoh and pilih_contoh != "-":
            gambar = Image.open(CONTOH / pilih_contoh)
        if gambar is not None:
            st.image(gambar, caption="Gambar yang dianalisis", use_container_width=True)

    with kanan:
        if gambar is None:
            st.info("Unggah foto atau pilih gambar contoh untuk memulai.")
        else:
            with st.spinner("Menganalisis gambar..."):
                probabilitas = prediksi(muat_model(pilihan), gambar)
            idx = int(np.argmax(probabilitas))
            st.subheader(f"Hasil: {PENYAKIT[kelas[idx]]}")
            st.metric("Tingkat keyakinan", f"{probabilitas[idx]:.1%}")
            if probabilitas[idx] < 0.6:
                st.warning("Keyakinan model rendah. Hasil ini sebaiknya tidak dijadikan patokan.")
            tabel = pd.DataFrame({"Kelas": kelas, "Probabilitas": probabilitas}).set_index("Kelas")
            st.bar_chart(tabel)

with tab2:
    st.subheader("Perbandingan CNN dan MobileNetV2 pada data uji")
    st.dataframe(pd.read_csv(RESULTS / "model_comparison.csv"), use_container_width=True)
    st.image(str(RESULTS / "model_comparison.png"), width=500)
    c1, c2 = st.columns(2)
    c1.image(str(RESULTS / "confusion_matrix_CNN.png"), caption="Confusion matrix CNN")
    c2.image(str(RESULTS / "confusion_matrix_MobileNetV2.png"), caption="Confusion matrix MobileNetV2")
    st.subheader("Kurva akurasi dan loss")
    for nama, berkas in [("CNN", "cnn_accuracy_loss.png"),
                         ("MobileNetV2", "mobilenetv2_accuracy_loss.png")]:
        file_kurva = RESULTS / berkas
        if file_kurva.exists():
            st.markdown(f"**{nama}**")
            st.image(str(file_kurva))

    st.subheader("Laporan klasifikasi per kelas")
    for nama in ["CNN", "MobileNetV2"]:
        file_laporan = RESULTS / f"classification_report_{nama}.csv"
        if file_laporan.exists():
            st.markdown(f"**{nama}**")
            st.dataframe(pd.read_csv(file_laporan, index_col=0).round(4),
                         use_container_width=True)

with tab3:

    st.markdown("""
**CassavaCare AI** membantu mengenali penyakit pada daun singkong dari sebuah foto.

- **Dataset:** Crop Diseases Classification (Kaggle, mexwell), asal kompetisi Cassava Leaf Disease.
- **Kelas:** CBB, CBSD, CGM, CMD, dan Healthy.
- **Model:** CNN buatan sendiri dan MobileNetV2 (transfer learning).

**Keterbatasan:** data sangat tidak seimbang (kelas CMD sekitar 61%), sehingga kelas lain lebih sulit dikenali.
Aplikasi ini adalah prototipe pembelajaran, bukan pengganti ahli pertanian.
""")