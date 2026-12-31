# cassavacare-ai
Cassava leaf disease classification using CNN and MobileNetV2 with Streamlit
# 🌿 CassavaCare AI

**CassavaCare AI: Cassava Leaf Disease Classification Using CNN and MobileNetV2**

Aplikasi web untuk mengenali penyakit pada daun singkong dari sebuah foto. Proyek ini membandingkan dua model deep learning, yaitu **CNN buatan sendiri** dan **MobileNetV2** (transfer learning), lalu menampilkannya dalam aplikasi **Streamlit**.

- **Mata kuliah:** Pembelajaran Mesin (Ujian Akhir), Informatika, Universitas Muhammadiyah Malang
- **Nama:** Nafisa Khalila Rahman
- **NIM:** 202510370110075
- **Tema:** Agriculture
- **Jenis data:** Gambar (Image)

## 📋 Daftar Isi

1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Dataset](#-dataset)
3. [Langkah-Langkah Instalasi](#-langkah-langkah-instalasi)
4. [Deskripsi Model](#-deskripsi-model)
5. [Analisis](#-analisis)
6. [Tautan Demo Langsung](#-tautan-demo-langsung)
7. [Struktur Proyek](#-struktur-proyek)
8. [Keterbatasan](#-keterbatasan)
9. [Referensi](#-referensi)

## 🎯 Deskripsi Proyek

### Latar belakang
Singkong (cassava) adalah tanaman pangan penting. Penyakit pada daunnya, seperti mosaik dan garis cokelat, dapat menurunkan hasil panen. Petani biasanya mengenali penyakit ini dengan mata, padahal gejala beberapa penyakit mirip satu sama lain sehingga mudah tertukar.

### Tujuan
1. Membuat sistem klasifikasi penyakit daun singkong berbasis gambar.
2. Membandingkan dua model deep learning (CNN dan MobileNetV2) dengan metrik yang relevan, bukan hanya akurasi.
3. Menyediakan aplikasi web yang bisa dipakai siapa saja untuk mencoba model.

## 📊 Dataset

- **Nama:** Crop Diseases Classification (asal data: kompetisi *Cassava Leaf Disease Classification*)
- **Sumber:** Kaggle, https://www.kaggle.com/datasets/mexwell/crop-diseases-classification
- **Jumlah gambar:** 17.938 foto daun singkong (JPG)
- **Jumlah kelas:** 5, tanpa menggabung atau memilih sebagian kelas
- **Augmentasi untuk menambah jumlah data:** tidak dipakai. Jumlah gambar asli sudah di atas syarat 5.000.

| Kelas | Arti | Jumlah gambar |
|---|---|---|
| CMD | Cassava Mosaic Disease | 11.027 |
| Healthy | Daun sehat | 2.166 |
| CGM | Cassava Green Mottle | 1.993 |
| CBSD | Cassava Brown Streak Disease | 1.831 |
| CBB | Cassava Bacterial Blight | 921 |

**Data sangat tidak seimbang:** kelas CMD sekitar 61% dari seluruh data, sedangkan CBB hanya sekitar 5%.

### Pembagian data
Data dibagi per kelas (stratified) dengan `random_state=42`, dan kedua model memakai pembagian yang sama.

| Bagian | Jumlah | Fungsi |
|---|---|---|
| Latih (train) | 12.556 | Melatih model |
| Validasi (val) | 2.691 | Memantau pelatihan |
| Uji (test) | 2.691 | Evaluasi akhir |

### Prapemrosesan
- Semua gambar diubah ukurannya menjadi 224 x 224 piksel.
- Skala piksel disesuaikan dengan kebutuhan masing-masing model (0 sampai 1 untuk CNN, -1 sampai 1 untuk MobileNetV2).
- **Augmentasi saat pelatihan** (acak, hanya pada data latih): dibalik horizontal dan vertikal, diputar sampai 15%, dan diperbesar (zoom) sampai 15%. Ini tidak menambah file data.
- **Bobot kelas (class weight)** dipakai supaya kelas yang jarang (seperti CBB) tidak diabaikan model.

## ⚙️ Langkah-Langkah Instalasi

Pastikan Python sudah terpasang di komputer.

1. **Clone repositori**
   ```bash
   git clone https://github.com/nafisakhalila/cassavacare-ai.git
   cd cassavacare-ai
   ```
2. **Buat virtual environment (disarankan)**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```
3. **Pasang dependensi**
   ```bash
   pip install -r requirements.txt
   pip install streamlit
   ```
4. **Jalankan aplikasi**
   ```bash
   python -m streamlit run app.py
   ```
5. Buka alamat yang muncul di terminal (biasanya `http://localhost:8501`).

Dependensi utama: TensorFlow 2.22.0, Pillow, Pandas, NumPy, dan Streamlit.

## 🧠 Deskripsi Model

### Model 1: CNN buatan sendiri
- 5 blok konvolusi (32, 64, 128, 128, 256 filter). Tiap blok berisi Conv2D, Batch Normalization, ReLU, dan MaxPooling.
- Dilanjutkan Global Average Pooling, Dense 128 unit, Dropout 0,4, dan lapisan keluaran softmax 5 kelas.
- Optimizer Adam (learning rate 1e-3). Learning rate turun otomatis kalau hasil validasi macet (`ReduceLROnPlateau`).
- `EarlyStopping` (sabar 5 epoch), maksimal 30 epoch.
- Dilatih dari nol (tanpa bobot awal).

### Model 2: MobileNetV2 (transfer learning)
- Memakai bobot awal **ImageNet** tanpa lapisan klasifikasi bawaan, lalu ditambah Global Average Pooling, Dropout 0,3, dan Dense softmax 5 kelas.
- **Tahap 1:** bagian dasar dibekukan, hanya lapisan baru yang dilatih (Adam 1e-3, maksimal 10 epoch).
- **Tahap 2 (fine-tuning):** 30 lapisan terakhir dibuka dan dilatih dengan learning rate kecil (Adam 1e-5, maksimal 10 epoch).
- `EarlyStopping` (sabar 3 epoch) di tiap tahap.

Kedua model memakai augmentasi, bobot kelas, dan pembagian data yang sama, supaya perbandingannya adil.

## 📈 Hasil dan Analisis

### Perbandingan pada data uji (2.691 gambar)

| Metrik | CNN | MobileNetV2 |
|---|---|---|
| Accuracy | **0,6730** | 0,6247 |
| Macro Precision | **0,5458** | 0,5009 |
| Macro Recall | **0,5955** | 0,5708 |
| Macro F1 | **0,5562** | 0,5178 |
| Inference (ms/gambar) | 7,62 | **4,22** |
| Ukuran model (MB) | **6,64** | 20,93 |
| Waktu latih (menit) | 30,58 | **12,03** |

![Perbandingan model](results/model_comparison.png)

### Kinerja per kelas
Angka dihitung dari confusion matrix.

| Kelas | Jumlah uji | Recall CNN | Recall MobileNetV2 | F1 CNN | F1 MobileNetV2 |
|---|---|---|---|---|---|
| CBB | 138 | 0,565 | 0,522 | 0,481 | 0,462 |
| CBSD | 275 | 0,495 | 0,491 | 0,548 | 0,456 |
| CGM | 299 | 0,589 | 0,475 | 0,442 | 0,421 |
| CMD | 1.654 | 0,744 | 0,668 | 0,827 | 0,777 |
| Healthy | 325 | 0,585 | 0,698 | 0,483 | 0,472 |


### 💻 Grafik Accuracy dan Loss

<details open>
<summary><b>CNN</b></summary>

![Accuracy dan Loss CNN](results/cnn_accuracy_loss.png)

</details>

<details open>
<summary><b>MobileNetV2</b></summary>

![Accuracy dan Loss MobileNetV2](results/mobilenetv2_accuracy_loss.png)

</details>

### Confusion matrix
| CNN | MobileNetV2 |
|---|---|
| ![CNN](results/confusion_matrix_CNN.png) | ![MobileNetV2](results/confusion_matrix_MobileNetV2.png) |


### Analisis
1. **CNN lebih baik di accuracy dan macro F1.** Accuracy 67,3% vs 62,5%, macro F1 0,556 vs 0,518.
2. **Accuracy bisa menyesatkan.** CMD mencakup 61,5% data uji, jadi menebak "CMD" terus sudah mendapat accuracy 61,5%. Karena itu macro F1 dan recall per kelas juga diperhatikan.
3. **Kesalahan terbanyak MobileNetV2:** CMD ditebak Healthy (220), CGM (200), dan CBSD (108).
4. **Kesalahan terbanyak CNN:** CMD ditebak CGM (233) dan Healthy (124), serta CGM ditebak Healthy (84).
5. **Dugaan penyebab (belum diuji):** gejala antar penyakit mirip, kondisi foto lapangan beragam, data tidak seimbang, dan fine-tuning MobileNetV2 belum optimal.
6. **Trade-off:** CNN lebih akurat dan lebih kecil (6,64 MB). MobileNetV2 lebih cepat dilatih dan lebih cepat saat inference.

## 🚀 Tautan Demo Langsung

**Aplikasi web (Streamlit Community Cloud):** [Buka CassavaCare AI](https://cassavacare-ai-af5fudtwqbwauc8vzvwgyq.streamlit.app/)
Fitur aplikasi:
- **Prediksi:** unggah foto daun singkong atau pilih gambar contoh, pilih model (MobileNetV2 atau CNN), lalu lihat hasil, tingkat keyakinan, dan grafik probabilitas tiap kelas. Muncul peringatan kalau keyakinan di bawah 60%.
- **Perbandingan Model:** tabel metrik, grafik, dan confusion matrix kedua model.
- **Tentang:** ringkasan dataset, model, dan keterbatasan.

## 📁 Struktur Proyek

```
cassavacare-ai/
├── app.py                  # Aplikasi Streamlit
├── requirements.txt        # Dependensi
├── README.md
├── models/
│   ├── class_names.json
│   ├── cnn_model.keras
│   └── mobilenetv2_model.keras
├── results/                # Tabel dan grafik hasil evaluasi
├── assets/contoh/          # Gambar contoh untuk demo
└── notebooks/              # Notebook pelatihan (Google Colab)
```

## ⚠️ Keterbatasan

- **Data tidak seimbang.** Kelas CMD sekitar 61% dan CBB hanya sekitar 5%, sehingga kelas kecil lebih sulit dikenali.
- **Model hanya mengenal 5 kelas daun singkong.** Foto selain daun singkong tetap diprediksi sebagai salah satu dari 5 kelas itu, kadang dengan keyakinan tinggi.
- **Foto dari luar dataset** (latar, cahaya, dan sudut berbeda) bisa menurunkan akurasi.
- **Hasil masih sedang** (akurasi CNN 67,3%, macro F1 0,56)."
- Waktu inferensi yang tertera diukur di Google Colab (GPU T4) dan sudah termasuk pemrosesan data, jadi bukan kecepatan di aplikasi web.

## 📚 Referensi

- Dataset: Crop Diseases Classification (mexwell), Kaggle. Berasal dari kompetisi Cassava Leaf Disease Classification.
- Sandler, M. dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.*
- TensorFlow, Keras, scikit-learn, dan Streamlit.
