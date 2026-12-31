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
5. [Hasil dan Analisis](#-hasil-dan-analisis)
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
| Accuracy | 0,4935 | **0,6224** |
| Macro Precision | 0,3331 | **0,4978** |
| Macro Recall | 0,3487 | **0,5708** |
| Macro F1 | 0,3193 | **0,5115** |
| Inference (ms/gambar) | 7,61 | **5,65** |
| Ukuran model (MB) | **6,64** | 20,93 |
| Waktu latih (menit) | **8,45** | 13,66 |

![Perbandingan model](results/model_comparison.png)

### Kinerja per kelas
Angka dihitung dari confusion matrix.

| Kelas | Jumlah uji | Recall CNN | Recall MobileNetV2 | F1 CNN | F1 MobileNetV2 |
|---|---|---|---|---|---|
| CBB | 138 | 0,457 | 0,565 | 0,353 | 0,447 |
| CBSD | 275 | 0,113 | 0,582 | 0,166 | 0,425 |
| CGM | 299 | 0,408 | 0,405 | 0,265 | 0,443 |
| CMD | 1.654 | 0,649 | 0,672 | 0,677 | 0,780 |
| Healthy | 325 | 0,117 | 0,631 | 0,137 | 0,462 |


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
1. **MobileNetV2 lebih baik di semua metrik kualitas.** Macro F1 naik dari 0,32 menjadi 0,51. Alasannya, MobileNetV2 sudah belajar fitur visual (tepi, tekstur, bentuk) dari ImageNet, sedangkan CNN belajar dari nol pada data yang sedikit dan tidak seimbang.
2. **Akurasi bisa menyesatkan pada data tidak seimbang.** Kelas CMD berisi 1.654 dari 2.691 gambar uji (sekitar 61,5%), sehingga model yang menebak "CMD" untuk semua gambar sudah mendapat akurasi sekitar 61,5%. Karena itu macro F1 dan recall per kelas dipakai sebagai ukuran utama.
3. **Percobaan awal CNN.** CNN versi pertama (tanpa Batch Normalization dan augmentasi) mendapat akurasi 60,83% tetapi macro F1 hanya 0,20, karena hampir semua gambar ditebak CMD. Setelah diperbaiki, akurasi turun menjadi 49,35% tetapi macro F1 naik menjadi 0,32, dan model mulai mengenali kelas lain.
4. **Kesalahan terbanyak MobileNetV2:** 201 gambar CMD ditebak Healthy, 198 ditebak CBSD, dan 107 ditebak CGM. Gambar CGM juga sering ditebak Healthy (75) dan CMD (53).
5. **CNN hampir selalu condong ke CMD.** Contohnya 399 gambar CMD ditebak CGM, dan 151 gambar CBSD ditebak CMD. Recall CBSD CNN hanya 11,3% dan Healthy 11,7%.
6. **Dugaan penyebab (belum diuji):** gejala beberapa penyakit singkong mirip secara visual, foto diambil di lapangan dengan latar dan cahaya yang beragam, dan datanya sangat tidak seimbang.
7. **Trade-off:** CNN lebih kecil (6,64 MB) dan lebih cepat dilatih, tetapi kualitasnya jauh di bawah MobileNetV2. Karena itu MobileNetV2 dipilih sebagai model utama aplikasi.

### Uji dengan foto dari internet
Foto dari Google dipakai untuk melihat perilaku model di luar data uji. Label asli foto belum dapat diverifikasi, jadi hasil ini hanya demonstrasi.

| Foto | Label sebenarnya | MobileNetV2 | CNN |
|---|---|---|---|
| Gambar contoh dari data uji | CMD | CMD (80,8%) | (isi jika sudah dicoba) |
| Foto daun hijau tanpa bercak | Belum terverifikasi (tampak sehat) | Healthy (67,7%) | CBSD (37,7%) |
| Foto daun berbercak cokelat dan kuning | Belum terverifikasi | CBSD (64,4%) | CMD (65,6%) |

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
- **Hasil absolut masih sedang** (akurasi MobileNetV2 62,24%, macro F1 0,51). Aplikasi ini prototipe untuk pembelajaran, bukan pengganti ahli pertanian.
- Waktu inferensi yang tertera diukur di Google Colab (GPU T4) dan sudah termasuk pemrosesan data, jadi bukan kecepatan di aplikasi web.

## 📚 Referensi

- Dataset: Crop Diseases Classification (mexwell), Kaggle. Berasal dari kompetisi Cassava Leaf Disease Classification.
- Sandler, M. dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.*
- TensorFlow, Keras, scikit-learn, dan Streamlit.
