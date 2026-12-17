# 🎓 Prediksi Kelulusan Siswa - Streamlit App

Aplikasi web Streamlit untuk UAS: **EDA → Preprocessing → Modeling → Metrik → Prediksi**
menggunakan dataset **Student Performance (Portugis)** dari UCI Machine Learning Repository.

**Target:** `Lulus` jika nilai akhir `G3 >= 10`, selain itu `Tidak Lulus`.

## Struktur Proyek
```
student-performance-app/
├── app.py                 # Antarmuka Streamlit
├── utils.py               # Load data, preprocessing, model, metrik
├── requirements.txt       # Dependensi
├── data/student-por.csv   # Dataset
├── .streamlit/config.toml # Tema
└── README.md
```

## Menjalankan di Komputer Lokal
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501

## Langkah 1 - Isi Identitas
Buka `app.py`, ubah bagian `STUDENT_INFO` (Nama, NIM, Kode Kelas).

## Langkah 2 - Upload ke GitHub
1. Buat akun di https://github.com lalu klik **New repository**.
2. Nama repo misalnya `student-performance-app`, pilih **Public**, klik **Create repository**.
3. Di folder proyek jalankan:
```bash
git init
git add .
git commit -m "UAS Streamlit prediksi kelulusan siswa"
git branch -M main
git remote add origin https://github.com/USERNAME/student-performance-app.git
git push -u origin main
```
(Alternatif tanpa git: di halaman repo klik **Add file → Upload files**, lalu seret semua isi folder proyek, termasuk folder `data` dan `.streamlit`.)

## Langkah 3 - Deploy ke Streamlit Community Cloud (gratis)
1. Buka https://share.streamlit.io lalu **Sign in with GitHub**.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Isi:
   - **Repository:** `USERNAME/student-performance-app`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - (opsional) **App URL:** pilih nama sendiri, mis. `kelulusan-siswa`
4. Klik **Deploy**, tunggu beberapa menit.
5. Salin link `https://nama-app-kamu.streamlit.app/` untuk dikumpulkan.

## Format Pengumpulan
```
NAMA        : TINI
NIM         : 241011402513
KODE KELAS  : 05TPLK004
DATASET     : Student Performance (Portugis) - UCI
Streamlit Link : https://nama-app-kamu.streamlit.app/
```

## Catatan Penting
- **G1 & G2** sangat berkorelasi dengan G3. Dengan keduanya, model sangat akurat; tanpa keduanya, prediksi jauh lebih sulit. Aplikasi menyediakan opsi untuk membandingkan keduanya.
- Kelas target tidak seimbang (~85% Lulus), sehingga model dievaluasi dengan precision, recall, F1, dan ROC-AUC, bukan hanya accuracy.
