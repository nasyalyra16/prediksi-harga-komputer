# Prediksi Harga Komputer

Aplikasi web (Streamlit) untuk memprediksi harga komputer berdasarkan spesifikasinya.
Dibuat untuk Tugas Praktikum 10 (Model Deployment dengan Streamlit), Data Mining.

## Dataset
*Computers* (paket Ecdat, koleksi Rdatasets): harga dan spesifikasi komputer di Amerika Serikat,
Januari 1993 - November 1995. Sebanyak 6.259 baris, menjadi 6.183 baris setelah duplikat dihapus.
Sumber: https://vincentarelbundock.github.io/Rdatasets/

| Atribut | Keterangan |
|---|---|
| price (target) | Harga komputer (US$) |
| speed | Kecepatan CPU (MHz) |
| hd | Kapasitas hard disk (MB) |
| ram | Kapasitas RAM (MB) |
| screen | Ukuran layar (inci) |
| ads | Jumlah iklan penawaran |
| trend | Indeks waktu (1 = Januari 1993, 35 = November 1995) |
| cd, multi, premium | Memiliki CD-ROM, multimedia, merek premium (ya/tidak) |

## Model
- Algoritma: regresi linear berganda.
- Pipeline (`model_harga_komputer.pkl`): StandardScaler (fitur numerik) + OneHotEncoder (fitur ya/tidak) + LinearRegression, disimpan dengan joblib.
- Pembagian data: 80% latih (4.946) dan 20% uji (1.237), `random_state=42`.
- Evaluasi pada data uji: R² = 0,780; MAE = US$ 197,10; RMSE = US$ 269,68.
- Versi library saat pelatihan: scikit-learn 1.6.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0.

## Fitur aplikasi
- 9 input (numerik dengan `selectbox` dan `number_input`, kategorikal dengan `radio`).
- Model dimuat dengan caching (`st.cache_resource`).
- Validasi input, peringatan untuk nilai di luar rentang data latih, dan penanganan error (file model tidak ditemukan, prediksi gagal).
- Informasi model dan grafik perbandingan harga prediksi dengan harga pada dataset.

## Cara menjalankan
```
pip install -r requirements.txt
streamlit run komputer_app.py
```

## Struktur proyek
```
komputer_app.py            # kode aplikasi Streamlit
model_harga_komputer.pkl   # pipeline hasil serialisasi
requirements.txt           # dependensi
README.md
```
