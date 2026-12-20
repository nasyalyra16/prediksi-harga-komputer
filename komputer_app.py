import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Harga Komputer",
    page_icon="💻",
    layout="centered",
)

# ---------------------------------------------------------------- Konstanta
MODEL_PATH = "model_harga_komputer.pkl"
FITUR = ["speed", "hd", "ram", "screen", "ads", "trend", "cd", "multi", "premium"]

# Rentang nilai pada data latih (dataset Computers setelah duplikat dihapus)
RENTANG_LATIH = {
    "speed": (25, 100),
    "hd": (80, 2100),
    "ram": (2, 32),
    "screen": (14, 17),
    "ads": (39, 339),
    "trend": (1, 35),
}
NAMA_FITUR = {
    "speed": "Kecepatan CPU",
    "hd": "Hard disk",
    "ram": "RAM",
    "screen": "Ukuran layar",
    "ads": "Jumlah iklan",
    "trend": "Indeks waktu",
}
# Hasil evaluasi pada data uji (dari proses pelatihan)
METRIK = {"R²": 0.780, "MAE (US$)": 197.10, "RMSE (US$)": 269.68}
HARGA = {"Termurah": 949, "Rata-rata": 2221.84, "Termahal": 5399}
PILIHAN_YN = {"Tidak": "no", "Ya": "yes"}


@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


# ------------------------------------------------- Memuat model (error handling)
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# ------------------------------------------------------------------ Tampilan
st.title("💻 Prediksi Harga Komputer")
st.write(
    "Masukkan spesifikasi komputer untuk memperoleh estimasi harga "
    "(dalam US dollar) berdasarkan model regresi linear berganda."
)

with st.expander("ℹ️ Informasi model"):
    st.markdown(
        "- **Algoritma:** regresi linear berganda (pipeline: StandardScaler + "
        "OneHotEncoder + LinearRegression)\n"
        "- **Dataset:** *Computers* (paket Ecdat, Rdatasets), harga dan "
        "spesifikasi komputer di Amerika Serikat, Januari 1993 – November 1995; "
        "6.183 baris setelah duplikat dihapus (4.946 data latih, 1.237 data uji)\n"
        "- **Target:** price (harga, US$)\n"
        "- **Fitur:** speed, hd, ram, screen, ads, trend, cd, multi, premium"
    )
    st.caption("Metrik evaluasi pada data uji:")
    st.table(pd.DataFrame([METRIK], index=["Nilai"]))

st.subheader("Spesifikasi Komputer")
kol1, kol2 = st.columns(2)
with kol1:
    speed = st.selectbox("Kecepatan CPU (MHz)", [25, 33, 50, 66, 75, 100], index=3)
    ram = st.selectbox("RAM (MB)", [2, 4, 8, 16, 24, 32], index=2)
    screen = st.selectbox("Ukuran layar (inci)", [14, 15, 17], index=1)
    hd = st.number_input("Hard disk (MB)", 0, 5000, 500, step=10)
with kol2:
    ads = st.number_input("Jumlah iklan penawaran (ads)", 0, 1000, 250, step=1)
    trend = st.number_input("Indeks waktu (1 = Jan 1993, 35 = Nov 1995)", 1, 60, 20, step=1)
    cd = st.radio("Memiliki CD-ROM?", list(PILIHAN_YN), index=1, horizontal=True)
    multi = st.radio("Memiliki multimedia?", list(PILIHAN_YN), index=0, horizontal=True)
    premium = st.radio("Merek premium?", list(PILIHAN_YN), index=1, horizontal=True)

# ------------------------------------------------------------ Tombol prediksi
if st.button("Prediksi Harga"):
    nilai = {
        "speed": speed, "hd": hd, "ram": ram, "screen": screen,
        "ads": ads, "trend": trend,
        "cd": PILIHAN_YN[cd], "multi": PILIHAN_YN[multi], "premium": PILIHAN_YN[premium],
    }

    # Validasi aturan: hard disk tidak boleh 0
    if hd <= 0:
        st.error("Kapasitas hard disk harus lebih dari 0 MB.")
    else:
        # Validasi ekstrapolasi: peringatan bila di luar rentang data latih
        luar = [
            f"{NAMA_FITUR[f]} ({nilai[f]})"
            for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai berikut berada di luar rentang data latih: "
                + ", ".join(luar)
                + ". Prediksi kurang reliable."
            )

        # Inferensi dengan penanganan error
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0)  # harga tidak mungkin negatif
            st.subheader("Hasil Prediksi")
            st.metric("Prediksi harga komputer", f"US$ {hasil:,.2f}")
            mae = METRIK["MAE (US$)"]
            st.success(
                f"Perkiraan rentang harga: US$ {max(hasil - mae, 0):,.0f} "
                f"– US$ {hasil + mae:,.0f} (± rata-rata kesalahan model)."
            )

            # Visualisasi: prediksi dibandingkan dengan harga pada dataset
            grafik = pd.DataFrame(
                {"Harga (US$)": [HARGA["Termurah"], HARGA["Rata-rata"], hasil, HARGA["Termahal"]]},
                index=["Termurah (dataset)", "Rata-rata (dataset)", "Prediksi Anda", "Termahal (dataset)"],
            )
            st.bar_chart(grafik)

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data tahun 1993–1995, "
    "bukan harga komputer saat ini."
)
