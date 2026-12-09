# Tim 26 — Deteksi Penghalang Aliran Udara Kipas

Repositori **Capstone Deep Learning (Program Studi Sains Data ITERA)** untuk mendeteksi tingkat tutupan kertas di depan kisi ventilasi kipas (**4 kelas: `0%`, `25%`, `50%`, `75%`**) menggunakan sinyal getaran IMU (`400 Hz`) dan arus kipas (`200 Hz`) berjendela `1 detik`.

> **Pertanyaan yang dijawab:** Sejauh mana model *deep learning* (1D CNN, RNN, Transformer, TL ResNet-18) dan pembanding non-DL (Statistik + FFT + Random Forest / SVM) dapat mendeteksi tingkat tutupan kipas pada data meja uji, serta apakah data primer satu sesi sudah cukup untuk generalisasi **lintas pemasangan kertas (`S1`)** tanpa bertumpu pada sidik blok (`S0`)?

## Anggota Tim & Pembagian Jalur

| Anggota | NIM | Jalur / Peran | Berkas Model |
|---|---|---|---|
| Gusti Putu Ferazka Dhiyamika | `123450046` | Transformer (`trf`) | `models/123450046/` |
| Abdillah Fikri Al Pome | `123450062` | 1D CNN (`cnn`), Integrator, Koordinator | `models/123450062/` |
| Arienta Khusnul Ananda | `123450097` | RNN (`Bi-LSTM`, `rnn`), Analis Non-DL | `models/123450097/` |
| Melinza Nabila | `123450122` | Transfer Learning (`tl`), Penjaga Data & Evaluasi | `models/123450122/` |

Lihat laporan lengkap tim di [reports/tim.md](reports/tim.md), diagnostik mutu data di [reports/diagnostik_sprint2.md](reports/diagnostik_sprint2.md), dan catatan pemakaian AI di [AI_LOG.md](AI_LOG.md).

## Data Meja & Protokol Evaluasi (`src/protokol/`)

- **Data primer meja:** `data/sesi-20261117-160506` (`96` kondisi = `8` blok fisik × `12` kondisi: `4` taraf penghalang × `2` ulangan blok × `3` kecepatan kipas `120/190/255`). Berkas data mentah tidak di-commit (`.gitignore`); hanya `data/MANIFEST.json` yang di-commit.
- **Konversi & pemotong jendela (`src/protokol/data.py`):**
  1. Konverter `models/123450062/siapkan_data_meja.py` menyelaraskan `label.csv`, `imu.csv` (`imu == "k"`), dan `daya.csv` (`arus_mA`) memakai jam ESP32 (`t_esp_ms` + offset median ke `t_host`) serta menomori `8` blok fisik (`1–8`).
  2. Membuang `1 detik` pertama setiap kondisi (fase peralihan).
  3. **Revisi Sprint 2 (`BATAS_CELAH_DETIK = 0.050`):** menolak jendela dengan cakupan `< 50%` atau celah waktu `> 50 ms`, lalu menginterpolasi ke grid `[400, 7]`, menghasilkan **`1.217` jendela bersih** (`427` latih, `79` validasi `S0` dari `blok 1–4`; `711` uji lintas-blok dari `blok 5–8`).
  4. Normalisasi z-score per kanal dihitung hanya dari `X_train`. `data_hash`: `af7acc147432cbea131238eecc5f629e`.
- **Metrik utama:** **F1-makro** (`val_macro_f1` / lintas-blok `S1`). Evaluasi akhir `--final` belum dijalankan (`n_test = 0`).

## Komparasi 3 Seed & Evaluasi Lintas-Blok (`S1`)

Hasil `python run_all.py --seeds 1 2 3` pada protokol baku `S0` (`src/protokol/data.py`, `≤ 50 ms`, `n_val = 79`, sumber [reports/hasil_komparasi.md](reports/hasil_komparasi.md)):

| Jalur / Pembanding | Model | `val_acc` (`S0`, 3 seed) | `val_macro_f1` (`S0`, 3 seed) | `S1` Lintas-Blok F1 | Durasi (s) |
|---|---|---|---|---|---:|
| `baseline` | Linear NumPy | 0.6245 ± 0.0512 | 0.4217 ± 0.0399 | — | 0.6 |
| `pembanding_rf` | Statistik + FFT + RF | 0.5274 ± 0.0319 | 0.2895 ± 0.0569 | 0.2669 (`0.2943` balanced) | 1.1 |
| `123450046` | Transformer (`patch=20`) | **0.7384 ± 0.0387** | **0.6757 ± 0.0301** | — | 10.9 |
| `123450097` | RNN (`Bi-LSTM`) | 0.7257 ± 0.0073 | 0.6754 ± 0.0195 | 0.4679 *(Sprint 1)* | 23.6 |
| `123450062` | CNN 1-D (`cnn_s2_reg`) | 0.6920 ± 0.0264 | 0.5797 ± 0.0513 | **0.4137 ± 0.0250** (`3 seed`) | 13.8 |
| `123450122` | TL (`ResNet-18 Hybrid`) | 0.5949 ± 0.0253 | 0.4800 ± 0.0753 | — | 101.1 |

## Purwarupa B-min & Contoh Inferensi

- **Artefak B-min:** `results/bmin/model_rf.joblib` (**`320,1 KB`**, latensi CPU **`11,85 ms/jendela`** untuk 1 contoh `[1, 400, 7]`) dijalankan lewat `python inferensi.py`. *(Alternatif DL paling ringan yang terukur di `S1`: `results/123450062/model.onnx`, `232,9 KB`, `0,74 ms/jendela`, `S1 F1 = 0,4137 ± 0,0250`.)*
- **Batas berlaku data (Status L3):** Koneksi Wi-Fi ESP32 putus-sambung `31 kali` sehingga `33,3%` jendela tertolak filter `≤ 50 ms`, dan Blok 1 (`75%`) di `train+val` cuma menyisakan `28` latih / `2` val. Uji sidik blok membuktikan model mudah mengenali pemasangan kertas antar-blok (`F1 = 0,894–0,982`), sehingga skor `S0` tidak mewakili generalisasi lintas-blok (`S1`). Data satu sesi ini belum layak untuk penerapan lapangan tanpa pengambilan ulang multi-blok per kelas.

```bash
python inferensi.py
```

Contoh keluaran `inferensi.py` pada jendela validasi (`≤ 50 ms`):

| Indeks Val | Label Asli | Prediksi | Peringatan Purwarupa |
|---|---|---|---|
| 37 | tanpa penghalang | tanpa penghalang | normal |
| 15 | kertas menutup 25% | kertas menutup 25% | ventilasi tertutup |
| 2 | kertas menutup 50% | kertas menutup 75% | ventilasi tertutup |
| 0 | kertas menutup 75% | kertas menutup 50% | ventilasi tertutup |
| 1 | kertas menutup 75% | kertas menutup 25% | ventilasi tertutup |

## Cara menjalankan ulang

> **Prasyarat data:** letakkan folder sesi meja `sesi-20261117-160506/` di `data/` (diperoleh dari pengelola meja / repositori sesi tim), lalu konversi satu kali ke `data/sesi_meja_t26/`.

```bash
git clone https://github.com/POMEST/Capstone_Tim_26.git
cd Capstone_Tim_26
python -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Data (satu kali setelah sesi-20261117-160506 ada di data/)
python models/123450062/siapkan_data_meja.py --sesi data/sesi-20261117-160506

# Audit mutu, uji otomatis, reproduksi 3 seed, dan analisis
python -m src.protokol.mutu          # celah, arus, sidik blok
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
python inferensi.py                  # verifikasi purwarupa B-min
```

*(Catatan uji tanpa data meja: buat data simulasi dengan `python -m src.protokol.buat_simulasi_dummy` dan arahkan `data/MANIFEST.json` ke `data/sesi_simulasi/`.)*

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate, split, manifest, baseline
src/protokol/      protokol tim: data.py, PROTOKOL.md, pembanding_rf.py, mutu.py, diagnostik_sprint2.py, analisis.py
tests/             suite pytest protokol (test_protokol.py)
data/              dataset sesi meja (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      kode model dan run.py masing-masing anggota
results/<nim>/     berkas hasil: pred_val.npy, metrics.json, model.onnx / bmin/model_rf.joblib
reports/           tim.md, hasil_komparasi.md, diagnostik_sprint2.md, catatan_analis.md, individu/<nim>.md
inferensi.py       contoh inferensi purwarupa B-min
run_all.py         orkestrasi pelatihan baseline, pembanding RF, dan semua model anggota
```

Lisensi: MIT.
