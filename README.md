# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Reproduksi Tim 26 — Deteksi Penghalang Aliran Udara Kipas

- **Tugas & metrik utama**: Klasifikasi 4 kelas (`0%`, `25%`, `50%`, `75%` tutupan kertas), masukan getaran IMU (400 Hz) + arus kipas (200 Hz) berjendela 1 detik (`[N, 400, 7]`), metrik utama **F1-makro** (`src/protokol/PROTOKOL.md`).
- **Jalur anggota**: `123450046` (`trf`), `123450062` (`cnn`), `123450097` (`rnn`), `123450122` (`tl`), ditambah pembanding non-DL `src.protokol.pembanding_rf` (statistik + FFT + Random Forest).

### Urutan perintah reproduksi (dari akar repositori)

1. **Pasang dependensi** (tambahan `pandas`, `scikit-learn`, `scipy` dipakai oleh pemotong protokol & pembanding Random Forest):

   ```bash
   pip install -r requirements.txt
   pip install pandas scikit-learn scipy
   ```

2. **Siapkan data primer meja ke skema protokol** (pastikan sesi `data/sesi-20261117-160506/` sudah disalin ke `data/`):

   ```bash
   python models/123450062/siapkan_data_meja.py --sesi data/sesi-20261117-160506
   ```

   *(Untuk menguji alur dengan data simulasi, jalankan `python -m src.protokol.buat_simulasi_dummy` dan `python -m src.protokol.uji_protokol` dengan `data/MANIFEST.json` menunjuk `data/sesi_simulasi/`.)*

3. **Jalankan pembanding non-DL (Random Forest + FFT)**:

   ```bash
   python -m src.protokol.pembanding_rf --seed 2026
   ```

4. **Jalankan baseline + seluruh jalur model dan rakit tabel komparasi** (`reports/hasil_komparasi.md`):

   ```bash
   # Sprint 1 (minimal 1 seed)
   python run_all.py --seeds 1

   # Sprint 2 (3 seed konfigurasi akhir)
   python run_all.py --seeds 1 2 3

   # Evaluasi akhir data uji (hanya sekali oleh Penjaga Data)
   python run_all.py --seeds 1 2 3 --final
   ```

   Untuk menjalankan satu jalur anggota saja, gunakan `python models/<nim>/run.py --seed 1` (atau `python run_all.py --seeds 1 --hanya <nim>`).

## Purwarupa B-min & Contoh Inferensi

- **Jalur terpilih**: **Non-DL (`Statistik + FFT + Random Forest`)** — artefak `results/bmin/model_rf.joblib` dan skrip `inferensi.py`.
- **Alasan pemilihan (akurasi + ukuran/latensi)**: Pada data meja Sprint 1 (protokol `X_val`, dalam-blok S0, `n=135`), Random Forest + FFT mencapai `val_macro_f1 = 0.6694` (`val_acc = 0.7704`), melampaui baseline (`0.4188`), CNN (`0.6272`), dan TL ResNet-18 (`0.5475`), serta sebanding dengan Transformer 3-seed (`0.6637 ± 0.0118`, ONNX `358.8 KB`) dan RNN seed 1 (`0.6814`), namun jauh lebih sederhana dan cepat dilatih (`2.4 s`).
- **Ukuran & latensi CPU**: `406.1 KB` (`results/bmin/model_rf.joblib`), latensi inferensi `15.054 ms/jendela` untuk 1 contoh `[1, 400, 7]` (jauh di bawah jendela 1000 ms).
- **Disclaimer (Status L3)**: Angka evaluasi di atas berasal dari validasi dalam-blok (**S0**) pada protokol `src/protokol/data.py`. Evaluasi lintas-blok (**S1**) berada pada `blok_test` yang belum dijalankan di Sprint 2 karena `--final` hanya dijalankan sekali pada evaluasi akhir.

### Cara Menjalankan Inferensi B-min

```bash
python inferensi.py
```

### Contoh Inferensi pada Data Validasi (5 Jendela, Bukan Data Latih)

| Indeks Val | Label Asli | Prediksi | Peringatan Purwarupa |
|---|---|---|---|
| 86 | tanpa penghalang | tanpa penghalang | normal |
| 58 | kertas menutup 25% | kertas menutup 50% | ventilasi tertutup |
| 9 | kertas menutup 50% | kertas menutup 50% | ventilasi tertutup |
| 0 | kertas menutup 75% | kertas menutup 75% | ventilasi tertutup |
| 1 | kertas menutup 75% | kertas menutup 75% | ventilasi tertutup |

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
