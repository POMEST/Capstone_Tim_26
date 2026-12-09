# Laporan Tim 26 — Deteksi Penghalang Aliran Udara Kipas

> **Status tim: L3 (jujur atas batas data).** Seluruh angka berasal dari berkas hasil (`results/*/metrics.json`, `reports/hasil_komparasi.md`, `reports/diagnostik_sprint2.md`, `models/*/catatan.md`, `models/123450062/hasil_sprint2.json`) tanpa pengambilan data ulang dan tanpa menyentuh evaluasi akhir `--final`.

## 1. Ringkasan
Tim 26 membandingkan empat keluarga *deep learning* (`Transformer`, `RNN`, `1D CNN`, `Transfer Learning ResNet-18`), pembanding non-DL (`Statistik + FFT + Random Forest`, `SVM`), dan `baseline` linear pada klasifikasi 4 tingkat tutupan penghalang kisi kipas (`0%`, `25%`, `50%`, `75%`) dari getaran IMU 6 sumbu (`400 Hz`) dan arus kipas (`200 Hz`) berjendela `1 detik`. **Temuan utama Sprint 2:** pada protokol bersih (`≤ 50 ms`, `1.217` jendela), validasi dalam-blok (`S0`) mencapai `F1-makro = 0,6757 ± 0,0301` (`Transformer`) dan `0,6754 ± 0,0195` (`RNN`), namun evaluasi lintas-blok (`S1`) jatuh menjadi `0,4137 ± 0,0250` (`CNN 1-D`) dan `0,2669–0,2943` (`RF`) karena tiap kelas latih hanya memiliki satu blok fisik (`NMI = 1,0`, sidik blok `0,894–0,982`), sehingga data satu sesi ini belum cukup membuktikan pengenalan penghalang lintas pemasangan kertas.

## 2. Protokol
- **Sumber data & pembersihan (Sprint 2):** Sesi primer meja `data/sesi-20261117-160506` (`96` kondisi = `8` blok fisik × `12` kondisi, tanpa pengambilan ulang), dikonversi oleh `models/123450062/siapkan_data_meja.py` ke `data/sesi_meja_t26/` dengan sumbu waktu jam ESP32 (`t_esp_ms` + offset median, karena `t_host` berjitter hingga `9,18 s`).
- **Pemotongan jendela & filter celah:** `src/protokol/data.py` membuang `1 detik` pertama tiap kondisi, mewajibkan cakupan `≥ 50%` **dan celah waktu `≤ 50 ms`**, lalu menginterpolasi ke grid `[400, 7]`. Dari `1.824` jendela teoretis, `1.382` lolos aturan Sprint 1 dan **`1.217` (`66,7%`)** lolos aturan Sprint 2 (`427` latih, `79` validasi `S0`, `711` uji `blok 5–8`).
- **Pemisahan & keadilan:** Split uji dipisah penuh per blok (`blok 1–4` latih/val vs `blok 5–8` uji); split latih/val memakai `src.common.split.indeks` (`seed=2026`, `porsi_val=0.2`) pada level `kondisi`. Normalisasi z-score dihitung hanya dari `X_train`. `data_hash`: `af7acc147432cbea131238eecc5f629e`.
- **Metrik utama & aturan uji:** **F1-makro** (3 seed pada konfigurasi akhir; `S1` lintas-blok sebagai evaluasi bermakna karena `S0` rentan sidik blok). Evaluasi akhir `--final` belum dijalankan (`n_test = 0`, tidak ada `pred_test.npy`).

## 3. Hasil

### 3.1 Komparasi 3 Seed pada Protokol Baku `S0` (`reports/hasil_komparasi.md`, `≤ 50 ms`, `n_val = 79`)

| Jalur / Pembanding | Model | Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Catatan |
|---|---|---:|---|---|---|---|
| `baseline` | Linear NumPy | 1, 2, 3 | 0.6245 ± 0.0512 | 0.4217 ± 0.0399 | 0.6 | Batas bawah starter |
| `pembanding_rf` | Statistik + FFT + RF | 1, 2, 3 | 0.5274 ± 0.0319 | 0.2895 ± 0.0569 | 1.1 | Non-DL pembanding tim |
| `123450046` | Transformer (`patch=20`) | 1, 2, 3 | **0.7384 ± 0.0387** | **0.6757 ± 0.0301** | 10.9 | ONNX `358,8 KB` |
| `123450097` | RNN (`Bi-LSTM`) | 1, 2, 3 | 0.7257 ± 0.0073 | 0.6754 ± 0.0195 | 23.6 | `152.036` param |
| `123450062` | CNN 1-D (`cnn_s2_reg`) | 1, 2, 3 | 0.6920 ± 0.0264 | 0.5797 ± 0.0513 | 13.8 | ONNX `232,9 KB`, `0,74 ms` |
| `123450122` | TL (`ResNet-18 Hybrid`) | 1, 2, 3 | 0.5949 ± 0.0253 | 0.4800 ± 0.0753 | 101.1 | `10,5M` param terlatih |

### 3.2 Evaluasi Dalam-Blok (`S0`) vs Lintas-Blok (`S1`) dan Ablation Sensor (`X0/X1/X2`)

| Jalur | Protokol Data | `S0` F1-makro | `S1` F1-makro (Lintas-Blok) | `S1` Getaran (`X1`) | `S1` Arus (`X2`) |
|---|---|---|---|---|---|
| `RF (default)` | Sprint 2 (`≤ 50 ms`) | 0.2356 | 0.2669 | — | — |
| `RF (balanced)` | Sprint 2 (`≤ 50 ms`) | 0.3600 | 0.2943 | — | — |
| `SVM-linear (balanced)` | Sprint 2 (`≤ 50 ms`) | 0.6690 | 0.2739 | — | — |
| `CNN 1-D (123450062)` | Sprint 2 (`≤ 50 ms`, 3 seed) | 0.5797 ± 0.0513 | **0.4137 ± 0.0250** | **0.4352** (s1) | 0.1913 (s1) |
| `RNN Bi-LSTM (123450097)` | Sprint 1 (`1.382` jendela, s1) | 0.6719 | **0.4679** | 0.4115 (`Bi-GRU`) | 0.2369 (`Bi-GRU`) |
| `Transformer (123450046)` | Sprint 1 (`S0` ablasi sensor) | 0.6319 (`patch=10`) | *(belum diuji S1)* | 0.6873 (`S0`) | 0.4095 (`S0`) |
| `TL ResNet-18 (123450122)` | Sprint 2 (`≤ 50 ms`, `S0` ablasi) | 0.5466 (s1) | *(belum diuji S1)* | 0.3572 (`S0`) | 0.8561 (`S0`) |

### 3.3 Diagnostik Sidik Blok, Per-Kelas (`25% ↔ 75%`), Kecepatan, & Artefak B-min
- **Sidik blok (`reports/diagnostik_sprint2.md`):** membedakan ulangan blok 1 vs 2 pada kelas yang sama menghasilkan `F1 = 0,5092` (`tanpa penghalang`), **`0,9471` (`25%`)**, **`0,9819` (`50%`)**, dan **`0,8941` (`75%`)**.
- **F1 per kelas pada `S1` (`CNN 1-D`, seed 1):** `0% = 0,6996`, `25% = 0,6466`, **`50% = 0,0000`**, `75% = 0,3670` (kelas `50%` kolaps dan tertukar dengan `25%/75%`).
- **F1 per kecepatan pada `S1`:**
  - `CNN 1-D` (`≤ 50 ms`): `120` = `0,4737`, `190` = `0,3759`, **`255` = `0,3565`**.
  - `RNN Bi-GRU` (Sprint 1): `120` = `0,4572`, `190` = `0,3935`, **`255` = `0,3277`**.
- **Ukuran & latensi kandidat purwarupa:** `B-min` `results/bmin/model_rf.joblib` (`320,1 KB`, latensi `11,85 ms/jendela`); `CNN 1-D` ONNX (`232,9 KB`, latensi `0,74 ms/jendela`); `Transformer` ONNX (`358,8 KB`, `0,08–1,01 ms`).

## 4. Analisis
1. **Fakta vs Interpretasi:** Fakta eksperimen menunjukkan bahwa seluruh model mengalami penurunan tajam dari `S0` ke `S1`, sedangkan sidik blok antar-ulangan untuk kelas berpenghalang mencapai `F1 = 0,894–0,982`. Interpretasinya: pada `blok 1–4`, `NMI(blok, kelas) = 1,0`, sehingga akurasi `S0` tinggi (`~0,68–0,74`) lebih banyak mencerminkan **sidik pemasangan kertas** di masing-masing blok daripada representasi fisik tutupan aliran udara.
2. **Mengapa arus saja (`X2`) gagal lintas-blok:** Pada `S1`, arus saja jatuh ke `0,1913` (`CNN`) dan `0,2369` (`Bi-GRU`), setara atau di bawah tebakan acak `0,25`. Ini selaras dengan temuan `reports/diagnostik_sprint2.md` bahwa baseline arus dan tegangan bus bergeser `10–25 mA` antara Blok 1–4 dan Blok 5–8 serta tidak monoton terhadap tutupan. Sebaliknya, getaran IMU (`X1`) mempertahankan sebagian besar sinyal (`0,4352` pada CNN, bahkan melampaui gabungan `0,4283`).
3. **Dampak mutu data (31 putus Wi-Fi & kelangkaan Blok 1):** `31` kali putus-sambung Wi-Fi ESP32 menurunkan laju efektif ke `75,9%` (`303,5 Hz` IMU, `151,8 Hz` arus). Setelah filter celah `≤ 50 ms`, Blok 1 (`75%`) cuma menyisakan `28` jendela latih dan `2` validasi (`[42, 22, 13, 2]` pada `X_val`). Di sisi lain, `20` jendela berarus `< 20 mA` (kipas mati) masih lolos filter celah. Ini menjelaskan tingginya varians `S0` dan kolapsnya kelas `50%` pada `S1`.
4. **Mengapa `CNN 1-D` dan `RNN` mengungguli `SVM`/`RF` pada `S1`:** Fitur global `Statistik + FFT` (`49` dimensi) sensitif terhadap pergeseran level absolut antar-blok sehingga `SVM-linear` (`0,2739`) dan `RF` (`0,2669–0,2943`) jatuh di `S1`. Dugaan (perlu uji lanjut pada data multi-blok): konvolusi temporal (`CNN`) dan urutan (`Bi-LSTM`) lebih mampu menangkap pola getaran relatif per putaran kipas.

## 5. Rekomendasi
- **Purwarupa B-min (`inferensi.py`):** Tim menyiapkan artefak non-DL `results/bmin/model_rf.joblib` (`320,1 KB`, `11,85 ms/jendela`, tanpa dependensi PyTorch saat inferensi) sebagai purwarupa minimal yang mudah direproduksi; namun **catatan jujur L3** wajib menyertainya karena performa lintas-blok `RF` (`S1 = 0,2669–0,2943`) masih dekat tebakan acak.
- **Kandidat terbaik lintas-blok (`S1`) untuk anggaran laptop meja:** Bila tetap membutuhkan inferensi ringan dari sinyal mentah, **`CNN 1-D` (`results/123450062/model.onnx`, `232,9 KB`, `0,74 ms/jendela`, `S1 = 0,4137 ± 0,0250`)** dengan kanal **getaran saja** (`0,4352`) lebih kecil dan lebih cepat daripada `RF` maupun `SVM`, serta mengungguli `SVM` di `S1` (`+0,14` F1).
- **Syarat wajib sebelum dipakai di lapangan:** Tambahkan minimal **2 blok fisik terpisah per kelas** di data latih dan gunakan koneksi serial/kabel ESP32 agar putus paket Wi-Fi tidak menghabiskan blok latih.

## 6. Pembagian Kerja
| Anggota | NIM | Jalur / Peran | Ablation yang Dikerjakan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Gusti Putu Ferazka Dhiyamika | `123450046` | Transformer (`trf`) | Sensor (`X0/X1/X2`), `patch_size` 10 vs 20, `pool`, kecepatan (S0) | Artefak B-min (`inferensi.py`) & bagian Rekomendasi awal |
| Abdillah Fikri Al Pome | `123450062` | CNN 1-D (`cnn`), Integrator, Koordinator | `S0 vs S1`, `X0/X1/X2` di `S1`, kecepatan `S1`, `SVM vs CNN`, regularisasi | Integrasi `run_all.py`, modul `mutu`/`analisis`, README, & penyusunan `reports/tim.md` |
| Arienta Khusnul Ananda | `123450097` | RNN (`Bi-LSTM`/`Bi-GRU`), Analis Non-DL | `S0 vs S1`, `X0/X1/X2` di `S1`, `Bi-GRU/Bi-LSTM/Uni-GRU`, `RF` fitur/bobot | `reports/catatan_analis.md` & bagian Hasil tabel komparasi |
| Melinza Nabila | `123450122` | Transfer Learning (`tl`), Penjaga Data | Filter celah `≤ 50 ms`, sidik blok, geser label, `X0/X1/X2`, `--no-augment`, `--no-stat` | `src/protokol/PROTOKOL.md`, `reports/diagnostik_sprint2.md`, & `tests/test_protokol.py` |

*(Catatan: jalur yang dipakai tim adalah `cnn`, `trf`, `rnn`, dan `tl` menggantikan `ae` sesuai pembagian 4 anggota tim; dampak ketiadaan `ae` digantikan oleh perbandingan dengan `SVM` dan `Random Forest`.)*
