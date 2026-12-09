# Catatan model 123450097 (Jalur RNN — Bidirectional LSTM)

**Kasus Tim 26**: Deteksi penghalang aliran udara kipas (klasifikasi 4 kelas: 0%, 25%, 50%, 75%).  
**Masukan**: Jendela 1 detik bergrid 400 Hz (`[N, 400, 7]`, 6 sumbu IMU + 1 kanal arus kipas).  
**Arsitektur**: `KipasRNN` (`models/123450097/model.py`) — *temporal frame stem* `Conv1d(7 -> 32, kernel=4, stride=4)` (400 titik → 100 frame 10 ms) + `LayerNorm` + 2 lapis `Bidirectional LSTM` (`hidden_size=64`, `152.036` parameter) + *dual temporal pooling* (`mean + max`) + kepala klasifikasi `LayerNorm -> Dropout(0.25) -> Linear(256, 4)`.  
*(Penyempurnaan Sprint 2: berpindah dari `Bi-GRU` Sprint 1 ke `Bi-LSTM` karena unggul pada evaluasi lintas-blok `S1`: `0.4679` vs `0.4378`.)*

## Alasan optimizer

Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-4`) dengan penjadwal **CosineAnnealingLR** (25 epoch) dan *gradient clipping* (`max_norm=1.0`):
- Pada jaringan berulang (LSTM/GRU), gradien langkah waktu berurutan rentan meledak atau mengecil; `AdamW` menstabilkan pembaruan parameter adaptif sementara *gradient clipping* menjaga norm gradien tetap terkendali.
- *Decoupled weight decay* menjaga regularisasi L2 tanpa mengganggu estimasi momen adaptif.
- Bobot kelas frekuensi-terbalik pada `CrossEntropyLoss` menjaga kontribusi seluruh 4 kelas seimbang terhadap metrik utama **F1-makro**.

## Regularisasi

1. **Standarisasi z-score per kanal** hanya dari data latih (`X_train`).
2. **LayerNorm** pada masukan frame dan sebelum kepala klasifikasi.
3. **Dropout** (`0.25` antar-lapis LSTM dan sebelum `Linear`) serta **weight decay** (`1e-4`).
4. **Augmentasi data latih**: geser waktu siklik ringan (`±10` sampel = ±25 ms) + derau Gaussian (`std=0.02`).

## Pencarian hyperparameter & perbandingan konfigurasi (tabel)

| ID | Data / Protokol | RNN | Hidden / Layers | Patch | LR | Dropout | Epochs | `val_acc` | `val_macro_f1` | Durasi (s) | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sim-01 | Simulasi (`buat_simulasi_dummy`, 722/190) | Bi-GRU | 64 / 2 | 4 | 1e-3 | 0.25 | 10 | 1.0000 | 1.0000 | — | Uji kerangka (`uji_simulasi.py`, epoch terbaik 5/10) |
| meja-01 | Data meja S0 (473/135) | Bi-GRU | 64 / 2 | 4 | 1e-3 | 0.25 | 25 | 0.7630 | 0.6814 | 125.5 | Sprint 1, `--seed 1` |
| **meja-02** | **Data meja S0 (473/135)** | **Bi-LSTM** | **64 / 2** | **4** | **1e-3** | **0.25** | **25** | **0.7630** | **0.6719** | **72.7** | **Sprint 2 konfigurasi akhir (`--seed 1`, unggul di S1)** |

## Ablation Sprint 2 (`models/123450097/eksperimen_sprint2.py`, `--seed 1`)

### Ablation 1: Validasi dalam-blok (`S0`) vs lintas-blok (`S1`)

- `S0`: latih `38` kondisi / `473` jendela, validasi `10` kondisi / `135` jendela di dalam blok yang sama (`blok 1–4`, split protokol standar).
- `S1`: latih seluruh `blok 1–4` (`608` jendela, `ulangan_blok 1`), evaluasi lintas pemasangan kertas pada `blok 5–8` (`774` jendela, `ulangan_blok 2`) tanpa menyentuh `--final`.

| Varian Arsitektur | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` | Selisih `S1 - S0` (F1) | Parameter |
|---|---|---|---|---|---|---|
| Bi-GRU (Sprint 1) | 0.7630 | 0.6814 | 0.5556 | 0.4378 | −0.2436 | 114.660 |
| **Bi-LSTM (Sprint 2)** | **0.7630** | **0.6719** | **0.5775** | **0.4679** | **−0.2040** | **152.036** |
| Uni-GRU | 0.7630 | 0.7012 | 0.5465 | 0.4372 | −0.2640 | 45.540 |

**Kesimpulan**: Kinerja lintas-blok (`S1`) turun ~0,20–0,26 F1-makro dibanding dalam-blok (`S0`) akibat perbedaan sidik pemasangan kertas dan pergeseran *baseline* arus antar-blok, namun `Bi-LSTM` (`0.4679`) paling tahan terhadap pergeseran blok dan jelas di atas tebakan acak 4 kelas (`0.2500`).

### Ablation 2: Kontribusi sensor pada evaluasi lintas-blok (`S1`, `Bi-GRU`)

| Varian | Masukan | `S1` `acc` | `S1` `macro_f1` | Catatan |
|---|---|---|---|---|
| `X0` (Keduanya) | 7 kanal (IMU + arus) | **0.5556** | **0.4378** | Terbaik lintas-blok |
| `X1` (Getaran saja) | 6 kanal IMU | 0.5297 | 0.4115 | Menjaga sebagian besar daya pisah |
| `X2` (Arus saja) | 1 kanal arus | 0.3178 | 0.2369 | Setara tebakan acak 4 kelas (`0.25`) |

**Kesimpulan**: Arus kipas saja (`X2`, F1-makro `0.2369`) gagal menggeneralisasi lintas-blok karena *baseline* arus bergeser antar-ulangan blok dan tidak monoton terhadap tutupan, sehingga fitur getaran IMU (`X1`) menjadi penopang utama dan kombinasi keduanya (`X0`) memberikan hasil tertinggi.

### Diagnostik Kecepatan Kipas pada `S1` (`Bi-GRU`, `X0`)

| Kecepatan (`kipas`) | Jumlah jendela `S1` | `acc` | `macro_f1` |
|---|---|---|---|
| `120` | 260 | 0.6038 | 0.4572 |
| `190` | 254 | 0.5630 | 0.3935 |
| `255` | 260 | 0.5000 | 0.3277 |

**Kesimpulan**: Pada evaluasi lintas-blok `S1`, kecepatan tinggi `255` memiliki F1-makro terendah (`0.3277`) dibanding `120` (`0.4572`) karena *patch stride=4* meredam komponen frekuensi tinggi dan fluktuasi arus di `255` paling sensitif terhadap pergeseran *baseline* tegangan bus antar-blok.

## Hasil 3 seed konfigurasi akhir (`Bi-LSTM`, protokol `S0` `src.protokol.data.muat()`, tanpa `--final`)

| Seed | `val_acc` | `val_macro_f1` | Latensi (ms/jendela) | Durasi (s) |
|---|---|---|---|---|
| 1 | 0.762963 | 0.671902 | 0.9874 | 72.7 |
| 2 | 0.762963 | 0.692379 | 2.1899 | 61.7 |
| 3 | 0.748148 | 0.643892 | 2.1004 | 65.7 |
| **Rerata ± SD** | **0.7580 ± 0.0086** | **0.6694 ± 0.0243** | **1.7592 ± 0.6700** | **66.7 ± 5.6** |

`data_hash` di `results/123450097/metrics.json`: `af7acc147432cbea131238eecc5f629e` (sama dengan `data/MANIFEST.json`).
