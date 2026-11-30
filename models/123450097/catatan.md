# Catatan model 123450097 (Jalur RNN — Bidirectional GRU)

**Kasus Tim 26**: Deteksi penghalang aliran udara kipas (klasifikasi 4 kelas: 0%, 25%, 50%, 75%).  
**Masukan**: Jendela 1 detik bergrid 400 Hz (`[N, 400, 7]`, 6 sumbu IMU + 1 kanal arus kipas).  
**Arsitektur**: `KipasRNN` (`models/123450097/model.py`) — *temporal frame stem* `Conv1d(7 -> 32, kernel=4, stride=4)` (400 titik → 100 frame 10 ms) + `LayerNorm` + 2 lapis `Bidirectional GRU` (`hidden_size=64`) + *dual temporal pooling* (`mean + max`) + kepala klasifikasi `LayerNorm -> Dropout(0.25) -> Linear(256, 4)`.

## Alasan optimizer

Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-4`) dengan penjadwal **CosineAnnealingLR** dan *gradient clipping* (`max_norm=1.0`):
- Pada jaringan berulang (GRU/LSTM), gradien langkah waktu berurutan rentan meledak atau mengecil; `AdamW` menstabilkan pembaruan parameter adaptif sementara *gradient clipping* menjaga norm gradien tetap terkendali.
- *Decoupled weight decay* menjaga regularisasi L2 tanpa mengganggu estimasi momen adaptif.
- Bobot kelas frekuensi-terbalik pada `CrossEntropyLoss` menjaga kontribusi seluruh 4 kelas seimbang terhadap metrik utama **F1-makro**.

## Regularisasi

1. **Standarisasi z-score per kanal** hanya dari data latih (`X_train`).
2. **LayerNorm** pada masukan frame dan sebelum kepala klasifikasi.
3. **Dropout** (`0.25` antar-lapis GRU dan sebelum `Linear`) serta **weight decay** (`1e-4`).
4. **Augmentasi data latih**: geser waktu siklik ringan (`±10` sampel = ±25 ms) + derau Gaussian (`std=0.02`).

## Pencarian hyperparameter (tabel)

| ID | Data | RNN | Hidden / Layers | Patch | LR | Dropout | Epochs | val_acc | val_macro_f1 | Durasi (s) | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sim-01 | Simulasi (`buat_simulasi_dummy`, 722/190) | Bi-GRU | 64 / 2 | 4 | 1e-3 | 0.25 | 10 | 1.0000 | 1.0000 | — | Uji kerangka jalur RNN (`uji_simulasi.py`, epoch terbaik 5/10) |
| meja-01 | Data meja 17 Nov (`sesi_meja_t26`, 473/135) | Bi-GRU | 64 / 2 | 4 | 1e-3 | 0.25 | 25 | 0.7630 | 0.6814 | 125.5 | Sprint 1, `--seed 1`, epoch terbaik 21/25, latensi 2,84 ms/jendela |

## Ablation (>= 2)

`run.py` mendukung ablation langsung via CLI:
1. **Jenis sel berulang**: `--rnn-type gru` vs `--rnn-type lstm`.
2. **Arah urutan**: bidirectional (default) vs `--no-bidirectional`.
3. **Kontribusi sensor**: `--sensor semua` vs `--sensor getaran` vs `--sensor arus`.
4. **Pooling temporal**: `--pool mean_max` vs `--pool mean` vs `--pool last`.

## Hasil 3 seed konfigurasi akhir

*(Diisi pada Sprint 2 setelah menjalankan `--seed 1`, `--seed 2`, `--seed 3` pada data meja.)*
