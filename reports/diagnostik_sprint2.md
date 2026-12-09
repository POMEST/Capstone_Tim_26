# Diagnostik Mutu Data Sprint 1 → Protokol Sprint 2 (Tim 26)

- **Sesi sumber**: `data/sesi-20261117-160506/` → `data/sesi_meja_t26/` (tanpa pengambilan data ulang)
- **`data_hash` MANIFEST lokal**: `af7acc147432cbea131238eecc5f629e`
- **Data uji (`--final`)**: belum disentuh (`pred_test.npy` = `[]`, `n_test > 0` = `[]`)

## 1. Mutu Rekaman & Dampak Filter Celah > 50 ms (Jam ESP32)

- Wi-Fi ESP32 tercatat putus-sambung **31 kali** di `log.txt`.
- Jendela teoretis (96 × 19): **1824**
- Lolos Sprint 1 (cakupan ≥ 50%): **1382** (75.8%)
- Lolos Sprint 2 (cakupan ≥ 50% & celah maks ≤ 50 ms): **1217** (66.7%)
- Ditolak karena celah > 50 ms: **165** jendela (celah maks IMU `496.0 ms`, daya `499.9 ms`).
- Jendela anomali kipas mati (`arus_mean < 20 mA`) yang masih lolos celah ≤ 50 ms: **20**.

| Blok fisik | Penghalang | Jendela Sprint 1 | Jendela Sprint 2 (≤ 50 ms) |
|---|---|---|---|
| 1 | kertas menutup 75% | 60 | 30 |
| 2 | kertas menutup 50% | 170 | 141 |
| 3 | kertas menutup 25% | 162 | 136 |
| 4 | tanpa penghalang | 216 | 199 |
| 5 | tanpa penghalang | 207 | 192 |
| 6 | kertas menutup 50% | 118 | 84 |
| 7 | kertas menutup 25% | 222 | 210 |
| 8 | kertas menutup 75% | 227 | 225 |

## 2. Modalitas yang Hilang & Ablasi Modalitas (Latih/Validasi)

- `kamera`: tidak aktif (`aktif: false`).
- `digital.csv`: **0 baris**; kolom `pintu_awal`/`pintu_akhir` pada `label.csv` kosong (**96/96 NaN**).
- `aktuator.csv`: hanya **176/192** entri perintah `kipas` yang terekam.
- `audio`: **50 berkas `.wav`** tidak tersegmentasi per kondisi dan tidak dipakai sebagai masukan model.

### Ablasi modalitas pada Train/Val (Random Forest + Statistik/FFT)

| Protokol | Modalitas | `n_train` / `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| Sprint 1 | Semua (IMU + Arus) | 473 / 135 | 0.7704 | 0.6694 |
| Sprint 1 | Getaran saja (IMU) | 473 / 135 | 0.5852 | 0.4777 |
| Sprint 1 | Arus saja (Daya) | 473 / 135 | 0.5037 | 0.4700 |
| Sprint 2 (≤ 50 ms) | Semua (IMU + Arus) | 427 / 79 | 0.5443 | 0.2693 |
| Sprint 2 (≤ 50 ms) | Getaran saja (IMU) | 427 / 79 | 0.3165 | 0.1793 |
| Sprint 2 (≤ 50 ms) | Arus saja (Daya) | 427 / 79 | 0.3797 | 0.2723 |

## 3. Sidik Blok / Pemasangan Kertas

- Pada `train+val` (`blok 1–4`), tiap kelas hanya memiliki 1 blok fisik (**`NMI(blok, kelas)` = 1.0000**).
- Uji membedakan `ulangan_blok = 1` vs `ulangan_blok = 2` pada **kelas penghalang yang sama** (`GroupKFold` per kondisi, RF):

| Kelas Penghalang | Pasangan Blok | Jumlah Jendela (≤ 50 ms) | Akurasi Sidik Blok | F1-Makro Sidik Blok |
|---|---|---|---|---|
| tanpa penghalang | [4, 5] | 391 | 0.5595 | 0.5180 |
| kertas menutup 25% | [3, 7] | 346 | 0.9710 | 0.9374 |
| kertas menutup 50% | [2, 6] | 225 | 0.9871 | 0.9216 |
| kertas menutup 75% | [1, 8] | 255 | 0.9728 | 0.8941 |

## 4. Uji Geser & Permutasi Label (Train/Val Sprint 2, RF)

| Skenario Label Latih | `val_acc` | `val_macro_f1` |
|---|---|---|
| Asli (tanpa geser) | 0.5443 | 0.2693 |
| Geser kelas (+1 mod 4) | 0.2025 | 0.2081 |
| Geser temporal (+1 kondisi latih) | 0.6329 | 0.3797 |
| Permutasi acak label latih | 0.2658 | 0.1668 |
