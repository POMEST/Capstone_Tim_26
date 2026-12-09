# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi sementara Sprint 2 pada data primer meja (`data_hash: af7acc147432cbea131238eecc5f629e`, `n_val = 135`, tanpa evaluasi data uji `--final`):

| Jalur / Pembanding | Sumber | Seed | `val_acc` | `val_macro_f1` | Catatan |
|---|---|---|---|---|---|
| **Baseline linear (batas bawah)** | `src.common.baseline` | 2026 | 0.5556 | 0.5017 | Batas bawah starter |
| **Pembanding non-DL (RF + FFT, batas bawah tim)** | `src.protokol.pembanding_rf` | 1, 2, 3 | 0.7185 ± 0.0257 | 0.6002 ± 0.0506 | `S1` lintas-blok: `0.2499` (`balanced`: `0.2918`) |
| **RNN Bi-LSTM (`123450097`)** | `models/123450097/run.py` | 1, 2, 3 | 0.7580 ± 0.0086 | 0.6694 ± 0.0243 | `S1` lintas-blok: `0.4679` (1 seed) |
| **CNN 1D (`123450062`)** | `models/123450062/run.py` | 1 | 0.7185 | 0.6272 | Sprint 1 (menunggu 3 seed Sprint 2) |
| **Transformer (`123450046`)** | `models/123450046/run.py` | 1 | 0.7259 | 0.6319 | Sprint 1 (menunggu 3 seed Sprint 2) |

Detail ablation non-DL tercatat di [`reports/catatan_analis.md`](catatan_analis.md). Satu analisis kesalahan per model dan angka `test_acc` akan dilengkapi setelah seluruh anggota menyelesaikan Sprint 2 dan evaluasi akhir.

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

- **Pilihan B-min (Purwarupa)**: **Non-DL (`Statistik + FFT + Random Forest`)** dengan artefak `results/bmin/model_rf.joblib` (`406.1 KB`) dan skrip `inferensi.py` (`15.054 ms/jendela` untuk 1 contoh `[1, 400, 7]` di CPU laptop).
- **Alasan**: Pada data meja `sesi-20261117-160506` (`X_val` S0, `n=135`), Random Forest + FFT memperoleh `val_macro_f1 = 0.6694` (`val_acc = 0.7704`), melampaui baseline (`0.4188`), CNN (`0.6272`), dan TL (`0.5475`), serta setara dengan Transformer 3-seed (`0.6637 ± 0.0118`, ONNX `358.8 KB`) dengan kompleksitas paling rendah (`2.4 s` latih).
- **Batas berlaku (Disclaimer L3)**: Seluruh metrik validasi di atas adalah evaluasi dalam-blok (**S0**) pada protokol `src/protokol/data.py`; performa lintas-blok (**S1**) pada `blok_test` belum dievaluasi hingga `--final` dijalankan sekali pada tahap akhir.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
