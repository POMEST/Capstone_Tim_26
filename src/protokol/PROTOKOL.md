# Protokol evaluasi tim — Tim 26 (Revisi Sprint 2)

Diisi Penjaga Data & Evaluasi (`123450122`), diperbarui pada Sprint 2 berdasarkan temuan diagnostik mutu data Sprint 1 dan saran pembimbing, untuk diajukan lewat *pull request* ke `main`.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Deteksi penghalang aliran udara kipas (Tim 26, pembimbing: Christyan Tamaro Nadeak) |
| Sumber dataset | Data primer meja `data/sesi-20261117-160506` (17 Nov 2026, dikonversi dengan `models/123450062/siapkan_data_meja.py` ke `data/sesi_meja_t26/` tanpa pengambilan data ulang) |
| Jenis tugas (`TUGAS`) | `klasifikasi` (4 kelas) |
| Target / label | Tingkat tutupan penghalang dari kolom `penghalang` pada `desain.csv`: `0` = `tanpa penghalang`, `1` = `kertas menutup 25%`, `2` = `kertas menutup 50%`, `3` = `kertas menutup 75%` |
| Masukan model | Getaran `imu.csv` baris `imu = kipas` (400 Hz: `ax, ay, az, gx, gy, gz`) dan arus `daya.csv` baris `kanal = kipas` (200 Hz: `arus`), dipotong menjadi jendela 1 detik pada grid 400 Hz (`[N, 400, 7]`) |
| Ukuran data latih / validasi / uji (Sprint 2, celah ≤ 50 ms) | **427 / 79 / 711** jendela (total **1.217** dari 1.824 teoretis; sebaran latih `[157, 114, 128, 28]`, validasi `[42, 22, 13, 2]`, uji `[192, 210, 84, 225]`). *(Pada Sprint 1 sebelum filter celah ≤ 50 ms: 473 / 135 / 774 = 1.382 jendela.)* |
| Cara split | **Data uji dipisah per blok fisik (`1..8`)**: 4 blok uji (`[5, 6, 7, 8]`, 1 blok per kelas) dipisah penuh dari 4 blok latih/validasi (`[1, 2, 3, 4]`, 1 blok per kelas). Di dalam blok `1..4`, **satuan pemisahan latih vs validasi adalah `kondisi`** (diurutkan per `(kelas, kondisi)` lalu dibagi dengan `src.common.split.indeks(..., porsi_val=0.2)` seed `2026`). Tidak ada `kondisi` yang muncul di latih dan validasi sekaligus, dan tidak ada `blok` yang muncul di latih/validasi dan uji sekaligus. |
| Metrik utama untuk komparasi | **F1-makro** (`val_macro_f1` / `test_macro_f1`), disertai sidik blok dan ukuran/latensi inferensi |
| Praproses yang sama untuk semua model | 1) Pertahankan sumbu waktu jam ESP32 (`t_esp_ms` + offset median ke `t_host`); 2) Filter `imu == "kipas"` dan `kanal == "kipas"`; 3) Buang 1 detik pertama setiap kondisi; 4) **Tolak jendela 1 detik dengan cakupan < 50% atau celah waktu > 50 ms**; 5) Interpolasi linear ke grid 400 Hz; 6) Normalisasi z-score per kanal dihitung dari `X_train` saja. |
| Anggaran komputasi per run | ≤ 20 menit pelatihan di CPU laptop |
| Evaluasi data uji (`--final`) | **Belum disentuh** (`n_test = 0` pada seluruh `results/*/metrics.json`, belum ada `pred_test.npy`); hanya dijalankan sekali oleh Penjaga Data pada sprint terakhir setelah koordinasi dengan pembimbing. |
| `data_hash` saat ini | `af7acc147432cbea131238eecc5f629e` (dihitung otomatis oleh `src.common.manifest.data_hash(b"split:2026")` dari 4 berkas di `data/MANIFEST.json`; catatan kartu Sprint 2 sebelum sinkronisasi mencantumkan `d84ee938fccc30bb54fe1d07249c4fc0` — seluruh anggota tim pada repo memakai `data/MANIFEST.json` yang sama sehingga sidik `af7acc147432cbea131238eecc5f629e` seragam di seluruh `results/*`). |

---

## Perubahan Protokol dari Sprint 1 ke Sprint 2

| Aspek | Protokol Sprint 1 | Protokol Sprint 2 (Revisi Jujur) | Alasan Perubahan (Saran Pembimbing & Diagnostik) |
|---|---|---|---|
| **Sumbu waktu** | Jam ESP32 (`t_esp_ms` + offset median) | **Dipertahankan** (jam ESP32) | `t_host` berjitter hingga `9,18 s` akibat gerombolan paket Wi-Fi; `t_esp_ms` monoton dan sinkron antar-sensor. |
| **Syarat kelulusan jendela** | Cakupan sampel ≥ 50% (`≥ 200` IMU, `≥ 100` daya) | **Cakupan ≥ 50% DAN celah maks ≤ 50 ms** (`BATAS_CELAH_DETIK = 0.050`) | Pada Sprint 1, **165 dari 1.382 jendela** memiliki celah `> 50 ms` hingga `499,9 ms` yang dijembatani interpolasi linear; penolakan celah `> 50 ms` menyisakan **1.217 jendela bersih**. |
| **Interpretasi `val_macro_f1`** | Dianggap indikasi awal performa model | **Diakui belum membuktikan pengenalan penghalang** | Di dalam `train+val` (`blok 1–4`), tiap kelas hanya memiliki **1 blok fisik** (`NMI(blok, kelas) = 1,0`). Uji sidik blok antar-ulangan blok pada kelas yang sama menghasilkan `macro_f1 = 0,954–0,965` untuk kelas berpenghalang (`25%/50%/75%`) vs `0,562` untuk `tanpa penghalang`, membuktikan model rentan mengenali pemasangan kertas/pergeseran baseline blok. |
| **Status data uji (`--final`)** | Disiapkan untuk evaluasi akhir | **Tetap belum disentuh; koordinasi `--final` & S1 dengan pembimbing** | Perbandingan yang bermakna baru terlihat lintas-blok; evaluasi `--final` hanya dijalankan sekali setelah koordinasi pembimbing. |
| **Pengujian otomatis (`pytest`)** | Skrip manual `uji_protokol.py` | **Suite `pytest` di `tests/test_protokol.py`** | Memverifikasi penolakan celah `> 50 ms`, bebas kebocoran satuan pemisahan (`kondisi` di latih/val & `blok` di latih/uji), dan normalisasi latih-saja. |

## Mengapa Sprint 1 Belum Menjawab Pertanyaan Kasus (Ringkasan Diagnostik)

Laporan diagnostik lengkap dibangkitkan oleh `python -m src.protokol.diagnostik_sprint2` ke [diagnostik_sprint2.md](file:///c:/Users/melin/workbench-workspace/capstone-deep-learning/reports/diagnostik_sprint2.md):
1. **Mutu rekaman**: `31` kali putus-sambung Wi-Fi ESP32 (celah terpanjang `26,915 s`), laju efektif hanya `75,9%` (`303,5 Hz` IMU, `151,8 Hz` daya), `20` jendela kipas mati (`arus_mean < 20 mA`) masih lolos celah `≤ 50 ms`, dan pada filter `≤ 50 ms` Blok 1 (`kertas menutup 75%` di `train+val`) hanya menyisakan **30 jendela** (`28` latih, `2` validasi). Dampaknya, RF turun dari `val_macro_f1 = 0,6694` (Sprint 1) menjadi `0,2693` (Sprint 2 `≤ 50 ms`).
2. **Modalitas hilang**: `kamera` tidak aktif, `digital.csv` kosong (`0` baris), `pintu_awal`/`pintu_akhir` kosong (`96/96`), `aktuator.csv` kehilangan `16/192` perintah kipas, serta audio `48 kHz` belum tersegmentasi per kondisi. Pada ablasi train/val, menghilangkan salah satu modalitas menurunkan performa Sprint 1 dari `0,6694` ke `0,4777` (IMU saja) dan `0,4700` (Arus saja).
3. **Sidik blok/pemasangan sangat dominan**: membedakan blok ulangan 1 vs 2 pada kelas yang **sama** mencapai akurasi `0,9710` / `F1 = 0,9374` (`25%`), `0,9871` / `F1 = 0,9216` (`50%`), `0,9728` / `F1 = 0,8941` (`75%`), sedangkan `tanpa penghalang` hanya `0,5595` / `F1 = 0,5180` — membuktikan sidik pemasangan kertas mendominasi perbedaan antar-blok, disertai pergeseran tegangan bus dan baseline arus `10–25 mA` di Blok 5–8.
4. **Uji geser & permutasi label**: pada Sprint 2 (`≤ 50 ms`), geser kelas (`+1 mod 4`) dan permutasi acak meruntuhkan `val_macro_f1` ke `0,2081` dan `0,1668`, sedangkan geser temporal `+1` kondisi dalam blok latih justru menghasilkan `0,3797` karena `11/12` kondisi per blok masih berbagi blok/pemasangan yang sama.

Disetujui pembimbing pada: Menunggu peninjauan *pull request* Sprint 2
