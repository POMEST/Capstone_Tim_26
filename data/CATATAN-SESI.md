# Catatan Sesi Data Meja — Tim 26

Ringkasan penyerahan data sesi meja, hasil pemeriksaan umum (Metode Bagian 8), hasil pemeriksaan khusus Tim 26, kondisi yang dikeluarkan/beranomali beserta alasannya, serta verifikasi keseragaman `data_hash`.

## 1. Sesi yang Dipakai dan Berkas Data

| Butir | Keterangan |
|---|---|
| Sesi sumber | `data/sesi-20261117-160506` (`tim=26`, `simulasi=False`, `versi_perekam=1.13`, `host=sditera-civ`, 17 Nov 2026) |
| Berkas mentah di `data/sesi-20261117-160506/` | `label.csv` (96 baris), `imu.csv` (893.023 baris), `daya.csv` (446.649 baris), `aktuator.csv` (456 baris), `lingkungan.csv` (2.233 baris), `digital.csv` (0 baris data), `audio_index.csv` (50 baris), `manifest.json`, `rencana.yaml`, `log.txt` |
| Audio dan citra | 50 berkas `audio/audio-0001.wav`–`audio-0050.wav` (48 kHz) disimpan lokal/penyimpanan tim dan tidak dimasukkan ke `data/MANIFEST.json`; tidak ada citra karena `kamera.aktif: false` |
| Berkas terkonversi (skema protokol) | `data/sesi_meja_t26/` (`desain.csv`, `imu.csv`, `daya.csv`, `manifest.json`) dibangkitkan lewat `python models/123450062/siapkan_data_meja.py --sesi data/sesi-20261117-160506` |
| `data/MANIFEST.json` | Mengarah ke 4 berkas di `data/sesi_meja_t26/` (`sumber`: `meja://ruang-cerdas-5v/sesi-20261117-160506`) |
| `data_hash` (dengan `split:2026`) | `af7acc147432cbea131238eecc5f629e` |

## 2. Pemeriksaan Umum (Panduan Metode Bagian 8)

1. **Integritas berkas (`manifest.json`)**: Dari 59 berkas yang tercatat di `data/sesi-20261117-160506/manifest.json`, **58/58 berkas data CSV, YAML, dan audio `.wav` cocok 100%** ukuran byte dan nilai `sha256`-nya. Hanya `log.txt` yang berselisih +103 byte (`7.290` vs `7.187` byte) karena baris penutup sesi (`Selesai. Data di ...`) ditulis sesudah `manifest.json` dibuat.
2. **Keselarasan rencana vs `label.csv`**: `rencana.yaml` sesuai dengan `rencana/t26-penghalang-kipas.yaml` (`sidik_susunan: f189cbe202e7fab8`). `label.csv` mencatat **96 kondisi** (24 per kelas penghalang, 32 per kecepatan kipas `[120, 190, 255]`). Durasi tiap kondisi `20,0001–20,0010 s`; jeda antar-kondisi normal `2,0009–2,1385 s`; jeda ganti blok (7 transisi) `31,81–188,53 s`.
3. **Mutu & laju sensor**:
   - `imu.csv`: semua baris berlabel `imu = "k"` (893.023 baris). Ditemukan **1 baris non-numerik rusak** (indeks `41932`: `827# antrean perintah penuh`), yang dibuang saat konversi menjadi **893.022 baris**. Laju efektif rata-rata **303,5 Hz** (75,9% dari nominal 400 Hz).
   - `daya.csv`: semua baris berlabel `kanal = "kipas"` (446.649 baris), **0 baris non-numerik**. Laju efektif rata-rata **151,8 Hz** (75,9% dari nominal 200 Hz).
   - **Penyebab penurunan laju**: `log.txt` mencatat **31 kali putus-sambung Wi-Fi ESP32** (`sambungan Wi-Fi ke ESP32 putus; disambung ulang`), dengan celah waktu terpanjang **26,915 s**.
4. **Sinkronisasi waktu**: `t_host` mengalami *jitter*/gerombolan paket Wi-Fi hingga **9,18 s**, sedangkan `t_esp_ms` monoton dan sinkron antara IMU dan daya dengan offset median identik `1794906248,7312 s`. Konverter `siapkan_data_meja.py` menggunakan `t_esp_ms` + offset median tersebut.
5. **Sensor tambahan & kolom kosong**: `lingkungan.csv` mencatat suhu `26,1–28,9 °C`, RH `56,0–60,0%`, dan iluminansi `200,8–232,5 lux`. `digital.csv` kosong (`0` baris data) dan kolom `pintu_awal`/`pintu_akhir` di `label.csv` kosong (`96/96` null). `aktuator.csv` hanya mencatat `176` entri `kipas` (seharusnya 192 untuk pasang nyala–mati di 96 kondisi) karena sebagian perintah hilang/terlambat saat Wi-Fi putus.
6. **Penomoran blok fisik untuk protokol**: Pada `label.csv`, kolom `blok` hanya bernilai `1–4` (taraf penghalang dalam satu ulangan blok). `siapkan_data_meja.py` menomori ulang pasangan `(ulangan_blok, blok)` menurut urutan waktu menjadi **8 blok fisik (`1–8`)**, sehingga `src/protokol/data.py` dapat memisahkan 4 blok latih/validasi (`blok 1–4`) dan 4 blok uji (`blok 5–8`) tanpa kebocoran blok.

## 3. Pemeriksaan Khusus Tim 26

### 3.1 Jumlah Kondisi (Rencana: 96 Kondisi = 8 Blok × 12 Kondisi)

- **Tercatat pada sesi (`label.csv` & `desain.csv`)**: **96 kondisi** (8 blok fisik × 12 kondisi), sesuai rencana (`selisih = 0`).
- **Setelah pemotongan jendela protokol (`src/protokol/data.py`)**:
  - **41 kondisi** memiliki cakupan penuh (`19/19` jendela 1 s valid).
  - **49 kondisi** memiliki cakupan parsial (`1–18` jendela 1 s valid akibat putus Wi-Fi).
  - **6 kondisi** tidak menghasilkan jendela valid (`0/19`, otomatis dikeluarkan pemotong jendela).
  - Total kondisi yang lolos menjadi jendela: **90 dari 96 kondisi**, menghasilkan **1.382 dari 1.824 jendela teoretis (75,8%)** — terbagi menjadi **473** latih (blok 1–4), **135** validasi (blok 1–4), dan **774** uji (blok 5–8).

### 3.2 Arus Kipas Berubah Antar-Taraf Penghalang pada Kecepatan yang Sama

Pengukuran arus aktif (`arus_mean >= 20 mA` per jendela 1 s, total **1.349 jendela** setelah memisahkan 33 jendela saat kipas gagal menyala) menunjukkan perubahan arus antar-taraf penghalang pada kecepatan kipas yang sama, dengan perbedaan perilaku antara `ulangan_blok = 1` dan `ulangan_blok = 2`:

| `ulangan_blok` | `kipas` | `tanpa penghalang` (mA) | `25%` (mA) | `50%` (mA) | `75%` (mA) | Uji antar-taraf (level kondisi) |
|---|---|---|---|---|---|---|
| **1 (Blok 1–4)** | **120** | 96,77 ± 2,20 (`n=71`) | 96,77 ± 1,98 (`n=52`) | 90,26 ± 4,25 (`n=49`) | 76,59 ± 2,21 (`n=13`) | ANOVA `F=41,52, p=3,19e-5` |
| **1 (Blok 1–4)** | **190** | 162,05 ± 2,85 (`n=73`) | 163,12 ± 5,17 (`n=38`) | 155,02 ± 6,52 (`n=47`) | 129,01 ± 8,43 (`n=16`) | ANOVA `F=44,44, p=1,01e-5` |
| **1 (Blok 1–4)** | **255** | 233,94 ± 4,58 (`n=72`) | 241,38 ± 12,60 (`n=68`) | 226,57 ± 15,65 (`n=58`) | 181,38 ± 7,81 (`n=25`) | ANOVA `F=18,32, p=2,18e-4` |
| **2 (Blok 5–8)** | **120** | 102,79 ± 4,94 (`n=75`) | 108,14 ± 2,75 (`n=72`) | 107,99 ± 2,97 (`n=37`) | 106,43 ± 5,80 (`n=76`) | ANOVA `F=1,10, p=0,396` |
| **2 (Blok 5–8)** | **190** | 166,82 ± 7,65 (`n=67`) | 174,30 ± 2,11 (`n=76`) | 175,57 ± 2,44 (`n=29`) | 165,43 ± 6,77 (`n=76`) | ANOVA `F=2,69, p=0,098` |
| **2 (Blok 5–8)** | **255** | 239,78 ± 8,21 (`n=65`) | 250,77 ± 4,02 (`n=74`) | 253,08 ± 4,20 (`n=45`) | 242,60 ± 13,20 (`n=75`) | ANOVA `F=2,14, p=0,154` |
| **Gabungan (1+2)** | **120** | 99,86 ± 4,89 (`n=146`) | 103,37 ± 6,14 (`n=124`) | 97,89 ± 9,59 (`n=86`) | 102,07 ± 11,90 (`n=89`) | ANOVA `F=0,32, p=0,811` |
| **Gabungan (1+2)** | **190** | 164,33 ± 6,14 (`n=140`) | 170,57 ± 6,30 (`n=114`) | 162,86 ± 11,37 (`n=76`) | 159,10 ± 15,57 (`n=92`) | ANOVA `F=3,37, p=0,035` |
| **Gabungan (1+2)** | **255** | 236,71 ± 7,16 (`n=137`) | 246,27 ± 10,29 (`n=142`) | 238,15 ± 17,86 (`n=103`) | 227,29 ± 29,24 (`n=100`) | ANOVA `F=2,19, p=0,114` |

**Temuan penting dari pemeriksaan arus**:
- Pada `ulangan_blok = 1`, arus turun tajam pada tutupan berat (`50%` dan `75%`) dan berbeda sangat signifikan pada seluruh kecepatan (`p < 0,001`).
- Mulai pertengahan Blok 5 (kondisi 56 ke atas) dan kembali pada akhir Blok 8 (kondisi 91–96), terjadi pergeseran *baseline* arus ke atas (~10–25 mA) seiring tegangan bus (`bus_mV`) yang lebih tinggi (`~4,50–4,72 V` di Blok 5–8 vs `~4,36–4,67 V` di Blok 1–4). Karena pergeseran *baseline* antar-blok tersebut, model tidak bisa hanya mengandalkan level arus absolut dan harus memanfaatkan fitur getaran IMU (`ax..gz`) bersama arus.

## 4. Kondisi dan Baris yang Dikeluarkan serta Catatan Anomali

### 4.1 Dikeluarkan otomatis oleh pemotong jendela `src/protokol/data.py` (6 kondisi → 0 jendela)

`src/protokol/data.py` mensyaratkan minimal `>= 200` sampel IMU dan `>= 100` sampel daya per jendela 1 detik setelah membuang 1 detik pertama. Enam kondisi berikut tidak memiliki satu pun jendela yang memenuhi syarat akibat putus sambungan Wi-Fi ESP32:

| Kondisi (`no`) | Blok fisik (`ulangan_blok`, `blok`) | Penghalang | Kecepatan (`kipas`) | Sampel IMU / Daya (`1–20 s`) | Alasan pengeluaran |
|---|---|---|---|---|---|
| **9** | 1 (`1, 1`) | `kertas menutup 75%` | 255 | 79 / 40 | Putus Wi-Fi ESP32; cakupan < syarat minimal jendela 1 s |
| **10** | 1 (`1, 1`) | `kertas menutup 75%` | 120 | 85 / 42 | Putus Wi-Fi ESP32; cakupan < syarat minimal jendela 1 s |
| **11** | 1 (`1, 1`) | `kertas menutup 75%` | 190 | 215 / 107 | Putus Wi-Fi ESP32; tersebar tipis sehingga 0 jendela lolos syarat |
| **12** | 1 (`1, 1`) | `kertas menutup 75%` | 120 | 12 / 7 | Putus Wi-Fi ESP32; cakupan < syarat minimal jendela 1 s |
| **71** | 6 (`2, 2`) | `kertas menutup 50%` | 120 | 0 / 0 | Putus Wi-Fi ESP32 penuh selama kondisi berlangsung |
| **72** | 6 (`2, 2`) | `kertas menutup 50%` | 120 | 238 / 118 | Putus Wi-Fi ESP32; 0 jendela lolos syarat cakupan |

### 4.2 Baris sensor rusak yang dikeluarkan saat konversi (`siapkan_data_meja.py`)

- `imu.csv` baris indeks `41932` (`t_esp_ms=439298`, isi teks `827# antrean perintah penuh`, kolom numerik `NaN`) dibuang (1 dari 893.023 baris).

### 4.3 Kondisi dengan anomali kipas mati (`arus ≈ 0 mA`, tetap berada di `desain.csv`)

Pada **7 kondisi** berikut, kipas tidak berputar (perintah PWM tidak tercatat atau terlambat masuk di `aktuator.csv` akibat putus Wi-Fi), sehingga seluruh **33 jendela valid** yang dihasilkan memiliki `arus_mean ≈ -0,14 mA` (`< 20 mA`):

| Kondisi (`no`) | Blok fisik | Penghalang | Kecepatan (`kipas`) | Jendela valid (semua kipas mati) | Catatan `aktuator.csv` |
|---|---|---|---|---|---|
| **1** | 1 | `kertas menutup 75%` | 255 | 5 / 19 | Tidak ada perintah `kipas=255` |
| **4** | 1 | `kertas menutup 75%` | 120 | 1 / 19 | Hanya `0@+19.99 s` di akhir |
| **14** | 2 | `kertas menutup 50%` | 190 | 3 / 19 | Tidak ada perintah `kipas=190` |
| **15** | 2 | `kertas menutup 50%` | 120 | 13 / 19 | Hanya `0@+20.02 s` di akhir |
| **31** | 3 | `kertas menutup 25%` | 190 | 4 / 19 | Hanya `0@+20.38 s` di akhir |
| **62** | 6 | `kertas menutup 50%` | 190 | 6 / 19 | Hanya `0@+20.00 s` di akhir |
| **69** | 6 | `kertas menutup 50%` | 255 | 1 / 19 | Perintah `255@+1.32 s` terlambat; data jendela valid terekam sebelum kipas aktif |

Ketujuh kondisi ini **tidak dihapus dari `data/sesi_meja_t26/desain.csv`** karena `src/protokol/data.py` sudah dibekukan dan penghapusan baris di `desain.csv` akan mengubah `data_hash` yang sudah dipakai tim. Sebagai gantinya, temuan ini dicatat di sini untuk analisis kesalahan model dan eksperimen ablation pada Sprint 2.

## 5. Verifikasi Kesamaan `data_hash`

Seluruh anggota tim memakai `data/MANIFEST.json` yang sama sehingga menghasilkan `data_hash` yang identik (`af7acc147432cbea131238eecc5f629e`):

- `data/MANIFEST.json` → `af7acc147432cbea131238eecc5f629e`
- `results/baseline/metrics.json` → `af7acc147432cbea131238eecc5f629e` (`val_acc = 0.555556`, `val_macro_f1 = 0.501734`)
- `results/123450062/metrics.json` (CNN) → `af7acc147432cbea131238eecc5f629e`
- `results/123450046/metrics.json` (Transformer) → `af7acc147432cbea131238eecc5f629e`
