# AI_LOG — Tim 26

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-28 | 123450062 | Antigravity (Claude/Gemini) | kerangka 1D CNN, `run.py`, konverter sesi meja ke skema protokol, draf catatan/laporan | menetapkan arsitektur & hiperparameter sendiri, memperbaiki penomoran blok (8 blok fisik), memeriksa skema data meja vs `data.py`, menulis ulang klaim yang belum terbukti sebagai dugaan |
| 2026-11-30 | 123450046 | Antigravity (Gemini) | perbaikan certifi DSWorkbench, kerangka KipasTransformer (`model.py`), `run.py`, `catatan.md` | menyesuaikan jalur `trf`, patch embedding 400->40 token, normalisasi latih-saja, ekspor ONNX, serta memeriksa kesesuaian dengan protokol `src/protokol/data.py` |
| 2026-12-02 | 123450122 | Antigravity (Gemini) | pemotong & protokol data (`data.py`, `PROTOKOL.md`), pembanding RF, kerangka TL ResNet-18 (`run.py`), perbaikan `run_all.py` | memilih ResNet-18 + STFT RGB-tiled + cabang statistik DC/RMS, menjaga BatchNorm blok beku di mode `eval()`, menambah bobot kelas terbalik untuk F1-makro, dan memperbaiki impor `torch` di Windows |
| 2026-12-06 | 123450122 | Antigravity (Gemini) | diagnostik mutu data Sprint 1 (`diagnostik_sprint2.py`, `reports/diagnostik_sprint2.md`), filter celah `> 50 ms` di `data.py`, pembaruan `PROTOKOL.md`, dan suite `pytest` (`tests/test_protokol.py`) | memastikan tidak menyentuh `--final`, menambahkan uji geser temporal `+1` kondisi, menguji sidik blok antar-ulangan pada kelas yang sama, dan melaporkan jujur selisih `data_hash` lokal vs kartu tugas |
| 2026-12-07 | 123450122 | Antigravity (Gemini) | penyempurnaan TL Sprint 2 (`models/123450122/run.py`), 4 ablasi (`--sensor`, `--no-augment`, `--no-stat`), evaluasi 3 seed, dan catatan hasil | menambahkan augmentasi Gaussian (`0.08`) untuk menekan overfitting pada 427 sampel, menjaga uji tanpa `--final`, serta menambahkan pelaporan F1 per kecepatan (`120/190/255`) |
| 2026-12-08 | 123450046 | Gemini | skrip ablation & 3 seed Transformer | pilih `patch_size=20` & verifikasi hasil di `catatan.md` |
| 2026-12-09 | 123450062 | Antigravity (Gemini) | penyempurnaan CNN Sprint 2 (`run.py`, `eksperimen_sprint2.py`), ablasi S0/S1/sensor/SVM, 3 seed, serta integrasi Sprint 2 (`run_all.py`, `README.md`, `reports/tim.md`) | memilih konfigurasi regularisasi berdasarkan F1 S1 bukan S0, memperbaiki ekspor ONNX tunggal (`dynamo=False`), memverifikasi seluruh angka langsung dari berkas hasil dan `pytest` |
