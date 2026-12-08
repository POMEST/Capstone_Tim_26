# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-28 | 123450062 | Antigravity (Claude/Gemini) | kerangka 1D CNN, run.py, konverter sesi meja ke skema protokol, draf catatan/laporan | menetapkan arsitektur & hiperparameter sendiri, memperbaiki penomoran blok (8 blok fisik), memeriksa skema data meja vs data.py, menulis ulang klaim yang belum terbukti sebagai dugaan |
| 2026-11-30 | 123450046 | Antigravity (Gemini) | perbaikan certifi DSWorkbench, kerangka KipasTransformer (model.py), run.py, catatan.md | menyesuaikan jalur trf, patch embedding 400->40 token, normalisasi latih-saja, ekspor ONNX, serta memeriksa kesesuaian dengan protokol src/protokol/data.py |
| 2026-12-02 | 123450122 | Antigravity (Gemini) | pemotong & protokol data (`data.py`, `PROTOKOL.md`), pembanding RF, kerangka TL ResNet-18 (`run.py`), perbaikan `run_all.py` | memilih ResNet-18 + STFT RGB-tiled + cabang statistik DC/RMS, menjaga BatchNorm blok beku di mode `eval()`, menambah bobot kelas terbalik untuk F1-makro, dan memperbaiki impor `torch` di Windows |
| 2026-12-08 | 123450046 | Antigravity (Gemini) | penyempurnaan Sprint 2 (patch=20, diagnostik kecepatan, ekspor ONNX legacy), 2 ablation + 3 seed, pembaruan catatan.md | memilih patch_size=20 dari hasil ablation, menambahkan flag --diagnostik-kecepatan, mencatat batas split S0 vs S1, dan memverifikasi hasil 3 seed tanpa --final |
