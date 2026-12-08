"""Skrip inferensi B-min Tim 26 (Non-DL: Statistik + FFT + Random Forest).

Tujuan purwarupa:
    Jendela getaran (6 sumbu IMU, 400 Hz) + arus kipas (1 kanal) berdurasi 1 detik
    ([400, 7]) -> taraf penghalang (0%, 25%, 50%, 75%) dan status peringatan
    'ventilasi tertutup' (bila tutupan >= 25%).

Pemakaian:
    python inferensi.py                 # muat artefak joblib (latih bila belum ada), ukur latensi, tampilkan 5 contoh validasi
    python inferensi.py --latih-ulang   # latih ulang artefak dari X_train protokol dan simpan ke results/bmin/model_rf.joblib
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

AKAR = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))

from src.common.evaluate import macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402
from src.protokol.pembanding_rf import ekstrak_fitur_statistik_fft  # noqa: E402

ARTEFAK_BAWAAN = AKAR / "results" / "bmin" / "model_rf.joblib"
NAMA_KELAS = data.KELAS_PENGHALANG


def latih_dan_simpan(artefak: Path, seed: int = 2026) -> Path:
    """Latih Random Forest pada X_train protokol dan simpan ke berkas joblib."""
    Xtr, ytr, _, _, _, _ = data.muat()
    Ftr = ekstrak_fitur_statistik_fft(Xtr)
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
    )
    clf.fit(Ftr, np.asarray(ytr, dtype=np.int64))
    artefak.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, artefak, compress=3)
    return artefak


def ukur_latensi_satu_contoh(clf, Xva: np.ndarray) -> float:
    """Ukur rata-rata latensi inferensi 1 jendela [1, 400, 7] di CPU (ms)."""
    # Pemanasan singkat
    _ = clf.predict(ekstrak_fitur_statistik_fft(Xva[:1]))
    n_uji = min(len(Xva), 50)
    t0 = time.perf_counter()
    for i in range(n_uji):
        fitur = ekstrak_fitur_statistik_fft(Xva[i : i + 1])
        _ = clf.predict(fitur)
    dt = time.perf_counter() - t0
    return (dt / max(1, n_uji)) * 1000.0


def pilih_contoh_validasi(yva: np.ndarray, jumlah: int = 5) -> list[int]:
    """Pilih indeks validasi yang mewakili seluruh kelas (0%, 25%, 50%, 75%)."""
    indeks: list[int] = []
    for c in sorted(np.unique(yva).tolist()):
        kandidat = np.flatnonzero(yva == c)
        if len(kandidat) > 0:
            indeks.append(int(kandidat[0]))
    for idx in range(len(yva)):
        if len(indeks) >= jumlah:
            break
        if idx not in indeks:
            indeks.append(idx)
    return indeks[:jumlah]


def main() -> None:
    ap = argparse.ArgumentParser(description="Inferensi B-min Tim 26 (Statistik + FFT + Random Forest).")
    ap.add_argument("--artefak", type=Path, default=ARTEFAK_BAWAAN)
    ap.add_argument("--latih-ulang", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    if a.latih_ulang or not a.artefak.exists():
        latih_dan_simpan(a.artefak, seed=a.seed)

    ukuran_kb = a.artefak.stat().st_size / 1024.0
    clf = joblib.load(a.artefak)
    clf.n_jobs = 1

    _, _, Xva, yva, _, _ = data.muat()
    yva = np.asarray(yva, dtype=np.int64)
    pred_all = clf.predict(ekstrak_fitur_statistik_fft(Xva))
    val_acc = float((pred_all == yva).mean())
    val_f1 = macro_f1(yva, pred_all)
    latensi_ms = ukur_latensi_satu_contoh(clf, Xva)

    print(f"Artefak       : {a.artefak.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")
    print(f"Metrik S0 Val : val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} (n={len(yva)})")
    print(f"Latensi CPU   : {latensi_ms:.3f} ms/jendela (1 contoh [1, 400, 7])")
    print("\nContoh inferensi pada data validasi (bukan data latih):")
    print("| Indeks Val | Label Asli | Prediksi | Peringatan Purwarupa |")
    print("|---|---|---|---|")
    for idx in pilih_contoh_validasi(yva, jumlah=5):
        fitur_1 = ekstrak_fitur_statistik_fft(Xva[idx : idx + 1])
        pred_1 = int(clf.predict(fitur_1)[0])
        asli_1 = int(yva[idx])
        status = "ventilasi tertutup" if pred_1 > 0 else "normal"
        print(f"| {idx} | {NAMA_KELAS[asli_1]} | {NAMA_KELAS[pred_1]} | {status} |")


if __name__ == "__main__":
    main()
