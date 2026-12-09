"""Analisis ringkas pasca-``run_all.py``: audit artefak, pembanding S0 vs S1, dan B-min Tim 26.

Menjalankan:
1. Audit seluruh ``results/*/metrics.json`` (konsistensi ``data_hash`` dan kepatuhan ``n_test == 0``).
2. Evaluasi lintas-blok ``S1`` (latih blok 1..4 -> uji blok 5..8 tanpa ``--final``) untuk
   pembanding non-DL (``Random Forest`` & ``SVM``) sebagai pembanding objektif terhadap DL.
3. Ringkasan ukuran dan latensi purwarupa B-min (``results/bmin/model_rf.joblib``).

Pemakaian:
    python -m src.protokol.analisis
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data, pembanding_rf  # noqa: E402


def audit_metrics() -> list[dict]:
    """Periksa semua metrics.json memakai data_hash yang sama dan belum menyentuh --final."""
    hash_baku = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    hasil = []
    for p in sorted((AKAR / "results").glob("*/metrics.json")):
        isi = json.loads(p.read_text(encoding="utf-8"))
        if isi.get("data_hash") != hash_baku:
            raise AssertionError(f"{p}: data_hash {isi.get('data_hash')} != {hash_baku}")
        if isi.get("n_test", 0) != 0:
            raise AssertionError(f"{p}: n_test harus 0 sebelum evaluasi akhir")
        hasil.append({"folder": p.parent.name, **isi})
    return hasil


def evaluasi_nondl_s1(seed: int = 1) -> list[dict]:
    """Bandingkan pembanding non-DL pada S0 (protokol standar) vs S1 (lintas-blok)."""
    folder = data._resolusi_folder_sesi(None)
    X_all, y_all, win_blok, _ = data._potong_jendela(folder)

    X_tr0, y_tr0, X_va0, y_va0, _, _ = data.muat(folder)
    mask_14 = np.isin(win_blok, [1, 2, 3, 4])
    mask_58 = np.isin(win_blok, [5, 6, 7, 8])
    X_tr1, y_tr1 = X_all[mask_14], y_all[mask_14]
    X_va1, y_va1 = X_all[mask_58], y_all[mask_58]

    F_tr0 = pembanding_rf.ekstrak_fitur_statistik_fft(X_tr0)
    F_va0 = pembanding_rf.ekstrak_fitur_statistik_fft(X_va0)
    F_tr1 = pembanding_rf.ekstrak_fitur_statistik_fft(X_tr1)
    F_va1 = pembanding_rf.ekstrak_fitur_statistik_fft(X_va1)

    model_map = {
        "RF (default)": lambda: RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "RF (balanced)": lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "SVM-linear (balanced)": lambda: make_pipeline(
            StandardScaler(), LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=5000)
        ),
    }

    ringkas = []
    for nama, buat_model in model_map.items():
        m0 = buat_model()
        m0.fit(F_tr0, y_tr0)
        p0 = m0.predict(F_va0)

        m1 = buat_model()
        m1.fit(F_tr1, y_tr1)
        t0 = time.perf_counter()
        p1 = m1.predict(F_va1)
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_va1))
        ringkas.append(
            {
                "nama": nama,
                "s0_f1": macro_f1(y_va0, p0),
                "s1_acc": akurasi(y_va1, p1),
                "s1_f1": macro_f1(y_va1, p1),
                "lat_batch_ms": lat_ms,
            }
        )
    return ringkas


def main() -> None:
    semua = audit_metrics()
    print(f"[OK] Audit {len(semua)} berkas results/*/metrics.json (data_hash seragam, n_test=0):")
    for r in semua:
        mt = r["metrik"]
        print(
            f"  - {r['folder']:14s} | model={r.get('model',''):8s} | seed={r['seed']} "
            f"| val_acc={mt['val_acc']:.4f} | val_macro_f1={mt['val_macro_f1']:.4f}"
        )

    print("\n[Analisis S0 vs S1 (lintas-blok, <= 50 ms) Pembanding Non-DL]:")
    for row in evaluasi_nondl_s1():
        print(
            f"  - {row['nama']:22s} | S0 F1={row['s0_f1']:.4f} "
            f"| S1 acc={row['s1_acc']:.4f} | S1 F1={row['s1_f1']:.4f}"
        )

    bmin_path = AKAR / "results" / "bmin" / "model_rf.joblib"
    if bmin_path.exists():
        kb = bmin_path.stat().st_size / 1024.0
        clf = joblib.load(bmin_path)
        clf.n_jobs = 1
        _, _, Xva, _, _, _ = data.muat()
        _ = clf.predict(pembanding_rf.ekstrak_fitur_statistik_fft(Xva[:1]))
        t0 = time.perf_counter()
        n_uji = min(50, len(Xva))
        for i in range(n_uji):
            _ = clf.predict(pembanding_rf.ekstrak_fitur_statistik_fft(Xva[i : i + 1]))
        lat1 = ((time.perf_counter() - t0) * 1000.0) / max(1, n_uji)
        print(f"\n[B-min] {bmin_path.relative_to(AKAR)}: ukuran={kb:.1f} KB | latensi_1={lat1:.3f} ms/jendela")


if __name__ == "__main__":
    main()
