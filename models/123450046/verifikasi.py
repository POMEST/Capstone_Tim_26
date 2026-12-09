"""Skrip verifikasi protokol, bebas kebocoran blok, data_hash, dan metrics.json (NIM 123450046).

Jalankan:
    python models/123450046/verifikasi.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = "123450046"


def main() -> None:
    # 1. Periksa bebas kebocoran blok & kondisi pada pemuat protokol
    X_tr, y_tr, X_va, y_va, X_te, y_te, meta = data.muat_dengan_meta()
    data.periksa_tanpa_kebocoran(
        np.asarray(meta["blok_train"]),
        np.asarray(meta["blok_val"]),
        np.asarray(meta["blok_test"]),
        np.asarray(meta["kondisi_train"]),
        np.asarray(meta["kondisi_val"]),
        np.asarray(meta["kondisi_test"]),
    )
    assert X_tr.shape[1:] == (400, 7) and X_va.shape[1:] == (400, 7) and X_te.shape[1:] == (400, 7)
    assert np.allclose(X_tr.mean(axis=(0, 1)), 0.0, atol=1e-4)
    assert np.allclose(X_tr.std(axis=(0, 1)), 1.0, atol=1e-3)
    print(
        f"[OK] Protokol bebas kebocoran: train={X_tr.shape} blok={meta['blok_train']}, "
        f"val={X_va.shape} blok={meta['blok_val']}, test={X_te.shape} blok={meta['blok_test']}"
    )

    # 2. Verifikasi data_hash terhadap data/MANIFEST.json tim
    expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    metrics_path = AKAR / "results" / NIM / "metrics.json"
    pred_val_path = AKAR / "results" / NIM / "pred_val.npy"
    if not metrics_path.exists() or not pred_val_path.exists():
        raise FileNotFoundError(f"Hasil belum ada di {metrics_path.parent}; jalankan run.py terlebih dahulu.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    pred_val = np.load(pred_val_path)

    wajib = {"metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test"}
    kurang = wajib - set(metrics)
    assert not kurang, f"Field wajib hilang di metrics.json: {kurang}"
    assert metrics["model"] == "trf", f"Model seharusnya 'trf', dapat {metrics['model']!r}"
    assert metrics["data_hash"] == expected_hash, (
        f"data_hash tidak cocok: {metrics['data_hash']} != {expected_hash}"
    )
    assert metrics["n_val"] == len(y_va) and pred_val.shape == (len(y_va),), (
        f"Panjang pred_val {pred_val.shape} tidak cocok dengan n_val={len(y_va)}"
    )
    assert set(np.unique(pred_val).tolist()) <= {0, 1, 2, 3}
    assert "val_macro_f1" in metrics["metrik"], "Metrik val_macro_f1 tidak ditemukan"

    print(
        f"[OK] metrics.json valid: seed={metrics['seed']}, data_hash={metrics['data_hash']}, "
        f"val_acc={metrics['metrik']['val_acc']:.6f}, val_macro_f1={metrics['metrik']['val_macro_f1']:.6f}"
    )

    # 3. Bandingkan dengan pembanding non-DL & baseline tim jika tersedia
    for ref_nama, ref_path in (
        ("Baseline linear", AKAR / "results" / "baseline" / "metrics.json"),
        ("Pembanding non-DL (RF)", AKAR / "results" / "pembanding_rf" / "metrics.json"),
    ):
        if ref_path.exists():
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            print(
                f"     Pembanding {ref_nama}: val_acc={ref['metrik']['val_acc']:.6f}, "
                f"val_macro_f1={ref['metrik']['val_macro_f1']:.6f}, hash_cocok={ref['data_hash'] == expected_hash}"
            )


if __name__ == "__main__":
    main()
