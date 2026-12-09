"""Eksperimen diagnostik, ablation, dan 3 seed Sprint 2 jalur CNN 1-D (NIM 123450062).

Menjalankan seluruh variasi yang diminta pada kartu #19 tanpa menyentuh ``--final``
atau menulis ``pred_test.npy``:
1. Perbandingan penyempurnaan CNN (konfigurasi Sprint 1 vs kandidat regularisasi Sprint 2).
2. Ablation 1 (S0 vs S1): Validasi dalam-blok (blok 1..4) vs lintas-blok (latih blok 1..4 -> uji blok 5..8).
3. Ablation 2 (X0 vs X1 vs X2 pada S1): Keduanya (7 ch) vs Getaran saja (6 ch) vs Arus saja (1 ch).
4. Ablation 3 (Non-DL vs CNN pada S1 & S0): Statistik+FFT -> SVM (Linear & RBF) & RF vs CNN 1-D (3 seed).
5. Diagnostik kecepatan kipas (120 vs 190 vs 255) & confusion per kelas pada S1.

Pemakaian:
    python models/123450062/eksperimen_sprint2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

AKAR = Path(__file__).resolve().parents[2]
DIREKTORI_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(DIREKTORI_MODEL))

from run import latih_dan_prediksi  # noqa: E402
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data, pembanding_rf  # noqa: E402


def muat_s0_dan_s1() -> tuple[dict, dict]:
    """Siapkan S0 (protokol standar <= 50 ms) dan S1 (lintas-blok blok 1..4 -> 5..8)."""
    folder = data._resolusi_folder_sesi(None)
    X_all, y_all, win_blok, win_kondisi = data._potong_jendela(folder)
    df_des = pd.read_csv(folder / "desain.csv")
    peta_kipas = dict(zip(df_des["kondisi"].astype(int), df_des["kipas"].astype(int)))
    win_kipas = np.array([peta_kipas[int(k)] for k in win_kondisi], dtype=np.int64)

    X_tr0, y_tr0, X_va0, y_va0, _, _, _ = data.muat_dengan_meta(folder)
    s0 = {"X_tr": X_tr0, "y_tr": y_tr0, "X_va": X_va0, "y_va": y_va0}

    mask_14 = np.isin(win_blok, [1, 2, 3, 4])
    mask_58 = np.isin(win_blok, [5, 6, 7, 8])
    s1 = {
        "X_tr": X_all[mask_14],
        "y_tr": y_all[mask_14],
        "X_va": X_all[mask_58],
        "y_va": y_all[mask_58],
        "kipas_va": win_kipas[mask_58],
    }
    return s0, s1


def f1_per_kelas(y: np.ndarray, p: np.ndarray, n_kelas: int = 4) -> list[float]:
    hasil = []
    for c in range(n_kelas):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        hasil.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return hasil


def eval_svm(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, kernel: str = "rbf") -> dict:
    Ftr = pembanding_rf.ekstrak_fitur_statistik_fft(X_tr)
    Fva = pembanding_rf.ekstrak_fitur_statistik_fft(X_va)
    if kernel == "linear":
        clf = make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced", random_state=1, max_iter=5000))
    else:
        clf = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=1))
    t0 = time.perf_counter()
    clf.fit(Ftr, y_tr)
    durasi = time.perf_counter() - t0
    t_inf0 = time.perf_counter()
    pred = clf.predict(Fva)
    lat_batch_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(X_va))
    t1 = time.perf_counter()
    for _ in range(100):
        _ = clf.predict(pembanding_rf.ekstrak_fitur_statistik_fft(X_va[:1]))
    lat_1_ms = ((time.perf_counter() - t1) * 1000.0) / 100.0
    return {
        "acc": float(akurasi(y_va, pred)),
        "macro_f1": float(macro_f1(y_va, pred)),
        "durasi_s": float(durasi),
        "lat_1_ms": float(lat_1_ms),
        "lat_batch_ms": float(lat_batch_ms),
        "pred": pred,
    }


def jalankan_cnn(
    nama: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int = 1,
    **kwargs,
) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    pred, _ = latih_dan_prediksi(
        seed=seed,
        final=False,
        Xtr=X_tr,
        ytr=y_tr,
        Xva=X_va,
        yva=y_va,
        ekspor_onnx=False,
        **kwargs,
    )
    durasi = time.perf_counter() - t0
    acc = float(akurasi(y_va, pred))
    f1 = float(macro_f1(y_va, pred))
    print(f"  => [{nama}] acc={acc:.4f} | macro_f1={f1:.4f} | durasi={durasi:.1f}s", flush=True)
    return pred, {"acc": acc, "macro_f1": f1, "durasi_s": durasi}


def main() -> None:
    s0, s1 = muat_s0_dan_s1()
    print(f"S0 (protokol <=50ms): train={s0['X_tr'].shape}, val={s0['X_va'].shape}")
    print(f"S1 (lintas-blok):     train={s1['X_tr'].shape}, val={s1['X_va'].shape}")

    ringkasan: dict = {"s0_shape": list(s0["X_tr"].shape), "s1_shape": list(s1["X_tr"].shape)}

    # 1. Tuning / penyempurnaan CNN pada S0 & S1 (seed=1)
    kandidat = {
        "cnn_s1_lama": {"channels": (32, 64, 128), "kernels": (11, 7, 5), "dropout": 0.30, "weight_decay": 1e-4, "noise_std": 0.02, "label_smoothing": 0.0, "epochs": 25},
        "cnn_s2_reg": {"channels": (32, 64, 128), "kernels": (11, 7, 5), "dropout": 0.40, "weight_decay": 1e-3, "noise_std": 0.06, "label_smoothing": 0.05, "epochs": 25},
        "cnn_s2_k7": {"channels": (32, 64, 64), "kernels": (7, 7, 7), "dropout": 0.35, "weight_decay": 1e-3, "noise_std": 0.05, "label_smoothing": 0.05, "epochs": 25},
        "cnn_s2_k15": {"channels": (32, 64, 128), "kernels": (15, 11, 7), "dropout": 0.40, "weight_decay": 1e-3, "noise_std": 0.06, "label_smoothing": 0.05, "epochs": 25},
    }
    print("\n=== 1. Kandidat Penyempurnaan CNN (S0 vs S1, seed=1) ===")
    hasil_kandidat = {}
    for nama, kw in kandidat.items():
        _, r0 = jalankan_cnn(f"{nama}/S0", s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], seed=1, **kw)
        _, r1 = jalankan_cnn(f"{nama}/S1", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], seed=1, **kw)
        hasil_kandidat[nama] = {"S0": r0, "S1": r1}
    ringkasan["kandidat"] = hasil_kandidat

    # Pilih konfigurasi dengan F1 S1 tertinggi
    terbaik_nama = max(hasil_kandidat, key=lambda k: hasil_kandidat[k]["S1"]["macro_f1"])
    kw_terbaik = kandidat[terbaik_nama]
    print(f"\nKonfigurasi terpilih (terbaik S1): {terbaik_nama} -> {kw_terbaik}")
    ringkasan["terbaik_nama"] = terbaik_nama

    # 2. Ablation sensor X0 / X1 / X2 pada S1
    print("\n=== 2. Ablation Sensor pada S1 (X0=semua, X1=getaran, X2=arus) ===")
    hasil_sensor = {}
    pred_s1_x0 = None
    for tag, sens in (("X0_semua", "semua"), ("X1_getaran", "getaran"), ("X2_arus", "arus")):
        pred_s, r_s = jalankan_cnn(f"S1-{tag}", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], seed=1, sensor=sens, **kw_terbaik)
        hasil_sensor[tag] = r_s
        if sens == "semua":
            pred_s1_x0 = pred_s
    ringkasan["ablation_sensor_s1"] = hasil_sensor

    # 3. Diagnostik per kecepatan & per kelas pada S1
    print("\n=== 3. Diagnostik Kecepatan & Kelas pada S1 (X0, seed=1) ===")
    diag_pwm = {}
    for pwm in (120, 190, 255):
        m = s1["kipas_va"] == pwm
        diag_pwm[str(pwm)] = {
            "n": int(m.sum()),
            "acc": float(akurasi(s1["y_va"][m], pred_s1_x0[m])),
            "macro_f1": float(macro_f1(s1["y_va"][m], pred_s1_x0[m])),
        }
        print(f"  kipas={pwm} (n={m.sum()}): acc={diag_pwm[str(pwm)]['acc']:.4f}, macro_f1={diag_pwm[str(pwm)]['macro_f1']:.4f}")
    f1_cls = f1_per_kelas(s1["y_va"], pred_s1_x0)
    print(f"  F1 per kelas S1 [0%, 25%, 50%, 75%]: {[round(x, 4) for x in f1_cls]}")
    ringkasan["diag_pwm_s1"] = diag_pwm
    ringkasan["f1_per_kelas_s1"] = f1_cls

    # 4. Non-DL (SVM Linear & RBF) pada S0 dan S1
    print("\n=== 4. Pembanding Non-DL SVM (Statistik + FFT) pada S0 & S1 ===")
    svm_res = {}
    for kern in ("linear", "rbf"):
        r0 = eval_svm(s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], kernel=kern)
        r1 = eval_svm(s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], kernel=kern)
        svm_res[kern] = {
            "S0": {k: v for k, v in r0.items() if k != "pred"},
            "S1": {k: v for k, v in r1.items() if k != "pred"},
        }
        print(f"  SVM-{kern}: S0 f1={r0['macro_f1']:.4f} | S1 f1={r1['macro_f1']:.4f} | lat_1={r1['lat_1_ms']:.3f} ms")
    ringkasan["svm"] = svm_res

    # 5. 3 Seed konfigurasi terpilih pada S0 dan S1
    print(f"\n=== 5. Evaluasi 3 Seed Konfigurasi Terpilih ({terbaik_nama}) pada S0 & S1 ===")
    s0_seeds, s1_seeds = [], []
    for sd in (1, 2, 3):
        _, r0 = jalankan_cnn(f"3seed-S0-s{sd}", s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], seed=sd, **kw_terbaik)
        _, r1 = jalankan_cnn(f"3seed-S1-s{sd}", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], seed=sd, **kw_terbaik)
        s0_seeds.append(r0)
        s1_seeds.append(r1)
    ringkasan["s0_3seed"] = s0_seeds
    ringkasan["s1_3seed"] = s1_seeds

    s0_f1s = [x["macro_f1"] for x in s0_seeds]
    s1_f1s = [x["macro_f1"] for x in s1_seeds]
    print(f"\nRINGKAS S0 3-seed F1: {np.mean(s0_f1s):.4f} +/- {np.std(s0_f1s, ddof=1):.4f}")
    print(f"RINGKAS S1 3-seed F1: {np.mean(s1_f1s):.4f} +/- {np.std(s1_f1s, ddof=1):.4f}")

    out_json = DIREKTORI_MODEL / "hasil_sprint2.json"
    out_json.write_text(json.dumps(ringkasan, indent=2), encoding="utf-8")
    print(f"Ringkasan disimpan ke {out_json.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
