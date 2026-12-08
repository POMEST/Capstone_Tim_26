"""Eksperimen diagnostik & ablation Sprint 2 jalur RNN (NIM 123450097).

Menjalankan tanpa menyentuh ``results/123450097/pred_test.npy`` (--final tidak dipakai):
1. Ablation 1 (S0 vs S1): Validasi dalam-blok (blok 1..4) vs lintas-blok (latih blok 1..4 -> uji blok 5..8).
2. Ablation 2 (X0 vs X1 vs X2): Keduanya (7 ch) vs Getaran saja (6 ch) vs Arus saja (1 ch) pada S1.
3. Ablation 3 (Arsitektur RNN): Bi-GRU vs Bi-LSTM vs Uni-GRU pada S0 & S1.
4. Diagnostik kecepatan kipas (120 vs 190 vs 255) pada S1.

Pemakaian:
    python models/123450097/eksperimen_sprint2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[2]
DIREKTORI_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(DIREKTORI_MODEL))

from run import latih_dan_prediksi  # noqa: E402
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402


def muat_s0_dan_s1() -> tuple[dict, dict]:
    """Siapkan S0 (dalam-blok) dan S1 (lintas-blok) plus kecepatan kipas per jendela S1."""
    folder = data._resolusi_folder_sesi(None)
    X_all, y_all, win_blok, win_kondisi = data._potong_jendela(folder)
    df_des = pd.read_csv(folder / "desain.csv")
    peta_kipas = dict(zip(df_des["kondisi"].astype(int), df_des["kipas"].astype(int)))
    win_kipas = np.array([peta_kipas[int(k)] for k in win_kondisi], dtype=np.int64)

    # S0: split protokol standar (train/val di dalam blok 1..4)
    X_tr0, y_tr0, X_va0, y_va0, X_te0, y_te0, meta = data.muat_dengan_meta(folder)
    s0 = {"X_tr": X_tr0, "y_tr": y_tr0, "X_va": X_va0, "y_va": y_va0}

    # S1: latih = seluruh blok 1..4 (ulangan_blok 1), val lintas-blok = blok 5..8 (ulangan_blok 2)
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


def jalankan_satu(
    nama: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int = 1,
    sensor: str = "semua",
    rnn_type: str = "gru",
    bidirectional: bool = True,
    epochs: int = 25,
) -> tuple[np.ndarray, dict]:
    pred, _, ringkasan = latih_dan_prediksi(
        seed=seed,
        final=False,
        Xtr=X_tr,
        ytr=y_tr,
        Xva=X_va,
        yva=y_va,
        sensor=sensor,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        epochs=epochs,
    )
    acc = akurasi(y_va, pred)
    f1 = macro_f1(y_va, pred)
    print(f"[{nama}] acc={acc:.4f} | macro_f1={f1:.4f} | param={ringkasan['n_param']} | lat={ringkasan['latensi_ms']:.2f}ms", flush=True)
    return pred, {"acc": acc, "macro_f1": f1, **ringkasan}


def main() -> None:
    s0, s1 = muat_s0_dan_s1()
    print(f"S0: train={s0['X_tr'].shape}, val={s0['X_va'].shape}")
    print(f"S1: train={s1['X_tr'].shape}, val_lintas_blok={s1['X_va'].shape}")

    print("\n=== Ablation 1 & 2: S0 vs S1 dan Sensor (X0=semua, X1=getaran, X2=arus) ===")
    jalankan_satu("S0-X0 (Bi-GRU, semua)", s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], sensor="semua")
    pred_s1_x0, _ = jalankan_satu("S1-X0 (Bi-GRU, semua)", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], sensor="semua")
    jalankan_satu("S1-X1 (Bi-GRU, getaran)", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], sensor="getaran")
    jalankan_satu("S1-X2 (Bi-GRU, arus)", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], sensor="arus")

    print("\n=== Ablation 3: Variasi Arsitektur RNN pada S0 & S1 ===")
    jalankan_satu("S0-BiLSTM (semua)", s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], rnn_type="lstm")
    jalankan_satu("S1-BiLSTM (semua)", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], rnn_type="lstm")
    jalankan_satu("S0-UniGRU (semua)", s0["X_tr"], s0["y_tr"], s0["X_va"], s0["y_va"], bidirectional=False)
    jalankan_satu("S1-UniGRU (semua)", s1["X_tr"], s1["y_tr"], s1["X_va"], s1["y_va"], bidirectional=False)

    print("\n=== Diagnostik Kecepatan Kipas pada S1-X0 (Bi-GRU, semua) ===")
    for pwm in (120, 190, 255):
        m = s1["kipas_va"] == pwm
        acc_p = akurasi(s1["y_va"][m], pred_s1_x0[m])
        f1_p = macro_f1(s1["y_va"][m], pred_s1_x0[m])
        print(f"  kipas={pwm} (n={m.sum()}): acc={acc_p:.4f}, macro_f1={f1_p:.4f}")


if __name__ == "__main__":
    main()
