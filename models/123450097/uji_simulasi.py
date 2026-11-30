"""Pengujian end-to-end models/123450097/run.py pada data simulasi Tim 26.

Memverifikasi:
1. Bentuk masukan [N, 400, 7] -> keluaran logit [N, 4] pada KipasRNN.
2. `python models/123450097/run.py --seed 1` (lewat jalur protokol `src.protokol.data`
   dan `src.common.evaluate`) berjalan sampai akhir pada sesi simulasi sementara
   tanpa mengubah `data/MANIFEST.json` maupun `results/123450097/`.

Jalankan:
    python models/123450097/uji_simulasi.py --seed 1
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[2]
DIREKTORI_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(DIREKTORI_MODEL))

from model import KipasRNN, hitung_parameter  # noqa: E402
from run import latih_dan_prediksi  # noqa: E402
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import buat_simulasi_dummy, data  # noqa: E402


def uji_bentuk_model() -> None:
    model = KipasRNN(in_channels=7, num_classes=4)
    x = torch.randn(8, 400, 7)
    y = model(x)
    assert y.shape == (8, 4), f"Bentuk keluaran salah: {tuple(y.shape)}"
    print(f"[OK] Bentuk model sesuai: masukan {tuple(x.shape)} -> keluaran {tuple(y.shape)} ({hitung_parameter(model)} param)")


def uji_simulasi_protokol(seed: int, epochs: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder_sim = Path(tmp) / "sesi_simulasi"
        buat_simulasi_dummy.buat_sesi_simulasi(folder_sim)
        Xtr, ytr, Xva, yva, Xte, yte, meta = data.muat_dengan_meta(folder_sim)
        assert Xtr.shape == (722, 400, 7) and Xva.shape == (190, 400, 7) and Xte.shape == (912, 400, 7)

        pred_val, pred_test, ringkasan = latih_dan_prediksi(
            seed=seed,
            final=True,
            Xtr=Xtr,
            ytr=ytr,
            Xva=Xva,
            yva=yva,
            Xte=Xte,
            epochs=epochs,
        )
        assert pred_val.shape == (len(yva),)
        assert pred_test is not None and pred_test.shape == (len(yte),)
        acc_va = akurasi(yva, pred_val)
        f1_va = macro_f1(yva, pred_val)
        print(
            f"[OK] Uji simulasi lulus: train={Xtr.shape}, val={Xva.shape}, test={Xte.shape} | "
            f"val_acc={acc_va:.4f}, val_macro_f1={f1_va:.4f} | ringkasan={json.dumps(ringkasan)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    uji_bentuk_model()
    uji_simulasi_protokol(seed=a.seed, epochs=a.epochs)


if __name__ == "__main__":
    main()
