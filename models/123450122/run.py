"""Skrip pelatihan dan evaluasi jalur Transfer Learning (TL) — NIM 123450122.

Mengadaptasi backbone pralatih ResNet-18 (bobot ImageNet-1K) ke data getaran + arus kipas
berukuran jendela 1 detik (``[N, 400, 7]``):
1. Spektrogram log-STFT 7 kanal dikelompokkan menjadi citra 3-kanal (R=akselerometer,
   G=giroskop, B=arus kipas) berukuran ``64x64``, dinormalisasi memakai statistik data latih saja.
2. Cabang statistik kanal (``mean``, ``std``, ``rms`` -> 21 fitur, dinormalisasi dari data latih
   saja) menjaga informasi level DC arus kipas dan energi getaran yang teredam pada spektrogram.
3. Lapisan awal ResNet-18 (``conv1``, ``bn1``, ``layer1``, ``layer2``) dibekukan (termasuk
   ``BatchNorm2d`` tetap pada mode ``eval()``); ``layer3``, ``layer4``, ``stat_net``, dan head
   klasifikasi 4 kelas di-*fine-tune* dengan bobot kelas terbalik untuk F1-makro.

Jalankan:
    python models/123450122/run.py --seed 1
    python models/123450122/run.py --seed 1 --final
"""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path

# Impor torch sebelum numpy/pandas untuk menghindari konflik inisialisasi DLL (WinError 1114) di Windows.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common.evaluate import macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "tl"

UKURAN_SPEKTROGRAM = (64, 64)
N_FFT = 64
HOP_LENGTH = 8
EPOCHS = 20
BATCH_SIZE = 32
LR = 3e-4
WEIGHT_DECAY = 1e-2
DROPOUT = 0.3


def ekstrak_masukan_tl(X: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Ubah jendela sinyal ``[N, 400, 7]`` menjadi citra STFT RGB ``[N, 3, 64, 64]`` & statistik ``[N, 21]``."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 7:
        raise ValueError(f"Masukan harus berbentuk [N, langkah, 7], dapat {arr.shape}")

    n, _, c = arr.shape
    xt = torch.from_numpy(arr)
    stft = torch.stft(
        xt.permute(0, 2, 1).reshape(n * c, -1),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=torch.hann_window(N_FFT, dtype=xt.dtype),
        center=True,
        return_complex=True,
    )
    mag = torch.log1p(stft.abs()).reshape(n, c, stft.shape[-2], stft.shape[-1])
    mag = F.interpolate(mag, size=(48, 48), mode="bilinear", align_corners=False)

    def _pita_rgb(kanal_slice: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            kanal_slice.reshape(n, 1, -1, mag.shape[-1]),
            size=UKURAN_SPEKTROGRAM,
            mode="bilinear",
            align_corners=False,
        )

    citra_rgb = torch.cat([_pita_rgb(mag[:, 0:3]), _pita_rgb(mag[:, 3:6]), _pita_rgb(mag[:, 6:7])], dim=1)
    stat_kanal = torch.cat([xt.mean(dim=1), xt.std(dim=1), torch.sqrt((xt ** 2).mean(dim=1))], dim=1)
    return citra_rgb, stat_kanal


class ResNet18HybridTL(nn.Module):
    """Backbone ResNet-18 pralatih (spektrogram RGB) + cabang statistik DC/RMS kanal."""

    def __init__(self, dim_stat: int, jumlah_kelas: int, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        for nama, param in self.backbone.named_parameters():
            if not (nama.startswith("layer3.") or nama.startswith("layer4.")):
                param.requires_grad = False

        in_fitur = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.cabang_stat = nn.Sequential(
            nn.Linear(dim_stat, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_fitur + 64, jumlah_kelas),
        )

    def train(self, mode: bool = True) -> ResNet18HybridTL:
        super().train(mode)
        # Jaga BatchNorm pada blok awal yang dibekukan tetap memakai statistik ImageNet
        for modul in (self.backbone.conv1, self.backbone.bn1, self.backbone.layer1, self.backbone.layer2):
            modul.eval()
        return self

    def forward(self, citra: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
        fitur_bb = self.backbone(citra)
        fitur_st = self.cabang_stat(stat)
        return self.head(torch.cat([fitur_bb, fitur_st], dim=1))


def _prediksi_batch(
    model: nn.Module,
    citra: torch.Tensor,
    stat: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    daftar: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(citra), BATCH_SIZE):
            logits = model(citra[i : i + BATCH_SIZE].to(device), stat[i : i + BATCH_SIZE].to(device))
            daftar.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(daftar, axis=0).astype(np.int64)


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih model ResNet-18 TL pada data primer/simulasi dan kembalikan (pred_val, pred_test|None)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    jumlah_kelas = len(getattr(data, "KELAS_PENGHALANG", range(int(ytr.max()) + 1)))

    R_tr, F_tr = ekstrak_masukan_tl(Xtr)
    R_va, F_va = ekstrak_masukan_tl(Xva)

    # Normalisasi spektrogram dan statistik dihitung dari data latih saja
    r_mu = R_tr.mean(dim=(0, 2, 3), keepdim=True)
    r_sd = R_tr.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    R_tr, R_va = (R_tr - r_mu) / r_sd, (R_va - r_mu) / r_sd

    f_mu = F_tr.mean(dim=0, keepdim=True)
    f_sd = F_tr.std(dim=0, keepdim=True).clamp_min(1e-6)
    F_tr, F_va = (F_tr - f_mu) / f_sd, (F_va - f_mu) / f_sd

    y_tr_t = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    y_va_np = np.asarray(yva, dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18HybridTL(dim_stat=F_tr.shape[1], jumlah_kelas=jumlah_kelas).to(device)

    param_latih = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_latih, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    hitung_kelas = np.bincount(np.asarray(ytr, dtype=np.int64), minlength=jumlah_kelas).astype(np.float64)
    bobot_np = len(ytr) / (jumlah_kelas * np.maximum(hitung_kelas, 1.0))
    bobot_np = bobot_np / bobot_np.mean()
    bobot_kelas = torch.tensor(bobot_np, dtype=torch.float32, device=device)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(R_tr, F_tr, y_tr_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen,
    )

    f1_terbaik = -1.0
    state_terbaik = copy.deepcopy(model.state_dict())

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, bf, by in loader:
            bx, bf, by = bx.to(device), bf.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx, bf)
            loss = F.cross_entropy(logits, by, weight=bobot_kelas, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        pred_va_ep = _prediksi_batch(model, R_va, F_va, device)
        f1_va = macro_f1(y_va_np, pred_va_ep)
        if f1_va >= f1_terbaik:
            f1_terbaik = f1_va
            state_terbaik = copy.deepcopy(model.state_dict())
        print(
            f"[epoch {epoch:02d}/{EPOCHS}] loss={total_loss / len(R_tr):.4f} "
            f"val_macro_f1={f1_va:.4f}",
            flush=True,
        )

    model.load_state_dict(state_terbaik)
    pred_val = _prediksi_batch(model, R_va, F_va, device)
    assert pred_val.shape == (len(Xva),), f"Bentuk pred_val salah: {pred_val.shape}"

    pred_test: np.ndarray | None = None
    if final and Xte is not None:
        R_te, F_te = ekstrak_masukan_tl(Xte)
        R_te = (R_te - r_mu) / r_sd
        F_te = (F_te - f_mu) / f_sd
        pred_test = _prediksi_batch(model, R_te, F_te, device)
        assert pred_test.shape == (len(Xte),), f"Bentuk pred_test salah: {pred_test.shape}"

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val, dtype=np.int64))

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(a.seed),
        "--pred-val",
        str(out / "pred_val.npy"),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test, dtype=np.int64))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
