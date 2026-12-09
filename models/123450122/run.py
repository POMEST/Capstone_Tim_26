"""Skrip pelatihan dan evaluasi jalur Transfer Learning (TL) — NIM 123450122 (Sprint 2).

Mengadaptasi backbone pralatih ResNet-18 (bobot ImageNet-1K) ke data getaran + arus kipas
berukuran jendela 1 detik (``[N, 400, 7]``, celah <= 50 ms sesuai protokol Sprint 2):
1. Spektrogram log-STFT 7 kanal dikelompokkan menjadi citra 3-kanal RGB (R=akselerometer,
   G=giroskop, B=arus kipas) berukuran ``64x64``, dinormalisasi memakai statistik data latih saja.
2. Cabang statistik (``mean``, ``std``, ``rms`` per kanal, dinormalisasi dari data latih saja)
   menjaga informasi level DC arus kipas dan energi getaran yang teredam pada spektrogram.
3. Augmentasi Gaussian ringan pada fitur latih (``--noise-std 0.08``) menekan *overfitting*
   pada 427 jendela latih Sprint 2.
4. Lapisan awal ResNet-18 (``conv1``, ``bn1``, ``layer1``, ``layer2``) dibekukan (``BatchNorm2d``
   tetap pada mode ``eval()``); ``layer3``, ``layer4``, ``cabang_stat``, dan head klasifikasi 4 kelas
   di-*fine-tune* dengan ``AdamW`` + ``CosineAnnealingLR`` serta bobot kelas terbalik.

Jalankan konfigurasi akhir (3 seed, tanpa --final di Sprint 2):
    python models/123450122/run.py --seed 1
    python models/123450122/run.py --seed 2
    python models/123450122/run.py --seed 3

Contoh ablation (1 seed, tidak menimpa results/123450122/):
    python models/123450122/run.py --seed 1 --sensor getaran --tanpa-simpan
    python models/123450122/run.py --seed 1 --sensor arus --tanpa-simpan
    python models/123450122/run.py --seed 1 --no-augment --tanpa-simpan
    python models/123450122/run.py --seed 1 --no-stat --tanpa-simpan
"""
from __future__ import annotations

import argparse
import copy
import random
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
import pandas as pd

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "tl"

UKURAN_SPEKTROGRAM = (64, 64)
N_FFT = 64
HOP_LENGTH = 8
EPOCHS = 25
BATCH_SIZE = 32
LR = 3e-4
WEIGHT_DECAY = 2e-2
DROPOUT = 0.35
NOISE_STD = 0.08


def tetapkan_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ekstrak_masukan_tl(X: np.ndarray, sensor: str = "semua") -> tuple[torch.Tensor, torch.Tensor]:
    """Ubah ``[N, 400, 7]`` menjadi citra STFT RGB ``[N, 3, 64, 64]`` & statistik ``[N, C*3]``."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 7:
        raise ValueError(f"Masukan harus berbentuk [N, langkah, 7], dapat {arr.shape}")

    n = arr.shape[0]
    xt_full = torch.from_numpy(arr)
    if sensor == "getaran":
        xt_stat = xt_full[:, :, 0:6]
    elif sensor == "arus":
        xt_stat = xt_full[:, :, 6:7]
    else:
        xt_stat = xt_full

    c_stat = xt_stat.shape[2]
    stft = torch.stft(
        xt_stat.permute(0, 2, 1).reshape(n * c_stat, -1),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=torch.hann_window(N_FFT, dtype=xt_stat.dtype),
        center=True,
        return_complex=True,
    )
    mag = torch.log1p(stft.abs()).reshape(n, c_stat, stft.shape[-2], stft.shape[-1])
    mag = F.interpolate(mag, size=(48, 48), mode="bilinear", align_corners=False)

    def _pita_rgb(kanal_slice: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            kanal_slice.reshape(n, 1, -1, mag.shape[-1]),
            size=UKURAN_SPEKTROGRAM,
            mode="bilinear",
            align_corners=False,
        )

    if sensor == "semua":
        citra_rgb = torch.cat([_pita_rgb(mag[:, 0:3]), _pita_rgb(mag[:, 3:6]), _pita_rgb(mag[:, 6:7])], dim=1)
    elif sensor == "getaran":
        zeros = torch.zeros((n, 1, *UKURAN_SPEKTROGRAM), dtype=mag.dtype)
        citra_rgb = torch.cat([_pita_rgb(mag[:, 0:3]), _pita_rgb(mag[:, 3:6]), zeros], dim=1)
    elif sensor == "arus":
        band_arus = _pita_rgb(mag[:, 0:1])
        citra_rgb = band_arus.repeat(1, 3, 1, 1)
    else:
        raise ValueError(f"Mode sensor tidak dikenal: {sensor!r}")

    stat_kanal = torch.cat(
        [xt_stat.mean(dim=1), xt_stat.std(dim=1), torch.sqrt((xt_stat ** 2).mean(dim=1))],
        dim=1,
    )
    return citra_rgb, stat_kanal


class ResNet18HybridTL(nn.Module):
    """Backbone ResNet-18 pralatih (spektrogram RGB) + cabang statistik DC/RMS opsional."""

    def __init__(
        self,
        dim_stat: int,
        jumlah_kelas: int,
        dropout: float = DROPOUT,
        pakai_stat: bool = True,
    ) -> None:
        super().__init__()
        self.pakai_stat = pakai_stat
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        for nama, param in self.backbone.named_parameters():
            if not (nama.startswith("layer3.") or nama.startswith("layer4.")):
                param.requires_grad = False

        in_fitur = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        if pakai_stat:
            self.cabang_stat = nn.Sequential(
                nn.Linear(dim_stat, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            dim_head = in_fitur + 64
        else:
            self.cabang_stat = None
            dim_head = in_fitur

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(dim_head, jumlah_kelas),
        )

    def train(self, mode: bool = True) -> ResNet18HybridTL:
        super().train(mode)
        # Jaga BatchNorm pada blok awal yang dibekukan tetap memakai statistik ImageNet
        for modul in (self.backbone.conv1, self.backbone.bn1, self.backbone.layer1, self.backbone.layer2):
            modul.eval()
        return self

    def forward(self, citra: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
        fitur = self.backbone(citra)
        if self.pakai_stat and self.cabang_stat is not None:
            fitur = torch.cat([fitur, self.cabang_stat(stat)], dim=1)
        return self.head(fitur)


def _prediksi_batch(
    model: nn.Module,
    citra: torch.Tensor,
    stat: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    daftar: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(citra), BATCH_SIZE):
            logits = model(citra[i : i + BATCH_SIZE].to(device), stat[i : i + BATCH_SIZE].to(device))
            daftar.append(logits.argmax(dim=1).cpu().numpy())
    latensi_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(citra))
    return np.concatenate(daftar, axis=0).astype(np.int64), latensi_ms


def _lapor_f1_per_kecepatan(meta: dict, y_va: np.ndarray, pred_val: np.ndarray) -> None:
    folder = Path(meta["folder_sesi"])
    desain_path = folder / "desain.csv"
    if not desain_path.exists():
        return
    des = pd.read_csv(desain_path)
    if "kipas" not in des.columns:
        return
    _, _, _, win_kondisi = data._potong_jendela(folder, batas_celah_detik=meta["batas_celah_detik"])
    mask_va = np.isin(win_kondisi, meta["kondisi_val"])
    peta_kipas = {int(r.kondisi): int(r.kipas) for r in des.itertuples(index=False)}
    kipas_va = np.asarray([peta_kipas[int(k)] for k in win_kondisi[mask_va]], dtype=np.int64)
    if len(kipas_va) != len(y_va):
        return
    bagian = []
    for spd in sorted(np.unique(kipas_va).tolist()):
        m = kipas_va == spd
        bagian.append(f"kipas={spd}: f1={macro_f1(y_va[m], pred_val[m]):.4f} (n={int(m.sum())})")
    print(f"[{NIM}/{JALUR}] per kecepatan (val) -> " + " | ".join(bagian), flush=True)


def latih_dan_prediksi(
    seed: int,
    final: bool,
    *,
    epochs: int = EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    dropout: float = DROPOUT,
    noise_std: float = NOISE_STD,
    sensor: str = "semua",
    augment: bool = True,
    pakai_stat: bool = True,
    pakai_bobot_kelas: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih model ResNet-18 TL pada data primer/simulasi dan kembalikan (pred_val, pred_test|None)."""
    tetapkan_seed(seed)

    Xtr, ytr, Xva, yva, Xte, _, meta = data.muat_dengan_meta()
    jumlah_kelas = len(getattr(data, "KELAS_PENGHALANG", range(int(ytr.max()) + 1)))

    R_tr, F_tr = ekstrak_masukan_tl(Xtr, sensor=sensor)
    R_va, F_va = ekstrak_masukan_tl(Xva, sensor=sensor)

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
    model = ResNet18HybridTL(
        dim_stat=F_tr.shape[1],
        jumlah_kelas=jumlah_kelas,
        dropout=dropout,
        pakai_stat=pakai_stat,
    ).to(device)

    param_latih = [p for p in model.parameters() if p.requires_grad]
    n_param_latih = sum(p.numel() for p in param_latih)
    print(
        f"[{NIM}/{JALUR}] seed={seed} | sensor={sensor} | aug={augment} | stat={pakai_stat} "
        f"| cw={pakai_bobot_kelas} | X_tr={tuple(Xtr.shape)} | X_va={tuple(Xva.shape)} "
        f"| trainable_params={n_param_latih:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_latih, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    if pakai_bobot_kelas:
        hitung_kelas = np.bincount(np.asarray(ytr, dtype=np.int64), minlength=jumlah_kelas).astype(np.float64)
        bobot_np = len(ytr) / (jumlah_kelas * np.maximum(hitung_kelas, 1.0))
        bobot_np = bobot_np / bobot_np.mean()
        bobot_kelas: torch.Tensor | None = torch.tensor(bobot_np, dtype=torch.float32, device=device)
    else:
        bobot_kelas = None

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(R_tr, F_tr, y_tr_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen,
    )

    f1_terbaik = -1.0
    epoch_terbaik = 1
    state_terbaik = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, bf, by in loader:
            bx, bf, by = bx.to(device), bf.to(device), by.to(device)
            if augment and noise_std > 0.0:
                bx = bx + noise_std * torch.randn_like(bx)
                bf = bf + noise_std * torch.randn_like(bf)
            optimizer.zero_grad()
            logits = model(bx, bf)
            loss = F.cross_entropy(logits, by, weight=bobot_kelas, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        pred_va_ep, _ = _prediksi_batch(model, R_va, F_va, device)
        f1_va = macro_f1(y_va_np, pred_va_ep)
        if f1_va >= f1_terbaik:
            f1_terbaik = f1_va
            epoch_terbaik = epoch
            state_terbaik = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(
                f"  [epoch {epoch:02d}/{epochs}] loss={total_loss / len(R_tr):.4f} "
                f"val_macro_f1={f1_va:.4f}",
                flush=True,
            )

    model.load_state_dict(state_terbaik)
    pred_val, latensi_ms = _prediksi_batch(model, R_va, F_va, device)
    assert pred_val.shape == (len(Xva),), f"Bentuk pred_val salah: {pred_val.shape}"
    print(
        f"[{NIM}/{JALUR}] epoch_terbaik={epoch_terbaik}/{epochs} | val_acc={akurasi(y_va_np, pred_val):.4f} "
        f"| val_macro_f1={macro_f1(y_va_np, pred_val):.4f} | latensi={latensi_ms:.3f} ms/jendela",
        flush=True,
    )
    _lapor_f1_per_kecepatan(meta, y_va_np, pred_val)

    pred_test: np.ndarray | None = None
    if final and Xte is not None:
        R_te, F_te = ekstrak_masukan_tl(Xte, sensor=sensor)
        R_te = (R_te - r_mu) / r_sd
        F_te = (F_te - f_mu) / f_sd
        pred_test, _ = _prediksi_batch(model, R_te, F_te, device)
        assert pred_test.shape == (len(Xte),), f"Bentuk pred_test salah: {pred_test.shape}"

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--noise-std", type=float, default=NOISE_STD)
    ap.add_argument("--sensor", choices=["semua", "getaran", "arus"], default="semua")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-stat", action="store_true")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--tanpa-simpan", action="store_true", help="untuk uji ablation tanpa menimpa results/123450122/")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(
        a.seed,
        a.final,
        epochs=a.epochs,
        lr=a.lr,
        weight_decay=a.weight_decay,
        dropout=a.dropout,
        noise_std=a.noise_std,
        sensor=a.sensor,
        augment=not a.no_augment,
        pakai_stat=not a.no_stat,
        pakai_bobot_kelas=not a.no_class_weight,
    )
    durasi = time.time() - t0
    print(f"[{NIM}/{JALUR}] durasi_total={durasi:.1f} s", flush=True)

    if a.tanpa_simpan:
        return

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
