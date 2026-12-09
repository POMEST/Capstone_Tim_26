"""Skrip pelatihan dan evaluasi jalur RNN (GRU/LSTM) — NIM 123450097.

Kasus Tim 26: Deteksi penghalang aliran udara kipas (klasifikasi 4 kelas:
0%, 25%, 50%, 75% tutupan kertas) dari sinyal getaran IMU + arus kipas
berjendela 1 detik.

Pemakaian baku:
    python models/123450097/run.py --seed 1
    python models/123450097/run.py --seed 1 --final
"""
from __future__ import annotations

import argparse
import copy
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
DIREKTORI_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(DIREKTORI_MODEL))

from model import KipasRNN, hitung_parameter, ke_waktu_pertama  # noqa: E402
from src.common.evaluate import macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = DIREKTORI_MODEL.name  # "123450097"
JALUR = "rnn"
JUMLAH_KELAS_BAKU = 4


def tetapkan_seed(seed: int) -> None:
    """Tetapkan seed agar pelatihan dapat direproduksi."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pilih_kanal_sensor(X: np.ndarray, sensor: str) -> np.ndarray:
    """Pilih subset kanal [N, T, C]: semua | getaran | arus."""
    if sensor == "semua":
        return X
    if X.shape[2] < 2:
        raise ValueError(f"--sensor {sensor!r} membutuhkan minimal 2 kanal, diterima {X.shape[2]}")
    if sensor == "getaran":
        return X[:, :, :-1].copy()
    if sensor == "arus":
        return X[:, :, -1:].copy()
    raise ValueError(f"Mode sensor tidak dikenal: {sensor!r}")


def standar_per_kanal(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Standarisasi z-score per kanal menggunakan statistik data latih saja."""
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xtr_s = ((Xtr - mu) / sd).astype(np.float32)
    Xva_s = ((Xva - mu) / sd).astype(np.float32)
    Xte_s = ((Xte - mu) / sd).astype(np.float32) if Xte is not None else None
    return Xtr_s, Xva_s, Xte_s


def hitung_bobot_kelas(ytr: np.ndarray, num_classes: int) -> np.ndarray:
    """Hitung bobot kelas frekuensi-terbalik dari y_train (rata-rata = 1.0)."""
    jumlah = np.bincount(ytr, minlength=num_classes).astype(np.float32)
    ada = jumlah > 0
    bobot = np.ones(num_classes, dtype=np.float32)
    if ada.any():
        bobot[ada] = len(ytr) / (ada.sum() * jumlah[ada])
        bobot[ada] /= bobot[ada].mean()
    return bobot


def _augmentasi_batch(xb, noise_std: float, max_shift: int):
    """Augmentasi ringan khusus data latih: geser waktu siklik + derau Gaussian."""
    import torch

    if max_shift > 0 and xb.shape[1] > 2 * max_shift:
        geser = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        if geser != 0:
            xb = torch.roll(xb, shifts=geser, dims=1)
    if noise_std > 0.0:
        xb = xb + torch.randn_like(xb) * noise_std
    return xb


def _prediksi_batch(model, X: np.ndarray, batch_size: int, device) -> tuple[np.ndarray, float]:
    """Inferensi per batch; kembalikan (logits, latensi_ms_per_jendela)."""
    import torch

    model.eval()
    hasil = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device)
            hasil.append(model(xb).cpu().numpy())
    dt = time.perf_counter() - t0
    latensi_ms = (dt / max(1, len(X))) * 1000.0
    return np.concatenate(hasil, axis=0), latensi_ms


def latih_dan_prediksi(
    seed: int,
    final: bool,
    Xtr: np.ndarray | None = None,
    ytr: np.ndarray | None = None,
    Xva: np.ndarray | None = None,
    yva: np.ndarray | None = None,
    Xte: np.ndarray | None = None,
    *,
    rnn_type: str = "lstm",
    hidden_size: int = 64,
    num_layers: int = 2,
    patch_size: int = 4,
    proj_dim: int = 32,
    bidirectional: bool = True,
    pool_mode: str = "mean_max",
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 25,
    batch_size: int = 64,
    sensor: str = "semua",
    use_class_weight: bool = True,
    augment: bool = True,
    noise_std: float = 0.02,
    max_shift: int = 10,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float | int]]:
    """Latih KipasRNN dan kembalikan (pred_val, pred_test|None, ringkasan)."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tetapkan_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if Xtr is None or ytr is None or Xva is None or yva is None:
        Xtr, ytr, Xva, yva, Xte_muat, _ = data.muat()
        if Xte is None:
            Xte = Xte_muat

    Xtr_n = pilih_kanal_sensor(ke_waktu_pertama(Xtr), sensor)
    Xva_n = pilih_kanal_sensor(ke_waktu_pertama(Xva), sensor)
    Xte_n = pilih_kanal_sensor(ke_waktu_pertama(Xte), sensor) if (final and Xte is not None) else None

    ytr_arr = np.asarray(ytr, dtype=np.int64).ravel()
    yva_arr = np.asarray(yva, dtype=np.int64).ravel()
    Xtr_n, Xva_n, Xte_n = standar_per_kanal(Xtr_n, Xva_n, Xte_n)

    num_classes = max(JUMLAH_KELAS_BAKU, int(max(ytr_arr.max(), yva_arr.max())) + 1)
    model = KipasRNN(
        in_channels=Xtr_n.shape[2],
        num_classes=num_classes,
        rnn_type=rnn_type,
        hidden_size=hidden_size,
        num_layers=num_layers,
        patch_size=patch_size,
        proj_dim=proj_dim,
        bidirectional=bidirectional,
        dropout=dropout,
        pool_mode=pool_mode,
    ).to(device)

    bobot = hitung_bobot_kelas(ytr_arr, num_classes) if use_class_weight else np.ones(num_classes, np.float32)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(bobot).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    ds_tr = TensorDataset(torch.from_numpy(Xtr_n), torch.from_numpy(ytr_arr))
    gen = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            if augment:
                xb = _augmentasi_batch(xb, noise_std=noise_std, max_shift=max_shift)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        logits_va, _ = _prediksi_batch(model, Xva_n, batch_size=batch_size, device=device)
        pred_va_ep = logits_va.argmax(axis=1)
        f1_ep = macro_f1(yva_arr, pred_va_ep)
        acc_ep = float((pred_va_ep == yva_arr).mean())
        if f1_ep > best_f1 or (abs(f1_ep - best_f1) < 1e-9 and acc_ep > best_acc):
            best_f1 = f1_ep
            best_acc = acc_ep
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"epoch {ep:02d}/{epochs:02d} | loss={total_loss / max(1, len(Xtr_n)):.4f} "
                f"| val_acc={acc_ep:.4f} | val_macro_f1={f1_ep:.4f}",
                flush=True,
            )

    model.load_state_dict(best_state)
    logits_va, latensi_ms = _prediksi_batch(model, Xva_n, batch_size=batch_size, device=device)
    pred_val = logits_va.argmax(axis=1).astype(np.int64)
    pred_test = None
    if final and Xte_n is not None:
        logits_te, _ = _prediksi_batch(model, Xte_n, batch_size=batch_size, device=device)
        pred_test = logits_te.argmax(axis=1).astype(np.int64)

    ringkasan: dict[str, float | int] = {
        "n_param": hitung_parameter(model),
        "best_epoch": best_epoch,
        "best_val_acc": round(float((pred_val == yva_arr).mean()), 6),
        "best_val_macro_f1": round(float(macro_f1(yva_arr, pred_val)), 6),
        "latensi_ms": round(float(latensi_ms), 4),
    }
    return pred_val, pred_test, ringkasan


def bangun_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pelatihan & evaluasi jalur RNN (Tim 26)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--rnn-type", choices=("gru", "lstm"), default="lstm")
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--patch-size", type=int, default=4)
    ap.add_argument("--proj-dim", type=int, default=32)
    ap.add_argument("--no-bidirectional", action="store_true")
    ap.add_argument("--pool", choices=("mean_max", "mean", "last"), default="mean_max")
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--sensor", choices=("semua", "getaran", "arus"), default="semua")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    return ap


def main() -> None:
    a = bangun_parser().parse_args()
    t0 = time.time()
    pred_val, pred_test, ringkasan = latih_dan_prediksi(
        a.seed,
        a.final,
        rnn_type=a.rnn_type,
        hidden_size=a.hidden_size,
        num_layers=a.num_layers,
        patch_size=a.patch_size,
        proj_dim=a.proj_dim,
        bidirectional=not a.no_bidirectional,
        pool_mode=a.pool,
        dropout=a.dropout,
        lr=a.lr,
        weight_decay=a.weight_decay,
        epochs=a.epochs,
        batch_size=a.batch_size,
        sensor=a.sensor,
        use_class_weight=not a.no_class_weight,
        augment=not a.no_augment,
    )
    durasi = time.time() - t0
    print(f"[RNN] ringkasan: {ringkasan} | durasi={durasi:.1f}s", flush=True)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val, dtype=np.int64))
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test, dtype=np.int64))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
