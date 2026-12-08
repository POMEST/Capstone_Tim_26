"""Skrip pelatihan dan evaluasi jalur Transformer (trf) — NIM 123450046.

Kasus Tim 26: Deteksi penghalang aliran udara kipas (4 kelas: 0%, 25%, 50%, 75%)
dari sinyal getaran IMU (400 Hz) + arus kipas (200 Hz -> grid 400 Hz) berjendela 1 detik.

Pemakaian baku:
    python models/123450046/run.py --seed 1
    python models/123450046/run.py --seed 1 --final
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# Impor torch sebelum numpy untuk mencegah galat inisialisasi DLL (WinError 1114) di Windows.
import torch
import numpy as np

AKAR = Path(__file__).resolve().parents[2]
DIREKTORI_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(DIREKTORI_MODEL))

from model import KipasTransformer, hitung_parameter, ke_waktu_pertama  # noqa: E402
from src.common.evaluate import macro_f1  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = DIREKTORI_MODEL.name  # "123450046"
JALUR = "trf"
JUMLAH_KELAS_BAKU = 4


def tetapkan_seed(seed: int) -> None:
    """Tetapkan seed dan mode deterministik agar pelatihan dapat direproduksi."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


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


def _ekspor_onnx(model, seq_len: int, in_channels: int, out_dir: Path) -> float | None:
    """Ekspor model ke ONNX untuk pencatatan ukuran artefak (KB)."""
    import torch

    try:
        model_cpu = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1, seq_len, in_channels, dtype=torch.float32)
        onnx_path = out_dir / "model.onnx"
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        return onnx_path.stat().st_size / 1024.0
    except Exception as exc:
        print(f"[{NIM}/{JALUR}] peringatan ekspor ONNX dilewati: {exc}", flush=True)
        return None


def latih_dan_prediksi(
    seed: int,
    final: bool,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patch_size: int = 20,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 128,
    dropout: float = 0.2,
    pool_mode: str = "cls",
    augment: bool = True,
    use_class_weight: bool = True,
    sensor: str = "semua",
    layout: str = "auto",
    ekspor_onnx: bool = True,
    diagnostik_kecepatan: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih Transformer Encoder pada data protokol tim dan kembalikan (pred_val, pred_test|None)."""
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tetapkan_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_raw, ytr_raw, Xva_raw, yva_raw, Xte_raw, _, meta = data.muat_dengan_meta()
    tugas = getattr(data, "TUGAS", "klasifikasi")

    Xtr = pilih_kanal_sensor(ke_waktu_pertama(Xtr_raw, layout=layout), sensor)
    Xva = pilih_kanal_sensor(ke_waktu_pertama(Xva_raw, layout=layout), sensor)
    Xte = (
        pilih_kanal_sensor(ke_waktu_pertama(Xte_raw, layout=layout), sensor)
        if (final and Xte_raw is not None)
        else None
    )

    Xtr, Xva, Xte = standar_per_kanal(Xtr, Xva, Xte)

    seq_len, in_channels = Xtr.shape[1], Xtr.shape[2]
    ytr = np.asarray(ytr_raw, dtype=np.int64).ravel()
    yva = np.asarray(yva_raw, dtype=np.int64).ravel()
    out_dim = max(JUMLAH_KELAS_BAKU, int(ytr.max()) + 1) if len(ytr) > 0 else JUMLAH_KELAS_BAKU

    if use_class_weight and len(ytr) > 0:
        bobot = torch.from_numpy(hitung_bobot_kelas(ytr, out_dim)).to(device)
        kriteria = torch.nn.CrossEntropyLoss(weight=bobot)
    else:
        kriteria = torch.nn.CrossEntropyLoss()

    model = KipasTransformer(
        in_channels=in_channels,
        seq_len=seq_len,
        num_classes=out_dim,
        patch_size=patch_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        pool_mode=pool_mode,
    ).to(device)

    print(
        f"[{NIM}/{JALUR}] tugas={tugas} | sensor={sensor} | X_train={tuple(Xtr.shape)} "
        f"| X_val={tuple(Xva.shape)} | patch={patch_size} | d_model={d_model} "
        f"| layers={num_layers} | params={hitung_parameter(model):,} | device={device.type}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    gen = torch.Generator()
    gen.manual_seed(seed)
    ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    noise_std = 0.02 if augment else 0.0
    max_shift = max(1, seq_len // 40) if augment else 0

    skor_terbaik = -float("inf")
    epoch_terbaik = 1
    bobot_terbaik = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_sampel = 0
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            if augment:
                xb = _augmentasi_batch(xb, noise_std=noise_std, max_shift=max_shift)
            opt.zero_grad(set_to_none=True)
            loss = kriteria(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            total_loss += float(loss.item()) * len(xb)
            n_sampel += len(xb)
        scheduler.step()

        logits_ep, _ = _prediksi_batch(model, Xva, batch_size=batch_size, device=device)
        f1_va = macro_f1(yva, logits_ep.argmax(axis=1))
        if f1_va > skor_terbaik:
            skor_terbaik = f1_va
            epoch_terbaik = ep
            bobot_terbaik = copy.deepcopy(model.state_dict())

        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            rata_loss = total_loss / max(1, n_sampel)
            print(f"  epoch {ep:02d}/{epochs:02d} | train_loss={rata_loss:.4f} | val_macro_f1={f1_va:.4f}", flush=True)

    model.load_state_dict(bobot_terbaik)
    logits_val, latensi_ms = _prediksi_batch(model, Xva, batch_size=batch_size, device=device)
    out_dir = AKAR / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_kb = _ekspor_onnx(model, seq_len, in_channels, out_dir) if ekspor_onnx else None
    onnx_info = f" | onnx={onnx_kb:.1f} KB" if onnx_kb is not None else ""
    print(
        f"[{NIM}/{JALUR}] epoch_terbaik={epoch_terbaik}/{epochs} "
        f"| latensi={latensi_ms:.3f} ms/jendela{onnx_info}",
        flush=True,
    )

    pred_val = logits_val.argmax(axis=1).astype(np.int64)
    if diagnostik_kecepatan:
        folder_sesi = Path(meta["folder_sesi"])
        df_desain = pd.read_csv(folder_sesi / "desain.csv")
        _, _, _, win_kondisi = data._potong_jendela(folder_sesi)
        mask_va_k = np.isin(win_kondisi, meta["kondisi_val"])
        kondisi_va_win = win_kondisi[mask_va_k]
        peta_kipas = dict(zip(df_desain["kondisi"].astype(int), df_desain["kipas"].astype(int)))
        kipas_va = np.asarray([peta_kipas[int(k)] for k in kondisi_va_win], dtype=np.int64)
        for spd in sorted(np.unique(kipas_va).tolist()):
            m_spd = kipas_va == spd
            f1_spd = macro_f1(yva[m_spd], pred_val[m_spd])
            acc_spd = float((yva[m_spd] == pred_val[m_spd]).mean())
            print(f"[{NIM}/{JALUR}] diagnostik kipas={spd} (n={int(m_spd.sum())}): val_acc={acc_spd:.4f} | val_macro_f1={f1_spd:.4f}", flush=True)
    pred_test = None
    if final and Xte is not None:
        logits_test, _ = _prediksi_batch(model, Xte, batch_size=batch_size, device=device)
        pred_test = logits_test.argmax(axis=1).astype(np.int64)

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser(description="Pelatihan dan evaluasi model Transformer Encoder (NIM 123450046).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patch-size", type=int, default=20)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dim-feedforward", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--pool", choices=["cls", "mean"], default="cls")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--sensor", choices=["semua", "getaran", "arus"], default="semua")
    ap.add_argument("--layout", choices=["auto", "nct", "ntc"], default="auto")
    ap.add_argument("--diagnostik-kecepatan", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(
        a.seed,
        a.final,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        weight_decay=a.weight_decay,
        patch_size=a.patch_size,
        d_model=a.d_model,
        nhead=a.nhead,
        num_layers=a.num_layers,
        dim_feedforward=a.dim_feedforward,
        dropout=a.dropout,
        pool_mode=a.pool,
        augment=not a.no_augment,
        use_class_weight=not a.no_class_weight,
        sensor=a.sensor,
        layout=a.layout,
        ekspor_onnx=not a.no_onnx,
        diagnostik_kecepatan=a.diagnostik_kecepatan,
    )
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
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
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
