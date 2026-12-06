"""Suite uji pytest untuk pemotong jendela dan pemisah data Tim 26 (Sprint 2)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

AKAR = manifest.AKAR
SESI_SIMULASI = AKAR / "data" / "sesi_simulasi"


@pytest.fixture()
def folder_sesi_uji(tmp_path: Path) -> Path:
    """Siapkan folder sesi simulasi yang terisolasi untuk pengujian pytest."""
    if SESI_SIMULASI.exists():
        tujuan = tmp_path / "sesi_simulasi"
        shutil.copytree(SESI_SIMULASI, tujuan)
        return tujuan

    from src.protokol import buat_simulasi_dummy

    tujuan = tmp_path / "sesi_simulasi"
    return buat_simulasi_dummy.buat_sesi(folder=tujuan)


def test_kontrak_muat_dan_bebas_kebocoran_satuan_pemisahan(folder_sesi_uji: Path) -> None:
    X_tr, y_tr, X_va, y_va, X_te, y_te, meta = data.muat_dengan_meta(folder_sesi=folder_sesi_uji)

    assert data.TUGAS == "klasifikasi"
    assert X_tr.ndim == 3 and X_tr.shape[1:] == (400, 7)
    assert X_va.ndim == 3 and X_va.shape[1:] == (400, 7)
    assert X_te.ndim == 3 and X_te.shape[1:] == (400, 7)
    assert X_tr.dtype == np.float32 and y_tr.dtype == np.int64
    assert set(np.unique(y_tr).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(y_va).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(y_te).tolist()) == {0, 1, 2, 3}

    # Satuan pemisahan blok (latih+validasi vs uji) tidak boleh beririsan
    blok_lv = set(meta["blok_train"]) | set(meta["blok_val"])
    blok_te = set(meta["blok_test"])
    assert blok_lv.isdisjoint(blok_te)

    # Satuan pemisahan kondisi (latih vs validasi vs uji) tidak boleh beririsan
    k_tr = set(meta["kondisi_train"])
    k_va = set(meta["kondisi_val"])
    k_te = set(meta["kondisi_test"])
    assert k_tr.isdisjoint(k_va)
    assert (k_tr | k_va).isdisjoint(k_te)


def test_periksa_tanpa_kebocoran_menolak_irisan() -> None:
    with pytest.raises(AssertionError, match="blok"):
        data.periksa_tanpa_kebocoran(np.array([1, 2]), np.array([1]), np.array([2, 3]))

    with pytest.raises(AssertionError, match="kondisi"):
        data.periksa_tanpa_kebocoran(
            np.array([1]),
            np.array([1]),
            np.array([2]),
            kondisi_train=np.array([10, 11]),
            kondisi_val=np.array([11, 12]),
            kondisi_test=np.array([20]),
        )


def test_tolak_celah_lebih_dari_50ms(folder_sesi_uji: Path) -> None:
    """Jendela dengan celah > 50 ms wajib ditolak pada Sprint 2 meski cakupan >= 50%."""
    X_tr_a, _, X_va_a, _, X_te_a, _, _ = data.muat_dengan_meta(folder_sesi=folder_sesi_uji)
    total_awal = len(X_tr_a) + len(X_va_a) + len(X_te_a)

    # Sisipkan celah 70 ms di tengah jendela ke-2 kondisi pertama (t_mulai + 2.30 .. 2.37)
    df_des = pd.read_csv(folder_sesi_uji / "desain.csv")
    t_mulai_0 = float(df_des.iloc[0]["t_mulai"])
    celah_a, celah_b = t_mulai_0 + 2.30, t_mulai_0 + 2.37

    df_imu = pd.read_csv(folder_sesi_uji / "imu.csv")
    df_imu = df_imu[~((df_imu["imu"] == "kipas") & (df_imu["t"] > celah_a) & (df_imu["t"] < celah_b))]
    df_imu.to_csv(folder_sesi_uji / "imu.csv", index=False)

    X_tr_s, _, X_va_s, _, X_te_s, _, _ = data.muat_dengan_meta(
        folder_sesi=folder_sesi_uji, batas_celah_detik=0.050
    )
    total_strict = len(X_tr_s) + len(X_va_s) + len(X_te_s)

    X_tr_n, _, X_va_n, _, X_te_n, _, _ = data.muat_dengan_meta(
        folder_sesi=folder_sesi_uji, batas_celah_detik=None
    )
    total_tanpa_batas = len(X_tr_n) + len(X_va_n) + len(X_te_n)

    assert total_strict == total_awal - 1
    assert total_tanpa_batas == total_awal


def test_buang_1_detik_awal_filter_kipas_dan_normalisasi_latih_saja(folder_sesi_uji: Path) -> None:
    X_tr_ref, _, X_va_ref, _, _, _, meta_ref = data.muat_dengan_meta(folder_sesi=folder_sesi_uji)
    assert np.allclose(X_tr_ref.mean(axis=(0, 1)), 0.0, atol=1e-5)
    assert np.allclose(X_tr_ref.std(axis=(0, 1)), 1.0, atol=1e-4)

    df_des = pd.read_csv(folder_sesi_uji / "desain.csv")
    df_imu = pd.read_csv(folder_sesi_uji / "imu.csv")
    df_daya = pd.read_csv(folder_sesi_uji / "daya.csv")

    # 1) Rusak 1 detik pertama setiap kondisi -> hasil muat harus tetap identik
    for row in df_des.itertuples(index=False):
        df_imu.loc[(df_imu["t"] >= row.t_mulai) & (df_imu["t"] < row.t_mulai + 1.0), ["ax", "ay", "az"]] += 5000.0
        df_daya.loc[(df_daya["t"] >= row.t_mulai) & (df_daya["t"] < row.t_mulai + 1.0), "arus"] += 5000.0

    # 2) Rusak baris non-kipas -> harus terabaikan
    df_imu.loc[df_imu["imu"] != "kipas", ["ax", "ay", "az"]] = -9999.0
    df_daya.loc[df_daya["kanal"] != "kipas", "arus"] = -9999.0

    # 3) Skala besar di blok uji -> statistik normalisasi, X_train, X_val tidak berubah
    blok_uji = set(meta_ref["blok_test"])
    for row in df_des[df_des["blok"].isin(blok_uji)].itertuples(index=False):
        df_imu.loc[(df_imu["t"] >= row.t_mulai) & (df_imu["t"] <= row.t_selesai), ["ax", "ay", "az"]] *= 25.0
        df_daya.loc[(df_daya["t"] >= row.t_mulai) & (df_daya["t"] <= row.t_selesai), "arus"] += 2500.0

    df_imu.to_csv(folder_sesi_uji / "imu.csv", index=False)
    df_daya.to_csv(folder_sesi_uji / "daya.csv", index=False)

    X_tr_new, _, X_va_new, _, _, _, meta_new = data.muat_dengan_meta(folder_sesi=folder_sesi_uji)
    assert np.allclose(meta_ref["norm_mean"], meta_new["norm_mean"], atol=1e-6)
    assert np.allclose(meta_ref["norm_std"], meta_new["norm_std"], atol=1e-6)
    assert np.array_equal(X_tr_ref, X_tr_new)
    assert np.array_equal(X_va_ref, X_va_new)


def test_data_uji_final_belum_disentuh() -> None:
    """Pastikan tidak ada pred_test.npy maupun evaluasi n_test > 0 sebelum izin pembimbing."""
    results_dir = AKAR / "results"
    pred_tests = list(results_dir.rglob("pred_test.npy"))
    assert pred_tests == [], f"pred_test.npy tidak boleh ada sebelum --final: {pred_tests}"

    for metrics_file in results_dir.rglob("metrics.json"):
        isi = json.loads(metrics_file.read_text(encoding="utf-8"))
        assert isi.get("n_test", 0) == 0, f"n_test harus 0 di {metrics_file}"
        assert not any(k.startswith("test_") for k in isi.get("metrik", {})), (
            f"Metrik test_* ditemukan di {metrics_file}"
        )


def test_split_data_primer_meja_bila_tersedia() -> None:
    """Jika sesi_meja_t26 ada di disk, pastikan aturan <= 50 ms dan bebas kebocoran tetap lolos."""
    sesi_meja = AKAR / "data" / "sesi_meja_t26"
    if not sesi_meja.exists():
        pytest.skip("data/sesi_meja_t26 belum tersedia di disk")

    X_tr, y_tr, X_va, y_va, X_te, y_te, meta = data.muat_dengan_meta(folder_sesi=sesi_meja)
    assert set(meta["blok_train"]).isdisjoint(set(meta["blok_test"]))
    assert set(meta["kondisi_train"]).isdisjoint(set(meta["kondisi_val"]))
    assert set(np.unique(y_tr).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(y_va).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(y_te).tolist()) == {0, 1, 2, 3}
    assert len(X_tr) + len(X_va) + len(X_te) == 1217
    assert manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()) == "af7acc147432cbea131238eecc5f629e"
