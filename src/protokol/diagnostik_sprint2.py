"""Skrip diagnostik mutu data Sprint 1 -> Sprint 2 Tim 26 (Penjaga Data 123450122).

Mengukur secara kuantitatif di mana sinyal hilang pada data Sprint 1 tanpa menyentuh evaluasi
data uji akhir (``--final``):
1. Mutu rekaman & dampak aturan baru ``tolak celah > 50 ms`` pada jam ESP32.
2. Modalitas yang hilang & ablasi modalitas (getaran IMU vs arus) pada latih/validasi.
3. Sidik blok / pemasangan (kemampuan membedakan blok ulangan 1 vs 2 pada kelas yang sama).
4. Uji geser & permutasi label pada latih/validasi.
5. Audit ``data_hash`` dan kepatuhan bahwa ``--final`` belum disentuh.

Jalankan:
    python -m src.protokol.diagnostik_sprint2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import normalized_mutual_info_score
from sklearn.model_selection import GroupKFold

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data, pembanding_rf  # noqa: E402

SESI_MENTAH = AKAR / "data" / "sesi-20261117-160506"
SESI_MEJA = AKAR / "data" / "sesi_meja_t26"
LAPORAN_KELUAR = AKAR / "reports" / "diagnostik_sprint2.md"


def _audit_mutu_rekaman() -> dict:
    des = pd.read_csv(SESI_MEJA / "desain.csv")
    imu = pd.read_csv(SESI_MEJA / "imu.csv")
    daya = pd.read_csv(SESI_MEJA / "daya.csv")
    t_imu = imu["t"].to_numpy(np.float64)
    t_daya = daya["t"].to_numpy(np.float64)

    _, y_s1, b_s1, k_s1 = data._potong_jendela(SESI_MEJA, batas_celah_detik=None)
    X_s2, y_s2, b_s2, k_s2 = data._potong_jendela(SESI_MEJA, batas_celah_detik=data.BATAS_CELAH_DETIK)

    # Hitung jendela dengan arus rata-rata < 20 mA (kipas gagal menyala)
    # Pakai arus mentah per jendela agar tidak bergantung z-score
    arus_raw = daya["arus"].to_numpy(np.float64)
    n_kipas_mati_s2 = 0
    for row in des.itertuples(index=False):
        t0 = float(row.t_mulai) + 1.0
        for w in range(19):
            wa, wb = t0 + w, t0 + w + 1.0
            i0, i1 = np.searchsorted(t_imu, wa - 1e-6), np.searchsorted(t_imu, wb - 1e-6)
            d0, d1 = np.searchsorted(t_daya, wa - 1e-6), np.searchsorted(t_daya, wb - 1e-6)
            if (i1 - i0) >= 200 and (d1 - d0) >= 100:
                gi = data._celah_maks_detik(t_imu[i0:i1], wa, wb)
                gd = data._celah_maks_detik(t_daya[d0:d1], wa, wb)
                if gi <= data.BATAS_CELAH_DETIK and gd <= data.BATAS_CELAH_DETIK:
                    if float(np.mean(arus_raw[d0:d1])) < 20.0:
                        n_kipas_mati_s2 += 1

    log_teks = (SESI_MENTAH / "log.txt").read_text(encoding="utf-8", errors="replace")
    n_wifi_putus = log_teks.count("putus")

    # Statistik celah pada jendela Sprint 1 yang ditolak oleh > 50 ms
    celah_imu_ms, celah_daya_ms = [], []
    for row in des.itertuples(index=False):
        t0 = float(row.t_mulai) + 1.0
        for w in range(19):
            wa, wb = t0 + w, t0 + w + 1.0
            i0, i1 = np.searchsorted(t_imu, wa - 1e-6), np.searchsorted(t_imu, wb - 1e-6)
            d0, d1 = np.searchsorted(t_daya, wa - 1e-6), np.searchsorted(t_daya, wb - 1e-6)
            if (i1 - i0) >= 200 and (d1 - d0) >= 100:
                celah_imu_ms.append(data._celah_maks_detik(t_imu[i0:i1], wa, wb) * 1000.0)
                celah_daya_ms.append(data._celah_maks_detik(t_daya[d0:d1], wa, wb) * 1000.0)

    per_blok = []
    for b in sorted(des["blok"].unique()):
        kelas_str = str(des.loc[des["blok"] == b, "penghalang"].iloc[0])
        per_blok.append(
            {
                "blok": int(b),
                "penghalang": kelas_str,
                "s1": int((b_s1 == b).sum()),
                "s2": int((b_s2 == b).sum()),
            }
        )

    return {
        "teoretis": int(len(des) * 19),
        "sprint1": int(len(y_s1)),
        "sprint2": int(len(y_s2)),
        "ditolak_50ms": int(len(y_s1) - len(y_s2)),
        "celah_imu_gt50": int(sum(g > 50.0 for g in celah_imu_ms)),
        "celah_daya_gt50": int(sum(g > 50.0 for g in celah_daya_ms)),
        "maks_celah_imu_ms": round(max(celah_imu_ms), 1),
        "maks_celah_daya_ms": round(max(celah_daya_ms), 1),
        "wifi_putus_log": int(n_wifi_putus),
        "kipas_mati_s2": int(n_kipas_mati_s2),
        "per_blok": per_blok,
        "X_s2": X_s2,
        "y_s2": y_s2,
        "b_s2": b_s2,
        "k_s2": k_s2,
    }


def _audit_modalitas(batas_celah: float | None) -> list[dict]:
    X_tr, y_tr, X_va, y_va, _, _, _ = data.muat_dengan_meta(
        folder_sesi=SESI_MEJA, batas_celah_detik=batas_celah
    )
    hasil = []
    for nama, sl in (
        ("Semua (IMU + Arus)", slice(0, 7)),
        ("Getaran saja (IMU)", slice(0, 6)),
        ("Arus saja (Daya)", slice(6, 7)),
    ):
        F_tr = pembanding_rf.ekstrak_fitur_statistik_fft(X_tr[:, :, sl])
        F_va = pembanding_rf.ekstrak_fitur_statistik_fft(X_va[:, :, sl])
        clf = RandomForestClassifier(n_estimators=200, random_state=2026, n_jobs=-1)
        clf.fit(F_tr, y_tr)
        pred = clf.predict(F_va)
        hasil.append(
            {
                "modalitas": nama,
                "n_tr": int(len(y_tr)),
                "n_va": int(len(y_va)),
                "val_acc": round(akurasi(y_va, pred), 4),
                "val_macro_f1": round(macro_f1(y_va, pred), 4),
            }
        )
    return hasil


def _audit_sidik_blok(X_s2: np.ndarray, y_s2: np.ndarray, b_s2: np.ndarray, k_s2: np.ndarray) -> dict:
    # 1. Konfounding blok vs kelas di dalam train+val (blok 1..4)
    m_lv = np.isin(b_s2, [1, 2, 3, 4])
    nmi_lv = float(normalized_mutual_info_score(b_s2[m_lv], y_s2[m_lv]))

    # 2. Separabilitas ulangan blok (blok 1 vs 2 pada KELAS YANG SAMA, GroupKFold per kondisi)
    F_s2 = pembanding_rf.ekstrak_fitur_statistik_fft(X_s2)
    per_kelas = []
    for k_idx, k_nama in enumerate(data.KELAS_PENGHALANG):
        m = y_s2 == k_idx
        bloks = sorted(np.unique(b_s2[m]).tolist())
        y_blk = (b_s2[m] == bloks[1]).astype(int)
        gkf = GroupKFold(n_splits=4)
        accs, f1s = [], []
        for tr_i, va_i in gkf.split(F_s2[m], y_blk, groups=k_s2[m]):
            clf = RandomForestClassifier(n_estimators=150, random_state=2026, n_jobs=-1)
            clf.fit(F_s2[m][tr_i], y_blk[tr_i])
            p = clf.predict(F_s2[m][va_i])
            accs.append(akurasi(y_blk[va_i], p))
            f1s.append(macro_f1(y_blk[va_i], p))
        per_kelas.append(
            {
                "kelas": k_nama,
                "blok_pair": bloks,
                "n_jendela": int(m.sum()),
                "acc": round(float(np.mean(accs)), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
            }
        )
    return {"nmi_blok_kelas_trainval": round(nmi_lv, 4), "per_kelas": per_kelas}


def _audit_geser_label(batas_celah: float | None = data.BATAS_CELAH_DETIK) -> list[dict]:
    X_tr, y_tr, X_va, y_va, _, _, meta = data.muat_dengan_meta(
        folder_sesi=SESI_MEJA, batas_celah_detik=batas_celah
    )
    F_tr = pembanding_rf.ekstrak_fitur_statistik_fft(X_tr)
    F_va = pembanding_rf.ekstrak_fitur_statistik_fft(X_va)

    rng = np.random.default_rng(2026)
    # Geser temporal: geser urutan label kondisi latih sebesar +1 posisi
    _, _, _, k_s2 = data._potong_jendela(SESI_MEJA, batas_celah_detik=batas_celah)
    k_tr_set = set(meta["kondisi_train"])
    # Ambil label per kondisi latih terurut
    des = pd.read_csv(SESI_MEJA / "desain.csv").sort_values("kondisi")
    peta_k_y = {int(r.kondisi): data.PETA_LABEL[str(r.penghalang).strip()] for r in des.itertuples(index=False)}
    kondisi_tr_urut = [k for k in sorted(k_tr_set)]
    y_kondisi_tr = [peta_k_y[k] for k in kondisi_tr_urut]
    y_kondisi_geser = np.roll(y_kondisi_tr, 1)
    peta_geser = dict(zip(kondisi_tr_urut, y_kondisi_geser))
    mask_tr_k = np.isin(k_s2, kondisi_tr_urut)
    y_tr_temp_shift = np.asarray([peta_geser[int(k)] for k in k_s2[mask_tr_k]], dtype=np.int64)

    skenario = [
        ("Asli (tanpa geser)", y_tr),
        ("Geser kelas (+1 mod 4)", (y_tr + 1) % 4),
        ("Geser temporal (+1 kondisi latih)", y_tr_temp_shift),
        ("Permutasi acak label latih", rng.permutation(y_tr)),
    ]
    hasil = []
    for nama, y_fit in skenario:
        clf = RandomForestClassifier(n_estimators=200, random_state=2026, n_jobs=-1)
        clf.fit(F_tr, y_fit)
        pred = clf.predict(F_va)
        hasil.append(
            {
                "skenario": nama,
                "val_acc": round(akurasi(y_va, pred), 4),
                "val_macro_f1": round(macro_f1(y_va, pred), 4),
            }
        )
    return hasil


def _audit_status_final() -> dict:
    pred_tests = [str(p.relative_to(AKAR)) for p in (AKAR / "results").rglob("pred_test.npy")]
    n_test_nonzero = []
    for p in (AKAR / "results").rglob("metrics.json"):
        isi = json.loads(p.read_text(encoding="utf-8"))
        if isi.get("n_test", 0) != 0:
            n_test_nonzero.append(str(p.relative_to(AKAR)))
    h = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    return {"data_hash": h, "pred_test_files": pred_tests, "n_test_nonzero": n_test_nonzero}


def main() -> None:
    mutu = _audit_mutu_rekaman()
    mod_s1 = _audit_modalitas(None)
    mod_s2 = _audit_modalitas(data.BATAS_CELAH_DETIK)
    sidik = _audit_sidik_blok(mutu["X_s2"], mutu["y_s2"], mutu["b_s2"], mutu["k_s2"])
    geser_s2 = _audit_geser_label(data.BATAS_CELAH_DETIK)
    final_audit = _audit_status_final()

    # Modalitas mentah yang hilang dari sesi
    lbl = pd.read_csv(SESI_MENTAH / "label.csv")
    dig = pd.read_csv(SESI_MENTAH / "digital.csv")
    akt = pd.read_csv(SESI_MENTAH / "aktuator.csv")
    aud = pd.read_csv(SESI_MENTAH / "audio_index.csv")

    lines = [
        "# Diagnostik Mutu Data Sprint 1 → Protokol Sprint 2 (Tim 26)",
        "",
        f"- **Sesi sumber**: `data/sesi-20261117-160506/` → `data/sesi_meja_t26/` (tanpa pengambilan data ulang)",
        f"- **`data_hash` MANIFEST lokal**: `{final_audit['data_hash']}`",
        f"- **Data uji (`--final`)**: belum disentuh (`pred_test.npy` = `{final_audit['pred_test_files']}`, `n_test > 0` = `{final_audit['n_test_nonzero']}`)",
        "",
        "## 1. Mutu Rekaman & Dampak Filter Celah > 50 ms (Jam ESP32)",
        "",
        f"- Wi-Fi ESP32 tercatat putus-sambung **{mutu['wifi_putus_log']} kali** di `log.txt`.",
        f"- Jendela teoretis (96 × 19): **{mutu['teoretis']}**",
        f"- Lolos Sprint 1 (cakupan ≥ 50%): **{mutu['sprint1']}** ({mutu['sprint1']/mutu['teoretis']*100:.1f}%)",
        f"- Lolos Sprint 2 (cakupan ≥ 50% & celah maks ≤ 50 ms): **{mutu['sprint2']}** ({mutu['sprint2']/mutu['teoretis']*100:.1f}%)",
        f"- Ditolak karena celah > 50 ms: **{mutu['ditolak_50ms']}** jendela (celah maks IMU `{mutu['maks_celah_imu_ms']} ms`, daya `{mutu['maks_celah_daya_ms']} ms`).",
        f"- Jendela anomali kipas mati (`arus_mean < 20 mA`) yang masih lolos celah ≤ 50 ms: **{mutu['kipas_mati_s2']}**.",
        "",
        "| Blok fisik | Penghalang | Jendela Sprint 1 | Jendela Sprint 2 (≤ 50 ms) |",
        "|---|---|---|---|",
    ]
    for b in mutu["per_blok"]:
        lines.append(f"| {b['blok']} | {b['penghalang']} | {b['s1']} | {b['s2']} |")

    lines += [
        "",
        "## 2. Modalitas yang Hilang & Ablasi Modalitas (Latih/Validasi)",
        "",
        f"- `kamera`: tidak aktif (`aktif: false`).",
        f"- `digital.csv`: **{len(dig)} baris**; kolom `pintu_awal`/`pintu_akhir` pada `label.csv` kosong (**{int(lbl['pintu_awal'].isna().sum())}/{len(lbl)} NaN**).",
        f"- `aktuator.csv`: hanya **{int((akt['nama'] == 'kipas').sum())}/192** entri perintah `kipas` yang terekam.",
        f"- `audio`: **{len(aud)} berkas `.wav`** tidak tersegmentasi per kondisi dan tidak dipakai sebagai masukan model.",
        "",
        "### Ablasi modalitas pada Train/Val (Random Forest + Statistik/FFT)",
        "",
        "| Protokol | Modalitas | `n_train` / `n_val` | `val_acc` | `val_macro_f1` |",
        "|---|---|---|---|---|",
    ]
    for r in mod_s1:
        lines.append(f"| Sprint 1 | {r['modalitas']} | {r['n_tr']} / {r['n_va']} | {r['val_acc']:.4f} | {r['val_macro_f1']:.4f} |")
    for r in mod_s2:
        lines.append(f"| Sprint 2 (≤ 50 ms) | {r['modalitas']} | {r['n_tr']} / {r['n_va']} | {r['val_acc']:.4f} | {r['val_macro_f1']:.4f} |")

    lines += [
        "",
        "## 3. Sidik Blok / Pemasangan Kertas",
        "",
        f"- Pada `train+val` (`blok 1–4`), tiap kelas hanya memiliki 1 blok fisik (**`NMI(blok, kelas)` = {sidik['nmi_blok_kelas_trainval']:.4f}**).",
        "- Uji membedakan `ulangan_blok = 1` vs `ulangan_blok = 2` pada **kelas penghalang yang sama** (`GroupKFold` per kondisi, RF):",
        "",
        "| Kelas Penghalang | Pasangan Blok | Jumlah Jendela (≤ 50 ms) | Akurasi Sidik Blok | F1-Makro Sidik Blok |",
        "|---|---|---|---|---|",
    ]
    for k in sidik["per_kelas"]:
        lines.append(f"| {k['kelas']} | {k['blok_pair']} | {k['n_jendela']} | {k['acc']:.4f} | {k['macro_f1']:.4f} |")

    lines += [
        "",
        "## 4. Uji Geser & Permutasi Label (Train/Val Sprint 2, RF)",
        "",
        "| Skenario Label Latih | `val_acc` | `val_macro_f1` |",
        "|---|---|---|",
    ]
    for g in geser_s2:
        lines.append(f"| {g['skenario']} | {g['val_acc']:.4f} | {g['val_macro_f1']:.4f} |")

    LAPORAN_KELUAR.parent.mkdir(parents=True, exist_ok=True)
    LAPORAN_KELUAR.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nLaporan diagnostik ditulis ke {LAPORAN_KELUAR}")


if __name__ == "__main__":
    main()
