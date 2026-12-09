"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan baseline dosen, pembanding non-DL (``src.protokol.pembanding_rf``),
dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu merakit
``reports/hasil_komparasi.md`` (rincian per seed + ringkasan rerata ± simpangan baku).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def _format_rerata_sb(nilai: list[float]) -> str:
    if not nilai:
        return "—"
    if len(nilai) == 1:
        return f"{nilai[0]:.4f}"
    return f"{statistics.mean(nilai):.4f} ± {statistics.stdev(nilai):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--tanpa-rf", action="store_true")
    a = ap.parse_args()

    ringkas: dict[str, list[dict]] = {}

    if not a.tanpa_baseline:
        for s in a.seeds:
            jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(s)])
            bl = json.loads((AKAR / "results" / "baseline" / "metrics.json").read_text("utf-8"))
            ringkas.setdefault("baseline", []).append(bl)

    if not a.tanpa_rf:
        for s in a.seeds:
            cmd_rf = [sys.executable, "-m", "src.protokol.pembanding_rf", "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                cmd_rf.append("--final")
            jalankan(cmd_rf)
            rf = json.loads((AKAR / "results" / "pembanding_rf" / "metrics.json").read_text("utf-8"))
            ringkas.setdefault("pembanding_rf", []).append(rf)

    anggota = sorted(
        p
        for p in (AKAR / "models").iterdir()
        if p.is_dir() and (p / "run.py").exists() and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya)
    )
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            hasil = json.loads((AKAR / "results" / m.name / "metrics.json").read_text("utf-8"))
            ringkas.setdefault(m.name, []).append(hasil)

    baris_ringkas = [
        "## Ringkasan Rerata ± Simpangan Baku (S0, Protokol `src/protokol/data.py`)",
        "",
        "| NIM / Pembanding | Model | Jumlah Seed | val_acc | val_macro_f1 | durasi (s) | perangkat |",
        "|---|---|---:|---|---|---|---|",
    ]
    for nama, daftar in ringkas.items():
        accs = [float(h["metrik"]["val_acc"]) for h in daftar]
        f1s = [float(h["metrik"]["val_macro_f1"]) for h in daftar]
        durs = [float(h.get("durasi_detik", 0.0)) for h in daftar]
        baris_ringkas.append(
            f"| {nama} | {daftar[-1].get('model', '')} | {len(daftar)} | "
            f"{_format_rerata_sb(accs)} | {_format_rerata_sb(f1s)} | "
            f"{statistics.mean(durs):.1f} | {daftar[-1].get('perangkat', '')} |"
        )

    baris_rinci = [
        "",
        "## Rincian per Seed",
        "",
        "| NIM / Pembanding | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for nama, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            te = mt.get("test_acc")
            te_str = f"{te:.4f}" if isinstance(te, (int, float)) else "—"
            baris_rinci.append(
                f"| {nama} | {h.get('model', '')} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | "
                f"{te_str} | {h.get('durasi_detik', 0):.1f} | {h.get('perangkat', '')} |"
            )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text(
        "# Hasil komparasi (dibangkitkan run_all.py)\n\n"
        + "\n".join(baris_ringkas)
        + "\n"
        + "\n".join(baris_rinci)
        + "\n",
        encoding="utf-8",
    )
    print("tabel komparasi →", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
