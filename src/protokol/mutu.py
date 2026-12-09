"""Audit mutu data, celah waktu ESP32, arus kipas, dan sidik blok Tim 26.

Menjalankan diagnostik mutu Sprint 2 (``src.protokol.diagnostik_sprint2``) tanpa
menyentuh data uji akhir (``--final``) dan menulis laporan ke
``reports/diagnostik_sprint2.md``.

Pemakaian:
    python -m src.protokol.mutu
"""
from __future__ import annotations

from src.protokol import diagnostik_sprint2


def main() -> None:
    diagnostik_sprint2.main()


if __name__ == "__main__":
    main()
