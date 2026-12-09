# Hasil komparasi (dibangkitkan run_all.py)

## Ringkasan Rerata ± Simpangan Baku (S0, Protokol `src/protokol/data.py`)

| NIM / Pembanding | Model | Jumlah Seed | val_acc | val_macro_f1 | durasi (s) | perangkat |
|---|---|---:|---|---|---|---|
| baseline | baseline | 3 | 0.6245 ± 0.0512 | 0.4217 ± 0.0399 | 0.6 | cpu laptop |
| pembanding_rf | rf | 3 | 0.5274 ± 0.0319 | 0.2895 ± 0.0569 | 1.1 | cpu laptop |
| 123450046 | trf | 3 | 0.7384 ± 0.0387 | 0.6757 ± 0.0301 | 10.9 | cpu laptop |
| 123450062 | cnn | 3 | 0.6920 ± 0.0264 | 0.5797 ± 0.0513 | 13.8 | cpu laptop |
| 123450097 | rnn | 3 | 0.7257 ± 0.0073 | 0.6754 ± 0.0195 | 23.6 | cpu laptop |
| 123450122 | tl | 3 | 0.5949 ± 0.0253 | 0.4800 ± 0.0753 | 101.1 | cpu laptop |

## Rincian per Seed

| NIM / Pembanding | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | baseline | 1 | 0.5949 | 0.4240 | — | 0.6 | cpu laptop |
| baseline | baseline | 2 | 0.5949 | 0.3807 | — | 0.6 | cpu laptop |
| baseline | baseline | 3 | 0.6835 | 0.4604 | — | 0.6 | cpu laptop |
| pembanding_rf | rf | 1 | 0.4937 | 0.2356 | — | 1.1 | cpu laptop |
| pembanding_rf | rf | 2 | 0.5570 | 0.3489 | — | 1.2 | cpu laptop |
| pembanding_rf | rf | 3 | 0.5316 | 0.2841 | — | 1.1 | cpu laptop |
| 123450046 | trf | 1 | 0.6962 | 0.6491 | — | 11.1 | cpu laptop |
| 123450046 | trf | 2 | 0.7722 | 0.6696 | — | 10.7 | cpu laptop |
| 123450046 | trf | 3 | 0.7468 | 0.7083 | — | 11.0 | cpu laptop |
| 123450062 | cnn | 1 | 0.6709 | 0.5357 | — | 12.1 | cpu laptop |
| 123450062 | cnn | 2 | 0.7215 | 0.6361 | — | 12.3 | cpu laptop |
| 123450062 | cnn | 3 | 0.6835 | 0.5672 | — | 17.0 | cpu laptop |
| 123450097 | rnn | 1 | 0.7215 | 0.6542 | — | 23.9 | cpu laptop |
| 123450097 | rnn | 2 | 0.7215 | 0.6795 | — | 23.1 | cpu laptop |
| 123450097 | rnn | 3 | 0.7342 | 0.6925 | — | 23.8 | cpu laptop |
| 123450122 | tl | 1 | 0.5949 | 0.5401 | — | 100.3 | cpu laptop |
| 123450122 | tl | 2 | 0.6203 | 0.5043 | — | 104.8 | cpu laptop |
| 123450122 | tl | 3 | 0.5696 | 0.3955 | — | 98.3 | cpu laptop |
