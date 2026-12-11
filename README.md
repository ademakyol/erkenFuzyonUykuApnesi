# Erken füzyon ile uyku apnesi tespiti (8 Hz)

Göğüs hareketi, karın hareketi, oronazal hava akışı ve SpO₂ kanalları 60 saniyelik pencerelerde, **ortak 8 Hz** örnekleme ile tek bir ham giriş matrisinde birleştirilir. Aynı matris 1B-ESA ve 2B-ESA ile okunur; 15 kanal alt kümesi taranır.

- **Giriş:** `X` şekli `(n, 480, 4)` — 60 s × 8 Hz, kanallar NPZ’de `flow, rib, abdo, spo2`
- **1B-ESA:** Conv1d `k=7`, genişlik 32-64-128
- **2B-ESA:** Conv2d `(7, 3)`, dolgu `(0, 1)`, genişlik 19-38-76 (C=4’te parametre ≈ 1B)
- **Birincil değerlendirme:** denek düzeyi; Apnea-ECG 4 kat, UCD 5 kat

Ham PhysioNet kayıtları bu depoda yoktur; `data/` ön işlemli 8 Hz pencerelerdir. Atıf: `CITATION.md`. Kod MIT lisanslıdır (`LICENSE`).

Makale **Veri ve Kod Erişilebilirliği** cümlesi (`MAKALE_VERI_KOD_ERISIM.txt`): PhysioNet ham kayıt `[26]`–`[29]`; bu depo 8 Hz pencereler + eğitim + Tablo 4 çıktısı. GitHub URL’sini o dosyadaki `DEPO_ADRESI` yerine yazın.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU önerilir (Tablo 4 tam tarama uzun sürer).

## Hızlı kontrol

```bash
python -c "from pathlib import Path; from src.load_8hz import load_8hz; d=load_8hz(Path('data/apnea/a01.npz')); print(d['X'].shape, d['fs'], d['channels'])"
```

Beklenen: `(n, 480, 4)  8  ['flow', 'rib', 'abdo', 'spo2']`

## Eğitim (makale protokolü)

Tek kombinasyon (örnek):

```bash
python src/train.py --datasets apnea --models 1d --only flow --protocol subject
```

Tablo 4’ün tam taraması (15 alt küme × 1B+2B × iki veri seti):

```bash
python src/train.py --protocol subject
```


Çıktı: `cikti/summary.csv`. Yayımlanan sayılar: `results/fair_1b2b_table.md` ve `results/ablation_master_v13.csv`.

## Klasör

```
data/apnea, data/ucd   8 Hz NPZ
src/load_8hz.py        yükleyici
src/folds.py           Apnea 4-kat / UCD 5-kat
src/models.py          1B ve 2B
src/train.py           eğitim
results/               makale özet tablosu
```
