# Veri

`apnea/` — Apnea-ECG çok kanallı 8 kayıt (`a01`–`a04`, `b01`, `c01`–`c03`).
`ucd/` — UCD 25 kayıt (`ucddb002` … `ucddb028`; 004 ve 016 yok).

Her NPZ:

| anahtar | şekil / anlam |
|---|---|
| `X` | `(n, 480, 4)` float32, 60 s × 8 Hz |
| `y` | `(n,)` 0 normal, 1 apne |
| `valid_mask` | geçerli pencere (UCD’de uyanıklık elenir) |
| `channels` | `flow`, `rib`, `abdo`, `spo2` |
| `fs` | 8 |

2B-ESA giriş sırası eğitimde `rib`, `abdo`, `flow`, `spo2` olacak şekilde yeniden dizilir.
