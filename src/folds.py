# -*- coding: utf-8 -*-
"""Denek düzeyi katlar: Apnea-ECG 4-kat, UCD 5-kat (makale Tablo 4)."""

APNEA_ECG_FOLDS_4_STRATIFIED = [
    {
        "test": ["b01", "a01"],
        "train": ["c01", "c02", "c03", "a04", "a02", "a03"],
    },
    {
        "test": ["c01", "a04"],
        "train": ["b01", "c02", "c03", "a01", "a02", "a03"],
    },
    {
        "test": ["c02", "a02"],
        "train": ["b01", "c01", "c03", "a01", "a04", "a03"],
    },
    {
        "test": ["c03", "a03"],
        "train": ["b01", "c01", "c02", "a01", "a04", "a02"],
    },
]

UCD25_FOLDS = [
    {
        "test": ["ucddb025", "ucddb006", "ucddb002", "ucddb017", "ucddb022"],
        "train": [
            "ucddb003", "ucddb005", "ucddb007", "ucddb008", "ucddb009", "ucddb010",
            "ucddb011", "ucddb012", "ucddb013", "ucddb014", "ucddb015", "ucddb018",
            "ucddb019", "ucddb020", "ucddb021", "ucddb023", "ucddb024", "ucddb026",
            "ucddb027", "ucddb028",
        ],
    },
    {
        "test": ["ucddb003", "ucddb010", "ucddb013", "ucddb009", "ucddb011"],
        "train": [
            "ucddb002", "ucddb005", "ucddb006", "ucddb007", "ucddb008", "ucddb012",
            "ucddb014", "ucddb015", "ucddb017", "ucddb018", "ucddb019", "ucddb020",
            "ucddb021", "ucddb022", "ucddb023", "ucddb024", "ucddb025", "ucddb026",
            "ucddb027", "ucddb028",
        ],
    },
    {
        "test": ["ucddb014", "ucddb012", "ucddb026", "ucddb005", "ucddb015"],
        "train": [
            "ucddb002", "ucddb003", "ucddb006", "ucddb007", "ucddb008", "ucddb009",
            "ucddb010", "ucddb011", "ucddb013", "ucddb017", "ucddb018", "ucddb019",
            "ucddb020", "ucddb021", "ucddb022", "ucddb023", "ucddb024", "ucddb025",
            "ucddb027", "ucddb028",
        ],
    },
    {
        "test": ["ucddb028", "ucddb024", "ucddb021", "ucddb007", "ucddb008"],
        "train": [
            "ucddb002", "ucddb003", "ucddb005", "ucddb006", "ucddb009", "ucddb010",
            "ucddb011", "ucddb012", "ucddb013", "ucddb014", "ucddb015", "ucddb017",
            "ucddb018", "ucddb019", "ucddb020", "ucddb022", "ucddb023", "ucddb025",
            "ucddb026", "ucddb027",
        ],
    },
    {
        "test": ["ucddb027", "ucddb023", "ucddb019", "ucddb020", "ucddb018"],
        "train": [
            "ucddb002", "ucddb003", "ucddb005", "ucddb006", "ucddb007", "ucddb008",
            "ucddb009", "ucddb010", "ucddb011", "ucddb012", "ucddb013", "ucddb014",
            "ucddb015", "ucddb017", "ucddb021", "ucddb022", "ucddb024", "ucddb025",
            "ucddb026", "ucddb028",
        ],
    },
]
