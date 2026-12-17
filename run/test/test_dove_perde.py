"""Test di «dove il gemello perde richieste»: la sezione che si legge e non pesa."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ftrun import dove_perde
from ftrun.mese import esegui
from ftrun.valutatore_mese import valuta_mese

from . import finti

SCHEDA = Path(__file__).resolve().parents[1] / "esempi" / "scheda_mese_prova.yaml"
ORE = 24


def _per(cartella: Path) -> dict:
    righe = list(csv.DictReader(open(cartella / "mese.csv")))
    return {t: [r for r in righe if r["traiettoria"] == t] for t in dove_perde.TRAIETTORIE}


def _finto(tmp_path, corse_gemello, corse_oggi, dove=None) -> Path:
    """Un mese finto con il file delle perse scritto a mano: tutte le perse di una traiettoria in un solo
    incrocio (ora, esagono), scelto da `dove[traiettoria]`, così le classifiche si controllano a occhio."""
    cartella = finti.mese(tmp_path / "mese", corse_gemello=corse_gemello, corse_oggi=corse_oggi,
                          giorni=len(corse_gemello))
    dove = dove or {"gemello": (19, 3), "oggi": (8, 7)}
    perse = {}
    for t, corse in (("gemello", corse_gemello), ("oggi", corse_oggi)):
        perse[t] = []
        for c in corse:
            tabella = np.zeros((ORE, finti.ESAGONI), dtype=np.int64)
            tabella[dove[t]] = finti.RICHIESTE - c
            perse[t].append(tabella)
    dove_perde.salva(cartella, perse, [f"esagono{i}" for i in range(finti.ESAGONI)])
    return cartella


def test_classifiche_a_mano(tmp_path):
    # tre giorni: il gemello fa 33, 28, 33 corse, il piano di oggi sempre 30. Perse = 90 − corse.
    cartella = _finto(tmp_path, [33, 28, 33], [30, 30, 30])
    dp = dove_perde.del_mese(cartella, _per(cartella))
    assert dp["disponibile"] and (dp["giorni"], dp["ore"], dp["esagoni"]) == (3, ORE, finti.ESAGONI)
    assert dp["quadra_con_mese_csv"] is True and dp["stessa_domanda"] is True
    tutto, persi = dp["ambiti"]
    assert tutto["ambito"] == dove_perde.TUTTO and tutto["quanti_giorni"] == 3
    # gemello: (57 + 62 + 57) / 3, oggi: 60
    assert tutto["totale"] == {"gemello": round(176 / 3, 4), "oggi": 60.0, "scarto": round(176 / 3 - 60, 4)}
    # il gemello perde tutto in (ora 19, H003), il piano di oggi tutto in (ora 8, H007)
    assert [(r["sigla"], r["ora"]) for r in tutto["esagono_ora_peggiori"]] == [("H003", 19)]
    assert [r["sigla"] for r in tutto["esagoni_peggiori"]] == ["H003"]
    assert [r["sigla"] for r in tutto["esagoni_migliori"]] == ["H007"]
    assert [r["ora"] for r in tutto["ore_peggiori"]] == [19]
    # le tre viste sommano allo stesso scarto
    assert sum(r["scarto"] for r in tutto["per_esagono"]) == pytest.approx(tutto["totale"]["scarto"], abs=1e-3)
    assert sum(r["scarto"] for r in tutto["per_ora"]) == pytest.approx(tutto["totale"]["scarto"], abs=1e-3)
    # l'ambito dei giorni persi è il solo giorno 2
    assert persi["ambito"] == dove_perde.PERSI and persi["giorni"] == [2]
    assert persi["totale"] == {"gemello": 62.0, "oggi": 60.0, "scarto": 2.0}


def test_senza_giorni_persi_un_ambito_solo(tmp_path):
    cartella = _finto(tmp_path, [33, 33], [30, 30])
    dp = dove_perde.del_mese(cartella, _per(cartella))
    assert [a["ambito"] for a in dp["ambiti"]] == [dove_perde.TUTTO]
    assert dp["ambiti"][0]["totale"]["scarto"] == -3.0


def test_la_sigla_e_la_posizione_e_l_h3_resta_accanto(tmp_path):
    cartella = _finto(tmp_path, [28], [30])
    riga = dove_perde.del_mese(cartella, _per(cartella))["ambiti"][0]["per_esagono"][3]
    assert (riga["sigla"], riga["esagono"]) == ("H003", "esagono3")


def test_file_che_non_torna_con_mese_csv_lo_dice(tmp_path):
    cartella = _finto(tmp_path, [28, 28], [30, 30])
    z = dove_perde.leggi(cartella)
    z["perse"][0, 0, 19, 3] += 1                                   # una persa in più che mese.csv non ha
    dove_perde.salva(cartella, {t: list(z["perse"][:, i]) for i, t in enumerate(dove_perde.TRAIETTORIE)}, z["esagoni"])
    dp = dove_perde.del_mese(cartella, _per(cartella))
    assert dp["quadra_con_mese_csv"] is False and any("ATTENZIONE" in n for n in dp["note"])


def test_mese_vecchio_non_disponibile_e_stesso_verdetto(tmp_path):
    """Si legge e non pesa: con il file o senza, controlli e verdetto sono gli stessi."""
    cartella = _finto(tmp_path, [33] * 14, [30] * 14)
    con = valuta_mese(cartella)
    assert con["dove_perde"]["disponibile"] and "## Dove il gemello perde richieste" in (cartella / "verdetto.md").read_text()
    (cartella / dove_perde.FILE).unlink()
    senza = valuta_mese(cartella)
    assert senza["dove_perde"]["disponibile"] is False and dove_perde.NON_DISPONIBILE in senza["dove_perde"]["nota"]
    assert (senza["verdetto"], senza["controlli"], senza["indici"]) == (con["verdetto"], con["controlli"], con["indici"])
    assert dove_perde.NON_DISPONIBILE in (cartella / "verdetto.md").read_text()


