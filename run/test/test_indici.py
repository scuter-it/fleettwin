"""Gli indici del mese (`ftrun/indici.py`): la sezione «Indici» di verdetto.md e verdetto.json.

Prove su mesi scritti a mano (`test/finti.py`), dove ogni indice si rifà con carta e penna, più una sul
mese di prova vero, contro `mese.csv`.
"""

import csv
import json
from pathlib import Path

import pytest
import yaml

from ftrun import indici
from ftrun.valutatore_mese import valuta_mese

from . import finti

RIF = Path(__file__).resolve().parents[1] / "riferimenti"


def _voci(esito: dict) -> dict:
    return {v["chiave"]: v for v in esito["indici"]["voci"]}


def test_gli_indici_tornano_a_mano(tmp_path):
    """14 giorni dal lunedì 1 giugno: 10 lavorati (4 ore di turno, 2 spostati, 4 cambi batteria, 30 km) e 4 no."""
    cartella = finti.mese(tmp_path / "mese", corse_gemello=33, corse_oggi=30)
    esito = valuta_mese(cartella)
    ind, v = esito["indici"], _voci(esito)
    assert (ind["giorni"], ind["veicoli"], ind["ore_di_turno"], ind["giorni_con_turno"]) == (14, 60, 40.0, 10)
    assert [x["chiave"] for x in ind["voci"]] == [
        "quota_servita", "corse_per_veicolo_giorno", "turnover", "spostati_per_ora_turno",
        "interventi_per_ora_turno", "km_furgone", "ore_veicolo_batteria_bassa", "margine_mese"]
    assert (v["quota_servita"]["gemello"], v["quota_servita"]["oggi"]) == (round(33 / 90, 4), round(30 / 90, 4))
    # flotta intera: corse / veicoli / giorni
    assert v["corse_per_veicolo_giorno"]["gemello"] == round(33 * 14 / 60 / 14, 4) == 0.55
    assert v["corse_per_veicolo_giorno"]["oggi"] == 0.5 and v["corse_per_veicolo_giorno"]["scarto"] == 0.05
    # per ora di turno LAVORATA: 20 spostati e 60 interventi in 40 ore, non in 14 × 4
    assert v["spostati_per_ora_turno"]["gemello"] == v["spostati_per_ora_turno"]["oggi"] == 0.5
    assert v["interventi_per_ora_turno"]["gemello"] == 1.5 and v["interventi_per_ora_turno"]["scarto"] == 0
    assert v["km_furgone"]["gemello"] == 300.0                       # 30 km nei 10 giorni lavorati
    assert v["ore_veicolo_batteria_bassa"]["oggi"] == 28.0            # 24 passi da 5 minuti = 2 ore-veicolo al giorno
    assert all(x["nota"] is None for k, x in v.items() if k != "margine_mese")
    scritto = json.loads((cartella / "verdetto.json").read_text())
    assert scritto["formato_verdetto_mese"] == 6 and scritto["indici"] == ind      # stesso Archivio, stessi indici


def test_le_corse_per_veicolo_sono_sulla_flotta_intera(tmp_path):
    """Stesse corse, ma il gemello tiene in servizio metà dei veicoli (gli altri sono scarichi): il `turnover`
    del Simulatore lo premia col doppio, le corse sulla flotta intera dicono che non è cambiato niente."""
    cartella = finti.mese(tmp_path / "mese", corse_gemello=30, corse_oggi=30, in_servizio=(0.45, 0.9))
    v = _voci(valuta_mese(cartella))
    assert v["corse_per_veicolo_giorno"]["scarto"] == 0
    assert v["turnover"]["diagnostica"] and v["turnover"]["gemello"] == pytest.approx(2 * v["turnover"]["oggi"], abs=1e-3)
    assert v["turnover"]["oggi"] == pytest.approx(30 / (60 * 0.9), abs=1e-3)      # corse per veicolo IN SERVIZIO
    assert not v["corse_per_veicolo_giorno"]["diagnostica"]
    md = (cartella / "verdetto.md").read_text()
    assert "| corse per veicolo al giorno (flotta intera) | 0.5000 | 0.5000 | +0.0000 |" in md
    assert "↳ diagnostica: `turnover` del Simulatore" in md


def test_il_margine_e_quello_del_conto_nella_sua_unita(tmp_path):
    """Il margine non si ricalcola: è quello del quinto controllo, con l'unità che il conto dichiara (euro a
    casa, token su Leonardo). Nessun importo è scritto qui: si confronta col conto, non con un numero."""
    pytest.importorskip("h3")                     # senza gli esagoni il rischio di rimozione non si calcola
    if not (RIF / "economia.yaml").exists():
        pytest.skip("qui l'economia non c'è: il conto non gira")
    unita = str(yaml.safe_load((RIF / "economia.yaml").read_text()).get("unita", "euro"))
    cartella = finti.mese(tmp_path / "mese", corse_gemello=33, corse_oggi=30)
    esito = valuta_mese(cartella)
    conto = next(c for c in esito["controlli"] if c["controllo"] == "il conto in euro")
    assert conto["esito"] != "non verificabile", "il mese finto deve far girare il conto"
    m = _voci(esito)["margine_mese"]
    assert conto["misura"]["unita"] == unita and m["unita"] == ("EUR" if unita == "euro" else unita)
    assert (m["gemello"], m["oggi"]) == tuple(conto["misura"]["conto"][t]["margine"] for t in ("gemello", "oggi"))
    assert m["scarto"] == conto["misura"]["scarto_margine"] and m["nota"] is None
    assert f"| margine del mese ({m['unita']}) |" in (cartella / "verdetto.md").read_text()


def test_quello_che_manca_e_non_disponibile_mai_un_numero(tmp_path):
    """Senza le date vere il conto in euro non gira: il margine è «non disponibile», con il motivo. Lo stesso
    per una colonna che manca in mese.csv: non diventa uno zero."""
    cartella = finti.mese(tmp_path / "mese", con_date=False, senza=("low_battery_vh", "interventions_per_shift_h"))
    esito = valuta_mese(cartella)
    v = _voci(esito)
    for chiave in ("margine_mese", "ore_veicolo_batteria_bassa", "spostati_per_ora_turno", "interventi_per_ora_turno"):
        assert (v[chiave]["gemello"], v[chiave]["oggi"], v[chiave]["scarto"]) == (None, None, None), chiave
        assert v[chiave]["nota"].startswith("non disponibile: ")
    assert "date vere" in v["margine_mese"]["nota"] and esito["indici"]["ore_di_turno"] is None
    assert v["quota_servita"]["gemello"] is not None and v["km_furgone"]["gemello"] == 300.0     # il resto c'è
    md = (cartella / "verdetto.md").read_text().split("## Indici")[1].split("## Limiti dichiarati")[0]
    assert "| margine del mese | non disponibile | non disponibile | — |" in md
    assert "- margine del mese: non disponibile: " in md


def test_i_controlli_e_il_verdetto_non_cambiano(tmp_path):
    """Gli indici si aggiungono e basta: i cinque controlli e il verdetto sono quelli di prima."""
    from ftrun.valutatore_mese import _leggi_mese, controlli_mese, verdetto_mese
    from ftrun.valutatore import RIFERIMENTI_PREDEFINITI
    cartella = finti.mese(tmp_path / "mese")
    info, per, scheda = _leggi_mese(cartella)
    rif = yaml.safe_load(RIFERIMENTI_PREDEFINITI.read_text())
    controlli = controlli_mese(cartella, info, per, scheda, rif, RIFERIMENTI_PREDEFINITI)
    esito = valuta_mese(cartella)
    assert esito["controlli"] == controlli and esito["verdetto"] == verdetto_mese(controlli)
    assert [c["controllo"] for c in controlli] == ["la flotta non collassa", "la batteria non deriva",
                                                   "differenza sul mese", "vicino alla realtà", "il conto in euro"]
    assert set(esito) == {"formato_verdetto_mese", "run", "riferimenti", "verdetto", "limiti_dichiarati",
                          "controlli", "indici", "dove_perde"}


def test_la_media_fra_i_mesi(tmp_path):
    """Tre mesi, corse del gemello 33, 30 e 36 al giorno: la tabella media, e una voce che manca in un mese
    solo resta «non disponibile» per tutti."""
    mesi = []
    for seme, corse in enumerate((33, 30, 36), start=1):
        senza = ("low_battery_vh",) if seme == 2 else ()
        mesi.append(valuta_mese(finti.mese(tmp_path / f"m{seme}", seme=seme, corse_gemello=corse, senza=senza))["indici"])
    media = indici.media_fra_i_mesi(mesi)
    v = {x["chiave"]: x for x in media["voci"]}
    assert media["mesi"] == 3 and media["veicoli"] == 60 and media["ore_di_turno"] == 40.0
    assert v["corse_per_veicolo_giorno"]["gemello"] == 0.55 and v["corse_per_veicolo_giorno"]["oggi"] == 0.5
    assert (v["corse_per_veicolo_giorno"]["scarto_minimo"], v["corse_per_veicolo_giorno"]["scarto_massimo"]) == (0.0, 0.1)
    assert v["ore_veicolo_batteria_bassa"]["gemello"] is None
    assert "manca in 1 mesi su 3" in v["ore_veicolo_batteria_bassa"]["nota"]
    assert "media fra 3 mesi" in "\n".join(indici.righe_md(media, "Indici (media fra i mesi)"))


