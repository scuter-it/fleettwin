"""L'economia in token che sale su Leonardo dà lo stesso verdetto di quella in euro che resta a casa.

È la prova che l'offuscamento non toglie niente: il conto è lineare in ogni importo, e le due domande
che pone — «il segno si rovescia?» e «il lavoro sfonda il tetto?» — non cambiano se si divide tutto per
il prezzo di un token. Se un giorno al conto si aggiunge un termine che non scala (una soglia in euro
assoluti, per esempio), questo test se ne accorge.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from ftrun import offusca
from ftrun.valutatore import RIFERIMENTI_PREDEFINITI
from ftrun.valutatore_mese import _leggi_mese, controlli_mese, verdetto_mese

RIF = Path(__file__).resolve().parents[1] / "riferimenti"
CONTO = "il conto in euro"


def economia_in_euro():
    """L'economia vera, o si salta: su Leonardo al suo posto c'è già quella in token (`lancia.sh`), e
    questi test non hanno niente da convertire. Nessun importo è scritto qui dentro: il cambio si legge
    dal file, perché un numero copiato in un test è un numero che viaggia col repository."""
    f = RIF / "economia.yaml"
    # si guarda l'unità PRIMA di leggere il resto: sul cluster il csv non ha nemmeno la colonna in euro,
    # e `offusca.leggi` si fermerebbe lì invece di saltare la prova
    if not f.exists():
        pytest.skip("qui l'economia non c'è: il conto si fa a casa")
    if str(yaml.safe_load(f.read_text()).get("unita", "euro")) != "euro":
        pytest.skip("qui l'economia è già in token: questa prova si fa a casa, dove ci sono gli euro")
    eco, tariffe = offusca.leggi(RIF)
    return eco, tariffe, float(eco["costi"]["COSTO_TOKEN_EUR"])


def _mese_con_conto(cartella: Path, interventi=(6, 3)):
    """Un mese di 6 giorni scritto a mano, con le date vere e gli interventi: è il minimo che serve al
    quinto controllo, che senza `data` e `jobs` si dichiara non verificabile."""
    h3 = pytest.importorskip("h3")
    celle = sorted(h3.grid_ring(h3.latlng_to_cell(45.4642, 9.19, 8), 4))[:20]
    date = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05", "2026-06-08"]  # 6 feriali
    veicoli = 60
    (cartella / "stati").mkdir(parents=True)

    def stato(nome, **altro):
        np.savez(cartella / "stati" / nome, cell=np.arange(veicoli) % 20, soc=np.full(veicoli, 600),
                 fault=np.zeros(veicoli, dtype=int), busy=np.zeros(veicoli, dtype=int), **altro)

    stato("giorno_00_inizio.npz", cells=np.array(celle))
    for g in range(1, len(date) + 1):
        for t in ("gemello", "oggi"):
            stato(f"giorno_{g:02d}_{t}.npz")
    colonne = ["run", "giorno", "data", "traiettoria", "requests", "served", "lost", "op_m",
               "relocated", "swaps", "jobs", "low_battery_steps"]
    with open(cartella / "mese.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonne)
        w.writeheader()
        for g, d in enumerate(date, start=1):
            for t, corse, lav in (("gemello", 34, interventi[0]), ("oggi", 30, interventi[1])):
                w.writerow({"run": "finto", "giorno": g, "data": d, "traiettoria": t, "requests": 90,
                            "served": corse, "lost": 90 - corse, "op_m": 30000, "relocated": 2,
                            "swaps": 4, "jobs": lav, "low_battery_steps": 200})
    (cartella / "mese.json").write_text(json.dumps(
        {"run": "finto", "giorni": len(date), "candidati": ["baseline"], "versioni_di_domani": 4,
         "metrica": "service_rate", "secondi": 1.0, "date": date,
         "spostamenti_notturni": {"tetto": 5, "totale": 12, "token": 24}}))
    (cartella / "scheda.yaml").write_text(yaml.safe_dump(
        {"mondo": {"scenario": {"month": 6}}, "operatore": {"giorni_lavorati": [0, 1, 2, 3, 4]}}))
    return cartella


def _controlli(cartella: Path, riferimenti: Path):
    info, per, scheda = _leggi_mese(cartella)
    return controlli_mese(cartella, info, per, scheda, yaml.safe_load(Path(riferimenti).read_text()),
                          riferimenti=Path(riferimenti))


def _riferimenti_in_token(dove: Path) -> Path:
    eco, tariffe, _ = economia_in_euro()
    offusca.scrivi(dove, *offusca.in_token(eco, tariffe))
    (dove / "milano.yaml").write_text(Path(RIFERIMENTI_PREDEFINITI).read_text())
    return dove / "milano.yaml"


def test_il_file_per_leonardo_non_porta_euro(tmp_path):
    eco, tariffe, _ = economia_in_euro()
    f_eco, f_rim = offusca.scrivi(tmp_path, *offusca.in_token(eco, tariffe))

    fuori = yaml.safe_load(f_eco.read_text())
    assert fuori["unita"] == "token" and fuori["costo_token"] == 1.0
    assert not [k for k in fuori if "eur" in k.lower()], "una chiave dice ancora euro"
    testo = f_eco.read_text()
    r, c = eco["ricavi"]["giugno_2026"], eco["costi"]
    segreti = [c["operatore_mese_eur"], c["TETTO_MASSIMO_MESE_EUR"], c["COSTO_TOKEN_EUR"],
               r["RICAVO_NETTO_PER_CORSA_EUR"], r["denaro_incassato_eur"], r["listino_eur"],
               "datalake", "Metabase", "SELECT"]
    for riservato in segreti:
        assert str(riservato) not in testo, f"«{riservato}» non deve salire su una macchina condivisa"

    righe = list(csv.DictReader(f_rim.open()))
    assert set(righe[0]) == {"h3", "attesi_per_veicolo_giorno"}, "sul cluster vanno solo esagono e tasso"
    assert len(righe) == len(tariffe)
    assert "rimozioni" not in f_rim.read_text().splitlines()[0], "i conteggi delle rimozioni restano a casa"


def test_stesso_verdetto_in_euro_e_in_token(tmp_path):
    cambio = economia_in_euro()[2]
    mese = _mese_con_conto(tmp_path / "mese")
    in_euro = _controlli(mese, RIFERIMENTI_PREDEFINITI)
    in_token = _controlli(mese, _riferimenti_in_token(tmp_path / "rif"))

    assert [c["controllo"] for c in in_euro] == [c["controllo"] for c in in_token]
    assert [c["esito"] for c in in_euro] == [c["esito"] for c in in_token]
    assert verdetto_mese(in_euro) == verdetto_mese(in_token)

    e = next(c for c in in_euro if c["controllo"] == CONTO)
    k = next(c for c in in_token if c["controllo"] == CONTO)
    assert e["esito"] != "non verificabile", "il mese finto deve far girare il conto, non saltarlo"
    assert e.get("blocca_verdetto") == k.get("blocca_verdetto")
    assert e["misura"]["unita"] == "euro" and k["misura"]["unita"] == "token"
    assert e["misura"]["soglia_token_compresi"] == k["misura"]["soglia_token_compresi"]
    for t in ("gemello", "oggi"):
        assert k["misura"]["conto"][t]["token_usati"] == e["misura"]["conto"][t]["token_usati"]
        for campo in ("ricavo", "lavoro", "rimozioni_attese", "margine"):
            atteso = e["misura"]["conto"][t][campo] / cambio
            assert k["misura"]["conto"][t][campo] == pytest.approx(atteso, abs=1.5), f"{t}.{campo}"


def test_anche_quando_il_lavoro_sfonda_il_tetto(tmp_path):
    """L'allarme che blocca il verdetto scatta nello stesso modo nelle due unità: è il caso che conta."""
    mese = _mese_con_conto(tmp_path / "mese", interventi=(400, 3))
    e = next(c for c in _controlli(mese, RIFERIMENTI_PREDEFINITI) if c["controllo"] == CONTO)
    k = next(c for c in _controlli(mese, _riferimenti_in_token(tmp_path / "rif")) if c["controllo"] == CONTO)
    assert e["esito"] == "attenzione" and e["blocca_verdetto"], "con 400 interventi al giorno il tetto salta"
    assert e["misura"]["oltre_il_tetto_meno_scarto"] == k["misura"]["oltre_il_tetto_meno_scarto"]
    assert e["esito"] == k["esito"] and e["blocca_verdetto"] == k["blocca_verdetto"]


def test_un_economia_gia_in_token_non_si_offusca_due_volte(tmp_path):
    eco, tariffe, _ = economia_in_euro()
    fuori, _ = offusca.in_token(eco, tariffe)
    with pytest.raises(ValueError, match="già in"):
        offusca.in_token(fuori, tariffe)
