"""Test di fumo del visualizzatore: la pagina si apre senza errori su un Archivio di prova (run e mese)."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ftrun.job import esegui as esegui_run  # noqa: E402
from ftrun.mese import esegui as esegui_mese  # noqa: E402
from ftrun.valutatore import valuta  # noqa: E402
from ftrun.valutatore_mese import valuta_mese  # noqa: E402

ESEMPI = Path(__file__).resolve().parents[1] / "esempi"
PAGINA = Path(__file__).resolve().parents[1] / "ftrun" / "visualizzatore.py"


@pytest.fixture(scope="module")
def archivio(tmp_path_factory):
    a = tmp_path_factory.mktemp("archivio")
    run = esegui_run(ESEMPI / "scheda_prova.yaml", a, stampa=lambda *x: None)
    valuta(run)
    mese = esegui_mese(ESEMPI / "scheda_mese_prova.yaml", a, stampa=lambda *x: None)
    valuta_mese(mese)          # senza, il pannello del verdetto non viene mai percorso
    return a


def _apri(archivio, scelta=None):
    at = AppTest.from_file(str(PAGINA), default_timeout=120)
    at.main_script_path = str(PAGINA)
    import sys
    sys.argv = [str(PAGINA), "--archivio", str(archivio)]
    at.run()
    if scelta:
        at.sidebar.radio(key="run").set_value(scelta).run()
    return at


def test_pagina_run(archivio):
    at = _apri(archivio, "prova_catena")
    assert not at.exception
    titoli = [h.value for h in at.subheader]
    assert "The Evaluator's verdict" in titoli and "Hexagon map" in titoli


def test_pagina_mese(archivio):
    """La pagina del mese segue l'ordine del discorso: cosa fa, dove, quanto vale, cosa non regge."""
    at = _apri(archivio, "mese_prova")
    assert not at.exception
    titoli = [h.value for h in at.subheader]
    assert "What the twin decides, night by night" in titoli
    assert "What we checked, and what we do not claim" in titoli
    assert at.metric, "manca la riga dei numeri in cima"


def test_archivio_vuoto(tmp_path):
    at = _apri(tmp_path)
    assert not at.exception and len(at.error) == 1


def test_il_mese_mostra_i_limiti_dichiarati(archivio):
    """Dal formato 2 un'attenzione non cambia il verdetto: se la pagina non la mostra, si perde.

    È il caso vero di oggi: la flotta che si stringe è un'attenzione in quasi tutti i mesi, e senza
    questo riquadro un «ok» sembrerebbe un risultato pulito.
    """
    import json

    at = _apri(archivio, "mese_prova")
    assert not at.exception
    esito = json.loads((archivio / "mese_prova" / "verdetto.json").read_text())
    # La pagina parla inglese ai mentor, il verdetto nasce in italiano: il confronto passa per la
    # tabella di traduzione, cosi' un controllo aggiunto domani e non tradotto fa cadere il test
    # invece di sparire dalla pagina.
    from ftrun.visualizzatore import CONTROLLI

    attese = [x["controllo"] for x in esito["limiti_dichiarati"]]
    mostrate = " ".join(w.value for w in at.warning)
    assert all(CONTROLLI.get(nome, nome) in mostrate for nome in attese), f"limiti non mostrati: {attese}"
    # e il conto non resta muto quando c'è: o la figura, o niente, mai un numero a caso
    conto = next(c for c in esito["controlli"] if c["controllo"] == "il conto in euro")
    titoli = [h.value for h in at.subheader]
    if (conto.get("misura") or {}).get("conto"):
        assert "Where the gain comes from" in titoli
    else:
        assert "Where the gain comes from" not in titoli


def test_il_mese_porta_gli_indici_nel_verdetto_intero(archivio):
    """Dal formato 4 il verdetto del mese porta gli indici (`ftrun/indici.py`), dal 5 due controlli misurati
    diversamente. Nella pagina del 14/12 sera gli indici non hanno un riquadro loro: si leggono nel pannello
    «The N checks in full», che mostra `verdetto.md` intero. Qui si controlla che ci arrivino tutti, e che il
    numero di formato che il visualizzatore conosce sia quello che il Valutatore scrive."""
    import json

    from ftrun.valutatore_mese import FORMATO
    from ftrun.visualizzatore import FORMATO_VERDETTO_MESE

    at = _apri(archivio, "mese_prova")
    assert not at.exception
    esito = json.loads((archivio / "mese_prova" / "verdetto.json").read_text())
    assert esito["formato_verdetto_mese"] == FORMATO == FORMATO_VERDETTO_MESE == 6
    testo = "\n".join(m.value for m in at.markdown)
    assert "## Indici" in testo
    assert esito["indici"]["voci"] and all(v["indice"] in testo for v in esito["indici"]["voci"])


def test_le_percentuali_tornano_e_non_mostrano_i_nostri_numeri():
    """Il conto a schermo è in PERCENTUALE del ricavo di oggi: deciso il 14/12 perché il ricavo per
    corsa e lo stipendio dell'operatore sono dati Scuter e il proiettore è una sala piena.

    Due cose da verificare, e la prima è quella che rende la figura onesta: **le parti devono sommare
    al totale**. Se non tornano, la cascata disegna tre barre che non spiegano la quarta, e chi guarda
    se ne accorge prima di noi."""
    from ftrun.visualizzatore import _percentuali

    esito = {"controlli": [{"controllo": "il conto in euro", "misura": {
        "conto": {"gemello": {"corse": 900, "ricavo": 1800, "token_usati": 370, "interventi": 185,
                              "rimozioni_attese": 400, "lavoro": 3000, "margine": -1600},
                  "oggi": {"corse": 840, "ricavo": 1680, "token_usati": 294, "interventi": 147,
                           "rimozioni_attese": 300, "lavoro": 3000, "margine": -1620}},
        "unita": "euro", "soglia_token_compresi": 660}}]}
    p = _percentuali(esito)
    assert p["ricavo"] == pytest.approx((1800 - 1680) / 1680 * 100)
    assert p["rimozioni"] == pytest.approx(-(400 - 300) / 1680 * 100)
    assert p["lavoro"] == pytest.approx(0.0)
    assert p["ricavo"] + p["rimozioni"] + p["lavoro"] == pytest.approx(p["totale"]), \
        "le parti non sommano al totale: la cascata mentirebbe"
    assert p["totale"] == pytest.approx((-1600 + 1620) / 1680 * 100)


def test_senza_il_conto_le_percentuali_non_si_inventano():
    from ftrun.visualizzatore import _percentuali
    assert _percentuali({"controlli": []}) is None
    assert _percentuali({"controlli": [{"controllo": "il conto in euro", "misura": None}]}) is None


def test_i_mondi_si_riconoscono_dal_seme_e_non_dal_nome(tmp_path):
    """`_mondi` mette insieme i run che sono lo stesso esperimento in un mondo diverso. Se guardasse il
    nome, basterebbe rinominare un run per falsare il «vince in 8 su 8»; guarda la Scheda."""
    import yaml
    from ftrun.visualizzatore import _config

    base = {"nome": "a", "descrizione": "x", "mese": {"giorni": 30, "seme_notte": 1, "seme_giornata_vera": 1},
            "candidati": {"layout": ["netta.npz"]}}
    altro = {"nome": "b", "descrizione": "y", "mese": {"giorni": 30, "seme_notte": 99, "seme_giornata_vera": 7},
             "candidati": {"layout": ["netta.npz"]}}
    diverso = {"nome": "c", "descrizione": "y", "mese": {"giorni": 30, "seme_notte": 1, "seme_giornata_vera": 1},
               "candidati": {"layout": ["domanda.npz"]}}
    def scrivi(d, nome):
        c = tmp_path / nome
        c.mkdir()
        (c / "scheda.yaml").write_text(yaml.safe_dump(d))
        return c
    assert _config(scrivi(base, "a")) == _config(scrivi(altro, "b")), "stesso esperimento, mondi diversi"
    assert _config(scrivi(diverso, "c")) != _config(tmp_path / "a"), "layout diverso = esperimento diverso"


def test_il_confronto_mette_i_run_in_una_tabella_sola(archivio):
    """La vista di confronto esiste e risponde: e' quella che il 14/12 mancava, e senza la quale ogni
    domanda vera - lo stesso mese con una manopola girata - finiva in uno script usa e getta."""
    at = _apri(archivio)
    at.sidebar.radio(key="vista").set_value("Compare runs").run()
    assert not at.exception
    assert "Compare runs" in [h.value for h in at.header]


def test_un_mese_corto_non_ferma_la_pagina_e_non_cita_una_settimana_che_non_c_e():
    """Su un mese piu' corto di sette giorni `prima_settimana[t]` vale None: il Valutatore allora
    confronta a partire dal giorno 0 e lo dice nella frase (`valutatore_mese`: `da = prima_sett[t]
    or inizio`).

    La riscrittura in inglese del 16/12 dava per scontato che la prima settimana ci fosse sempre:
    la pagina del mese si fermava con un errore, e nel caso in cui una sola traiettoria mancasse
    avrebbe detto «from the end of the first week» su numeri che partono dal giorno 0."""
    from ftrun.visualizzatore import _limite_in_inglese

    misura = {"inizio": {"esagoni_occupati": 70, "km_dal_centro_medi": 3.0},
              "prima_settimana": {"gemello": None, "oggi": None},
              "fine": {"gemello": {"esagoni_occupati": 61, "km_dal_centro_medi": 2.80},
                       "oggi": {"esagoni_occupati": 64, "km_dal_centro_medi": 2.91}},
              "soglie": {"esagoni_quota_minima": 0.8, "km_quota_minima": 0.8,
                         "esagoni_quota_blocco": 0.5, "km_quota_blocco": 0.5}}
    detto = _limite_in_inglese("la flotta non collassa", misura, "frase italiana")
    assert "from day 0 to the end of the month" in detto
    assert "end of the first week" not in detto
    assert "70" in detto and "61" in detto, "i numeri devono partire dal giorno 0"
    assert "on day 0 the hexagons occupied were" not in detto, "sarebbe detto due volte"

    # e con la prima settimana al suo posto la frase torna quella di prima
    misura["prima_settimana"] = {"gemello": {"esagoni_occupati": 76, "km_dal_centro_medi": 3.31},
                                 "oggi": {"esagoni_occupati": 72, "km_dal_centro_medi": 3.20}}
    intero = _limite_in_inglese("la flotta non collassa", misura, "frase italiana")
    assert intero.startswith("from the end of the first week to the end of the month")
    assert "76" in intero and "on day 0 the hexagons occupied were 70" in intero


def test_un_controllo_che_non_sappiamo_tradurre_tiene_la_sua_frase():
    """Nessun ripiego silenzioso: se un controllo non e' fra quelli riscritti, la pagina mostra la
    frase italiana del Valutatore invece di inventarne una."""
    from ftrun.visualizzatore import _limite_in_inglese

    assert _limite_in_inglese("la batteria non deriva", {"qualcosa": 1}, "frase italiana") == "frase italiana"
    assert _limite_in_inglese("la flotta non collassa", {}, "frase italiana") == "frase italiana"
