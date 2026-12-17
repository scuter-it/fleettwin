"""Le regole delle ripetizioni (`ftrun/ripetizioni.py`), e il Valutatore a giornate che applica la sua.

Caso B, una ripetizione è una giornata: vinte, pari e perse si contano separate; i pari stanno dalla parte
del candidato; il controllo passa se (vinte + pari) / totale ≥ quota E la differenza media è positiva.
Fino al 14/12 il controllo «differenza reale» contava un pari come una sconfitta.

Caso A, una ripetizione è un mese (in fondo): vinto netto o perso netto solo oltre il rumore del mese,
altrimenti pari; «ok» se tutta la fascia della media è sopra zero, «sfavorevole» se è tutta sotto, «incerto»
se contiene lo zero; allarme se i persi netti superano la quota.
"""

import math

import pytest
import torch
import yaml

from ftrun import ripetizioni
from ftrun.valutatore import RIFERIMENTI_PREDEFINITI, analisi_vincitori, verifica_credibilita


# ---- Caso B: una ripetizione è una giornata ---------------------------------------------------------



def test_i_pari_stanno_dalla_parte_del_candidato():
    r = ripetizioni.conta([0] * 18 + [1, 2], 0.90)                 # 2 vinte, 18 pari: regge sempre, e migliora
    assert (r["vinte"], r["pari"], r["perse"]) == (2, 18, 0) and r["quota_vinte_o_pari"] == 1.0 and r["passa"]
    r = ripetizioni.conta([0] * 17 + [1, 1, -1], 0.90)             # 19 su 20 fra vinte e pari, media positiva
    assert (r["vinte"], r["pari"], r["perse"]) == (2, 17, 1) and r["passa"]


def test_un_candidato_identico_al_piano_di_oggi_non_passa():
    """Pareggia sempre, quindi regge nel 100 % delle ripetizioni: lo ferma la differenza media, che è zero."""
    r = ripetizioni.conta([0.0] * 20, 0.90)
    assert (r["vinte"], r["pari"], r["perse"]) == (0, 20, 0) and r["quota_vinte_o_pari"] == 1.0
    assert r["differenza_media"] == 0 and not r["passa"]


def test_la_differenza_media_deve_essere_positiva():
    r = ripetizioni.conta([0.1] * 9 + [-5.0], 0.90)                # vince 9 volte su 10, ma di poco, e perde di molto
    assert r["quota_vinte_o_pari"] == 0.9 and r["differenza_media"] < 0 and not r["passa"]


@pytest.mark.parametrize("totale", [10, 20, 30, 40, 50, 70, 90])
def test_la_soglia_e_compresa(totale):
    """Nove su dieci passa, anche quando 0,9 × totale non è un numero tondo in virgola mobile."""
    reggono = round(0.9 * totale)
    assert ripetizioni.conta([1.0] * reggono + [-0.5] * (totale - reggono), 0.90)["passa"]
    assert not ripetizioni.conta([1.0] * (reggono - 1) + [-0.5] * (totale - reggono + 1), 0.90)["passa"]


def test_casi_al_bordo():
    una = ripetizioni.conta([1.5], 0.90)
    assert una["passa"] and una["fascia"] is None and "non calcolabile" in ripetizioni.frase(una)
    nessuna = ripetizioni.conta([], 0.90)
    assert nessuna["totale"] == 0 and not nessuna["passa"]
    assert ripetizioni.esito(float("nan")) == "persa"              # un numero che non c'è non è una vittoria
    assert [ripetizioni.esito(x) for x in (3, 0, -3)] == ["vinta", "pari", "persa"]


# ---- Il Valutatore a giornate: controllo «differenza reale» --------------------------------------

def _run_finto(quote: dict) -> dict:
    """Un run a giornate ridotto a quello che la Verifica di credibilità legge: per ogni candidato la quota
    servita giornata per giornata. Il piano di oggi serve il 50 % ogni giorno."""
    nomi = ["baseline", *quote]
    giornate = len(next(iter(quote.values())))
    servita = torch.tensor([[0.5] * giornate, *quote.values()], dtype=torch.float64)
    uno = torch.ones(len(nomi), giornate, dtype=torch.float64)
    return {"info": {"esecuzione": {"ore_turno_per_giornata": 4.0}, "dimensioni": {"passi": 288}},
            "grezzi": {"candidati": nomi, "giornate": list(range(giornate)),
                       "derivate": {"service_rate": servita, "interventions_per_shift_h": 2 * uno, "op_km": 30 * uno}},
            "scheda": {"mondo": {"scenario": {"month": 6}, "giornate": {"giorni_di_fila": 1, "rumore_fleettwin": False}},
                       "operatore": {"turni": [[18, 4]], "batterie_furgone": 20}, "flotta": {"veicoli": 100},
                       "obiettivo": {"metrica": "service"}, "esecuzione": {"passo_secondi": 300}}}




def test_l_analisi_dei_vincitori_non_e_cambiata():
    """La regola nuova vale per il controllo, non per l'analisi: lì «il migliore non batte» resta com'era,
    con i pari contati come non battuti."""
    rif = yaml.safe_load(RIFERIMENTI_PREDEFINITI.read_text())
    run = _run_finto({"pari_e_due_vinte": [0.5] * 8 + [0.6, 0.6], "identico": [0.5] * 10})
    v = analisi_vincitori(run, rif, [])
    assert v["vincitori"] == ["pari_e_due_vinte", "baseline", "identico"]


# ---- Caso A: una ripetizione è un mese, col suo rumore ----------------------------------------------



def test_il_rumore_di_una_ripetizione():
    """Tanti errori standard della media delle differenze al suo interno. Con un valore solo non si misura."""
    dentro = [3, -1] * 15                                          # 30 giornate: media +1, un giorno sopra e uno sotto
    es = math.sqrt(sum((x - 1) ** 2 for x in dentro) / 29) / math.sqrt(30)
    assert ripetizioni.errore_standard(dentro) == pytest.approx(es)
    assert ripetizioni.rumore(dentro, 2.0) == pytest.approx(2 * es)
    assert ripetizioni.rumore(dentro, 1.0) == pytest.approx(es)
    assert ripetizioni.rumore([5.0] * 30, 2.0) == 0                # sempre uguale: nessun rumore
    assert ripetizioni.rumore([5.0], 2.0) is None and ripetizioni.rumore([], 2.0) is None


def test_netto_vuol_dire_oltre_il_rumore():
    assert [ripetizioni.esito_netto(x, 1.5) for x in (1.6, 1.5, 0.3, 0, -0.3, -1.5, -1.6)] == [
        "vinto netto", "pari", "pari", "pari", "pari", "pari", "perso netto"]       # il bordo è ancora un pari
    assert [ripetizioni.esito_netto(x, 0) for x in (0.1, 0, -0.1)] == ["vinto netto", "pari", "perso netto"]
    assert ripetizioni.esito_netto(9.0, None) == "pari"            # senza un rumore misurato niente è netto
    assert ripetizioni.esito_netto(float("nan"), 1.0) == "perso netto"        # un numero che non c'è non è un pari




def test_un_candidato_inutile_non_regge_anche_se_pareggia_sempre():
    """Dentro il rumore in tutte le ripetizioni: venti pari. Se bastasse «media > 0» passerebbe una volta su
    due, a caso. Con la fascia no: contiene lo zero."""
    r = ripetizioni.giudica([0.3, -0.2] * 10, [1.5] * 20, 2.0, 0.10)
    assert (r["vinti_netti"], r["pari"], r["persi_netti"]) == (0, 20, 0)
    assert r["differenza_media"] > 0 and not r["fascia_sopra_zero"] and not r["regge"] and not r["allarme"]
    assert r["giudizio"] == "incerto"
    identico = ripetizioni.giudica([0.0] * 20, [0.0] * 20, 2.0, 0.10)
    assert identico["pari"] == 20 and not identico["regge"]        # la fascia è lo zero: né «sopra» né «sotto»
    assert identico["giudizio"] == "incerto"


@pytest.mark.parametrize("totale", [10, 20, 30, 40, 50, 70, 90])
def test_l_allarme_scatta_solo_oltre_la_quota(totale):
    """Un decimo giusto di persi netti non «supera» il 10 %, anche quando 0,1 × totale non è tondo in virgola
    mobile; uno in più sì. E con l'allarme la ripetizione non regge, qualunque sia la fascia."""
    decimo = round(0.1 * totale)
    al_bordo = ripetizioni.giudica([2.0] * (totale - decimo) + [-2.0] * decimo, [1.0] * totale, 2.0, 0.10)
    assert al_bordo["persi_netti"] == decimo and not al_bordo["allarme"] and al_bordo["regge"]
    oltre = ripetizioni.giudica([2.0] * (totale - decimo - 1) + [-2.0] * (decimo + 1), [1.0] * totale, 2.0, 0.10)
    assert oltre["allarme"] and oltre["fascia_sopra_zero"] and not oltre["regge"]


def test_il_percento_c_e_solo_se_ha_senso():
    """In percento del piano di oggi. Se la base manca o non è positiva (un margine in perdita) non si inventa."""
    assert ripetizioni.giudica([1.0, 2.0], [0.5, 0.5], 2.0, 0.10, base=30.0)["differenza_media_percento"] == pytest.approx(5.0)
    for base in (None, 0.0, -500.0):
        r = ripetizioni.giudica([1.0, 2.0], [0.5, 0.5], 2.0, 0.10, base=base)
        assert r["differenza_media_percento"] is None
        assert "in percento non disponibile" in ripetizioni.frase_netti(r, "mesi", "token")


def test_casi_al_bordo_dei_mesi():
    uno = ripetizioni.giudica([1.5], [0.4], 2.0, 0.10)
    assert uno["vinti_netti"] == 1 and uno["fascia"] is None and not uno["regge"]         # con un mese solo non si giudica
    assert uno["giudizio"] == "incerto"
    assert "non calcolabile" in ripetizioni.frase_netti(uno)
    nessuno = ripetizioni.giudica([], [], 2.0, 0.10)
    assert nessuno["totale"] == 0 and not nessuno["regge"] and not nessuno["allarme"]
    sotto = ripetizioni.giudica([-1.0, -1.2, -0.8], [2.0] * 3, 2.0, 0.10)                 # peggio, ma mai oltre il rumore
    assert sotto["pari"] == 3 and sotto["fascia_sotto_zero"] and not sotto["regge"] and not sotto["allarme"]
    assert sotto["giudizio"] == "sfavorevole"                      # tutta la fascia sotto zero è un risultato, non un dubbio
    with pytest.raises(ValueError, match="uno per ripetizione"):
        ripetizioni.giudica([1.0, 2.0], [0.5], 2.0, 0.10)
