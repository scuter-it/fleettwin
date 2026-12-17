"""Test della pagina unica: il servizio, il lancio (con comandi finti) e le difese del server."""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from ftrun import lancio as modulo_lancio
from ftrun.lancio import Lancio, LancioRifiutato
from ftrun.linguaggio import MotoreFinto
from ftrun.pagina.__main__ import servi
from ftrun.pagina.servizio import Rifiuto, Servizio, pulito
from ftrun.valutatore_mese import valuta_mese

from . import finti

ESEMPI = Path(__file__).resolve().parent.parent / "esempi"


@pytest.fixture
def base(tmp_path):
    """La Scheda di prova con un Modello città finto: basta al controllo della Scheda."""
    modello = tmp_path / "modello"
    modello.mkdir()
    (modello / "base_giugno.npz").write_bytes(b"")
    d = yaml.safe_load((ESEMPI / "scheda_mese_prova.yaml").read_text())
    d["mondo"]["modello_citta"] = str(modello)
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return p


@pytest.fixture
def archivio(tmp_path):
    a = tmp_path / "archivio"
    valuta_mese(finti.mese(a / "fatto"))
    finti.mese(a / "senza_verdetto")
    return a


def servizio(archivio, base, motore=None, **altro):
    return Servizio(archivio, [base], motore=motore, cartella_lanci=archivio.parent / "lanci", **altro)


# --------------------------------------------------------------------------- il servizio


def test_stato_e_archivio(archivio, base):
    s = servizio(archivio, base)
    st = s.stato()
    assert st["motore"] is None and st["senza_motore"] and st["lancio"] is None
    assert [(b["nome"], b["valida"], b["mese"]) for b in st["basi"]] == [("mese_prova", True, True)]
    assert st["esempi"] and all(set(e) == {"caso", "domanda"} for e in st["esempi"])
    mesi = {m["run"]: m["verdetto"] for m in s.mesi()}
    assert set(mesi) == {"fatto", "senza_verdetto"} and mesi["fatto"] and mesi["senza_verdetto"] is None
    json.dumps(st, allow_nan=False)


def test_rapporto_e_rifiuti(archivio, base):
    s = servizio(archivio, base)
    r = s.rapporto("fatto")
    assert r["verdetto"]["stato"]
    json.dumps(r, allow_nan=False)
    assert pytest.raises(Rifiuto, s.rapporto, "senza_verdetto").value.codice == 422
    for strano in ("non_c_e", "../fatto", "", None, "fatto/stati"):
        assert pytest.raises(Rifiuto, s.rapporto, strano).value.codice == 404


def test_pulito_toglie_i_nan():
    assert pulito({"a": float("nan"), "b": [1.5, float("inf")], 3: "x"}) == {"a": None, "b": [1.5, None], "3": "x"}


def test_bozza_senza_domanda_e_la_base(archivio, base):
    b = servizio(archivio, base).bozza("", "mese_prova")
    assert b["nome"] == "mese_prova" and b["applicate"] == [] and b["mese"] and b["giorni"] == 3
    assert b["in_archivio"] is False and yaml.safe_load(b["yaml"])["nome"] == "mese_prova"


def test_bozza_con_la_domanda_passa_dall_orchestratore(archivio, base):
    motore = MotoreFinto({"mosse": [{"mossa": "tetto_spostamenti_per_turno", "valore": 7},
                                    {"mossa": "manopola_inventata", "valore": 1}], "perche": "lo chiede la domanda"})
    b = servizio(archivio, base, motore).bozza("Sette spostamenti a turno invece di cinque.", "mese_prova")
    assert [(a["mossa"], a["valore"]) for a in b["applicate"]] == [("tetto_spostamenti_per_turno", 7)]
    assert b["scartate"][0]["mossa"] == "manopola_inventata" and b["perche"] == "lo chiede la domanda"
    assert b["nome"] != "mese_prova" and "Sette spostamenti" in motore.chieste[0][1]


def test_il_turno_mostra_anche_il_valore_di_prima(archivio, base):
    """Il turno muove più voci della Scheda insieme: il «prima» lo si legge dal catalogo, non resta vuoto."""
    motore = MotoreFinto({"mosse": [{"mossa": "turno", "valore": "17-23"}], "perche": "x"})
    b = servizio(archivio, base, motore).bozza("Il turno diventa 17-23.", "mese_prova")
    assert [(a["mossa"], a["prima"], a["valore"]) for a in b["applicate"]] == [("turno", "18-22", "17-23")]


def test_il_giudizio_ha_piu_spazio_per_pensare(archivio, base):
    from ftrun.pagina import servizio as modulo

    class Lento(MotoreFinto):
        gettoni, secondi = 8000, 300
        visti = []                                    # di classe: lo vede anche la copia che fa la pagina

        def chiedi(self, sistema, utente):
            Lento.visti.append((self.gettoni, self.secondi))
            return super().chiedi(sistema, utente)

    motore = Lento({"racconto": "Tutto bene.", "risposta": "risponde", "mosse_proposte": []})
    s = servizio(archivio, base, motore)
    s.lettura("fatto", s.rapporto("fatto")["impronta"])
    assert Lento.visti == [(modulo.GETTONI_LETTURA, modulo.SECONDI_LETTURA)]     # la domanda è partita con più spazio
    assert (motore.gettoni, motore.secondi) == (8000, 300)                        # il motore della pagina non cambia


def test_bozza_rifiuti(archivio, base):
    s = servizio(archivio, base)
    assert pytest.raises(Rifiuto, s.bozza, "Una domanda", "mese_prova").value.codice == 503      # senza motore
    assert pytest.raises(Rifiuto, s.bozza, "", "/etc/passwd").value.codice == 400                # non è una base
    assert pytest.raises(Rifiuto, s.bozza, "x" * 1001, "mese_prova").value.codice == 400
    storto = servizio(archivio, base, MotoreFinto(["mi dispiace, non posso"]))
    assert pytest.raises(Rifiuto, storto.bozza, "Una domanda", "mese_prova").value.codice == 502


def test_una_base_non_valida_si_vede_e_non_si_usa(archivio, tmp_path):
    rotta = tmp_path / "rotta.yaml"
    rotta.write_text("nome: rotta\n")
    s = servizio(archivio, rotta)
    assert s.stato()["basi"][0]["valida"] is False and s.stato()["basi"][0]["nota"]
    assert pytest.raises(Rifiuto, s.bozza, "", s.stato()["basi"][0]["nome"]).value.codice == 400


def test_si_lancia_solo_una_bozza_approvata(archivio, base, monkeypatch):
    partiti = []
    monkeypatch.setattr("ftrun.pagina.servizio.Lancio", lambda dati, a, c: partiti.append(dati["nome"]) or FintoLancio(dati["nome"]))
    s = servizio(archivio, base)
    numero = s.bozza("", "mese_prova")["id"]
    assert pytest.raises(Rifiuto, s.lancia, numero, False).value.codice == 400
    assert pytest.raises(Rifiuto, s.lancia, numero, "true").value.codice == 400              # un sì vero, non una scritta
    assert pytest.raises(Rifiuto, s.lancia, "99", True).value.codice == 404
    assert partiti == []
    assert s.lancia(numero, True)["esito"] == "gira" and partiti == ["mese_prova"]
    assert pytest.raises(Rifiuto, s.lancia, numero, True).value.codice == 409                # uno alla volta
    assert s.stato_lancio()["lancio"]["run"] == "mese_prova"


class FintoLancio:
    esito = "gira"

    def __init__(self, nome):
        self.nome = nome

    def stato(self):
        return {"run": self.nome, "esito": self.esito}


def test_chiedi_lega_la_risposta_al_verdetto(archivio, base):
    s = servizio(archivio, base, MotoreFinto({"sostenuta": True, "fatti": ["corse"]}))
    r = s.rapporto("fatto")
    a = s.chiedi("fatto", r["impronta"], "Il gemello fa più corse?")
    assert a["fonte"] == "modello" and [f["nome"] for f in a["fatti"]] == ["corse", "verdetto"]
    assert pytest.raises(Rifiuto, s.chiedi, "fatto", "un'altra impronta", "Il gemello fa più corse?").value.codice == 409
    assert pytest.raises(Rifiuto, s.chiedi, "fatto", r["impronta"], "").value.codice == 400


def test_lettura_dell_orchestratore(archivio, base):
    senza = servizio(archivio, base)
    r = senza.rapporto("fatto")
    assert pytest.raises(Rifiuto, senza.lettura, "fatto", r["impronta"]).value.codice == 503
    motore = MotoreFinto({"racconto": "Il gemello fa più corse.", "risposta": "risponde",
                          "mosse_proposte": [{"mossa": "tetto_spostamenti_per_turno", "valore": 7}], "perche": "per provare"})
    s = servizio(archivio, base, motore)
    l = s.lettura("fatto", r["impronta"])
    # la Scheda del mese finto è ridotta all'osso: la mossa esce fra le proposte o fra le scartate, ma esce
    assert [x["mossa"] for x in l["proposte"] + l["scartate"]] == ["tetto_spostamenti_per_turno"]
    assert l["perche"] == "per provare"
    assert l["risposta"] in ("risponde", "non lo so") and "racconto" not in l          # la prosa non va in pagina
    assert (archivio / "fatto" / "lettura.md").is_file()
    assert s.lettura("fatto", r["impronta"]) == l and len(motore.chieste) == 1          # la seconda volta non richiede


# --------------------------------------------------------------------------- il lancio


def _dati(base, nome="lanciato"):
    d = yaml.safe_load(Path(base).read_text())
    d["nome"] = nome
    return d


def test_lancio_fa_i_due_passi_e_conta_i_giorni(tmp_path, base):
    archivio = tmp_path / "a"
    crea = ("from pathlib import Path; import sys; c = Path(sys.argv[1]) / 'stati'; c.mkdir(parents=True); "
            "[(c / f'giorno_{d:02d}_gemello.npz').write_bytes(b'') for d in (1, 2, 3)]; print('mese fatto')")
    comandi = {"simulazione": [sys.executable, "-c", crea, str(archivio / "lanciato")],
               "valutatore": [sys.executable, "-c", "print('verdetto fatto')"]}
    l = Lancio(_dati(base), archivio, tmp_path / "lanci", comando=comandi.__getitem__)
    l.aspetta(60)
    st = l.stato()
    assert (st["esito"], st["passo"], st["giorni"], st["giorni_fatti"], st["errore"]) == ("finito", "valutatore", 3, 3, "")
    log = (tmp_path / "lanci" / "lanciato.log").read_text()
    assert log.index("== simulazione") < log.index("mese fatto") < log.index("== valutatore") < log.index("verdetto fatto")
    assert yaml.safe_load((tmp_path / "lanci" / "lanciato.yaml").read_text())["nome"] == "lanciato"


def test_lancio_fallito_si_ferma_e_mostra_il_log(tmp_path, base):
    comandi = {"simulazione": [sys.executable, "-c", "import sys; print('memoria finita'); sys.exit(3)"],
               "valutatore": [sys.executable, "-c", "print('non ci arrivo')"]}
    l = Lancio(_dati(base), tmp_path / "a", tmp_path / "lanci", comando=comandi.__getitem__)
    l.aspetta(60)
    st = l.stato()
    assert st["esito"] == "fallito" and st["passo"] == "simulazione" and "memoria finita" in st["errore"]
    assert "non ci arrivo" not in (tmp_path / "lanci" / "lanciato.log").read_text()


def test_lancio_non_sovrascrive_e_vuole_un_mese(tmp_path, base):
    (tmp_path / "a" / "lanciato").mkdir(parents=True)
    with pytest.raises(LancioRifiutato, match="c'è già"):
        Lancio(_dati(base), tmp_path / "a", tmp_path / "lanci")
    senza = _dati(base, "notte")
    del senza["mese"]
    with pytest.raises(LancioRifiutato, match="solo mesi"):
        Lancio(senza, tmp_path / "a", tmp_path / "lanci")


def test_i_comandi_veri_sono_quelli_che_si_lanciano_a_mano(tmp_path, base, monkeypatch):
    lanciati = []

    class Fatto:
        returncode = 0

    monkeypatch.setattr(modulo_lancio.subprocess, "run", lambda comando, **k: lanciati.append(comando) or Fatto())
    l = Lancio(_dati(base), tmp_path / "a", tmp_path / "lanci")
    l.aspetta(60)
    assert lanciati == [[sys.executable, "-m", "ftrun.mese", str(tmp_path / "lanci" / "lanciato.yaml"), "--archivio", str(tmp_path / "a")],
                        [sys.executable, "-m", "ftrun.valutatore_mese", str(tmp_path / "a" / "lanciato")]]


# --------------------------------------------------------------------------- il server


@pytest.fixture
def porta(archivio, base):
    server = servi(servizio(archivio, base), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def _chiedi(porta, strada, corpo=None, intestazioni=None):
    richiesta = urllib.request.Request(f"http://127.0.0.1:{porta}{strada}", headers=intestazioni or {},
                                       data=None if corpo is None else json.dumps(corpo).encode())
    try:
        with urllib.request.urlopen(richiesta, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


DI_CASA = {"Content-Type": "application/json", "X-FleetTwin-Request": "pagina"}


def test_il_server_serve_la_pagina_e_i_dati(porta):
    codice, corpo, intestazioni = _chiedi(porta, "/")
    assert codice == 200 and b"FleetTwin" in corpo
    assert "default-src 'none'" in intestazioni["Content-Security-Policy"] and intestazioni["Cache-Control"] == "no-store"
    for fisso in ("/app.js", "/mentor.css", "/pagina.css", "/assets/scuter-logo.png"):
        assert _chiedi(porta, fisso)[0] == 200
    assert json.loads(_chiedi(porta, "/api/stato")[1])["basi"][0]["nome"] == "mese_prova"
    assert json.loads(_chiedi(porta, "/api/rapporto/fatto")[1])["verdetto"]["stato"]
    codice, corpo, _ = _chiedi(porta, "/api/bozza", {"domanda": "", "base": "mese_prova"}, DI_CASA)
    assert codice == 200 and json.loads(corpo)["nome"] == "mese_prova"


def test_il_server_rifiuta_quello_che_non_e_di_casa(porta):
    assert _chiedi(porta, "/api/stato", intestazioni={"Host": "sito.esempio"})[0] == 403          # DNS rebinding
    assert _chiedi(porta, "/api/rapporto/..%2F..%2Fetc")[0] == 404
    assert _chiedi(porta, "/servizio.py")[0] == 404 and _chiedi(porta, "/api/stato?x=1")[0] == 404
    corpo = {"domanda": "", "base": "mese_prova"}
    assert _chiedi(porta, "/api/bozza", corpo, {"Content-Type": "application/json"})[0] == 403    # senza l'intestazione della pagina
    assert _chiedi(porta, "/api/bozza", corpo, {**DI_CASA, "Origin": "http://sito.esempio"})[0] == 403
    assert _chiedi(porta, "/api/bozza", corpo, {**DI_CASA, "Content-Type": "text/plain"})[0] == 415
    assert _chiedi(porta, "/api/bozza", {**corpo, "file": "/etc/passwd"}, DI_CASA)[0] == 400      # una voce in più
    assert _chiedi(porta, "/api/altro", corpo, DI_CASA)[0] == 404
    assert _chiedi(porta, "/api/lancia", {"id": "1", "approvata": False}, DI_CASA)[0] == 404      # nessuna bozza: niente da lanciare
