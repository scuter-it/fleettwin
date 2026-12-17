"""Test dell'Orchestratore. Girano senza rete e senza chiave: il motore è finto.

Quello che questi test tengono fermo:
  - ogni mossa del catalogo punta a una voce vera della Scheda (se qualcuno rinomina una chiave
    del formato C, qui si rompe prima che si rompa una demo);
  - quello che il modello si inventa non entra nel file: finisce fra le scartate;
  - con un motore fuori da questa macchina gli importi non partono;
  - stessa risposta del modello, stesso file, byte per byte.
"""

import copy
import json
from pathlib import Path

import pytest
import yaml

from ftrun import orchestratore as orc
from ftrun.linguaggio import MotoreFinto, RispostaNonValida
from ftrun.scheda import leggi

ESEMPI = Path(__file__).resolve().parents[1] / "esempi"


class MotoreRemotoFinto(MotoreFinto):
    """Come il finto, ma dichiara di essere fuori da questa macchina."""
    nome = "finto remoto"
    remoto = True


def _valore_di_prova(m: orc.Mossa):
    if m.insieme:
        return next(iter(m.insieme))
    if m.tipo == "scelta":
        return m.valori[0]
    if m.tipo == "ore_o_mai":
        return 168
    return int(m.minimo) if m.tipo == "intero" else float(m.minimo)


@pytest.fixture
def modello_finto(tmp_path):
    """Una cartella del Modello città con il solo file di scenario: basta al controllo della Scheda."""
    cartella = tmp_path / "modello"
    cartella.mkdir()
    (cartella / "base_giugno.npz").write_bytes(b"")
    return str(cartella)


@pytest.fixture
def base(tmp_path, modello_finto):
    d = yaml.safe_load((ESEMPI / "scheda_mese_prova.yaml").read_text())
    d["mondo"]["modello_citta"] = modello_finto
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return p


# --------------------------------------------------------------------------- il catalogo


def test_ogni_mossa_punta_a_una_voce_vera(base):
    """Applicata una per una, ogni mossa atterra dove dice di atterrare."""
    partenza = yaml.safe_load(base.read_text())
    for nome, m in orc.MOSSE.items():
        d = copy.deepcopy(partenza)
        valore = _valore_di_prova(m)
        applicate, scartate = orc.applica(d, [{"mossa": nome, "valore": valore}])
        assert not scartate, f"{nome}: {scartate}"
        assert len(applicate) == 1
        if m.insieme:
            for percorso, atteso in m.insieme[valore].items():
                assert orc._prendi(d, percorso) == atteso, f"{nome} → {percorso}"
        else:
            assert orc._prendi(d, m.percorso) == valore, f"{nome} → {m.percorso}"


def test_le_schede_mosse_restano_valide(base, modello_finto):
    """Dopo ogni mossa la Scheda passa ancora il controllo del formato C."""
    partenza = yaml.safe_load(base.read_text())
    for nome, m in orc.MOSSE.items():
        if nome == "mese_simulato":
            continue                     # chiede un file dei giorni vero (asse day_dates): è il test della catena
        d = copy.deepcopy(partenza)
        orc.applica(d, [{"mossa": nome, "valore": _valore_di_prova(m)}])
        p = base.with_name(f"mossa_{nome}.yaml")
        p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
        leggi(p, modello_finto)




# --------------------------------------------------------------------------- la bozza


def test_bozza_applica_le_mosse_e_resta_valida(base, modello_finto, tmp_path):
    motore = MotoreFinto({"mosse": [{"mossa": "tetto_spostamenti_per_turno", "valore": 7},
                                    {"mossa": "ore_fermo_per_spostamento", "valore": 168},
                                    {"mossa": "destinazione_spostamento", "valore": "zone_bonus"}],
                          "perche": "la domanda chiede più spostamenti di notte"})
    b = orc.bozza("e se di notte spostassimo di più?", base, motore)
    assert not b.scartate
    assert len(b.applicate) == 3
    piano = b.dati["candidati"]["piano_di_oggi"]
    assert piano["spostamenti_massimi_per_turno"] == 7
    assert piano["ore_fermo_per_spostamento"] == 168
    assert piano["destinazione_spostamento"] == "zone_bonus"
    assert b.nome != "mese_prova" and b.nome.startswith("mese_prova_")
    f = orc.scrivi_bozza(b, tmp_path / "bozza.yaml", "e se di notte spostassimo di più?", motore)
    testo = f.read_text()
    assert testo.startswith("# BOZZA — da approvare a mano")
    assert "e se di notte spostassimo di più?" in testo
    leggi(f, modello_finto)                      # la bozza è una Scheda valida


def test_quello_che_il_modello_si_inventa_non_entra(base, tmp_path, modello_finto):
    motore = MotoreFinto({"mosse": [
        {"mossa": "aumenta_i_ricavi", "valore": 3},                      # manopola che non esiste
        {"mossa": "veicoli", "valore": 4000},                            # fuori dominio
        {"mossa": "destinazione_spostamento", "valore": "periferia"},    # valore inventato
        {"mossa": "giorni_del_mese", "valore": 7.5},                     # non intero
        {"mossa": "veicoli", "valore": 150},                             # questa sì
    ], "perche": "prova"})
    b = orc.bozza("domanda qualunque", base, motore)
    assert [a["mossa"] for a in b.applicate] == ["veicoli"]
    assert b.dati["flotta"]["veicoli"] == 150
    motivi = {s["mossa"]: s["motivo"] for s in b.scartate}
    assert "aumenta_i_ricavi" in motivi and "inventata" in motivi["aumenta_i_ricavi"]
    assert "fuori dominio" in motivi["veicoli"]
    assert "non è" in motivi["destinazione_spostamento"]
    assert "intero" in motivi["giorni_del_mese"]
    f = orc.scrivi_bozza(b, tmp_path / "bozza.yaml", "domanda qualunque", motore)
    assert "SCARTATA: aumenta_i_ricavi" in f.read_text()
    leggi(f, modello_finto)


def test_mossa_su_un_blocco_che_non_c_e(tmp_path, modello_finto):
    """Una mossa sul mese, su una Scheda che non è un mese, si scarta: non si inventa il blocco."""
    d = yaml.safe_load((ESEMPI / "scheda_prova.yaml").read_text())
    d["mondo"]["modello_citta"] = modello_finto
    p = tmp_path / "giornate.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    motore = MotoreFinto({"mosse": [{"mossa": "giorni_del_mese", "valore": 30}], "perche": "x"})
    b = orc.bozza("facciamo un mese", p, motore)
    assert not b.applicate
    assert "non ha il blocco «mese»" in b.scartate[0]["motivo"]


def test_risposta_che_non_e_json(base):
    motore = MotoreFinto(["mi dispiace, non posso aiutarti con questo"])
    with pytest.raises(RispostaNonValida):
        orc.bozza("domanda", base, motore)


def test_bozza_sempre_uguale_a_se_stessa(base, tmp_path):
    risposta = {"mosse": [{"mossa": "versioni_di_domani", "valore": 64}], "perche": "più versioni"}
    scritti = []
    for i in (1, 2):
        motore = MotoreFinto(copy.deepcopy(risposta))
        b = orc.bozza("quante versioni?", base, motore)
        scritti.append(orc.scrivi_bozza(b, tmp_path / f"b{i}.yaml", "quante versioni?", motore).read_text())
    assert scritti[0] == scritti[1]


# --------------------------------------------------------------------------- la riservatezza


@pytest.fixture
def run_finito(tmp_path, base):
    """Una cartella d'Archivio con verdetto e Scheda, come la lascia il Valutatore del mese."""
    cartella = tmp_path / "archivio" / "mese_prova"
    cartella.mkdir(parents=True)
    (cartella / "scheda.yaml").write_text(base.read_text())
    (cartella / "verdetto.json").write_text(json.dumps({
        "formato_verdetto_mese": 2,
        "run": "mese_prova",
        "verdetto": {"stato": "ok", "motivi": ["nessun controllo fallito"]},
        "limiti_dichiarati": [{"controllo": "la batteria non deriva",
                               "spiegazione": "passi con batteria bassa da 200 a 400 al giorno"}],
        "controlli": [
            {"controllo": "la flotta non collassa", "esito": "attenzione",
             "misura": {"fine_su_inizio": {"gemello": {"esagoni_occupati": 0.88}}},
             "spiegazione": "esagoni occupati 80 → 70"},
            {"controllo": "differenza sul mese", "esito": "ok", "misura": {"corse_al_giorno": 33.0},
             "spiegazione": "gemello 33,0 corse al giorno contro 30,0 del piano di oggi"},
            {"controllo": "il conto in euro", "esito": "ok",
             "misura": {"margine_mese_eur": -1234.0, "ricavo_per_corsa_eur": 1.50},
             "spiegazione": "margine del mese −1.234 € con 1,50 € netti per corsa"},
        ],
    }, ensure_ascii=False))
    return cartella


def test_la_sintesi_riservata_non_porta_gli_importi(run_finito):
    s = orc.sintesi_del_run(run_finito, riservato=True)
    testo = json.dumps(s, ensure_ascii=False)
    assert "1234" not in testo and "1,50" not in testo and "€" not in testo
    eco = [c for c in s["controlli"] if c["controllo"] == "il conto in euro"][0]
    assert eco["esito"] == "ok"                      # l'esito resta: è il numero che non esce
    assert eco["misura"] is None


def test_la_sintesi_in_casa_porta_tutto(run_finito):
    s = orc.sintesi_del_run(run_finito, riservato=False)
    assert "1234" in json.dumps(s, ensure_ascii=False)


def test_la_guardia_ferma_gli_importi_verso_un_motore_remoto(run_finito):
    remoto = MotoreRemotoFinto({"racconto": "x", "mosse_proposte": []})
    with pytest.raises(orc.DatoRiservato):
        orc.controlla_riservatezza(json.dumps(orc.sintesi_del_run(run_finito, riservato=False)), remoto)
    orc.controlla_riservatezza(json.dumps(orc.sintesi_del_run(run_finito, riservato=False)),
                               MotoreFinto({}))      # in casa non si ferma niente


def test_al_motore_remoto_non_arriva_nessun_importo(run_finito):
    remoto = MotoreRemotoFinto({"racconto": "è andata bene", "mosse_proposte": [], "perche": ""})
    orc.lettura(run_finito, remoto)
    chiesto = "\n".join(s + u for s, u in remoto.chieste)
    assert "1234" not in chiesto and "€" not in chiesto and "1.50" not in chiesto


# --------------------------------------------------------------------------- la lettura


def test_lettura_scrive_il_racconto_e_la_proposta(run_finito):
    motore = MotoreFinto({"racconto": "Il gemello serve due corse al giorno più del piano di oggi.",
                          "mosse_proposte": [{"mossa": "peso_batteria", "valore": 0.1},
                                             {"mossa": "inventata", "valore": 1}],
                          "perche": "la batteria deriva"})
    l = orc.lettura(run_finito, motore)
    assert l.racconto.startswith("Il gemello serve")
    assert [p["mossa"] for p in l.proposte] == ["peso_batteria"]
    assert l.scartate[0]["mossa"] == "inventata"
    f = orc.scrivi_lettura(l, run_finito, motore)
    testo = f.read_text()
    assert "## Com'è andata" in testo and "peso_batteria" in testo
    assert "Proposte scartate" in testo
    assert yaml.safe_load((run_finito / "scheda.yaml").read_text())["mese"].get("stato_lasciato") is None


def test_lettura_senza_racconto_e_un_errore(run_finito):
    with pytest.raises(RispostaNonValida):
        orc.lettura(run_finito, MotoreFinto({"racconto": "   ", "mosse_proposte": []}))


# --------------------------------------------------------------------------- la domanda viaggia


def test_la_domanda_resta_nella_scheda_anche_dopo_l_archivio(base, tmp_path, modello_finto):
    """L'Archivio riscrive la Scheda con yaml.safe_dump: la domanda dev'essere una voce, non un commento."""
    motore = MotoreFinto({"mosse": [{"mossa": "peso_batteria", "valore": 0.3}], "perche": "x"})
    domanda = "non voglio finire il mese con la flotta scarica"
    b = orc.bozza(domanda, base, motore)
    assert b.dati["domanda"] == domanda
    f = orc.scrivi_bozza(b, tmp_path / "bozza.yaml", domanda, motore)
    leggi(f, modello_finto)                                   # la voce in più non rompe il formato C
    # come fa l'Archivio: rileggi e riscrivi: i commenti si perdono, la voce no
    riscritta = tmp_path / "scheda.yaml"
    riscritta.write_text(yaml.safe_dump(yaml.safe_load(f.read_text()), allow_unicode=True, sort_keys=False))
    assert "#" not in riscritta.read_text()
    assert yaml.safe_load(riscritta.read_text())["domanda"] == domanda


def test_senza_la_domanda_non_si_pronuncia(run_finito):
    """Scheda compilata a mano: il modello può dire quello che vuole, resta «non lo so»."""
    motore = MotoreFinto({"racconto": "tutto bene", "risposta": "risponde", "mosse_proposte": []})
    assert orc.lettura(run_finito, motore).risposta == "non lo so"


def test_con_la_domanda_il_giudizio_vale(run_finito):
    scheda = yaml.safe_load((run_finito / "scheda.yaml").read_text())
    scheda["domanda"] = "e se di notte spostassimo di più?"
    (run_finito / "scheda.yaml").write_text(yaml.safe_dump(scheda, allow_unicode=True, sort_keys=False))
    motore = MotoreFinto({"racconto": "Il run ha cambiato le versioni di domani, non gli spostamenti.",
                          "risposta": "non risponde",
                          "mosse_proposte": [{"mossa": "tetto_spostamenti_per_turno", "valore": 7}],
                          "perche": "la domanda chiedeva gli spostamenti"})
    l = orc.lettura(run_finito, motore)
    assert l.risposta == "non risponde"
    testo = orc.scrivi_lettura(l, run_finito, motore).read_text()
    assert "e se di notte spostassimo di più?" in testo
    assert "NON RISPONDE" in testo


def test_una_quarta_parola_vale_non_lo_so(run_finito):
    scheda = yaml.safe_load((run_finito / "scheda.yaml").read_text())
    scheda["domanda"] = "una domanda qualunque"
    (run_finito / "scheda.yaml").write_text(yaml.safe_dump(scheda, allow_unicode=True, sort_keys=False))
    motore = MotoreFinto({"racconto": "x", "risposta": "assolutamente sì", "mosse_proposte": []})
    assert orc.lettura(run_finito, motore).risposta == "non lo so"
