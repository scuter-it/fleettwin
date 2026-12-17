"""L'innesto fra GEPA e l'esame, provato senza rete.

Qui non si misura se GEPA migliora il prompt — quello lo dice il giro vero, che costa ore di
chiamate. Qui si prova che l'innesto REGGE: che il valutatore abbia la forma che GEPA si aspetta,
che il nostro motore sappia fare da modello che riflette, che la guardia sulla riservatezza stia
anche su quella strada (è la più ricca che esca verso un modello), e che un giro intero con budget
minuscolo arrivi in fondo senza rompersi.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import pytest

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from ftrun import esame, evoluzione  # noqa: E402
from ftrun.linguaggio import Motore, MotoreFinto  # noqa: E402
from ftrun.orchestratore import RUOLO_BOZZA, DatoRiservato  # noqa: E402

CASI_VERI = sorted(glob.glob(str(RADICE / "esempi" / "domande" / "*.yaml")))


class MotoreDiProva(Motore):
    """Risponde sempre la stessa cosa, e tiene il conto di quante volte gli hanno chiesto.

    Serve a provare un giro di GEPA: le risposte non si possono preparare in fila, perché l'ordine
    delle chiamate lo decide GEPA e cambia con il budget.
    """

    nome = "di prova"

    def __init__(self, mosse=None, prompt_nuovo="Istruzioni riscritte.", remoto=False):
        self.mosse = mosse if mosse is not None else []
        self.prompt_nuovo = prompt_nuovo
        self.remoto = remoto
        self.blocchi = 0
        self.testi = 0
        self.visto = []

    def chiedi(self, sistema, utente):
        self.blocchi += 1
        self.visto.append(utente)
        return {"mosse": list(self.mosse), "perche": "motore di prova"}

    def chiedi_testo(self, sistema, utente):
        self.testi += 1
        self.visto.append(utente)
        return f"Ecco le istruzioni nuove:\n```\n{self.prompt_nuovo}\n```"


@pytest.fixture
def treno():
    return esame.leggi_casi(CASI_VERI, "treno")


def test_il_valutatore_ha_la_forma_che_vuole_gepa(treno):
    """GEPA chiama `(candidato, caso)` e si aspetta `(punteggio, diagnostica)`."""
    valuta = evoluzione.valutatore(MotoreDiProva())
    punteggio, diagnostica = valuta(RUOLO_BOZZA, treno[0])
    assert isinstance(punteggio, float) and 0.0 <= punteggio <= 1.0
    assert diagnostica["caso"] == treno[0].nome
    assert "stadio" in diagnostica and "domanda" in diagnostica




def test_chi_riflette_riceve_testo_e_torna_testo():
    motore = MotoreDiProva(prompt_nuovo="Muovi solo quello che la domanda chiede.")
    riflette = evoluzione.riflettore(motore)
    fuori = riflette("Il prompt di adesso è questo, miglioralo.")
    assert "Muovi solo quello" in fuori
    assert motore.testi == 1 and motore.blocchi == 0, "a chi riflette si chiede prosa, non dati"


def test_chi_riflette_capisce_anche_la_lista_di_messaggi():
    motore = MotoreDiProva()
    riflette = evoluzione.riflettore(motore)
    riflette([{"role": "system", "content": "sei un ingegnere"},
              {"role": "user", "content": "migliora questo"}])
    assert "migliora questo" in motore.visto[0]


def test_la_guardia_sta_anche_sulla_strada_della_riflessione():
    """È la strada per cui esce di più: se la diagnostica porta un importo, non si parte."""
    riflette = evoluzione.riflettore(MotoreDiProva(remoto=True))
    with pytest.raises(DatoRiservato):
        riflette("la diagnostica dice: margine_mese_eur 1234")


def test_con_motore_in_casa_la_guardia_lascia_passare():
    riflette = evoluzione.riflettore(MotoreDiProva(remoto=False))
    assert riflette("margine_mese_eur 1234"), "in casa non esce niente: non c'è niente da fermare"


def test_il_confronto_dice_di_non_tenere_un_prompt_che_rompe(treno):
    """Il numero che conta non è la media: è quanti casi si rompono."""
    buono = MotoreDiProva(mosse=[{"mossa": "turno", "valore": "17-23"}])
    c = evoluzione.confronta("prompt di prima", "prompt di dopo", treno[:2], buono)
    assert c["rotti"] == [] and c["vinti"] == []
    assert not c["si_tiene"], "senza guadagni non si tiene nemmeno se non rompe niente"


def test_un_giro_intero_di_gepa_arriva_in_fondo(treno, tmp_path):
    """La prova di fumo: budget minuscolo, motori finti, ma l'API di GEPA è quella vera."""
    pytest.importorskip("gepa")
    motore = MotoreDiProva(mosse=[{"mossa": "turno", "valore": "17-23"}])
    scelto, risultato = evoluzione.evolvi(treno[:2], treno[:2], motore, budget=6, minibatch=1,
                                          uscita=tmp_path / "giro")
    assert isinstance(scelto, str) and scelto.strip()
    assert motore.blocchi >= 2, "GEPA deve aver fatto valutare almeno i casi del treno"
    assert risultato is not None


def test_chi_traduce_e_chi_riflette_possono_essere_due_modelli_diversi(treno, tmp_path):
    """Il modello che riflette fa il lavoro difficile: deve poter essere il più bravo della stanza."""
    pytest.importorskip("gepa")
    traduce = MotoreDiProva(mosse=[{"mossa": "turno", "valore": "17-23"}])
    riflette = MotoreDiProva(prompt_nuovo="Istruzioni riscritte da chi ne sa di più.")
    evoluzione.evolvi(treno[:2], treno[:2], traduce, budget=6, minibatch=1,
                      uscita=tmp_path / "giro", motore_riflessione=riflette)
    assert traduce.blocchi >= 2, "chi traduce deve aver valutato i casi"
    assert traduce.testi == 0, "chi traduce non deve essere stato chiamato a riflettere"
    assert riflette.testi >= 1, "chi riflette deve aver scritto almeno una riscrittura"
    assert riflette.blocchi == 0, "chi riflette non deve essere stato chiamato a tradurre"


def test_senza_secondo_motore_riflette_quello_che_traduce(treno, tmp_path):
    pytest.importorskip("gepa")
    uno = MotoreDiProva(mosse=[{"mossa": "turno", "valore": "17-23"}])
    evoluzione.evolvi(treno[:2], treno[:2], uno, budget=6, minibatch=1, uscita=tmp_path / "giro")
    assert uno.blocchi >= 2 and uno.testi >= 1, "da solo fa tutti e due i mestieri"
