"""Il motore linguistico davanti a risposte malfatte: nessuna rete, solo risposte finte.

PERCHE' QUESTI TEST. Il 16/12/2026 un modello del catalogo NVIDIA che ragiona ad alta voce ha
risposto con «content» vuoto e tutto il discorso dentro «reasoning_content»: l'esame intero e'
caduto con un errore di tipo, invece di segnare zero a quel caso e tirare avanti. Un metro che si
rompe sul primo caso storto non misura niente, quindi la risposta malfatta dev'essere un errore
nostro, previsto e con scritto dentro il perche'.
"""

from __future__ import annotations

import io
import json

import pytest

from ftrun import linguaggio


def _finta_risposta(messaggio: dict, finish_reason: str = "stop"):
    """Si mette al posto di urlopen e restituisce la risposta che vogliamo noi."""
    corpo = json.dumps({"choices": [{"message": messaggio, "finish_reason": finish_reason}]})

    class Finta(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    return lambda *a, **k: Finta(corpo.encode())


@pytest.fixture
def motore():
    return linguaggio.MotoreHTTP("https://esempio.invalido/v1", "modello/di-prova", "chiave-finta")


def test_risposta_normale(monkeypatch, motore):
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen",
                        _finta_risposta({"content": '{"mosse": []}'}))
    assert motore.chiedi("ruolo", "domanda") == {"mosse": []}


def test_contenuto_vuoto_ma_il_blocco_sta_nel_ragionamento(monkeypatch, motore):
    """Il modello che pensa ad alta voce: la risposta c'e', solo in un altro campo."""
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen", _finta_risposta(
        {"content": None,
         "reasoning_content": 'Ragiono un po\'... ecco: {"mosse": [{"mossa": "veicoli"}]} e basta.'}))
    assert motore.chiedi("ruolo", "domanda") == {"mosse": [{"mossa": "veicoli"}]}


def test_niente_da_nessuna_parte_e_tagliato_per_lunghezza(monkeypatch, motore):
    """Qui non si puo' fare niente, ma l'errore deve dire che cosa cambiare: i gettoni."""
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen",
                        _finta_risposta({"content": None, "reasoning_content": None}, "length"))
    with pytest.raises(linguaggio.RispostaNonValida) as e:
        motore.chiedi("ruolo", "domanda")
    assert "lunghezza" in str(e.value) and "gettoni" in str(e.value)


def test_contenuto_vuoto_senza_spiegazione(monkeypatch, motore):
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen",
                        _finta_risposta({"content": "   "}, "content_filter"))
    with pytest.raises(linguaggio.RispostaNonValida) as e:
        motore.chiedi("ruolo", "domanda")
    assert "content_filter" in str(e.value)


def test_il_blocco_non_e_testo():
    """La porta d'ingresso: quello che non e' testo non e' un blocco di dati."""
    with pytest.raises(linguaggio.RispostaNonValida) as e:
        linguaggio._json_dal_testo(None)
    assert "non è testo" in str(e.value)


def test_i_gettoni_si_alzano_dall_ambiente(monkeypatch):
    monkeypatch.setenv("FTRUN_LLM_URL", "https://esempio.invalido/v1")
    monkeypatch.setenv("FTRUN_LLM_MODELLO", "modello/di-prova")
    monkeypatch.setenv("FTRUN_LLM_GETTONI", "6000")
    monkeypatch.delenv("FTRUN_LLM_CHIAVE", raising=False)
    monkeypatch.delenv("FTRUN_LLM_CHIAVE_FILE", raising=False)
    assert linguaggio.da_ambiente().gettoni == 6000


def test_il_tempo_scaduto_e_un_errore_nostro(monkeypatch, motore):
    """Il tempo scaduto in lettura non passa da URLError: se non lo prendiamo, cade tutto."""
    def scaduto(*a, **k):
        raise TimeoutError("the read operation timed out")
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen", scaduto)
    with pytest.raises(linguaggio.RispostaNonValida) as e:
        motore.chiedi("ruolo", "domanda")
    assert "non ha risposto entro" in str(e.value) and "FTRUN_LLM_SECONDI" in str(e.value)


def test_i_secondi_si_alzano_dall_ambiente(monkeypatch):
    monkeypatch.setenv("FTRUN_LLM_URL", "https://esempio.invalido/v1")
    monkeypatch.setenv("FTRUN_LLM_MODELLO", "modello/di-prova")
    monkeypatch.setenv("FTRUN_LLM_SECONDI", "300")
    monkeypatch.delenv("FTRUN_LLM_CHIAVE", raising=False)
    monkeypatch.delenv("FTRUN_LLM_CHIAVE_FILE", raising=False)
    assert linguaggio.da_ambiente().secondi == 300


def test_lo_schema_ricopiato_non_e_la_risposta(monkeypatch, motore):
    """Chi ragiona ad alta voce ricopia prima il modello vuoto del formato, e la risposta sta sotto.

    Prendendo il primo blocco si prende il fac-simile: è successo il 16/12/2026 su un caso vero,
    e l'esame l'ha segnato come «risposta non valida» quando la risposta c'era.
    """
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen", _finta_risposta({"content": '''
        Devo rispondere nel formato {"mosse": [{"mossa": "<nome>", "valore": <valore>}]}.
        Vediamo: il mese chiesto è agosto e la settimana sono sette giorni.
        {"mosse": [{"mossa": "mese_simulato", "valore": "agosto_2026"},
                   {"mossa": "giorni_del_mese", "valore": 7}], "perche": "agosto, una settimana"}
    '''}))
    fuori = motore.chiedi("ruolo", "domanda")
    assert [m["mossa"] for m in fuori["mosse"]] == ["mese_simulato", "giorni_del_mese"]


def test_fra_due_ripensamenti_vale_l_ultimo(monkeypatch, motore):
    """Il pensiero sta prima, la risposta sta in fondo."""
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen", _finta_risposta({"content": '''
        Forse {"mosse": [{"mossa": "veicoli", "valore": 20}]}... no, aspetta: ne tolgo venti da 100.
        {"mosse": [{"mossa": "veicoli", "valore": 80}], "perche": "100 meno venti"}
    '''}))
    assert motore.chiedi("ruolo", "domanda")["mosse"][0]["valore"] == 80


def test_se_c_e_solo_il_facsimile_l_errore_lo_dice(monkeypatch, motore):
    monkeypatch.setattr(linguaggio.urllib.request, "urlopen", _finta_risposta(
        {"content": 'Rispondo così: {"mosse": [{"mossa": "<nome>", "valore": <valore>}]}'}))
    with pytest.raises(linguaggio.RispostaNonValida) as e:
        motore.chiedi("ruolo", "domanda")
    assert "ricopiato lo schema" in str(e.value)
