"""Il contratto fra ftrun e fleettwin: `ftrun/richiede.py`.

Prima questi controlli erano nove, sparsi fra `adattatore.py`, `formato_b.py` e `scheda.py`,
e ognuno nominava il ramo di git in cui quella cosa era arrivata. Adesso stanno in un elenco
solo, controllato una volta all'import di `ftrun.adattatore`.
"""

import pytest

def test_questo_fleettwin_soddisfa_tutto_quello_che_chiediamo():
    """Se questo cade, ftrun e fleettwin si sono disallineati: l'elenco dice su cosa."""
    from ftrun.richiede import mancanti
    assert mancanti() == []


def test_il_contratto_si_accorge_di_quello_che_manca(monkeypatch):
    """La prova che il controllo controlla davvero. Invece di mutilare `fleettwin` — che
    rompe a catena gli import e dice poco — gli do' richieste finte e guardo cosa riporta:
    una funzione che non c'e', un parametro che non c'e', un campo che non c'e'."""
    from ftrun import richiede

    monkeypatch.setattr(richiede, "RICHIESTE", (
        ("fleettwin.world", "funzione_inventata", None,
         "una cosa che non esiste", "mondo.inventato"),
        ("fleettwin.world_model", "load_world_model", "parametro_inventato",
         "un'altra cosa che non esiste", "mondo.giornate.inventato"),
    ))
    monkeypatch.setattr(richiede, "CAMPI", (
        ("fleettwin.config", "OpsConfig", "campo_inventato",
         "una terza cosa", "operatore.inventato"),
    ))
    monkeypatch.setattr(richiede, "VALORI", ())

    fuori = richiede.mancanti()
    assert len(fuori) == 3
    assert any("funzione_inventata" in x and "mondo.inventato" in x for x in fuori)
    assert any("`parametro_inventato`" in x for x in fuori)
    assert any("campo_inventato" in x and "operatore.inventato" in x for x in fuori)
    # e il messaggio dice cosa fare, non solo cosa manca
    with pytest.raises(RuntimeError, match="troppo vecchio") as e:
        richiede.controlla()
    assert "pip install" in str(e.value)
    assert "ftrun/richiede.py" in str(e.value)


def test_il_contratto_si_accorge_di_un_valore_non_accettato(monkeypatch):
    """`relocation_target=2` e' il caso difficile: il campo c'e' da prima delle zone bonus,
    quello che puo' mancare e' il VALORE. Un controllo sui soli nomi non lo prenderebbe."""
    from ftrun import richiede

    monkeypatch.setattr(richiede, "RICHIESTE", ())
    monkeypatch.setattr(richiede, "CAMPI", ())
    monkeypatch.setattr(richiede, "VALORI", (
        ("fleettwin.config", "Policy", "relocation_target", 99,
         "spostare in un posto che non esiste", "candidati.inventato"),
    ))
    fuori = richiede.mancanti()
    assert len(fuori) == 1 and "relocation_target=99" in fuori[0]


def test_il_contratto_non_nomina_rami_di_git():
    """Il motivo per cui esiste: i messaggi vecchi dicevano 'ramo feat/tetto-spostamenti',
    che a un anno di distanza non aiuta nessuno."""
    from ftrun import richiede

    testo = "".join(str(r) for r in richiede.RICHIESTE + richiede.CAMPI + richiede.VALORI)
    assert "feat/" not in testo
    assert "in main dal" not in testo
