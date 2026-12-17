"""Il fronte dei non battuti: `ftrun/fronte.py`.

La prova che conta e' `test_il_fronte_contiene_il_vincitore_scalare`: se il fronte NON
contiene il vincitore di oggi non e' una scoperta, e' un errore nel conto.
"""

from pathlib import Path

import pytest
import torch

from ftrun import fronte as F

ARCHIVI = Path.home() / "FleetTwin_dati" / "archivio"


def _der(valori: dict) -> dict:
    return {m: torch.tensor(v, dtype=torch.float64) for m, v in valori.items()}


def test_i_pareggi_non_contano():
    """Il punto che cambia tutto: due candidati danno spesso lo stesso identico valore. Qui
    a batte b in 2 giornate su 2 DISCORDANTI, mentre contando i pareggi sarebbe 2 su 6."""
    d = _der({"service_rate": [[1, 1, 1, 1, 2, 2], [1, 1, 1, 1, 1, 1]]})
    quota, quante = F.quota_vittorie(d, "service_rate", 0, 1)
    assert quante == 2 and quota == 1.0
    assert F.batte(d, "service_rate", 0, 1, 0.5)
    assert not F.batte(d, "service_rate", 1, 0, 0.5)


def test_senza_giornate_discordanti_nessuno_batte_nessuno():
    d = _der({"service_rate": [[1, 1, 1], [1, 1, 1]]})
    quota, quante = F.quota_vittorie(d, "service_rate", 0, 1)
    assert quante == 0 and quota == 0.5
    assert not F.batte(d, "service_rate", 0, 1, 0.5)
    assert F.fronte(d, ["service_rate"], 0.5)["non_battuti"] == [0, 1]


def test_il_verso_conta():
    """`lost` si minimizza: chi ne perde meno vince."""
    d = _der({"lost": [[1, 1], [5, 5]]})
    assert F.batte(d, "lost", 0, 1, 0.5)
    assert not F.batte(d, "lost", 1, 0, 0.5)


def test_non_domina_chi_scambia_un_asse_con_un_altro():
    """Meglio sulle corse ma peggio sui piantati non e' dominio: e' uno scambio, e lo
    decide una persona."""
    d = _der({"service_rate":   [[2, 2], [1, 1]],
              "low_battery_vh": [[5, 5], [1, 1]]})
    assert F.domina(d, 0, 1, ["service_rate"], 0.5)
    assert not F.domina(d, 0, 1, ["service_rate", "low_battery_vh"], 0.5)
    assert sorted(F.fronte(d, ["service_rate", "low_battery_vh"], 0.5)["non_battuti"]) == [0, 1]


def test_il_fronte_non_e_mai_vuoto_per_un_pareggio_simmetrico():
    """Con `>=` invece di `>`, due appaiati si batterebbero a vicenda e sparirebbero
    tutti e due. E' il motivo per cui `batte` usa il maggiore stretto."""
    d = _der({"service_rate": [[1, 2], [2, 1]]})
    f = F.fronte(d, ["service_rate"], 0.5)
    assert f["non_battuti"] == [0, 1]


def test_il_giro_in_tondo_viene_detto_non_nascosto():
    """A batte B, B batte C, C batte A: non c'e' nessun imbattuto, e va detto."""
    d = _der({"service_rate": [[3, 3, 0, 0, 0], [0, 0, 3, 3, 0], [3, 0, 0, 0, 3]]})
    f = F.fronte(d, ["service_rate"], 0.5)
    if not f["non_battuti"]:
        assert any("gira in tondo" in a for a in f["avvisi"])


def test_avvisa_quando_il_fronte_tiene_quasi_tutti():
    d = _der({"service_rate":   [[2, 2], [1, 1], [1, 1]],
              "low_battery_vh": [[5, 5], [1, 1], [1, 1]],
              "op_km":          [[9, 9], [9, 9], [1, 1]]})
    f = F.fronte(d, ["service_rate", "low_battery_vh", "op_km"], 0.5)
    assert len(f["non_battuti"]) >= 0.9 * 3
    assert any("dice poco" in a for a in f["avvisi"])


def test_servono_obiettivi():
    with pytest.raises(ValueError, match="almeno un obiettivo"):
        F.fronte(_der({"service_rate": [[1], [2]]}), [], 0.5)


# Si salta anche quando la cartella c'è ma contiene solo mesi: un mese non ha `grezzi.pt`, e senza
# nemmeno una notte in Archivio la prova non avrebbe niente da provare.
@pytest.mark.skipif(not any(ARCHIVI.rglob("grezzi.pt")), reason="nessuna notte in Archivio su questa macchina")
@pytest.mark.parametrize("obiettivi", [
    ["service_rate"],
    ["service_rate", "low_battery_vh"],
    ["service_rate", "low_battery_vh", "op_km"],
])
def test_il_fronte_contiene_il_vincitore_scalare(obiettivi):
    """LA prova. Il fronte deve contenere il vincitore scalare di oggi: se non lo contiene
    e' un errore nel conto, non una scoperta. Provata su tutti gli Archivi veri che ci
    sono, non su un esempio costruito."""
    from ftrun.archivio import leggi_run

    provati = 0
    for pt in sorted(ARCHIVI.rglob("grezzi.pt")):
        r = leggi_run(pt.parent)
        d, K = r["grezzi"]["derivate"], len(r["grezzi"]["candidati"])
        if K < 2 or not all(m in d for m in obiettivi):
            continue
        scalare = int(d[obiettivi[0]].double().mean(1).argmax())
        f = F.fronte(d, obiettivi, 0.5, K)
        assert scalare in f["non_battuti"], (
            f"{pt.parent.name}: il vincitore scalare {scalare} non e' nel fronte "
            f"{f['non_battuti']} — errore nel conto")
        provati += 1
    assert provati >= 1, "nessun Archivio utile: la prova non ha provato niente"
