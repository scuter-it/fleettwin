"""Le Schede dello stesso mese in piu' mondi: cambia il mondo, non l'esperimento."""

from pathlib import Path

import pytest
import yaml

from ftrun.varianti import controlla_identificativi, varianti

# `mese.giorni` e' obbligatorio nel formato C, e serve per sapere quante estrazioni consuma un
# mese: senza, non si puo' dire se due mondi se le scambiano.
BASE = {"nome": "x", "mese": {"giorni": 30, "seme_notte": 500000, "seme_giornata_vera": 5,
                              "versioni_di_domani": 64},
        "candidati": {"layout": ["riferimenti/layout/netta.npz"]}, "obiettivo": {"metrica": "service"}}


def test_cambia_solo_il_mondo():
    """Tutto cio' che non e' il seme deve restare identico: se cambiasse anche una manopola, il
    confronto fra i mondi non direbbe piu' se la differenza viene dal mondo o dalla manopola."""
    v = varianti(BASE, 4, "p")
    for _, d in v:
        assert d["candidati"] == BASE["candidati"]
        assert d["obiettivo"] == BASE["obiettivo"]
        assert d["mese"]["versioni_di_domani"] == 64


def test_i_semi_delle_notti_non_si_sovrappongono():
    """Due mondi che decidessero sulle stesse versioni di domani non sarebbero due mondi."""
    v = varianti(BASE, 8, "p")
    usati = [set(range(d["mese"]["seme_notte"],
                       d["mese"]["seme_notte"] + 30 * d["mese"]["versioni_di_domani"])) for _, d in v]
    for i in range(len(usati)):
        for j in range(i + 1, len(usati)):
            assert not usati[i] & usati[j], f"i mondi {i} e {j} decidono sulle stesse giornate"


def test_nomi_tutti_diversi_e_leggibili():
    assert [n for n, _ in varianti(BASE, 3, "c_cercata")] == ["c_cercata_seme1", "c_cercata_seme2", "c_cercata_seme3"]


def test_il_layout_si_puo_sostituire():
    v = varianti(BASE, 2, "p", layout="riferimenti/layout/cercata_seme1.npz")
    assert all(d["candidati"]["layout"] == ["riferimenti/layout/cercata_seme1.npz"] for _, d in v)
    assert BASE["candidati"]["layout"] == ["riferimenti/layout/netta.npz"], "la Scheda di partenza non si tocca"


def test_un_mondo_solo_non_e_una_misura():
    with pytest.raises(ValueError, match="almeno due mondi"):
        varianti(BASE, 1, "p")


def test_le_schede_scritte_si_rileggono(tmp_path):
    from ftrun.varianti import scrivi
    f = tmp_path / "base.yaml"
    f.write_text(yaml.safe_dump(BASE))
    fatti = scrivi(f, tmp_path / "fuori", 3, "p", stampa=lambda *a: None)
    assert len(fatti) == 3
    # Era `== 1`, cioe' il seme consecutivo: e' la riga che teneva fermo il difetto del 16/12.
    assert yaml.safe_load(fatti[0].read_text())["mese"]["seme_giornata_vera"] == 1000


def test_le_giornate_vere_di_due_mondi_non_si_sovrappongono():
    """Il difetto del 16/12: il Simulatore estrae da `seme_giornata_vera + giorno`, non dal seme del
    mese. Con i semi 1 e 2 due mesi di trenta giorni condividevano 29 giornate su 30."""
    v = varianti(BASE, 8, "p")
    usate = [set(range(d["mese"]["seme_giornata_vera"] + 1,
                       d["mese"]["seme_giornata_vera"] + d["mese"]["giorni"] + 1)) for _, d in v]
    for i in range(len(usate)):
        for j in range(i + 1, len(usate)):
            assert not usate[i] & usate[j], f"i mondi {i} e {j} giocano le stesse giornate"


def test_il_nome_tiene_l_etichetta_e_il_seme_e_distanziato():
    """Il mondo si chiama ancora `_seme3`, cosi' gli Archivi restano leggibili, ma il valore no."""
    v = varianti(BASE, 3, "p")
    assert [n for n, _ in v] == ["p_seme1", "p_seme2", "p_seme3"]
    assert [d["mese"]["seme_giornata_vera"] for _, d in v] == [1000, 2000, 3000]


def test_semi_consecutivi_non_si_scrivono_proprio():
    """La guardia e' il punto: meglio fermarsi che scrivere otto Schede che sembrano indipendenti."""
    consecutivi = [(f"p_seme{i}", {"mese": {"giorni": 30, "versioni_di_domani": 64,
                                            "seme_giornata_vera": i, "seme_notte": i * 100_000}})
                   for i in range(1, 9)]
    with pytest.raises(ValueError, match="29 estrazioni in comune"):
        controlla_identificativi(consecutivi)


def test_una_giornata_vera_non_finisce_fra_le_versioni_notturne():
    """L'altro verso dello stesso errore: le giornate di un mondo dentro le notti di un altro."""
    scontro = [("a", {"mese": {"giorni": 30, "versioni_di_domani": 64,
                               "seme_giornata_vera": 1000, "seme_notte": 500_000}}),
               ("b", {"mese": {"giorni": 30, "versioni_di_domani": 64,
                               "seme_giornata_vera": 500_100, "seme_notte": 900_000}})]
    with pytest.raises(ValueError, match="estrazioni in comune"):
        controlla_identificativi(scontro)


def test_i_mondi_si_possono_chiamare_uno_per_uno():
    """`--semi 1 2 3 4`: i numeri sono NOMI. E' la via che usa `leonardo/semi.sbatch`, che fino al
    16/12 si riscriveva i semi da solo — ed e' li' che il difetto e' vissuto."""
    v = varianti(BASE, None, "p", etichette=[1, 2, 3, 4])
    assert [n for n, _ in v] == ["p_seme1", "p_seme2", "p_seme3", "p_seme4"]
    assert [d["mese"]["seme_giornata_vera"] for _, d in v] == [1000, 2000, 3000, 4000]


def test_la_vecchia_abitudine_dei_semi_distanti_funziona_ancora():
    """Chi scrive `1 101 201 301`, come diceva il commento di `semi.sbatch` fino al 16/12, ottiene i
    mondi con gli stessi nomi di prima: le cartelle vecchie dell'Archivio restano leggibili."""
    v = varianti(BASE, None, "p", etichette=[1, 101, 201, 301])
    assert [n for n, _ in v] == ["p_seme1", "p_seme101", "p_seme201", "p_seme301"]
    assert [d["mese"]["seme_giornata_vera"] for _, d in v] == [1000, 101000, 201000, 301000]


def test_due_mondi_con_lo_stesso_nome_non_si_scrivono():
    """I nomi diventano cartelle dell'Archivio: il secondo cancellerebbe il primo, zitto."""
    with pytest.raises(ValueError, match="stesso nome"):
        varianti(BASE, None, "p", etichette=[1, 2, 2])


