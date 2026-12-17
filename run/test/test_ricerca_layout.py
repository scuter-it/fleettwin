"""I vincoli e il generatore della Ricerca layout, senza mondo e senza GPU.

Si prova QUI, su funzioni pure, cio' che su un cluster costerebbe un job: che una disposizione non
ammessa venga scartata col motivo giusto, e che il generatore non ne produca mai una non ammessa. Una
ricerca sfrutta tutto cio' che e' gratis, quindi se il controllo sbaglia, il risultato e' un layout che
mette veicoli dove non puo' metterli e nessuno se ne accorge guardando le corse."""

import numpy as np
import pytest

from ftrun.ricerca_layout import da_muovere, da_regola, valido, varia

FLOTTA = 10


@pytest.fixture
def v():
    ammessi = np.array([True, True, True, False, False])     # gli ultimi due: fuori area o chiusi
    return {"ammessi": ammessi, "domanda": np.array([5.0, 3.0, 2.0, 9.0, 9.0]),
            "rimozione_per_veicolo_giorno": np.zeros(5), "ricavo_per_corsa": 1.0, "unita": "euro", "chiusi": 1}


def test_una_disposizione_buona_passa(v):
    assert valido(np.array([5, 3, 2, 0, 0]), v, FLOTTA) is None


def test_il_totale_deve_tornare(v):
    assert "invece di 10" in valido(np.array([5, 3, 1, 0, 0]), v, FLOTTA)


def test_niente_veicoli_fuori_area_o_in_esagoni_chiusi(v):
    motivo = valido(np.array([4, 3, 2, 1, 0]), v, FLOTTA)
    assert "fuori dall'area di servizio" in motivo


def test_il_tetto_per_esagono_si_fa_rispettare(v):
    assert valido(np.array([8, 1, 1, 0, 0]), v, FLOTTA, massimo_per_esagono=5).startswith("un esagono ne ha 8")
    assert valido(np.array([4, 3, 3, 0, 0]), v, FLOTTA, massimo_per_esagono=5) is None


def test_il_generatore_non_esce_mai_dai_vincoli(v):
    """Mille variazioni di fila: nessuna deve finire fuori area, e la flotta non cambia mai di numero."""
    rng = np.random.default_rng(0)
    q = np.array([5, 3, 2, 0, 0])
    for _ in range(1000):
        q = varia(q, v, rng, mosse=3)
        assert valido(q, v, FLOTTA) is None, q


def test_le_variazioni_cambiano_davvero_qualcosa(v):
    rng = np.random.default_rng(0)
    q = np.array([5, 3, 2, 0, 0])
    assert any(not np.array_equal(varia(q, v, rng, mosse=2), q) for _ in range(20))


def test_da_regola_sta_dentro_i_vincoli_anche_con_pesi_fuori_area(v):
    """La domanda e' alta proprio negli esagoni non ammessi: la regola non deve mandarceli."""
    import torch  # noqa: F401  (la regola non ne ha bisogno: e' qui solo per simmetria con il modulo)
    q = da_regola(v["domanda"], v, FLOTTA)
    assert valido(q, v, FLOTTA) is None
    assert q[3] == 0 and q[4] == 0


def test_da_muovere_conta_i_veicoli_che_mancano_non_quelli_che_avanzano():
    import torch
    ora = torch.tensor([0, 0, 0, 1, 1, 2])                   # 3 esagoni: 3 veicoli nel 0, 2 nel 1, 1 nel 2
    assert da_muovere(np.array([3, 2, 1]), ora, 3) == 0      # gia' li'
    assert da_muovere(np.array([6, 0, 0]), ora, 3) == 3      # tre da portare nel primo
    assert da_muovere(np.array([2, 2, 2]), ora, 3) == 1      # uno solo manca nel terzo
