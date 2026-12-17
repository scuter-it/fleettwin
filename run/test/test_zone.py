"""Le zone dai flussi: si provano su un grafo costruito apposta, non sul Modello citta'.

Il Modello citta' e' privato e non sta nel repository, quindi un test che ne avesse bisogno si
salterebbe sempre e non proverebbe niente. Qui il grafo e' finto ma con una struttura NOTA: se il
procedimento la ritrova, ritrova anche quella vera."""

import numpy as np
import pytest

nx = pytest.importorskip("networkx")

from ftrun.zone import _dirada, da_grafo


def _due_gruppi(n=20, forte=100.0, debole=40.0, seme=0):
    """Due gruppi fitti, legati fra loro solo da archi deboli: la struttura che vogliamo ritrovare.

    Gli archi deboli ci sono APPOSTA: sono la coda che nella citta' vera rende il grafo molto denso e
    nasconde le zone. Il peso 40 non e' a caso: e' tarato perche' il grafo intero dia una modularita' bassa,
    cioe' il regime di una citta' vera. Con archi deboli a 1, come li avevo scritti la prima volta,
    Louvain trova le comunita' anche senza diradare e il test proverebbe un caso che non esiste."""
    rng = np.random.default_rng(seme)
    G = nx.Graph()
    for g in (0, 1):
        for i in range(n):
            for j in range(i + 1, n):
                G.add_edge(g * n + i, g * n + j, weight=forte * (1 + 0.1 * rng.random()))
    for i in range(n):
        for j in range(n):
            G.add_edge(i, n + j, weight=debole * (1 + 0.1 * rng.random()))
    return G


def test_sul_grafo_intero_le_zone_non_si_vedono():
    """E' il caso vero: con tutti gli archi deboli dentro, le due comunita' si confondono."""
    G = _due_gruppi()
    com, H = da_grafo(G, quantile=0.0)
    assert nx.community.modularity(H, com, weight="weight") < 0.3


def test_diradando_le_zone_tornano_fuori():
    G = _due_gruppi()
    com, H = da_grafo(G, quantile=0.5)
    assert len(com) == 2
    assert sorted(len(c) for c in com) == [20, 20]
    assert nx.community.modularity(H, com, weight="weight") > 0.4


def test_il_diradamento_tiene_i_nodi_e_toglie_solo_archi():
    G = _due_gruppi()
    H = _dirada(G, 0.9)
    assert H.number_of_nodes() == G.number_of_nodes(), "un esagono senza flussi forti resta un esagono"
    assert H.number_of_edges() < G.number_of_edges()


def test_su_un_grafo_senza_struttura_il_diradamento_non_la_inventa():
    """La prova che conta: la modularita' sale diradando anche quando non c'e' niente da trovare.
    Per questo la soglia non si sceglie massimizzando la modularita' ma confrontando col finto."""
    rng = np.random.default_rng(1)
    G = nx.Graph()
    for i in range(40):
        for j in range(i + 1, 40):
            G.add_edge(i, j, weight=float(rng.random()))
    _, H0 = da_grafo(G, quantile=0.0)
    com9, H9 = da_grafo(G, quantile=0.9)
    com0, _ = da_grafo(G, quantile=0.0)
    m0 = nx.community.modularity(H0, com0, weight="weight")
    m9 = nx.community.modularity(H9, com9, weight="weight")
    assert m9 > m0, "se questo non vale, il confronto col grafo finto non servirebbe"


def test_stesso_seme_stesse_zone():
    G = _due_gruppi()
    a, _ = da_grafo(G, 0.5, seme=3)
    b, _ = da_grafo(G, 0.5, seme=3)
    assert [sorted(c) for c in a] == [sorted(c) for c in b]
