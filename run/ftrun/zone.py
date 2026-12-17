"""Le zone di Milano, trovate dai flussi veri invece che disegnate a mano.

PERCHE'. Le zone che usiamo oggi sono le zone bonus del contratto: un disegno. Il Modello citta' pero'
sa, per ogni esagono, DOVE VANNO le corse che partono da li' (`od`, fasce orarie x esagoni x esagoni): e'
un grafo di flussi, e dentro c'e' come si muove davvero la citta'. Trovarci le comunita' da' insiemi
di esagoni fra cui la gente si sposta, ricavati dai dati.

A COSA SERVE. Alla Ricerca layout. Il 14/12 sei ricerche su sei hanno perso contro `netta` perche'
muovono UN VEICOLO PER VOLTA e non escono mai dall'intorno del punto di partenza. Con le zone si
muovono gruppi: e' la "mossa piu' grande" che manca. E si vedono sulla mappa, il che non guasta.

DUE TRAPPOLE, tutte e due misurate e non ragionate.

  1. SUL GRAFO INTERO LE ZONE NON CI SONO. Il 52% delle coppie di esagoni ha un flusso: tutti vanno
     un po' dappertutto, e Louvain restituisce tre blocchi uguali con modularita' 0,222, cioe' niente.
     Le zone compaiono solo tenendo i flussi FORTI e buttando la coda.

  2. MA LA MODULARITA' SALE SEMPRE QUANDO SI DIRADA, anche su un grafo senza nessuna struttura: meno
     archi, comunita' piu' pulite, per costruzione. Quindi la soglia NON si sceglie massimizzando la
     modularita' - sarebbe la stessa trappola delle otto giornate imparate a memoria. Si confronta
     con un grafo FINTO: stessi nodi, stessi gradi, archi rimescolati. Misurato sul v0.7:

         soglia    archi   zone    vera    finta            scarto
          50%       6123     4     0,310   0,061 ±0,002     0,248
          18%       2327     4     0,421   0,122 ±0,005     0,299
           8%       1103     6     0,504   0,201 ±0,005     0,303   <- il migliore
           5%        613     7     0,550   0,292 ±0,009     0,258

     Il vero stacca il finto di 0,30 con una dispersione di 0,005: le zone sono della citta', non del
     diradare. Si tiene la soglia dove lo SCARTO e' massimo, non dove lo e' la modularita'.

Uso:
    python -m ftrun.zone --modello ~/FleetTwin_dati/modello-citta/days/anno_base.npz
    python -m ftrun.zone --controlla      # rifa' il confronto col grafo finto e stampa la tabella
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

MODELLO = Path("~/FleetTwin_dati/modello-citta/days/anno_base.npz")
SOGLIA_PREDEFINITA = 0.92     # si tengono gli archi sopra questo quantile: l'8% piu' forte
FORMATO_ZONE = 1


def _grafo(modello: Path):
    """Il grafo non orientato dei flussi fra esagoni dentro l'area di servizio."""
    import networkx as nx
    with np.load(Path(modello).expanduser(), allow_pickle=False) as z:
        celle = [str(c) for c in z["cells"]]
        od = z["od"].astype(float).sum(axis=0)       # somma sulle fasce orarie
        dentro = z["service_area"].astype(bool)
    S = od + od.T                                     # andata e ritorno sono lo stesso legame
    idx = np.flatnonzero(dentro)
    G = nx.Graph()
    G.add_nodes_from(int(i) for i in idx)
    for a, i in enumerate(idx):
        for j in idx[a + 1:]:
            if S[i, j] > 0:
                G.add_edge(int(i), int(j), weight=float(S[i, j]))
    return G, celle, dentro


def _dirada(G, quantile: float):
    import networkx as nx
    pesi = [d["weight"] for *_, d in G.edges(data=True)]
    s = float(np.quantile(pesi, quantile))
    H = nx.Graph()
    H.add_nodes_from(G.nodes)
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if d["weight"] >= s)
    return H


def da_grafo(G, quantile: float = SOGLIA_PREDEFINITA, seme: int = 0) -> tuple:
    """Le comunita' di un grafo pesato qualunque, diradato al quantile dato. Separata da `zone` per
    poterla provare senza il Modello citta', che e' privato e non sta nel repository."""
    import networkx as nx
    H = _dirada(G, quantile)
    com = sorted(nx.community.louvain_communities(H, weight="weight", seed=seme), key=len, reverse=True)
    return com, H


def zone(modello: Path = MODELLO, quantile: float = SOGLIA_PREDEFINITA, seme: int = 0) -> dict:
    """h3 -> numero di zona, per gli esagoni dell'area di servizio."""
    import networkx as nx
    G, celle, dentro = _grafo(modello)
    H = _dirada(G, quantile)
    com = sorted(nx.community.louvain_communities(H, weight="weight", seed=seme), key=len, reverse=True)
    mappa = {}
    for n, gruppo in enumerate(com):
        for i in gruppo:
            mappa[celle[i]] = n
    return {"zone": mappa, "quante": len(com),
            "modularita": float(nx.community.modularity(H, com, weight="weight")),
            "archi": H.number_of_edges(), "quantile": quantile, "formato_zone": FORMATO_ZONE}


def controlla(modello: Path = MODELLO, quantili=(0.50, 0.82, 0.92, 0.95), quante_finte: int = 10,
              stampa=print) -> list:
    """Il confronto col grafo finto, che e' l'unica prova che le zone non siano un effetto del diradare."""
    import networkx as nx
    G, _, _ = _grafo(modello)
    righe = []
    stampa(f"{'soglia':>8}{'archi':>8}{'zone':>6}{'vera':>8}{'finta':>16}{'scarto':>9}")
    for q in quantili:
        H = _dirada(G, q)
        if H.number_of_edges() < 50:
            continue
        c = nx.community.louvain_communities(H, weight="weight", seed=0)
        vera = nx.community.modularity(H, c, weight="weight")
        finte = []
        for k in range(quante_finte):
            F = nx.double_edge_swap(H.copy(), nswap=4 * H.number_of_edges(),
                                    max_tries=80 * H.number_of_edges(), seed=k)
            cf = nx.community.louvain_communities(F, weight="weight", seed=0)
            finte.append(nx.community.modularity(F, cf, weight="weight"))
        m, sd = float(np.mean(finte)), float(np.std(finte))
        righe.append({"quantile": q, "archi": H.number_of_edges(), "zone": len(c),
                      "vera": vera, "finta": m, "finta_sd": sd, "scarto": vera - m})
        stampa(f"{int((1 - q) * 100):7}%{H.number_of_edges():8}{len(c):6}{vera:8.3f}"
               f"{m:10.3f} ±{sd:.3f}{vera - m:9.3f}")
    return righe


def scrivi(r: dict, uscita: Path) -> Path:
    uscita = Path(uscita).expanduser()
    uscita.parent.mkdir(parents=True, exist_ok=True)
    with uscita.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h3", "zona"])
        for h3, n in sorted(r["zone"].items(), key=lambda t: (t[1], t[0])):
            w.writerow([h3, n])
    return uscita


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modello", default=str(MODELLO))
    ap.add_argument("--uscita", default="riferimenti/zone.csv")
    ap.add_argument("--quantile", type=float, default=SOGLIA_PREDEFINITA)
    ap.add_argument("--controlla", action="store_true", help="solo il confronto col grafo finto")
    a = ap.parse_args(argv)
    if a.controlla:
        controlla(Path(a.modello))
        return 0
    r = zone(Path(a.modello), a.quantile)
    f = scrivi(r, Path(a.uscita))
    print(f"{r['quante']} zone, modularita' {r['modularita']:.3f} su {r['archi']} archi "
          f"(tenuto il {int((1 - a.quantile) * 100)}% piu' forte) -> {f}")
    print("  il confronto col grafo finto: python -m ftrun.zone --controlla")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
