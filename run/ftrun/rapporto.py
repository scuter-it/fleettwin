"""Il rapporto di un mese: tutto quello che la pagina mostra, letto dall'Archivio e dal verdetto.

È il ponte fra l'Archivio (formato D) e la pagina. Non calcola niente di suo e non giudica: copia il
verdetto del Valutatore, gli indici, la sezione «dove perde» e le corse giorno per giorno in una forma
sola, che la pagina disegna e su cui `ftrun.fatti` scrive le sue frasi. Non scrive nell'Archivio.

L'idea della pagina viene dalla demo della mentor NVIDIA del 16/12, che però leggeva tre file sintetici
e li giudicava con sei regole sue. Qui il giudizio è uno solo, quello di `ftrun.valutatore_mese`.

TRE COSE CHE IL RAPPORTO GARANTISCE.
1. **Niente indici H3.** Gli esagoni escono con la sigla (`H000`…) e una posizione nel disegno, da 0 a
   100. L'indice H3 dice dov'è l'esagono in città e resta nell'Archivio.
2. **L'impronta.** `impronta` è l'inizio dell'hash di `verdetto.json`: una risposta data su un verdetto
   non vale per un altro, e la pagina lo controlla prima di mostrarla.
3. **Il controllo riservato è marcato.** «Il conto in euro» porta `riservato: true`: la pagina, che gira
   su questa macchina, lo mostra; le frasi per un motore remoto ne tengono solo l'esito.

Uso:  python -m ftrun.rapporto ~/FleetTwin_dati/archivio/<mese>      (stampa il rapporto, non scrive niente)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from . import dove_perde
from .valutatore_mese import _leggi_mese

FORMATO = 1
RISERVATI = ("il conto in euro",)
INDICI_RISERVATI = ("margine_mese",)


class SenzaVerdetto(FileNotFoundError):
    """Il mese c'è ma il Valutatore non è ancora passato."""


def _posizioni(esagoni: list) -> list:
    """Dove disegnare ogni esagono, da 0 a 100 sui due assi, con le proporzioni della città. Senza `h3`
    (o con sigle che non sono indici H3, come nei mesi finti dei test) gli esagoni vanno in fila."""
    try:
        import h3
        punti = [h3.cell_to_latlng(e) for e in esagoni]
    except Exception:
        lato = max(1, math.ceil(math.sqrt(len(esagoni))))
        return [(100.0 * (i % lato + 0.5) / lato, 100.0 * (i // lato + 0.5) / lato) for i in range(len(esagoni))]
    lat0 = sum(p[0] for p in punti) / len(punti)
    xs = [p[1] * math.cos(math.radians(lat0)) for p in punti]
    ys = [p[0] for p in punti]
    ampiezza = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return [(round(50 + 90 * (x - cx) / ampiezza, 2), round(50 - 90 * (y - cy) / ampiezza, 2)) for x, y in zip(xs, ys)]


def _senza_h3(righe: list) -> list:
    return [{k: v for k, v in r.items() if k != "esagono"} for r in righe]


def _dove(dove: dict) -> tuple[dict, list]:
    """La sezione «dove perde» senza indici H3, e la mappa (sigla e posizione di ogni esagono)."""
    if not dove.get("disponibile"):
        return dove, []
    tutti = dove["ambiti"][0]["per_esagono"]
    mappa = [{"sigla": r["sigla"], "x": x, "y": y}
             for r, (x, y) in zip(tutti, _posizioni([r["esagono"] for r in tutti]))]
    ambiti = [{**a, **{k: _senza_h3(a[k]) for k in ("esagoni_peggiori", "esagoni_migliori", "esagono_ora_peggiori",
                                                    "per_esagono", "per_ora")}} for a in dove["ambiti"]]
    return {**dove, "ambiti": ambiti}, mappa


def _numero(riga: dict, colonna: str) -> float | None:
    try:
        return float(riga[colonna])
    except (KeyError, TypeError, ValueError):
        return None


def del_mese(cartella: Path) -> dict:
    cartella = Path(cartella).expanduser()
    f = cartella / "verdetto.json"
    if not f.is_file():
        raise SenzaVerdetto(f"{cartella}: manca verdetto.json. Prima: python -m ftrun.valutatore_mese {cartella}")
    grezzo = f.read_bytes()
    v = json.loads(grezzo)
    info, per, scheda = _leggi_mese(cartella)
    # un verdetto scritto prima del formato 6 non ha la sezione: si ricava qui, senza toccare il file
    dove, mappa = _dove(v.get("dove_perde") or dove_perde.del_mese(cartella, per))

    oggi = {int(r["giorno"]): r for r in per["oggi"]}
    giorni = []
    for r in sorted(per["gemello"], key=lambda r: int(r["giorno"])):
        d = int(r["giorno"])
        g, o = _numero(r, "served"), _numero(oggi.get(d, {}), "served")
        giorni.append({"giorno": d, "data": r.get("data") or None, "piano_scelto": r.get("candidato"),
                       "gemello": g, "oggi": o, "scarto": None if g is None or o is None else g - o})
    scarti = [x["scarto"] for x in giorni if x["scarto"] is not None]
    n = max(1, len(scarti))
    media_g = sum(x["gemello"] for x in giorni if x["scarto"] is not None) / n
    media_o = sum(x["oggi"] for x in giorni if x["scarto"] is not None) / n
    corse = {"gemello": round(media_g, 3), "oggi": round(media_o, 3), "scarto": round(media_g - media_o, 3),
             "percento": round(100 * (media_g - media_o) / media_o, 2) if media_o else None,
             "giorni_meglio": sum(s > 0 for s in scarti), "giorni_pari": sum(s == 0 for s in scarti),
             "giorni_peggio": sum(s < 0 for s in scarti)}

    controlli = [{"controllo": c.get("controllo"), "esito": c.get("esito"), "spiegazione": c.get("spiegazione"),
                  "riservato": str(c.get("controllo", "")).strip().lower() in RISERVATI}
                 for c in v.get("controlli", [])]
    ind = v.get("indici") or {}
    indici = [{**voce, "riservato": voce.get("chiave") in INDICI_RISERVATI} for voce in ind.get("voci", [])]
    try:                                  # le manopole del catalogo, coi nomi che usa l'Orchestratore
        from .orchestratore import valori_di_adesso
        manopole = valori_di_adesso(scheda)
    except Exception:                     # una Scheda vecchia o finta: il rapporto esce lo stesso
        manopole = {}
    return {
        "formato_rapporto": FORMATO, "run": info.get("run"), "tipo": "mese",
        "impronta": hashlib.sha256(grezzo).hexdigest()[:16],
        "formato_verdetto_mese": v.get("formato_verdetto_mese"),
        "verdetto": {"stato": (v.get("verdetto") or {}).get("stato"),
                     "motivi": (v.get("verdetto") or {}).get("motivi", [])},
        "controlli": controlli,
        "limiti_dichiarati": v.get("limiti_dichiarati", []),
        "limiti_della_tappa": info.get("limiti") or [],
        "corse": corse, "giorni": giorni,
        "indici": {"voci": indici, "giorni": ind.get("giorni"), "veicoli": ind.get("veicoli"),
                   "ore_di_turno": ind.get("ore_di_turno")},
        "dove_perde": dove, "mappa": mappa,
        "domanda": scheda.get("domanda"), "manopole": manopole,
        "contesto": {"descrizione": scheda.get("descrizione"), "giorni": info.get("giorni"),
                     "candidati": len(info.get("candidati") or []), "versioni_di_domani": info.get("versioni_di_domani"),
                     "metrica": info.get("metrica"), "prima_data": (info.get("date") or [None])[0],
                     "veicoli": (scheda.get("flotta") or {}).get("veicoli"),
                     "turni": (scheda.get("operatore") or {}).get("turni"),
                     "secondi": info.get("secondi"), "codice": info.get("versioni")},
    }


def incrocio(cartella: Path, sigla: str, ora: int, giorni: list) -> tuple[float, float] | None:
    """Le richieste perse al giorno in un esagono e in un'ora, in media sui `giorni` dati (contati da 1):
    (gemello, oggi). None se il mese non ha il file o se sigla, ora o giorni sono fuori dal file."""
    z = dove_perde.leggi(cartella)
    try:
        posizione = int(sigla[1:])
        if z is None or sigla != dove_perde.sigla(posizione) or not giorni:
            return None
        g, o = z["perse"][[d - 1 for d in giorni], :, ora, posizione].mean(axis=0)
    except (IndexError, ValueError):
        return None
    return float(g), float(o)


def elenco(archivio: Path) -> list:
    """I mesi dell'Archivio, dal più recente: nome, se hanno il verdetto, e il suo stato."""
    fuori = []
    archivio = Path(archivio).expanduser()
    if not archivio.is_dir():
        return fuori
    for cartella in archivio.iterdir():
        if not (cartella / "mese.json").is_file():
            continue
        stato = None
        if (cartella / "verdetto.json").is_file():
            try:
                stato = (json.loads((cartella / "verdetto.json").read_text()).get("verdetto") or {}).get("stato")
            except (ValueError, OSError):
                stato = None
        fuori.append({"run": cartella.name, "verdetto": stato, "quando": (cartella / "mese.json").stat().st_mtime})
    return sorted(fuori, key=lambda r: -r["quando"])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    print(json.dumps(del_mese(Path(argv[0])), indent=1, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
