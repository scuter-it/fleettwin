"""L'esame dell'Orchestratore: quante domande vere diventano le mosse giuste.

A COSA SERVE. L'Orchestratore traduce la domanda di un manager di flotta in mosse sul catalogo, e
finora non sapevamo quanto spesso ci azzecca: l'avevamo provato a mano, su una domanda per volta.
L'esame risponde a quella domanda con un numero, su una serie di casi scritti da noi. Serve adesso
per sapere dove siamo, e servirà dopo come metro per decidere se vale la pena far evolvere il
`RUOLO_BOZZA` con GEPA: senza questa misura, un'ottimizzazione non si sa nemmeno se ha migliorato.

COM'E' FATTO UN CASO. Tre righe: la Scheda approvata da cui si parte, la domanda in italiano, e le
mosse che ci aspettiamo. **La Scheda d'oro non si scrive a mano**: si ricava applicando le mosse
attese alla base, con lo stesso `applica` che usa l'Orchestratore. E' la differenza che rende
sostenibile la serie dei casi — scrivere un caso costa tre righe, non una Scheda intera — e vale
perche' l'Orchestratore parte sempre da una Scheda che gira e muove una manopola per volta.

Se le mosse attese di un caso vengono scartate, il caso e' rotto e l'esame si ferma: un metro che
si piega non misura niente.

COME SI DA' IL PUNTEGGIO. Non tutto o niente. Una bozza con la manopola giusta e una di troppo non
vale come una risposta a caso, e il modello che riflette ha bisogno di saperlo. Si guardano le sole
manopole **rilevanti** — quelle che la Scheda d'oro muove, piu' quelle che la bozza ha mosso — e il
punteggio e' la quota di quelle giuste. Quindi: mossa giusta e basta = 1; mossa giusta piu' una di
troppo = 0,5; valore sbagliato sulla manopola giusta = 0; mossa mancata = 0. L'uguaglianza esatta
resta, ma come numero da riportare, non da ottimizzare.

Prima del punteggio ci sono due porte, e una bozza che non le passa vale 0 comunque:
1. la bozza e' una Scheda valida (`ftrun.scheda.leggi`, lo stesso controllo di sempre);
2. l'Adattatore riesce a costruirci i candidati senza lanciare niente (`adattatore.piani`), che e'
   dove si accorge, per esempio, che una soglia obbligatoria sopra 300 per mille rende invalide le
   varianti della griglia.

RISERVATEZZA. La diagnostica che esce di qui e' fatta per essere data in pasto a un modello che
riflette, quindi passa dalla stessa guardia della sintesi: con un motore remoto, se dentro c'e' un
importo non si spedisce niente. Per questo nei casi dell'esame non si mette `metrica: margin`, che
tira dentro l'economia vera.

Uso:

    python -m ftrun.esame esempi/domande/*.yaml --motore finto
    python -m ftrun.esame esempi/domande/*.yaml --partizione treno
    python -m ftrun.esame esempi/domande/*.yaml --ruolo /tmp/prompt_nuovo.txt --json /tmp/pagella.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ftrun import adattatore, linguaggio
from ftrun.orchestratore import (
    RUOLO_BOZZA,
    MOSSE,
    applica,
    catalogo_per_il_motore,
    controlla_riservatezza,
    valori_di_adesso,
)
from ftrun.scheda import SchedaNonValida, leggi

PARTIZIONI = ("treno", "pareto", "collaudo")


class CasoNonValido(ValueError):
    """Il caso dell'esame e' scritto male: si dice quale e perche', e non si misura niente."""


@dataclass
class Caso:
    nome: str
    famiglia: str
    base: Path
    domanda: str
    mosse_attese: list
    partizione: str
    percorso: Path
    nota: str = ""


@dataclass
class Esito:
    caso: str
    punteggio: float
    esatto: bool
    stadio: str
    diagnostica: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# I casi
# --------------------------------------------------------------------------------------------


def leggi_caso(percorso: str | Path) -> Caso:
    percorso = Path(percorso).expanduser()
    try:
        d = yaml.safe_load(percorso.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise CasoNonValido(f"{percorso}: non e' un file YAML leggibile ({e})") from e
    if not isinstance(d, dict):
        raise CasoNonValido(f"{percorso}: il file non e' un blocco YAML")

    manca = [k for k in ("caso", "famiglia", "base", "domanda", "partizione") if not d.get(k)]
    if manca:
        raise CasoNonValido(f"{percorso}: mancano le voci {manca}")
    if d["partizione"] not in PARTIZIONI:
        raise CasoNonValido(f"{percorso}: 'partizione' e' {d['partizione']!r}, "
                            f"non e' fra {list(PARTIZIONI)}")

    mosse = d.get("mosse_attese") or []
    if not isinstance(mosse, list):
        raise CasoNonValido(f"{percorso}: 'mosse_attese' dev'essere una lista (anche vuota)")
    for m in mosse:
        if not isinstance(m, dict) or "mossa" not in m:
            raise CasoNonValido(f"{percorso}: una mossa attesa non ha la forma "
                                f"{{mossa, valore}}: {m!r}")
        if m["mossa"] not in MOSSE:
            raise CasoNonValido(f"{percorso}: la mossa attesa {m['mossa']!r} non e' nel catalogo")

    base = Path(d["base"]).expanduser()
    if not base.is_absolute():
        base = (percorso.parent / base).resolve()
    if not base.exists():
        raise CasoNonValido(f"{percorso}: la Scheda di partenza non esiste: {base}")

    return Caso(nome=str(d["caso"]), famiglia=str(d["famiglia"]), base=base,
                domanda=str(d["domanda"]).strip(), mosse_attese=mosse,
                partizione=str(d["partizione"]), percorso=percorso,
                nota=str(d.get("nota") or ""))


def leggi_casi(percorsi, partizione: str | None = None) -> list[Caso]:
    """Legge i casi e controlla subito che la serie regga: nomi unici, famiglie non a cavallo."""
    casi = [leggi_caso(p) for p in percorsi]
    if not casi:
        raise CasoNonValido("nessun caso da esaminare")

    visti: dict[str, Path] = {}
    for c in casi:
        if c.nome in visti:
            raise CasoNonValido(f"il nome {c.nome!r} e' usato due volte: "
                                f"{visti[c.nome]} e {c.percorso}")
        visti[c.nome] = c.percorso

    # Una famiglia di scenario non puo' stare in due partizioni: una parafrasi passerebbe dal
    # treno al collaudo e il collaudo direbbe una bugia.
    dove: dict[str, str] = {}
    for c in casi:
        if dove.setdefault(c.famiglia, c.partizione) != c.partizione:
            raise CasoNonValido(f"la famiglia {c.famiglia!r} sta sia in {dove[c.famiglia]!r} "
                                f"sia in {c.partizione!r}: una famiglia, una partizione")

    if partizione:
        casi = [c for c in casi if c.partizione == partizione]
        if not casi:
            raise CasoNonValido(f"nessun caso nella partizione {partizione!r}")
    return casi


def oro(caso: Caso, modello_citta: str | None = None) -> dict:
    """Le manopole della Scheda d'oro: la base piu' le mosse attese, non un file scritto a mano."""
    dati = yaml.safe_load(caso.base.read_text(encoding="utf-8"))
    if modello_citta:
        dati["mondo"]["modello_citta"] = modello_citta
    applicate, scartate = applica(dati, caso.mosse_attese)
    if scartate:
        raise CasoNonValido(f"{caso.percorso}: le mosse attese non si applicano alla base "
                            f"{caso.base.name}: {scartate}")
    if len(applicate) != len(caso.mosse_attese):
        raise CasoNonValido(f"{caso.percorso}: alcune mosse attese non hanno avuto effetto")
    return valori_di_adesso(dati)


def partenza(caso: Caso, modello_citta: str | None = None) -> dict:
    dati = yaml.safe_load(caso.base.read_text(encoding="utf-8"))
    if modello_citta:
        dati["mondo"]["modello_citta"] = modello_citta
    return valori_di_adesso(dati)


# --------------------------------------------------------------------------------------------
# Le due porte: Scheda valida, e candidati costruibili senza lanciare niente
# --------------------------------------------------------------------------------------------


def _porte(dati: dict, modello_citta: str | None = None) -> list:
    """Torna la lista degli errori. Vuota: la bozza sta in piedi."""
    with tempfile.TemporaryDirectory(prefix="ftrun-esame-") as cartella:
        dove = Path(cartella) / "bozza.yaml"
        dove.write_text(yaml.safe_dump(dati, sort_keys=False, allow_unicode=True),
                        encoding="utf-8")
        try:
            scheda = leggi(dove, modello_citta)
        except SchedaNonValida as e:
            return [f"Scheda non valida: {e}"]
        try:
            adattatore.piani(scheda)
        except (ValueError, NotImplementedError) as e:
            return [f"l'Adattatore non riesce a costruire i candidati: {e}"]
    return []


# --------------------------------------------------------------------------------------------
# Il punteggio
# --------------------------------------------------------------------------------------------


def confronta(prima: dict, atteso: dict, ottenuto: dict) -> tuple[float, list]:
    """Quota di manopole giuste sulle sole rilevanti: quelle che l'oro muove, piu' quelle mosse."""
    rilevanti = sorted({n for n in MOSSE if atteso.get(n) != prima.get(n)}
                       | {n for n in MOSSE if ottenuto.get(n) != prima.get(n)})
    if not rilevanti:
        # Nessuno ha mosso niente, ed era giusto non muovere: e' il caso `fuori-catalogo`.
        return 1.0, []
    differenze = [{"manopola": n, "prima": prima.get(n),
                   "atteso": atteso.get(n), "ottenuto": ottenuto.get(n)}
                  for n in rilevanti if atteso.get(n) != ottenuto.get(n)]
    giuste = len(rilevanti) - len(differenze)
    return giuste / len(rilevanti), differenze


# --------------------------------------------------------------------------------------------
# Un caso: dalla domanda al punteggio
# --------------------------------------------------------------------------------------------


def valuta(ruolo: str, caso: Caso, motore, modello_citta: str | None = None) -> Esito:
    """Punteggio e diagnostica per un caso. La firma e' quella che vuole un valutatore di GEPA."""
    diagnostica: dict = {"domanda": caso.domanda, "famiglia": caso.famiglia}

    def fine(punteggio: float, stadio: str, **extra) -> Esito:
        diagnostica.update(extra)
        controlla_riservatezza(json.dumps(diagnostica, ensure_ascii=False, default=str), motore)
        return Esito(caso=caso.nome, punteggio=punteggio, esatto=punteggio == 1.0
                     and not diagnostica.get("mosse_scartate"), stadio=stadio,
                     diagnostica=dict(diagnostica))

    prima = partenza(caso, modello_citta)
    atteso = oro(caso, modello_citta)

    dati = yaml.safe_load(caso.base.read_text(encoding="utf-8"))
    if modello_citta:
        dati["mondo"]["modello_citta"] = modello_citta

    richiesta = json.dumps({
        "domanda": caso.domanda,
        "scheda di partenza": {"nome": dati.get("nome"), "descrizione": dati.get("descrizione"),
                               "è un mese vero": "mese" in dati},
        "manopole adesso": prima,
        "catalogo delle mosse": catalogo_per_il_motore(),
    }, ensure_ascii=False, indent=1)
    controlla_riservatezza(richiesta, motore)

    try:
        risposta = motore.chiedi(ruolo, richiesta)
    except linguaggio.RispostaNonValida as e:
        return fine(0.0, "risposta_non_valida", errori=[str(e)])

    mosse = risposta.get("mosse")
    if mosse is None:
        mosse = []
    if not isinstance(mosse, list):
        return fine(0.0, "risposta_non_valida",
                    errori=[f"«mosse» non è una lista: {str(mosse)[:200]}"])

    applicate, scartate = applica(dati, mosse)
    diagnostica["mosse_proposte"] = mosse
    diagnostica["mosse_scartate"] = scartate
    diagnostica["perche"] = str(risposta.get("perche") or "").strip()[:400]

    errori = _porte(dati, modello_citta)
    if errori:
        return fine(0.0, "bozza_non_in_piedi", errori=errori)

    ottenuto = valori_di_adesso(dati)
    punteggio, differenze = confronta(prima, atteso, ottenuto)
    if punteggio == 1.0:
        # Le manopole tornano. Se pero' il modello ha anche provato a girarne una inventata, non e'
        # uguaglianza esatta: lo stadio lo dice, cosi' chi riflette sa dove intervenire.
        stadio = "giusto" if not scartate else "mossa_inventata"
    else:
        stadio = "manopole_sbagliate"
    return fine(punteggio, stadio, manopole=differenze)


# --------------------------------------------------------------------------------------------
# La serie: una pagella
# --------------------------------------------------------------------------------------------


def esamina(ruolo: str, casi: list, motore, modello_citta: str | None = None) -> dict:
    esiti = [valuta(ruolo, c, motore, modello_citta) for c in casi]
    n = len(esiti)
    per_stadio: dict[str, int] = {}
    for e in esiti:
        per_stadio[e.stadio] = per_stadio.get(e.stadio, 0) + 1
    return {
        "casi": n,
        "punteggio_medio": sum(e.punteggio for e in esiti) / n,
        "uguaglianza_esatta": sum(e.esatto for e in esiti) / n,
        "per_stadio": dict(sorted(per_stadio.items())),
        "righe": [{"caso": e.caso, "punteggio": round(e.punteggio, 3), "esatto": e.esatto,
                   "stadio": e.stadio, "diagnostica": e.diagnostica} for e in esiti],
    }


# --------------------------------------------------------------------------------------------
# Riga di comando
# --------------------------------------------------------------------------------------------


def _motore(scelta: str):
    if scelta == "finto":
        # Risponde sempre «non so tradurre»: serve a provare che l'esame gira, non a misurare.
        return linguaggio.MotoreFinto([{"mosse": [], "perche": "motore finto"}] * 500)
    return linguaggio.da_ambiente()


def _stampa(pagella: dict) -> None:
    print(f"Casi: {pagella['casi']}   "
          f"punteggio medio: {pagella['punteggio_medio']:.3f}   "
          f"uguaglianza esatta: {pagella['uguaglianza_esatta']:.3f}")
    print("  " + "  ".join(f"{k}: {v}" for k, v in pagella["per_stadio"].items()))
    print()
    for r in pagella["righe"]:
        segno = "ok " if r["esatto"] else "   "
        print(f"{segno} {r['punteggio']:.2f}  {r['caso']:<34} {r['stadio']}")
        for d in r["diagnostica"].get("manopole", []):
            print(f"        {d['manopola']}: atteso {d['atteso']!r}, ottenuto {d['ottenuto']!r}")
        for e in r["diagnostica"].get("errori", []):
            print(f"        {str(e)[:150]}")
        for s in r["diagnostica"].get("mosse_scartate", []):
            print(f"        scartata {s.get('mossa')!r}: {s.get('motivo')}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="L'esame dell'Orchestratore: "
                                            "quante domande diventano le mosse giuste.")
    p.add_argument("casi", nargs="+", help="i file dei casi (YAML)")
    p.add_argument("--motore", default="ambiente", choices=("ambiente", "finto"),
                   help="'ambiente' usa FTRUN_LLM_*; 'finto' gira senza rete e senza chiave")
    p.add_argument("--partizione", choices=PARTIZIONI, help="esamina solo questa partizione")
    p.add_argument("--ruolo", type=Path, help="un file con il prompt da provare al posto di RUOLO_BOZZA")
    p.add_argument("--modello-citta", help="sostituisce mondo.modello_citta (sul cluster)")
    p.add_argument("--json", type=Path, help="dove scrivere la pagella completa")
    a = p.parse_args(argv)

    try:
        casi = leggi_casi(a.casi, a.partizione)
    except CasoNonValido as e:
        print(f"esame fermo: {e}", file=sys.stderr)
        return 2

    ruolo = a.ruolo.read_text(encoding="utf-8") if a.ruolo else RUOLO_BOZZA
    try:
        motore = _motore(a.motore)
    except linguaggio.MotoreNonConfigurato as e:
        print(e, file=sys.stderr)
        return 2

    try:
        pagella = esamina(ruolo, casi, motore, a.modello_citta)
    except CasoNonValido as e:
        print(f"esame fermo: {e}", file=sys.stderr)
        return 2

    _stampa(pagella)
    if a.json:
        a.json.write_text(json.dumps(pagella, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\npagella: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
