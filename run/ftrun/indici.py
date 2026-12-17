"""Gli indici del mese: quello che `mese.csv` già misura e il verdetto non diceva.

Fino al 14/12 `verdetto.md` riportava solo le corse al giorno. Qui escono gli altri indici, per le due
traiettorie (gemello e piano di oggi), calcolati sul MESE INTERO e non come media di giornate:

  quota servita                       corse / richieste del mese
  corse per veicolo al giorno         corse / veicoli della FLOTTA INTERA / giorni
  veicoli spostati per ora di turno   (spostati + recuperati) / ore di turno del mese
  interventi per ora di turno         (spostati + recuperati + cambi batteria + riparazioni) / ore di turno
  km del furgone                      nel mese
  ore-veicolo con batteria bassa      nel mese
  margine del mese                    dal conto in euro del quinto controllo, NELLA SUA UNITÀ

LE CORSE PER VEICOLO SI CONTANO SULLA FLOTTA INTERA. La colonna `turnover` del Simulatore divide per i
veicoli IN SERVIZIO: un veicolo scarico esce dal denominatore, quindi chi lascia scooter scarichi in giro
si vede alzare l'indice senza aver fatto una corsa in più. Qui il denominatore è la flotta, che non
cambia. `turnover` resta accanto come diagnostica, col suo nome: la distanza fra i due numeri dice quanti
veicoli erano fuori servizio.

LE ORE DI TURNO sono quelle che il Simulatore ha usato, giorno per giorno: si ricavano da `mese.csv`
(interventi del giorno diviso `interventions_per_shift_h`), senza rifare il calendario della Scheda. I
giorni senza turno non entrano nel denominatore, quindi l'indice è «per ora di turno LAVORATA»: la media
della colonna su 30 giorni, con 8 sabati e domeniche a zero, direbbe 22/30 del valore vero. Un giorno in
cui nessuna delle due traiettorie ha fatto un intervento è indistinguibile da un giorno senza turno; le ore
contate sono scritte accanto (`ore_di_turno`) proprio perché si possano controllare.

IL MARGINE NON SI INVENTA. Viene dal conto del quinto controllo, con l'unità che quel conto dichiara:
euro a casa, token su Leonardo (`ftrun/offusca.py`). Se il conto non c'è — mancano i file dell'economia,
le date vere o gli interventi — la voce è «non disponibile» con il motivo, mai un numero. Vale per ogni
voce: una colonna che manca in `mese.csv` dà «non disponibile», non uno zero.

Uso:  python -m ftrun.indici ~/FleetTwin_dati/archivio/<mese>      (stampa la tabella, non scrive niente)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TRAIETTORIE = ("gemello", "oggi")
NON_DISPONIBILE = "non disponibile"
CONTO = "il conto in euro"                      # il nome del quinto controllo in `valutatore_mese.py`
SPOSTATI = ("relocated", "recovered")           # come `moved` in fleettwin.kpi
INTERVENTI = SPOSTATI + ("swaps", "repairs")    # come `interventions` in fleettwin.kpi
FORMATO = 1


def _num(riga: dict, colonna: str) -> float | None:
    v = riga.get(colonna)
    return None if v in (None, "") else float(v)


def _somma(righe: list, *colonne: str) -> float | None:
    """Somma sul mese di una o più colonne. `None` se una colonna manca: non si sostituisce con zero."""
    tot = 0.0
    for r in righe:
        for k in colonne:
            v = _num(r, k)
            if v is None:
                return None
            tot += v
    return tot


def _media(righe: list, colonna: str) -> float | None:
    s = _somma(righe, colonna)
    return None if s is None or not righe else s / len(righe)


def ore_di_turno(per: dict) -> tuple[float | None, int]:
    """(ore di turno del mese, giorni con turno), come le ha contate il Simulatore.

    Le due traiettorie giocano la stessa giornata con lo stesso turno: bastano gli interventi di una delle
    due per ricavare le ore di quel giorno. `None` se a `mese.csv` mancano le colonne che servono."""
    ore, con_turno = 0.0, 0
    for g in range(min(len(per[t]) for t in TRAIETTORIE)):
        del_giorno = 0.0
        for t in TRAIETTORIE:
            fatti = _somma([per[t][g]], *INTERVENTI)
            per_ora = _num(per[t][g], "interventions_per_shift_h")
            if fatti is None or per_ora is None:
                return None, 0
            if fatti > 0 and per_ora > 0:
                del_giorno = max(del_giorno, round(fatti / per_ora, 3))
        ore += del_giorno
        con_turno += del_giorno > 0
    return ore, con_turno


def _veicoli(cartella: Path) -> int | None:
    """La flotta intera: quanti veicoli ha lo stato di partenza del mese (formato F)."""
    f = Path(cartella) / "stati" / "giorno_00_inizio.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as z:
        return int(len(z["cell"]))


def _margine(controlli: list) -> tuple[dict | None, str | None, str | None]:
    """(margine per traiettoria, unità dichiarata, motivo se manca). Solo quello che il conto ha scritto."""
    c = next((x for x in controlli if x["controllo"] == CONTO), None)
    if c is None:
        return None, None, "il verdetto non ha il conto in euro"
    misura = c.get("misura") if isinstance(c.get("misura"), dict) else {}
    conto = misura.get("conto") or {}
    margini = {t: (conto.get(t) or {}).get("margine") for t in TRAIETTORIE}
    if any(v is None for v in margini.values()):
        return None, None, c.get("spiegazione") or "il conto in euro non ha il margine"
    if not misura.get("unita"):
        return None, None, "il conto non dichiara la sua unità"
    return {t: float(v) for t, v in margini.items()}, str(misura["unita"]), None


def _voce(chiave: str, indice: str, unita: str, valori: dict | None, cifre: int, manca: str = "",
          diagnostica: bool = False) -> dict:
    """Una riga della tabella. Senza i due valori la voce è «non disponibile» e dice perché."""
    g, o = ((valori or {}).get(t) for t in TRAIETTORIE)
    c_e = g is not None and o is not None
    if c_e:
        g, o = round(g, cifre), round(o, cifre)     # lo scarto è fra i due numeri scritti: la riga torna a mano
    return {"chiave": chiave, "indice": indice, "unita": unita, "cifre": cifre, "diagnostica": diagnostica,
            "gemello": g if c_e else None, "oggi": o if c_e else None,
            "scarto": round(g - o, cifre) if c_e else None,
            "nota": None if c_e else f"{NON_DISPONIBILE}: {manca or 'mese.csv non ha le colonne che servono'}"}


def _diviso(numeratori: dict, denominatore: float | None) -> dict | None:
    if not denominatore or any(v is None for v in numeratori.values()):
        return None
    return {t: v / denominatore for t, v in numeratori.items()}


def del_mese(cartella: Path, info: dict, per: dict, controlli: list) -> dict:
    """Gli indici di un mese. `per` sono le righe di mese.csv per traiettoria, `controlli` quelli del verdetto."""
    giorni = int(info.get("giorni") or len(per["oggi"]))
    veicoli = _veicoli(cartella)
    ore, giorni_con_turno = ore_di_turno(per)
    corse = {t: _somma(per[t], "served") for t in TRAIETTORIE}
    richieste = {t: _somma(per[t], "requests") for t in TRAIETTORIE}
    quota = (None if any(v is None for v in (*corse.values(), *richieste.values()))
             else {t: corse[t] / max(1.0, richieste[t]) for t in TRAIETTORIE})
    km = {t: _somma(per[t], "op_m") for t in TRAIETTORIE}
    margine, unita, perche = _margine(controlli)
    senza_ore = ("mese.csv non ha gli interventi per ora di turno" if ore is None
                 else "nel mese non c'è nessuna ora di turno" if not ore else "")
    voci = [
        _voce("quota_servita", "quota servita", "quota", quota, 4),
        _voce("corse_per_veicolo_giorno", "corse per veicolo al giorno (flotta intera)", "corse",
              _diviso(corse, (veicoli or 0) * giorni), 4,
              manca="manca lo stato di partenza del mese, cioè il numero di veicoli della flotta"),
        _voce("turnover", "`turnover` del Simulatore (corse per veicolo IN SERVIZIO al giorno)", "corse",
              {t: _media(per[t], "turnover") for t in TRAIETTORIE}, 4, diagnostica=True),
        _voce("spostati_per_ora_turno", "veicoli spostati per ora di turno", "veicoli",
              _diviso({t: _somma(per[t], *SPOSTATI) for t in TRAIETTORIE}, ore), 3, manca=senza_ore),
        _voce("interventi_per_ora_turno", "interventi per ora di turno", "interventi",
              _diviso({t: _somma(per[t], *INTERVENTI) for t in TRAIETTORIE}, ore), 3, manca=senza_ore),
        _voce("km_furgone", "km del furgone nel mese", "km", _diviso(km, 1000.0), 1),
        _voce("ore_veicolo_batteria_bassa", "ore-veicolo con batteria bassa nel mese", "ore-veicolo",
              {t: _somma(per[t], "low_battery_vh") for t in TRAIETTORIE}, 1),
        _voce("margine_mese", "margine del mese", ("EUR" if unita == "euro" else unita) or NON_DISPONIBILE,
              margine, 0, manca=perche or ""),
    ]
    return {"formato_indici": FORMATO, "giorni": giorni, "veicoli": veicoli,
            "ore_di_turno": None if ore is None else round(ore, 1), "giorni_con_turno": giorni_con_turno,
            "voci": voci}


def media_fra_i_mesi(mesi: list) -> dict:
    """La stessa tabella, come media fra più mesi della stessa Scheda (cambiano solo i semi).

    Una voce che manca anche in un solo mese resta «non disponibile»: una media su una parte dei mesi
    sarebbe un numero di un'altra cosa. Lo scarto porta anche il minimo e il massimo visti fra i mesi."""
    if not mesi:
        raise ValueError("nessun mese di cui fare la media")
    n, voci = len(mesi), []
    for i, prima in enumerate(mesi[0]["voci"]):
        righe = [m["voci"][i] for m in mesi]
        assert all(r["chiave"] == prima["chiave"] for r in righe), "indici di formati diversi"
        mancano = sum(1 for r in righe if r["gemello"] is None)
        unita = {r["unita"] for r in righe if r["gemello"] is not None}
        if mancano or len(unita) != 1:
            if mancano:
                perche = next(r["nota"] for r in righe if r["nota"]).removeprefix(f"{NON_DISPONIBILE}: ")
                motivo = f"manca in {mancano} mesi su {n} ({perche})"
            else:
                motivo = f"i mesi hanno unità diverse ({', '.join(sorted(unita))})"
            voci.append(_voce(prima["chiave"], prima["indice"], prima["unita"], None, prima["cifre"],
                              manca=motivo, diagnostica=prima["diagnostica"]))
            continue
        cifre = prima["cifre"] + (1 if prima["chiave"] == "margine_mese" else 0)
        v = _voce(prima["chiave"], prima["indice"], unita.pop(),
                  {t: sum(r[t] for r in righe) / n for t in TRAIETTORIE}, cifre, diagnostica=prima["diagnostica"])
        v["scarto_minimo"] = round(min(r["scarto"] for r in righe), cifre)
        v["scarto_massimo"] = round(max(r["scarto"] for r in righe), cifre)
        voci.append(v)

    def comune(chiave):
        valori = {m.get(chiave) for m in mesi}
        return valori.pop() if len(valori) == 1 else None

    return {"formato_indici": FORMATO, "mesi": n, "giorni": comune("giorni"), "veicoli": comune("veicoli"),
            "ore_di_turno": comune("ore_di_turno"), "giorni_con_turno": comune("giorni_con_turno"), "voci": voci}


def _scrivi(v: dict, chiave: str) -> str:
    x = v[chiave]
    if x is None:
        return NON_DISPONIBILE if chiave != "scarto" else "—"
    segno = "+" if chiave == "scarto" else ""
    if v["unita"] == "quota":
        return f"{100 * x:{segno}.1f} punti" if chiave == "scarto" else f"{x:.1%}"
    return f"{x:{segno}.{v['cifre']}f}"


def righe_md(ind: dict, titolo: str = "Indici") -> list:
    """La sezione per `verdetto.md` (un mese) e `verdetto_semi.md` (media fra i mesi)."""
    quanti = (f"media fra {ind['mesi']} mesi" if ind.get("mesi", 0) > 1 else
              "un mese solo" if ind.get("mesi") else "sul mese intero")
    base = [f"{ind['giorni']} giorni" if ind.get("giorni") else "",
            f"{ind['veicoli']} veicoli" if ind.get("veicoli") else "",
            f"{ind['ore_di_turno']:g} ore di turno in {ind['giorni_con_turno']} giorni" if ind.get("ore_di_turno") else ""]
    righe = ["", f"## {titolo}", "",
             f"Gemello contro piano di oggi, {quanti}" + (f" ({', '.join(x for x in base if x)})" if any(base) else "") + ".",
             "", "| Indice | Gemello | Piano di oggi | Scarto |", "|---|---|---|---|"]
    for v in ind["voci"]:
        nome = ("↳ diagnostica: " if v["diagnostica"] else "") + v["indice"]
        if v["chiave"] == "margine_mese" and v["gemello"] is not None:
            nome += f" ({v['unita']})"
        righe.append(f"| {nome} | {_scrivi(v, 'gemello')} | {_scrivi(v, 'oggi')} | {_scrivi(v, 'scarto')} |")
    note = [f"- {v['indice']}: {v['nota']}" for v in ind["voci"] if v["nota"]]
    return righe + ([""] + note if note else [])


def main(argv=None) -> int:
    from .valutatore import RIFERIMENTI_PREDEFINITI
    from .valutatore_mese import _leggi_mese, controlli_mese
    import yaml

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 1
    cartella = Path(argv[0]).expanduser()
    info, per, scheda = _leggi_mese(cartella)
    rif = yaml.safe_load(Path(RIFERIMENTI_PREDEFINITI).read_text())
    controlli = controlli_mese(cartella, info, per, scheda, rif, Path(RIFERIMENTI_PREDEFINITI))
    print("\n".join(righe_md(del_mese(cartella, info, per, controlli))).strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
