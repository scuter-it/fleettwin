"""Le regole delle ripetizioni: un risultato vale se regge rifacendolo, non una volta.

Si confronta un candidato col piano di oggi su più ripetizioni. I casi sono DUE, perché una ripetizione
può avere o no un rumore suo.

A · UNA RIPETIZIONE È UN MESE (`valutatore_semi.py`): lo stesso mese rifatto con le STESSE variabili e
    solo il caso diverso. Un mese ha molte giornate, quindi ha un rumore suo: di quanto la differenza
    media fra le sue giornate può spostarsi per caso (`rumore`: tanti errori standard quanti ne dice
    `riferimenti/milano.yaml`; è la stessa fascia del controllo «differenza sul mese» del mese singolo).
    Tre cose distinte (`giudica`, `frase_netti`):
      DESCRIZIONE  un mese è VINTO NETTO se la differenza supera il suo rumore, PERSO NETTO se sta sotto
                   meno il suo rumore, altrimenti è PARI. I tre conteggi escono sempre.
      GIUDIZIO     «ok» se TUTTA la fascia della differenza media fra i mesi è sopra zero; «incerto» se
                   la fascia contiene lo zero; «sfavorevole» se è TUTTA sotto zero (allora in media il
                   candidato fa peggio, ed è un risultato, non un dubbio). Accanto c'è sempre la media,
                   nella sua unità e in percento del piano di oggi.
      ALLARME      scatta se i persi netti superano la quota di allarme delle ripetizioni.

B · UNA RIPETIZIONE È UNA GIORNATA (`valutatore.py`, controllo «differenza reale»): una giornata sola non
    ha un rumore suo, quindi lì resta la regola del 14/12 mattina (`esito`, `conta`, `frase`):
      - VINTA se il candidato fa più del piano di oggi, PARI se fa esattamente uguale, PERSA se fa meno;
      - i pari contano come primo a pari merito, cioè dalla parte del candidato;
      - il controllo PASSA se (vinte + pari) / totale ≥ quota E la differenza media è > 0 (la seconda
        condizione ferma un candidato identico al piano di oggi, che pareggia sempre).

PERCHÉ LA REGOLA DEI MESI È CAMBIATA (14/12 sera). Con la regola B applicata ai mesi, venti mesi della
Scheda della demo davano 14 mesi sopra zero e 6 sotto: 70 %, sotto il 90 % richiesto. Ma i sei sotto
valevano da −0,2 % a −2,4 % del piano di oggi ed erano TUTTI dentro il rumore del loro mese, come dieci
dei quattordici sopra. Con un vantaggio medio piccolo e una dispersione fra mesi
più grande del vantaggio, circa un mese su quattro finisce sotto zero per caso: contare i segni chiede a un vantaggio vero
ma piccolo di vincere quasi sempre, e non può. Contare come pari quello che sta dentro il rumore toglie
il problema, ma da solo farebbe passare un gemello inutile una volta su due (sarebbe sempre «pari», con
una media a caso sopra o sotto zero): per questo il giudizio non guarda il segno della media ma tutta la
sua fascia.

PERCHÉ ESISTONO LE RIPETIZIONI. Fino al 14/12 «ok» si decideva dentro un mese solo: il 13/12 quattro
mesi uguali, con i soli semi diversi, hanno dato tre vantaggi diversi e uno svantaggio, cioè un «ok»
e tre no. E nel Valutatore a giornate un pareggio contava come una sconfitta.

Le soglie non sono qui: stanno in `riferimenti/milano.yaml`, come tutte.
"""

from __future__ import annotations

import math

VINTA, PARI, PERSA = "vinta", "pari", "persa"
VINTO_NETTO, PERSO_NETTO = "vinto netto", "perso netto"          # il pari è lo stesso
FAVOREVOLE, INCERTO, SFAVOREVOLE = "ok", "incerto", "sfavorevole"    # il giudizio sulla fascia della media


# ---- B · una ripetizione è una giornata: vinta, pari, persa ------------------------------------------

def esito(differenza: float) -> str:
    """Una ripetizione, dalla differenza candidato − piano di oggi. Un valore non numerico è una sconfitta."""
    if differenza > 0:
        return VINTA
    return PARI if differenza == 0 else PERSA


def conta(differenze, quota: float) -> dict:
    """Conta le ripetizioni e applica la regola. `differenze`: candidato − piano di oggi, una per ripetizione.

    La fascia è quella della differenza MEDIA: due errori standard sotto e sopra, più il minimo e il massimo
    visti. Con una ripetizione sola l'errore standard non esiste, e la fascia resta `None`."""
    d = [float(x) for x in differenze]
    n = len(d)
    esiti = [esito(x) for x in d]
    vinte, pari, perse = (esiti.count(e) for e in (VINTA, PARI, PERSA))
    media = sum(d) / n if n else float("nan")
    fascia = None
    if n > 1:
        es = math.sqrt(sum((x - media) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
        fascia = {"errore_standard": es, "da": media - 2 * es, "a": media + 2 * es,
                  "minimo": min(d), "massimo": max(d)}
    regge = (vinte + pari) / n if n else float("nan")
    return {"totale": n, "vinte": vinte, "pari": pari, "perse": perse,
            "quota_vinte_o_pari": regge, "quota_richiesta": quota,
            "differenza_media": media, "fascia": fascia,
            # il confronto si fa sui conteggi, non sul rapporto: 18 su 20 dev'essere 0,90 anche in virgola mobile
            "passa": bool(n and vinte + pari + 1e-9 >= quota * n and media > 0)}


def frase(r: dict, cosa: str = "ripetizioni", unita: str = "", cifre: int = 2) -> str:
    """Il conteggio in una riga, sempre con vinte, pari e perse separate: «3 vinte, 0 pari, 1 persa su 4 …»."""
    def n(k, uno, molti):
        return f"{r[k]} {uno if r[k] == 1 else molti}"
    u = f" {unita}" if unita else ""
    testo = (f"{n('vinte', 'vinta', 'vinte')}, {r['pari']} pari, {n('perse', 'persa', 'perse')} su {r['totale']} {cosa}"
             f" (regge nel {r['quota_vinte_o_pari']:.0%}, richiesto {r['quota_richiesta']:.0%}); "
             f"differenza media {r['differenza_media']:+.{cifre}f}{u}")
    f = r["fascia"]
    if f is None:
        return testo + ", fascia non calcolabile con una ripetizione sola"
    return testo + (f", fascia da {f['da']:+.{cifre}f} a {f['a']:+.{cifre}f} (due errori standard; "
                    f"minimo {f['minimo']:+.{cifre}f}, massimo {f['massimo']:+.{cifre}f})")


# ---- A · una ripetizione è un mese: vinto netto, pari, perso netto ---------------------------------

def errore_standard(valori) -> float | None:
    """L'errore standard della media di `valori`. `None` con meno di due valori: non si può misurare."""
    d = [float(x) for x in valori]
    n = len(d)
    if n < 2:
        return None
    media = sum(d) / n
    return math.sqrt(sum((x - media) ** 2 for x in d) / (n - 1)) / math.sqrt(n)


def rumore(differenze_dentro, errori_standard: float) -> float | None:
    """Il rumore di UNA ripetizione, dalle differenze al suo interno (per un mese: candidato − piano di
    oggi, giornata per giornata): `errori_standard` volte l'errore standard della loro media. È di quanto
    la differenza della ripetizione può spostarsi per caso. `None` se non si può misurare."""
    es = errore_standard(differenze_dentro)
    return None if es is None else errori_standard * es


def esito_netto(differenza: float, rumore_suo: float | None) -> str:
    """Una ripetizione, dalla sua differenza e dal SUO rumore. Dentro il rumore, bordo compreso, è un pari.
    Senza un rumore misurato niente è «netto». Un valore non numerico è un perso netto."""
    if differenza != differenza:
        return PERSO_NETTO
    if rumore_suo is None or rumore_suo != rumore_suo:
        return PARI
    if differenza > rumore_suo:
        return VINTO_NETTO
    return PERSO_NETTO if differenza < -rumore_suo else PARI


def giudica(differenze, rumori, errori_standard: float, quota_allarme: float, base: float | None = None) -> dict:
    """Descrizione, giudizio e allarme su più ripetizioni che hanno ciascuna il suo rumore.

    `differenze`: candidato − piano di oggi, una per ripetizione; `rumori`: il rumore di ciascuna, nello
    stesso ordine (`rumore`); `base`: quanto fa in media il piano di oggi, nella stessa unità, per dire la
    differenza anche in percento (`None` se manca o non è positivo: un percento lì non avrebbe senso).
    La fascia è quella della differenza MEDIA fra le ripetizioni: `errori_standard` errori standard sotto
    e sopra, più il minimo e il massimo visti. Con una ripetizione sola la fascia non esiste, e il
    giudizio resta «incerto»."""
    d, rum = [float(x) for x in differenze], list(rumori)
    if len(d) != len(rum):
        raise ValueError(f"{len(d)} differenze ma {len(rum)} rumori: ne serve uno per ripetizione")
    n = len(d)
    esiti = [esito_netto(x, r) for x, r in zip(d, rum)]
    vinti, pari, persi = (esiti.count(e) for e in (VINTO_NETTO, PARI, PERSO_NETTO))
    media = sum(d) / n if n else float("nan")
    es, fascia = errore_standard(d), None
    if es is not None:
        fascia = {"errore_standard": es, "da": media - errori_standard * es, "a": media + errori_standard * es,
                  "minimo": min(d), "massimo": max(d)}
    sopra, sotto = bool(fascia and fascia["da"] > 0), bool(fascia and fascia["a"] < 0)
    # il confronto si fa sui conteggi, non sul rapporto: 2 su 20 è il 10 % giusto, e «supera» è stretto
    allarme = bool(n and persi > quota_allarme * n + 1e-9)
    return {"totale": n, "vinti_netti": vinti, "pari": pari, "persi_netti": persi, "esiti": esiti,
            "differenza_media": media,
            "differenza_media_percento": 100 * media / base if n and base is not None and base > 0 else None,
            "fascia": fascia, "errori_standard": errori_standard,
            "fascia_sopra_zero": sopra, "fascia_sotto_zero": sotto,
            "giudizio": FAVOREVOLE if sopra else SFAVOREVOLE if sotto else INCERTO,
            "quota_persi_netti": persi / n if n else float("nan"), "quota_allarme": quota_allarme,
            "allarme": allarme, "regge": sopra and not allarme}


def frase_media(r: dict, unita: str = "", cifre: int = 2) -> str:
    """La media, sempre nella sua unità e in percento: «+0.50 corse al giorno (+1.5% del piano di oggi)»."""
    u = f" {unita}" if unita else ""
    p = r.get("differenza_media_percento")
    return (f"{r['differenza_media']:+.{cifre}f}{u} "
            + (f"({p:+.1f}% del piano di oggi)" if p is not None else "(in percento non disponibile)"))


def frase_netti(r: dict, cosa: str = "ripetizioni", unita: str = "", cifre: int = 2) -> str:
    """I tre conteggi e la media in una riga: «4 vinti netti, 16 pari, 0 persi netti su 20 mesi; …»."""
    def n(k, uno, molti):
        return f"{r[k]} {uno if r[k] == 1 else molti}"
    testo = (f"{n('vinti_netti', 'vinto netto', 'vinti netti')}, {r['pari']} pari, "
             f"{n('persi_netti', 'perso netto', 'persi netti')} su {r['totale']} {cosa}; "
             f"differenza media {frase_media(r, unita, cifre)}")
    f = r["fascia"]
    if f is None:
        return testo + ", fascia non calcolabile con una ripetizione sola"
    return testo + (f", fascia da {f['da']:+.{cifre}f} a {f['a']:+.{cifre}f} ({r['errori_standard']:g} errori standard; "
                    f"minimo {f['minimo']:+.{cifre}f}, massimo {f['massimo']:+.{cifre}f})")
