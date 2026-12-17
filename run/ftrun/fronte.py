"""Più obiettivi insieme, confrontati a coppie: il fronte dei non battuti.

PERCHE' NON UN PUNTEGGIO SOLO. Oggi il Valutatore ordina i candidati su una metrica sola e
chiama vincitori quelli che il migliore non batte. Ma un piano che fa più corse di solito fa
anche più lavoro, e con un numero solo quel prezzo non si vede: si sceglie senza sapere cosa
si sta scambiando. Il fronte dei non battuti non sceglie al posto di nessuno — dice quali
candidati nessun altro batte su TUTTI gli assi insieme, e lascia il resto a chi decide.

IL TETTO RESTA UN VINCOLO, NON UN ASSE. Il tetto di spesa non si massimizza e non si
scambia con le corse: o un candidato ci sta dentro o è fuori dal confronto. Metterlo fra gli
obiettivi vorrebbe dire accettare di sforarlo in cambio di qualcos'altro.

LA MALEDIZIONE DEL VINCITORE PEGGIORA. Più assi si aggiungono, più candidati sopravvivono —
perché basta essere i migliori su UNO per non essere battuti. Con molti assi il fronte tende
a contenere tutti, e "non battuto" smette di voler dire qualcosa. Per questo `fronte()`
avverte quando il fronte è quasi tutto, e per questo il confronto resta appaiato giornata per
giornata invece di passare dalle medie.

I PAREGGI, che sono il punto che fa la differenza. Due candidati danno spesso lo stesso
identico valore nella stessa giornata: su un run vero succede in più di metà delle
giornate. Contando i pareggi come sconfitte, "a batte b in almeno metà delle giornate" non
può quasi mai essere vero, e tutti risultano non battuti qualunque cosa dicano i dati —
sullo stesso run il migliore batteva il peggiore nel 33% delle giornate contando i pareggi, e
nel 72% guardando solo quelle in cui i due differiscono. Qui si guardano solo le giornate
DISCORDANTI: è il test dei segni, e i pareggi non portano informazione sul confronto.
"""

from __future__ import annotations

# +1 = più alto è meglio, -1 = più basso è meglio.
VERSO: dict[str, int] = {
    "service_rate": +1,                 # quota di richieste servite
    "turnover": +1,                     # corse per veicolo al giorno
    "margin_month": +1,                 # margine al mese (solo se la Scheda accende l'economia)
    "revenue_month": +1,
    "lost": -1,                         # richieste perse
    "low_battery_vh": -1,               # ore-veicolo con la batteria sotto soglia: i piantati
    "op_km": -1,                        # chilometri del furgone
    "interventions_per_shift_h": -1,    # lavoro dell'operatore
    "moved_per_shift_h": -1,
    "logistics_month": -1,
}

ITALIANO: dict[str, str] = {
    "service_rate": "richieste servite", "turnover": "corse per veicolo",
    "margin_month": "margine al mese", "revenue_month": "ricavo al mese",
    "lost": "richieste perse", "low_battery_vh": "ore-veicolo a batteria scarica",
    "op_km": "km del furgone", "interventions_per_shift_h": "interventi per ora di turno",
    "moved_per_shift_h": "spostamenti per ora di turno", "logistics_month": "logistica al mese",
}

# Quelli che servono a decidere, nell'ordine in cui contano. Si usano quelli presenti.
PREDEFINITI = ("margin_month", "service_rate", "low_battery_vh", "op_km")


def obiettivi_disponibili(derivate: dict, voluti=PREDEFINITI) -> list[str]:
    return [m for m in voluti if m in derivate and m in VERSO]


def quota_vittorie(derivate: dict, metrica: str, a: int, b: int) -> tuple[float, int]:
    """Quota di giornate DISCORDANTI in cui `a` batte `b`, e quante sono.

    I pareggi non si contano: non dicono niente su chi dei due è meglio, e sono tanti.
    Senza nemmeno una giornata discordante i due sono indistinguibili su questa metrica,
    e la quota vale 0.5 — nessuno dei due batte l'altro.
    """
    diff = (derivate[metrica][a].double() - derivate[metrica][b].double()) * VERSO[metrica]
    discordi = diff != 0
    quante = int(discordi.sum())
    if quante == 0:
        return 0.5, 0
    return float((diff[discordi] > 0).double().mean()), quante


def batte(derivate: dict, metrica: str, a: int, b: int, quota: float) -> bool:
    """Maggiore STRETTO, non maggiore-o-uguale. Sulle sole giornate discordanti le due quote
    sommano a 1: con `>=` e quota 0.5 due candidati appaiati si batterebbero a vicenda e
    sparirebbero tutti e due dal fronte."""
    return quota_vittorie(derivate, metrica, a, b)[0] > quota


def domina(derivate: dict, a: int, b: int, obiettivi, quota: float) -> bool:
    """`a` domina `b` se lo batte su OGNI obiettivo. Esigente apposta: chi è meglio su un
    asse e peggio su un altro non domina, perché quello è uno scambio da decidere, non un
    verdetto da calcolare."""
    return all(batte(derivate, m, a, b, quota) for m in obiettivi)


def fronte(derivate: dict, obiettivi, quota: float, quanti: int | None = None) -> dict:
    """I candidati che nessun altro batte su tutti gli obiettivi insieme."""
    obiettivi = list(obiettivi)
    if not obiettivi:
        raise ValueError("fronte: serve almeno un obiettivo")
    K = quanti if quanti is not None else len(derivate[obiettivi[0]])
    battuti: dict[int, int] = {}
    for a in range(K):
        for b in range(K):
            if a != b and b not in battuti and domina(derivate, a, b, obiettivi, quota):
                battuti[b] = a
    dentro = [k for k in range(K) if k not in battuti]
    avvisi = []
    if len(dentro) >= 0.9 * K:
        avvisi.append(
            f"il fronte tiene {len(dentro)} candidati su {K}: con {len(obiettivi)} obiettivi "
            "basta essere i migliori su uno solo per non essere battuti, quindi 'non battuto' "
            "qui dice poco. Guarda meno assi, o giornate diverse.")
    if not dentro:
        # Non e' un errore di conto: "batte in piu' della meta' delle giornate" NON e'
        # transitiva. A puo' battere B, B battere C e C battere A — il paradosso di
        # Condorcet. Quando succede non c'e' nessun candidato imbattuto, e dirlo e' piu'
        # onesto che inventare un vincitore.
        avvisi.append(
            "nessun candidato resta imbattuto: il confronto gira in tondo (A batte B, B "
            "batte C, C batte A). Non c'e' un ordine fra questi piani su questi assi; "
            "guarda meno assi o piu' giornate.")
    if len(dentro) == 1:
        avvisi.append("un solo candidato non battuto: controlla su giornate diverse prima di "
                      "crederci, è il caso in cui la maledizione del vincitore morde di più.")
    return {"obiettivi": obiettivi, "quota": quota, "candidati": K,
            "non_battuti": dentro, "battuti_da": battuti, "avvisi": avvisi}
