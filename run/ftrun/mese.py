"""Un mese vero, deciso notte per notte (vedi la sezione "Un mese vero" dell'artefatto).

Due traiettorie giocano lo stesso mese, giorno per giorno, ognuna ripartendo dal proprio stato:
  - "gemello": ogni notte prova tutti i candidati su N versioni possibili di domani (stesso stato
    di partenza, semi diversi), sceglie il migliore secondo l'obiettivo, e lo gioca sulla
    giornata "vera" (un seme ancora diverso, mai usato per decidere);
  - "oggi": il piano di oggi, sempre, sulle stesse giornate vere.

I candidati sono i piani della griglia, più i layout dati nella Scheda. Le giornate vengono dal
Generatore `file`: senza `mondo.giornate.prima_data` ogni giorno ha lo stesso tipo di giorno
(tappa 1); con `prima_data` il giorno d usa la domanda della sua data vera, meteo e calendario
compresi (tappa 2: serve un file prodotto da `scm.behavior days`). Nessun LLM, nessuna ristima
delle formule.

Uso:  python -m ftrun.mese esempi/scheda_mese_prova.yaml [--archivio DIR] [--sovrascrivi]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import yaml

from fleettwin.kpi import derived
from fleettwin.plans import plan_arrays
from fleettwin.sim_batched import simulate_batched
from fleettwin.sim_reference import KPI_NAMES

from . import adattatore, dove_perde, stato as F
from .archivio import ARCHIVIO_PREDEFINITO
from .scheda import STATO_LASCIATO, SchedaNonValida, leggi
from .valutatore import OBIETTIVI

TRAIETTORIE = ("gemello", "oggi")
# Versione di `mese.json` (formato D). 2 (14/12): due chiavi nuove, `modalita` (come il motore fa girare un
# passo) e `spostamenti_notturni` (tetto, veicoli spostati per notte, token spesi). Chi legge la 1 legge anche
# la 2: le chiavi si aggiungono, nessuna cambia significato. 3 (17/12): accanto a mese.csv esce
# `perse_ora_esagono.npz`, le richieste perse per ora e per esagono nelle giornate vere (`dove_perde.py`).
# Si aggiunge un file e una chiave: mese.csv, notti.csv e gli stati sono quelli della 2, riga per riga.
FORMATO_MESE = 3


def _simula(world, lista, giornate, device, per_esagono=False, modo=None) -> dict:
    arrays = plan_arrays(lista, step_seconds=world.step_seconds)
    return simulate_batched(world, arrays, torch.as_tensor(giornate), device=device,
                            track_spatial=per_esagono, **(modo or {}))


def esegui(percorso_scheda, cartella_archivio=None, sovrascrivi=False, stampa=print, modello_citta=None) -> Path:
    scheda = leggi(percorso_scheda, modello_citta=modello_citta)
    if "mese" not in scheda.dati:
        raise SchedaNonValida(f"{percorso_scheda}: manca il blocco 'mese'")
    mese, ex, g = scheda["mese"], scheda["esecuzione"], scheda["mondo"]["giornate"]
    giorni, versioni = mese["giorni"], mese["versioni_di_domani"]
    econ = adattatore.economia(scheda)
    metrica = OBIETTIVI[scheda["obiettivo"]["metrica"]]
    lista = adattatore.piani(scheda)
    i_base = [p.name for p in lista].index("baseline")
    cartella = Path(cartella_archivio or ARCHIVIO_PREDEFINITO).expanduser() / scheda.nome
    if cartella.exists() and not sovrascrivi:
        raise FileExistsError(f"{cartella} esiste già")
    (cartella / "stati").mkdir(parents=True, exist_ok=True)
    (cartella / "scheda.yaml").write_text(yaml.safe_dump(scheda.dati, allow_unicode=True, sort_keys=False))

    # Giorno 1: entrambe le traiettorie partono dallo stesso stato (quello di FleetTwin, o un file F)
    primo = adattatore.indice_prima_data(scheda)
    date = None
    if primo is not None:
        tutte = adattatore.date_del_file(adattatore.file_scenario(scheda))
        if primo + giorni > len(tutte):
            raise SchedaNonValida(f"il file ha {len(tutte)} date: da {tutte[primo]} non ci stanno {giorni} giorni")
        date = tutte[primo:primo + giorni]
    world0 = adattatore.costruisci_mondo(scheda)
    # I candidati: ogni piano con il layout di stasera, più (tappa 2) ogni layout dato con il piano di oggi.
    # Un layout è uno stato in cui cambia solo l'esagono dei veicoli: la notte li sposta, il resto resta.
    candidati = [(p.name, i, None) for i, p in enumerate(lista)]
    candidati += [(f"layout:{n}", i_base, cell) for n, cell in adattatore.layouts(scheda, world0)]
    nomi = [c[0] for c in candidati]
    stampa(f"Mese {scheda.nome}: {giorni} giorni, {len(nomi)} candidati × {versioni} versioni di domani per notte")
    if mese.get("stato_iniziale"):
        stati = {t: F.carica(Path(mese["stato_iniziale"]).expanduser(), world0.cells, world0.n_vehicles) for t in TRAIETTORIE}
    else:
        stati = {t: {c: world0.init[c].clone() for c in F.COLONNE} for t in TRAIETTORIE}
    F.salva(cartella / "stati" / "giorno_00_inizio.npz", stati["gemello"], world0.cells, istante="inizio", origine="iniziale")
    esagoni_inizio = int(torch.unique(stati["gemello"]["cell"]).numel())
    pesi = {k: float((mese.get("stato_lasciato") or {}).get(k) or 0.0) for k in STATO_LASCIATO}
    soglia_noleggio = float(scheda["flotta"]["soglia_noleggio_permille"])
    tetto_notte = scheda["vincoli"].get("spostamenti_notturni_massimi")
    # La notte prima del giorno d la prepara il turno della SERA PRIMA: se quel giorno l'operatore
    # non lavora, non c'e' nessuno che sposti i veicoli. Senza questo, il gemello lavorava anche di
    # domenica (misurato il 10/12: quasi tutte le notti del mese, molte più di quelle che l'operatore fa).
    modo = adattatore.modalita(scheda)          # come il motore fa girare un passo: stessi numeri, tempi diversi
    giorni_op = scheda["operatore"].get("giorni_lavorati")
    spostati = []          # quanti veicoli la notte ha spostato davvero, giorno per giorno (gemello)
    perse = {t: [] for t in TRAIETTORIE}   # richieste perse per ora e per esagono, nelle giornate vere

    dow0 = g["giorno_settimana"]          # il giorno della settimana del primo giorno, prima di toccarlo
    righe_mese, righe_notte, t0 = [], [], time.perf_counter()
    for d in range(1, giorni + 1):
        # Ricostruiamo il mondo di questo giorno (stesso Modello città, calendario diverso).
        # Tappa 2: con `mondo.giornate.prima_data` il giorno d usa la domanda della sua data vera
        # (lam_days del file); altrimenti avanza solo il giorno della settimana, feriale o festivo.
        if date is None:
            # `g` È il blocco della Scheda, quindi va letto il giorno di partenza salvato PRIMA del ciclo:
            # leggerlo da `g` dopo averlo scritto faceva somme su somme e il calendario usciva storto
            # (lun mar gio dom gio mar lun … con 4 giorni festivi al mese invece di 8). Corretto il 7/12.
            scheda.dati["mondo"]["giornate"]["giorno_settimana"] = (dow0 + d - 1) % 7
            world = adattatore.costruisci_mondo(scheda)
        else:
            world = adattatore.costruisci_mondo(scheda, giorno=d - 1)
        T = world.n_steps
        id_vera = [mese["seme_giornata_vera"] + d]
        ids_notte = list(range(mese["seme_notte"] + d * versioni, mese["seme_notte"] + (d + 1) * versioni))

        tetto_stanotte = tetto_notte
        if tetto_notte is not None and giorni_op is not None and ((dow0 + d - 2) % 7) not in giorni_op:
            tetto_stanotte = 0

        # Notte (gemello): tutti i candidati sulle versioni di domani, dallo stato di stasera
        # (un lancio per ogni layout diverso: i piani condividono il layout di stasera)
        medie, batteria, dispersione, spenti = [], [], [], []
        for cell, gruppo in _gruppi(candidati):
            F.applica(world, _con_layout(stati["gemello"], cell, tetto_stanotte))
            notte = _simula(world, [lista[i] for _, i, _ in gruppo], ids_notte, ex["dispositivo"], modo=modo)
            medie.append(derived(notte["kpi"], world, econ)[metrica].mean(1))             # [k]
            b, dsp, sp = _stato_lasciato(notte["state"], esagoni_inizio, soglia_noleggio)  # [k], [k], [k]
            batteria.append(b), dispersione.append(dsp), spenti.append(sp)
        medie, batteria, dispersione, spenti = (torch.cat(x) for x in (medie, batteria, dispersione, spenti))
        # `peso_spenti` e' una PENALE: si sottrae. Un veicolo che nessuno puo' noleggiare e' un veicolo
        # tolto dalla flotta, quindi col peso a 1 costa quanto la quota di servizio che si porta via.
        punteggio = (medie + pesi["peso_batteria"] * batteria + pesi["peso_dispersione"] * dispersione
                     - pesi["peso_spenti"] * spenti)
        scelto = int(torch.argmax(punteggio))
        for k, n in enumerate(nomi):
            righe_notte.append([scheda.nome, d, n, round(float(medie[k]), 6), round(float(batteria[k]), 4),
                                round(float(dispersione[k]), 4), round(float(spenti[k]), 4),
                                round(float(punteggio[k]), 6), int(k == scelto)])

        # Giorno: la giornata vera, per le due traiettorie, ognuna dal proprio stato
        for traiettoria, k in (("gemello", scelto), ("oggi", i_base)):
            _, i_piano, cell = candidati[k]
            partenza = _con_layout(stati[traiettoria], cell, tetto_stanotte)
            if traiettoria == "gemello":
                spostati.append(int(partenza.pop("_spostamenti_notturni", 0)))
            F.applica(world, partenza)
            # per esagono SEMPRE, anche con `esecuzione.per_esagono: false`: quella voce spegne la tabella
            # grande delle versioni di domani, qui sono due giornate al giorno e non pesano
            giorno = _simula(world, [lista[i_piano]], id_vera, ex["dispositivo"], per_esagono=True, modo=modo)
            perse[traiettoria].append(giorno["lost_by_hour_cell"][0, 0])
            der = derived(giorno["kpi"], world, econ)
            riga = [scheda.nome, d, date[d - 1] if date else "", traiettoria, nomi[k], id_vera[0],
                    *(int(giorno["kpi"][n][0, 0]) for n in KPI_NAMES),
                    *(round(float(der[n][0, 0]), 6) for n in der if n not in KPI_NAMES)]
            righe_mese.append(riga)
            fine = F.estrai(giorno["state"], 0, 0)
            stati[traiettoria] = F.a_mezzanotte(fine, T)
            F.salva(cartella / "stati" / f"giorno_{d:02d}_{traiettoria}.npz", stati[traiettoria], world.cells,
                    istante=f"fine giorno {d}", origine=f"{scheda.nome}/{traiettoria}/{nomi[k]}")
        stampa(f"  giorno {d:2d}: scelto {nomi[scelto]:32s} ({metrica} atteso {float(medie[scelto]):.4f}, "
               f"oggi {float(medie[i_base]):.4f})  [{time.perf_counter() - t0:.0f} s]")

    nomi_der = [n for n in derived(notte["kpi"], world, econ) if n not in KPI_NAMES]
    with open(cartella / "mese.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "giorno", "data", "traiettoria", "candidato", "giornata", *KPI_NAMES, *nomi_der])
        w.writerows(righe_mese)
    with open(cartella / "notti.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "giorno", "candidato", f"{metrica}_atteso", "batteria_attesa",
                    "dispersione_attesa", "spenti_attesi", "punteggio", "scelto"])
        w.writerows(righe_notte)
    dove_perde.salva(cartella, perse, world0.cells)
    riassunto = _riassunto(righe_mese, nomi_der, metrica)
    info = {"formato_mese": FORMATO_MESE, "run": scheda.nome, "giorni": giorni, "versioni_di_domani": versioni,
            "date": date, "tappa": 2 if date else 1, "perse_ora_esagono": dove_perde.FILE,
            "candidati": nomi, "metrica": metrica, "stato_lasciato": pesi, "esagoni_inizio": esagoni_inizio,
            "secondi": round(time.perf_counter() - t0, 1),
            "modalita": modo.get("mode", "early"),
            "versioni": {"fleettwin": adattatore.versione_git(__import__("fleettwin")),
                         "fleettwin_run": adattatore.versione_git(__import__("ftrun"))},
            "spostamenti_notturni": {"tetto": tetto_notte, "per_giorno": spostati,
                                     "totale": sum(spostati), "token": 2 * sum(spostati)},
            "riassunto": riassunto, "avvisi_scheda": scheda.avvisi,
            "limiti": [("ogni giorno usa la domanda della sua data (lam_days), meteo e calendario compresi"
                        if date else "ogni giornata ha lo stesso tipo di giorno (feriale/festivo dal calendario)"),
                               "candidati = piani della griglia, più i layout dati in candidati.layout (uno con il piano di oggi)",
                               ("spostamenti notturni: il layout si applica INTERO e GRATIS, quindi il "
                                "risultato è un limite superiore, non un piano eseguibile"
                                if tetto_notte is None else
                                f"spostamenti notturni: al massimo {tetto_notte} veicoli a notte, "
                                f"{2 * sum(spostati)} token in tutto sul mese")]}
    (cartella / "mese.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    stampa(f"Mese: {riassunto['gemello'][metrica]:.4f} gemello contro {riassunto['oggi'][metrica]:.4f} oggi "
           f"({metrica}, media sui giorni); giorni in cui il gemello fa meglio: {riassunto['giorni_gemello_meglio']}/{giorni}")
    stampa(f"Archivio: {cartella}")
    return cartella


def _gruppi(candidati: list) -> list:
    """I candidati raggruppati per layout, nell'ordine in cui compaiono: [(cell|None, [candidati...]), ...]."""
    out = []
    for c in candidati:
        for cell, gruppo in out:
            if cell is c[2]:
                gruppo.append(c)
                break
        else:
            out.append((c[2], [c]))
    return out


def _con_layout(stato: dict, cell, massimo=None) -> dict:
    """Lo stato di stasera con i veicoli spostati VERSO il layout `cell` (None = nessuno spostamento).

    `massimo` = quanti veicoli al massimo l'operatore puo' spostare stanotte.
      - None: il layout si applica intero. E' il LIMITE SUPERIORE, non un piano: dice quanto varrebbe
        avere la flotta dove serve, senza chiedersi chi la sposta (il 10/12 voleva dire, ogni notte, diversi
        turni interi di lavoro: molto più di quello che un turno ha davvero).
      - un numero: la notte avvicina lo stato al layout il piu' possibile dentro quel tetto. Partono i
        veicoli degli esagoni che ne hanno PIU' di quanti il layout ne vuole, i piu' fermi per primi e
        solo quelli sani e liberi; arrivano negli esagoni che ne vogliono di piu'.
    """
    if cell is None:
        return stato
    s = dict(stato)
    cell = cell.to(torch.int64)
    if massimo is None:
        s["cell"] = cell.clone()
        s["_spostamenti_notturni"] = int((cell != stato["cell"].to(torch.int64)).sum())
        return s
    dove = stato["cell"].to(torch.int64).clone()
    n_celle = int(max(int(dove.max()), int(cell.max()))) + 1
    manca = torch.bincount(cell, minlength=n_celle) - torch.bincount(dove, minlength=n_celle)
    libero = (stato["fault"] == 0) & (stato["busy"] <= 0)
    arrivi = [c for c in torch.argsort(manca, descending=True).tolist() if manca[c] > 0]
    mosse = 0
    for v in torch.argsort(stato["idle"], descending=True).tolist():
        if mosse >= massimo or not arrivi:
            break
        da = int(dove[v])
        if not bool(libero[v]) or manca[da] >= 0:
            continue
        a = arrivi[0]
        dove[v], manca[da], manca[a] = a, manca[da] + 1, manca[a] - 1
        if manca[a] <= 0:
            arrivi.pop(0)
        mosse += 1
    s["cell"] = dove
    s["_spostamenti_notturni"] = mosse
    return s


def _stato_lasciato(stato_kmv: dict, esagoni_inizio: int, soglia_noleggio: float = 0.0) -> tuple:
    """Per ogni candidato, media sulle versioni di domani di: batteria media (0–1), dispersione
    (esagoni occupati a fine giornata / esagoni occupati all'inizio del mese) e SPENTI (quota di
    veicoli sotto la soglia di noleggio, cioe' che domani nessuno puo' prendere).

    Gli spenti servono perche' la MEDIA non vede la coda: col tetto 7 e i layout, il 10/12, la
    batteria media saliva mentre alcuni veicoli restavano spenti in periferia
    per quasi tutto il mese. Il furgone non li raggiunge: il contratto dice di dare la precedenza a
    quelli vicini, e un veicolo lontano e scarico non viene scelto mai.
    """
    soc = stato_kmv["soc"].to(torch.float64)                              # [K, M, V]
    batteria = soc.mean(dim=(1, 2)) / 1000.0
    spenti = (soc < soglia_noleggio).to(torch.float64).mean(dim=(1, 2))   # [K]
    cell = stato_kmv["cell"]
    K, M, V = cell.shape
    occupati = torch.zeros(K, M, dtype=torch.float64)
    for k in range(K):
        for m in range(M):
            occupati[k, m] = torch.unique(cell[k, m]).numel()
    dispersione = occupati.mean(1) / max(1, esagoni_inizio)
    return batteria.cpu(), dispersione.cpu(), spenti.cpu()


def _riassunto(righe, nomi_der, metrica) -> dict:
    col = ["run", "giorno", "data", "traiettoria", "candidato", "giornata", *KPI_NAMES, *nomi_der]
    per = {t: [dict(zip(col, r)) for r in righe if r[3] == t] for t in TRAIETTORIE}
    out = {}
    for t, rs in per.items():
        out[t] = {n: round(sum(float(r[n]) for r in rs) / len(rs), 6) for n in (*KPI_NAMES, *nomi_der)}
    out["giorni_gemello_meglio"] = sum(1 for a, b in zip(per["gemello"], per["oggi"]) if float(a[metrica]) > float(b[metrica]))
    out["giorni_pari"] = sum(1 for a, b in zip(per["gemello"], per["oggi"]) if float(a[metrica]) == float(b[metrica]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scheda")
    ap.add_argument("--archivio")
    ap.add_argument("--sovrascrivi", action="store_true")
    ap.add_argument("--modello-citta")
    args = ap.parse_args(argv)
    try:
        esegui(args.scheda, args.archivio, args.sovrascrivi, modello_citta=args.modello_citta)
    except (SchedaNonValida, FileExistsError, NotImplementedError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
