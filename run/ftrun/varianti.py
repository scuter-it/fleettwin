"""Lo stesso mese in piu' mondi: da una Scheda ne scrive N, uguali tranne il seme del mondo.

PERCHE' ESISTE. Il 14/12 un mese solo diceva un certo vantaggio; gli stessi identici parametri in
otto mondi diversi ne davano in media poco piu' di meta', e il mese di partenza era il piu' fortunato degli otto. Un
numero misurato su un mondo solo non e' una misura, e' un aneddoto. Da allora ogni confronto si fa su
piu' mondi, e queste Schede si scrivevano a mano, tre volte di fila, sbagliando ogni tanto una chiave.

COSA CAMBIA E COSA NO. Cambia `seme_giornata_vera` (quale giornata esce davvero) e, di conseguenza,
`seme_notte` (le versioni di domani su cui il gemello decide): sono mondi diversi, non decisioni
diverse. Non cambia nient'altro, perche' se cambiasse anche una manopola il confronto fra i mondi non
direbbe piu' se e' il mondo a fare la differenza o la manopola.

I SEMI VANNO DISTANZIATI, NON CONTATI. Il Simulatore non estrae dal seme del mese: estrae
dall'identificativo della singola giornata, che e' `seme_giornata_vera + giorno` (`ftrun/mese.py`).
Quindi due mesi con semi 1 e 2, lunghi trenta giorni, usano 29 giornate su 30 con LE STESSE
estrazioni, spostate di un giorno: sembrano otto mondi e sono otto volte quasi lo stesso mondo. Fino
al 16/12/2026 era cosi' per tutti i gruppi di semi che avevamo (`p`, `p_netta`, `p_netta64`,
`demo-17/mondi`), e il Valutatore su piu' semi lo diceva — 28 coppie con estrazioni in comune — senza
che nessuno collegasse il suo avviso a questa riga. Da qui il passo: il NOME del mondo resta
`_seme1 … _seme8`, il VALORE del seme e' distanziato di `PASSO_VERA`.

E non basta distanziarli: le giornate vere non devono mai finire nemmeno fra le versioni notturne di
un altro mondo. `controlla_identificativi` lo verifica prima di scrivere qualunque cosa, con lo
stesso conto di `ftrun/valutatore_semi.py`. Se non torna, non scrive: meglio fermarsi che produrre
otto Schede che sembrano indipendenti e non lo sono.

Uso:
    python -m ftrun.varianti esempi/scheda_demo_finale.yaml --quanti 8 --uscita esempi/conferma
    python -m ftrun.varianti esempi/scheda_demo_finale.yaml --quanti 8 --uscita esempi/conferma \\
        --layout riferimenti/layout/cercata_seme1.npz --prefisso c_cercata
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

PASSO_NOTTE = 1000       # i semi delle notti di due mondi non devono mai sovrapporsi
PASSO_VERA = 1000        # ne' quelli delle giornate vere: un mese lungo al massimo 31 giorni ci sta
                         # dentro con larghezza, e il nome del mondo resta `_seme1 … _seme8`


def _giornate(seme_vera: int, giorni: int) -> set:
    """Gli identificativi delle giornate vere di un mese: `seme_giornata_vera + giorno`, giorno da 1."""
    return set(range(seme_vera + 1, seme_vera + giorni + 1))


def _notti(seme_notte: int, giorni: int, versioni: int) -> set:
    """Gli identificativi delle versioni di domani: `seme_notte + giorno * versioni`, giorno da 1."""
    return set(range(seme_notte + versioni, seme_notte + (giorni + 1) * versioni))


def controlla_identificativi(schede: list) -> None:
    """Nessuna estrazione in comune fra i mondi: ne' giornata con giornata, ne' giornata con notte.

    E' il controllo che il 16/12 mancava. Lo stesso conto lo rifa' `ftrun.valutatore_semi` sugli
    Archivi, ma allora i run sono gia' girati: qui si paga solo la scrittura di otto file.
    """
    insiemi = []
    for nome, d in schede:
        m, giorni = d["mese"], int(d["mese"]["giorni"])
        versioni = int(m["versioni_di_domani"])
        insiemi.append((nome, _giornate(int(m["seme_giornata_vera"]), giorni),
                        _notti(int(m["seme_notte"]), giorni, versioni)))
    for i, (nome_a, vere_a, notti_a) in enumerate(insiemi):
        for nome_b, vere_b, notti_b in insiemi[i + 1:]:
            comuni = (vere_a | notti_a) & (vere_b | notti_b)
            if comuni:
                quante = len(vere_a & vere_b)
                raise ValueError(
                    f"{nome_a} e {nome_b} riuserebbero {len(comuni)} estrazioni in comune "
                    f"({quante} fra le giornate vere): non sarebbero due mondi, sarebbero due volte "
                    f"quasi lo stesso mondo. Allarga PASSO_VERA o PASSO_NOTTE, oppure accorcia il mese.")


def etichette_dei_mondi(quanti: int | None, primo_seme: int = 1, etichette=None) -> list:
    """I numeri che compaiono nel nome dei mondi: `1 2 3 …`, oppure quelli chiesti uno per uno.

    Sono NOMI, non semi: il seme vero lo calcola `varianti` moltiplicando per `PASSO_VERA`. Chi
    chiama con `1 101 201 301` — l'abitudine nata il 14/12, quando il valore del seme era anche il
    nome — ottiene gli stessi quattro mondi di prima nei nomi e quattro mondi davvero distanti nei
    semi.
    """
    if etichette is None:
        if quanti is None:
            raise ValueError("dire quanti mondi, oppure come si chiamano uno per uno")
        etichette = [primo_seme + k for k in range(quanti)]
    etichette = [int(e) for e in etichette]
    if len(etichette) < 2:
        raise ValueError("servono almeno due mondi: con uno solo non si misura niente")
    if len(set(etichette)) != len(etichette):
        raise ValueError(f"due mondi con lo stesso nome: {etichette}; i nomi finiscono nelle cartelle "
                         "dell'Archivio, e il secondo cancellerebbe il primo")
    return etichette


def varianti(dati: dict, quanti: int | None, prefisso: str, layout: str | None = None,
             primo_seme: int = 1, etichette=None) -> list:
    """Le N Schede, gia' pronte da scrivere: [(nome, dati), ...]."""
    etichette = etichette_dei_mondi(quanti, primo_seme, etichette)
    base_notte = int(dati["mese"]["seme_notte"])
    out = []
    for k, etichetta in enumerate(etichette):
        d = copy.deepcopy(dati)
        # L'etichetta conta (il mondo si chiama `_seme3`), il valore del seme e' distanziato: se
        # fossero consecutivi i mesi si scambierebbero le giornate, vedi in testa al file.
        d["nome"] = f"{prefisso}_seme{etichetta}"
        d["mese"]["seme_giornata_vera"] = etichetta * PASSO_VERA
        d["mese"]["seme_notte"] = base_notte + k * PASSO_NOTTE * int(d["mese"]["versioni_di_domani"])
        if layout is not None:
            d["candidati"]["layout"] = [layout]
        out.append((d["nome"], d))
    controlla_identificativi(out)
    return out


def scrivi(percorso: Path, uscita: Path, quanti: int | None, prefisso: str | None = None,
           layout: str | None = None, primo_seme: int = 1, stampa=print, etichette=None) -> list:
    dati = yaml.safe_load(Path(percorso).read_text())
    uscita = Path(uscita).expanduser()
    uscita.mkdir(parents=True, exist_ok=True)
    fatti = []
    for nome, d in varianti(dati, quanti, prefisso or dati["nome"], layout, primo_seme, etichette):
        f = uscita / f"{nome}.yaml"
        f.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))
        fatti.append(f)
    stampa(f"{len(fatti)} Schede in {uscita}: {fatti[0].name} … {fatti[-1].name}"
           + (f"  (layout {layout})" if layout else ""))
    return fatti


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scheda")
    ap.add_argument("--quanti", type=int, default=None, help="quanti mondi (senza --semi: 8)")
    ap.add_argument("--uscita", default="esempi/conferma")
    ap.add_argument("--prefisso", default=None, help="il nome dei run; senza, quello della Scheda di partenza")
    ap.add_argument("--layout", default=None, help="un file F da mettere in candidati.layout al posto del suo")
    ap.add_argument("--primo-seme", type=int, default=1)
    ap.add_argument("--semi", type=int, nargs="+", default=None,
                    help="i nomi dei mondi uno per uno (1 2 3 4): al posto di --quanti/--primo-seme. "
                         "Sono nomi, non semi: il seme lo distanzia questo modulo")
    a = ap.parse_args(argv)
    if a.semi and a.quanti:
        ap.error("o --quanti, o --semi con i nomi dei mondi: insieme non si sa quale vince")
    scrivi(Path(a.scheda), Path(a.uscita), a.quanti or (None if a.semi else 8), a.prefisso, a.layout,
           a.primo_seme, etichette=a.semi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
