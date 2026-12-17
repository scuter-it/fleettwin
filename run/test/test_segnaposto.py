"""I riferimenti segnaposto: stessa forma dei veri, nessun numero vero dentro.

Questi test saltano da soli dove `riferimenti/` non c'e' — cioe' nella copia pubblica del
codice, che e' esattamente il posto in cui il segnaposto serve. Dove il file vero c'e', e'
li' che possono accorgersi di una deriva fra i due.
"""

import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ftrun.segnaposto import SEGNAPOSTO, VERI, pare_sentinella

veri_mancanti = pytest.mark.skipif(
    not (VERI / "milano.yaml").exists(),
    reason="i riferimenti veri non ci sono: e' la copia pubblica, e va bene cosi'")


def foglie(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from foglie(v, f"{p}.{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from foglie(v, f"{p}[{i}]")
    else:
        yield p, d


def test_i_quattro_file_ci_sono():
    for n in ("milano.yaml", "economia.yaml", "rimozioni_per_esagono.csv", "zone.csv"):
        assert (SEGNAPOSTO / n).exists(), f"manca {n}: rigenera con python -m ftrun.segnaposto"


@veri_mancanti
@pytest.mark.parametrize("nome", ["milano.yaml", "economia.yaml"])
def test_stesse_chiavi_del_file_vero(nome):
    """Se qualcuno aggiunge una chiave al file vero e scorda il segnaposto, il codice
    pubblico si rompe su un KeyError invece che su un numero finto. Meglio saperlo qui."""
    vere = {k for k, _ in foglie(yaml.safe_load((VERI / nome).read_text()))}
    seg = {k for k, _ in foglie(yaml.safe_load((SEGNAPOSTO / nome).read_text()))}
    assert vere == seg, (f"chiavi diverse in {nome}: solo nel vero {sorted(vere - seg)}, "
                         f"solo nel segnaposto {sorted(seg - vere)}. "
                         f"Rigenera con python -m ftrun.segnaposto")


@veri_mancanti
def test_nessun_importo_vero_nel_segnaposto():
    """Il controllo che conta: `offusca.py` e' lineare, una sola ancora in euro lo annulla."""
    eco = yaml.safe_load((VERI / "economia.yaml").read_text())
    importi = {v for _, v in foglie(eco)
               if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 100}
    assert importi, "non ho trovato nessun importo nel file vero: il test non sta provando niente"
    for f in SEGNAPOSTO.iterdir():
        testo = f.read_text()
        for x in importi:
            fuori = re.compile(r"(^|[^0-9.,])" + re.escape(f"{x:g}") + r"([^0-9]|$)", re.M)
            assert not fuori.search(testo), f"{x:g} compare in {f.name}"


def test_le_sentinelle_sopravvivono():
    """`costi.soglia_token_compresi: capacita_turni` NON e' un valore, e' una parola che il
    codice confronta: sostituirla fa finire una stringa dentro una sottrazione."""
    eco = yaml.safe_load((SEGNAPOSTO / "economia.yaml").read_text())
    assert eco["costi"]["soglia_token_compresi"] == "capacita_turni"
    mil = yaml.safe_load((SEGNAPOSTO / "milano.yaml").read_text())
    assert mil["modello_citta_congelato"]["destinazione_spostamenti"] == "zone_bonus"
    assert mil["osservato"]["area_servizio"] == "observed"


def test_pare_sentinella_distingue_parola_e_prosa():
    assert pare_sentinella("capacita_turni")
    assert pare_sentinella("observed")
    assert not pare_sentinella("Misure del 10/12 su un seme solo")
    assert not pare_sentinella("a" * 30)


def test_gli_esagoni_non_sono_di_milano():
    """Dove l'operatore trova rimozioni e dove stanno le zone bonus e' informazione
    operativa: le celle del segnaposto stanno intorno a (45.0, 9.0), non al Duomo."""
    h3 = pytest.importorskip("h3")
    with (SEGNAPOSTO / "zone.csv").open() as f:
        celle = [r["h3"] for r in csv.DictReader(f)]
    assert celle
    duomo = h3.latlng_to_cell(45.4642, 9.1900, 8)
    for c in celle:
        assert h3.grid_distance(c, duomo) > 20, f"{c} e' troppo vicina a Milano"


def test_il_valutatore_gira_col_segnaposto(tmp_path):
    """Lo scopo di tutto: senza il file vero il codice parte lo stesso."""
    fuori = subprocess.run(
        [sys.executable, "-c",
         "import os; os.environ['FTRUN_RIFERIMENTI'] = r'%s';"
         "from ftrun.valutatore import RIFERIMENTI_PREDEFINITI as R; print(R)"
         % (SEGNAPOSTO / "milano.yaml")],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert fuori.returncode == 0, fuori.stderr
    assert "segnaposto" in fuori.stdout
