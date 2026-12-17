"""Due controlli della Scheda nati il 17/12 da due lanci caduti dalla pagina: il layout deve avere
la flotta della Scheda, e il mese deve stare dentro le date del file dei giorni."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from ftrun import orchestratore as orc
from ftrun.scheda import SchedaNonValida, leggi

ESEMPI = Path(__file__).resolve().parents[1] / "esempi"


@pytest.fixture
def mese(tmp_path):
    """La Scheda del mese di prova su un file dei giorni finto: dieci date, dal lunedì 2 novembre."""
    cartella = tmp_path / "modello-finto-dei-controlli"
    cartella.mkdir()
    date = np.array([f"2026-11-{g:02d}" for g in range(2, 12)])
    np.savez(cartella / "giorni.npz", day_dates=date, lam_days=np.zeros(1))
    d = yaml.safe_load((ESEMPI / "scheda_mese_prova.yaml").read_text())
    d["mondo"]["modello_citta"] = str(cartella)
    d["mondo"]["scenario"]["nome_file"] = "giorni"
    d["mondo"]["giornate"]["prima_data"] = "2026-11-02"
    d["mese"]["giorni"] = 10
    return d


def _leggi(tmp_path, d):
    p = tmp_path / "scheda.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return leggi(p)


def test_il_mese_deve_stare_dentro_le_date_del_file(tmp_path, mese):
    _leggi(tmp_path, mese)                                   # dieci giorni su dieci date: ci sta
    mese["mese"]["giorni"] = 11
    with pytest.raises(SchedaNonValida) as e:
        _leggi(tmp_path, mese)
    assert "solo 10 giorni" in str(e.value) and "2026-11-11" in str(e.value)
    mese["mondo"]["giornate"]["prima_data"] = "2026-11-09"   # partendo dopo ne restano tre
    mese["mese"]["giorni"] = 3
    _leggi(tmp_path, mese)
    mese["mese"]["giorni"] = 4
    with pytest.raises(SchedaNonValida, match="solo 3 giorni"):
        _leggi(tmp_path, mese)


def test_il_layout_deve_avere_la_flotta_della_scheda(tmp_path, mese):
    layout = tmp_path / "disposizione.npz"
    np.savez(layout, cell=np.zeros(5, dtype=np.int64))
    mese["candidati"]["layout"] = [str(layout)]
    mese["flotta"]["veicoli"] = 5
    _leggi(tmp_path, mese)
    mese["flotta"]["veicoli"] = 7
    with pytest.raises(SchedaNonValida) as e:
        _leggi(tmp_path, mese)
    assert "dispone 5 veicoli" in str(e.value) and "ne chiede 7" in str(e.value)
    mese["candidati"]["layout"] = "osservato"                # senza file, qualunque flotta va bene
    _leggi(tmp_path, mese)


def test_il_catalogo_ha_i_mesi_da_gennaio_a_novembre():
    import datetime
    voci = orc.MOSSE["mese_simulato"].insieme
    assert len(voci) == 11 and "aprile_2026" in voci and "dicembre_2026" not in voci
    for nome, cambi in voci.items():
        prima = datetime.date.fromisoformat(cambi[("mondo", "giornate", "prima_data")])
        assert prima.weekday() == 0 and prima.day <= 7, nome                    # il primo lunedì
        assert prima.month == cambi[("mondo", "scenario", "month")], nome
