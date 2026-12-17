"""Nella copia pubblica i riferimenti veri non ci sono: i test girano sui riferimenti segnaposto.

I valori del segnaposto sono inventati, quindi qui si prova che il codice gira e che i conti tornano,
non che un verdetto voglia dire qualcosa. Chi ha i propri riferimenti li indica con FTRUN_RIFERIMENTI.
"""

import os
from pathlib import Path

os.environ.setdefault("FTRUN_RIFERIMENTI", str(Path(__file__).resolve().parent.parent / "riferimenti" / "segnaposto" / "milano.yaml"))
