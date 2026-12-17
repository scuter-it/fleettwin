"""Il server della pagina: solo per questa macchina, solo strade fisse. Vedi `ftrun/pagina/__init__.py`."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .servizio import RADICE, Rifiuto, Servizio

WEB = Path(__file__).parent / "web"
FISSI = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/mentor.css": ("mentor.css", "text/css; charset=utf-8"), "/pagina.css": ("pagina.css", "text/css; charset=utf-8"),
         "/assets/scuter-logo.png": ("assets/scuter-logo.png", "image/png"),
         "/assets/scuter-fleet.jpg": ("assets/scuter-fleet.jpg", "image/jpeg")}
CORPO_MASSIMO = 8192
# Niente script, stili o immagini da fuori; niente richieste verso altri siti; la pagina non si incornicia.
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
ARCHIVIO_PREDEFINITO = "~/FleetTwin_dati/archivio"


class Gestore(BaseHTTPRequestHandler):
    servizio: Servizio = None

    def _manda(self, codice: int, corpo, tipo: str = "application/json; charset=utf-8") -> None:
        if not isinstance(corpo, bytes):
            corpo = json.dumps(corpo, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(codice)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(corpo)

    def _di_casa(self) -> bool:
        """Solo richieste fatte a 127.0.0.1 o localhost su questa porta (anche contro il DNS rebinding)."""
        porta = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{porta}", f"localhost:{porta}")

    def _rispondi(self, azione) -> None:
        try:
            self._manda(200, azione())
        except Rifiuto as e:
            self._manda(e.codice, {"errore": e.messaggio})
        except Exception as e:                        # un guaio nostro: la pagina resta in piedi e lo dice
            self._manda(500, {"errore": f"Errore interno ({type(e).__name__}). Guarda il terminale della pagina."})
            raise

    def do_GET(self) -> None:
        if not self._di_casa():
            return self._manda(403, b"Solo da questa macchina", "text/plain; charset=utf-8")
        url = urlsplit(self.path)
        s = self.servizio
        if url.query:
            return self._manda(404, b"Non trovato", "text/plain")
        if url.path == "/favicon.ico":
            return self._manda(204, b"", "image/x-icon")
        if url.path == "/api/stato":
            return self._rispondi(s.stato)
        if url.path == "/api/mesi":
            return self._rispondi(s.mesi)
        if url.path == "/api/lancio":
            return self._rispondi(s.stato_lancio)
        if url.path.startswith("/api/rapporto/"):
            return self._rispondi(lambda: s.rapporto(unquote(url.path.removeprefix("/api/rapporto/"))))
        if url.path not in FISSI:
            return self._manda(404, b"Non trovato", "text/plain")
        nome, tipo = FISSI[url.path]
        self._manda(200, (WEB / nome).read_bytes(), tipo)

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        s = self.servizio
        strade = {"/api/bozza": ({"domanda", "base"}, lambda c: s.bozza(c["domanda"], c["base"])),
                  "/api/lancia": ({"id", "approvata"}, lambda c: s.lancia(c["id"], c["approvata"])),
                  "/api/chiedi": ({"run", "impronta", "domanda"}, lambda c: s.chiedi(c["run"], c["impronta"], c["domanda"])),
                  "/api/lettura": ({"run", "impronta"}, lambda c: s.lettura(c["run"], c["impronta"]))}
        if url.path not in strade or url.query:
            return self._manda(404, {"errore": "Strada non prevista."})
        origine = f"http://{self.headers.get('Host', '')}"
        if (not self._di_casa() or self.headers.get("Origin", origine) != origine
                or self.headers.get("X-FleetTwin-Request") != "pagina"):
            return self._manda(403, {"errore": "Solo richieste della pagina, da questa macchina."})
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._manda(415, {"errore": "Serve JSON."})
        try:
            lunghezza = int(self.headers.get("Content-Length", "0"))
            if not 0 < lunghezza <= CORPO_MASSIMO:
                return self._manda(413, {"errore": "Richiesta troppo lunga."})
            corpo = json.loads(self.rfile.read(lunghezza))
        except (ValueError, UnicodeError):
            return self._manda(400, {"errore": "La richiesta non è JSON."})
        chiavi, azione = strade[url.path]
        if not isinstance(corpo, dict) or set(corpo) != chiavi:
            return self._manda(400, {"errore": f"Servono esattamente queste voci: {', '.join(sorted(chiavi))}."})
        self._rispondi(lambda: azione(corpo))

    def log_message(self, *_):                        # domande e risultati non finiscono nel terminale
        pass


def servi(servizio: Servizio, porta: int) -> ThreadingHTTPServer:
    gestore = type("GestoreDellaPagina", (Gestore,), {"servizio": servizio})
    return ThreadingHTTPServer(("127.0.0.1", porta), gestore)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="La pagina unica di FleetTwin: dalla domanda al verdetto.")
    ap.add_argument("--archivio", default=ARCHIVIO_PREDEFINITO, help=f"l'Archivio dei mesi (predefinito {ARCHIVIO_PREDEFINITO})")
    ap.add_argument("--base", action="append", help="una Scheda di base da cui partire; si può ripetere "
                                                    "(predefinito: esempi/scheda_mese_*.yaml)")
    ap.add_argument("--modello-citta", help="sostituisce mondo.modello_citta, come in ftrun.scheda")
    ap.add_argument("--porta", type=int, default=8765)
    a = ap.parse_args(argv)
    basi = a.base or sorted((RADICE / "esempi").glob("scheda_mese_*.yaml"))
    servizio = Servizio(a.archivio, basi, modello_citta=a.modello_citta)
    try:
        server = servi(servizio, a.porta)
    except OSError:
        raise SystemExit(f"La porta {a.porta} è occupata: chiudi l'altra pagina o scegli --porta.") from None
    st = servizio.stato()
    print(f"FleetTwin, la pagina: http://127.0.0.1:{server.server_port}   (Ctrl+C per chiudere)", flush=True)
    print(f"  Archivio: {servizio.archivio}", flush=True)
    print(f"  Schede di base: {', '.join(b['nome'] + ('' if b['valida'] else ' (NON VALIDA)') for b in st['basi'])}", flush=True)
    print(f"  Motore linguistico: {st['motore']['nome'] if st['motore'] else st['senza_motore']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
