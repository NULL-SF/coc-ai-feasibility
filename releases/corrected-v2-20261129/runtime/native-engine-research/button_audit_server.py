"""Private real-engine server for the manual/Playwright button audit.

Never changes the user's saved configuration or the server on port 8766.
"""
import json
import signal
import threading
import urllib.request
from functools import partial
from pathlib import Path
import tempfile
import time

from engine_runtime import ROOT
from saved_configuration import SavedConfiguration
import serve_original_battle as service


def main():
    out = ROOT / 'android-runtime/full-button-audit'
    out.mkdir(exist_ok=True)
    with urllib.request.urlopen('http://127.0.0.1:8766/api/configuration/saved') as r:
        snapshot = json.load(r)
    (out / 'source.json').write_text(json.dumps(snapshot, indent=2))
    folder = tempfile.TemporaryDirectory(prefix='coc-real-button-audit-')
    service.configurations = SavedConfiguration(Path(folder.name) / 'saved.json')
    service.configurations.save(snapshot['scenario'], 0)
    probes = {}

    class Handler(service.Handler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == '/audit/editor':
                from original_layout_session import get_session
                from verify_editor_transitions import PROBE
                editor = get_session()
                try:
                    with editor.lock:
                        pid = editor.scene.pid
                        if pid not in probes:
                            probes[pid] = editor.scene.runtime.session.create_script(PROBE)
                            probes[pid].load()
                        value = probes[pid].exports_sync.inspect()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps(value).encode())
                except Exception as e:
                    self.send_error(500, str(e))
                return
            super().do_GET()

    server = service.ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=str(ROOT/'visualization')))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:' + str(server.server_port)
    (out / 'url.txt').write_text(base)
    print('PRIVATE_URL', base, flush=True)
    try:
        started = time.monotonic()
        result = service.battle.create(snapshot['scenario'])
        print('MAIN_READY', round(time.monotonic()-started, 2), result.get('error'), flush=True)
        while True:
            signal.pause()
    finally:
        from original_layout_session import get_session
        get_session().stop()
        service.battle.stop()
        server.shutdown()
        folder.cleanup()


if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    main()
