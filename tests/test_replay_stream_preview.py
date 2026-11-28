import io
import json
import struct
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import coc_battle  # Adds the native host modules to the existing import path.
from PIL import Image
from serve_original_battle import Handler


class PreviewStreamTest(unittest.TestCase):
    def test_preview_keeps_battle_metadata_and_original_capture(self):
        image = Image.effect_noise((1280, 720), 80).convert('RGB')
        capture = io.BytesIO()
        image.save(capture, 'JPEG', quality=95)
        original = capture.getvalue()
        target = SimpleNamespace(
            changed=threading.Condition(), revision=3, jpeg=original,
            image_metadata=dict(revision=3, step=1234, camera_revision=2,
                                battle_id='original-battle', width=1280, height=720))

        class PreviewHandler(Handler):
            def do_GET(self):
                self.serve_frames(target, False)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), PreviewHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            results = {}
            for query in ('', '?preview=1', '?preview=1&snapshot=1'):
                with urllib.request.urlopen(
                        f'http://127.0.0.1:{server.server_port}/api/frames{query}',
                        timeout=5) as response:
                    prefix = response.read(12)
                    self.assertEqual(prefix[:4], b'COCF')
                    header_size, payload_size = struct.unpack('<II', prefix[4:])
                    metadata = json.loads(response.read(header_size))
                    payload = response.read(payload_size)
                    results[query] = (metadata, payload)
            full, preview = results[''], results['?preview=1']
            self.assertEqual(full[1], original)
            self.assertEqual(target.jpeg, original)
            for key in ('step', 'camera_revision', 'battle_id', 'revision'):
                self.assertEqual(preview[0][key], full[0][key])
            self.assertEqual(Image.open(io.BytesIO(preview[1])).size, (960, 540))
            self.assertLess(len(preview[1]), len(full[1]) / 2)
            snapshot = results['?preview=1&snapshot=1']
            self.assertEqual(snapshot[0], preview[0])
            self.assertEqual(snapshot[1], preview[1])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)
