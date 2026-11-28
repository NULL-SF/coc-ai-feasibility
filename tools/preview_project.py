"""Preview the project showcase with Python's standard library."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
import webbrowser

ROOT = Path(__file__).resolve().parents[1]

class PreviewHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path == '/':
            self.send_response(302)
            self.send_header('Location', '/showcase/')
            self.end_headers()
            return
        super().do_GET()

    def send_head(self):
        requested = (ROOT / unquote(urlsplit(self.path).path).lstrip('/')).resolve()
        allowed = (ROOT / 'showcase', ROOT / 'docs/figures')
        if not any((requested == folder or folder in requested.parents) for folder in allowed):
            self.send_error(404)
            return None
        if requested.is_dir() and not (requested / 'index.html').is_file():
            self.send_error(404)
            return None
        return super().send_head()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='本地项目展示：无需模型、GPU或模拟器。')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), partial(PreviewHandler, directory=str(ROOT))) as server:
        url = f'http://127.0.0.1:{server.server_port}/showcase/'
        print(f'项目展示：{url}\nCtrl+C 退出；此页面展示截图与已有结果，不启动训练或模拟器。', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
