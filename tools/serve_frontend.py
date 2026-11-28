"""Static viewer and streaming same-origin API proxy. No engine imports."""
import argparse
import json
import urllib.request
import urllib.error
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

class Handler(SimpleHTTPRequestHandler):
    backend='http://127.0.0.1:8766'
    def do_GET(self):
        if self.path.startswith('/api/'):
            return self.proxy()
        if self.path=='/' or self.path.startswith('/?'):
            self.path='/original.html'
        if self.path.split('?')[0] in ('/coverage.html','/original-matrix.html'):
            self.send_response(302);self.send_header('Location',self.backend+self.path);self.end_headers();return
        return super().do_GET()
    def do_POST(self):
        if not self.path.startswith('/api/'):
            self.send_error(404);return
        self.proxy()
    def proxy(self):
        size=int(self.headers.get('Content-Length',0))
        if size>4*1024*1024:
            self.send_error(413);return
        data=self.rfile.read(size) if self.command=='POST' else None
        req=urllib.request.Request(self.backend+self.path,data=data,method=self.command,
            headers={'Content-Type':self.headers.get('Content-Type','application/json')})
        headers_sent=False
        try:
            try:response=urllib.request.urlopen(req,timeout=160)
            except urllib.error.HTTPError as exc:response=exc
            with response:
                self.send_response(response.status)
                for k in ['Content-Type','Content-Length','Cache-Control']:
                    if response.headers.get(k):self.send_header(k,response.headers[k])
                self.send_header('Connection','close');self.end_headers();headers_sent=True;self.close_connection=True
                while block:=response.read1(64*1024):self.wfile.write(block);self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError):pass
        except (urllib.error.URLError,TimeoutError) as exc:
            if not headers_sent:
                raw=json.dumps({'error':'Battle backend unavailable'}).encode()
                self.send_response(502);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            self.close_connection=True

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8770);p.add_argument('--backend',default=Handler.backend);args=p.parse_args()
    from urllib.parse import urlsplit
    u=urlsplit(args.backend)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost') or u.path not in ('','/'):
        p.error('Expected a loopback HTTP backend')
    Handler.backend=args.backend.rstrip('/')
    root=Path(__file__).resolve().parent.parent/'frontend'
    print(f'Frontend http://127.0.0.1:{args.port}; API proxy {Handler.backend}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,directory=str(root))).serve_forever()
if __name__=='__main__':main()
