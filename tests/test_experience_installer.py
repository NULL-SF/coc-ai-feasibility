"""Exercise real local HTTP download/resume/hash paths, without public downloads."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('experience_installer',Path(__file__).resolve().parents[1]/'tools/install_experience.py')
installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)

class InstallerDownloadTests(unittest.TestCase):
    def test_cached_resume_ignored_range_and_corruption(self):
        payload=b'pinned simulator asset\n'*100
        calls=[];response_mode={'value':'resume'}
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                header=self.headers.get('Range');calls.append(header)
                offset=int(header.split('=')[1].split('-')[0]) if header and response_mode['value']=='resume' else 0
                data=payload[offset:]
                if response_mode['value']=='corrupt-once':
                    response_mode['value']='resume';data=b'x'*len(payload)
                full_length=len(data)
                if response_mode['value']=='cut-once':
                    response_mode['value']='resume';data=data[:len(data)//2]
                self.send_response(206 if offset else 200)
                if offset:self.send_header('Content-Range',f'bytes {offset}-{len(payload)-1}/{len(payload)}')
                self.send_header('Content-Length',str(full_length));self.end_headers();self.wfile.write(data)
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                cache=Path(directory);name='fixture.tar.gz'
                manifest={'base_url':f'http://127.0.0.1:{server.server_port}/','assets':{name:{'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}}}
                with patch.object(installer,'CACHE',cache),patch.object(installer,'MANIFEST',manifest),patch.object(installer.time,'sleep'):
                    partial=cache/(name+'.partial');partial.write_bytes(payload[:101])
                    target=installer.download(name)
                    self.assertEqual(target.read_bytes(),payload);self.assertEqual(calls[-1],'bytes=101-')
                    count=len(calls);installer.download(name);self.assertEqual(len(calls),count)
                    target.unlink();partial.write_bytes(payload[:99]);response_mode['value']='ignore-range'
                    self.assertEqual(installer.download(name).read_bytes(),payload)
                    target.unlink();response_mode['value']='cut-once';count=len(calls)
                    self.assertEqual(installer.download(name).read_bytes(),payload)
                    self.assertEqual(calls[count+1],'bytes=%d-'%(len(payload)//2))
                    target.unlink();response_mode['value']='corrupt-once';count=len(calls)
                    self.assertEqual(installer.download(name).read_bytes(),payload);self.assertEqual(len(calls)-count,2)
        finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main()
