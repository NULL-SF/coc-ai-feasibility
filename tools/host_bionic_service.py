"""Offline Bionic service with an IPC relay out of its rootless network namespace."""
import os,select,signal,socket,subprocess,sys,threading,time,uuid
try:
    from .probe_host_bionic import command,STAGE
except ImportError:
    from probe_host_bionic import command,STAGE

def relay():
    if '--relay-tcp' in sys.argv:peer=socket.create_connection(('127.0.0.1',27042))
    else:
        peer=socket.socket(socket.AF_UNIX);peer.connect('\0/ipc/frida.sock')
    while True:
        readable,_,_=select.select([0,peer],[],[])
        for source in readable:
            data=os.read(0,65536) if source==0 else peer.recv(65536)
            if not data:return
            if source==0:peer.sendall(data)
            else:sys.stdout.buffer.write(data);sys.stdout.buffer.flush()

class HostBionicService:
    def __init__(self,port=0,*,gadget=False):self.gadget=gadget;self.port=port;self.server=None;self.server_pid=None;self.relays=[];self.stopping=False;self.components=[];self.component_counter=0;self.component_lock=threading.Lock()
    def start(self):
        self.ipc_root=STAGE/'ipc'/uuid.uuid4().hex
        self.log=(STAGE/'host-service.log').open('ab')
        server_command=command(component_binary=STAGE/'gadget_component',ipc_root=self.ipc_root) if self.gadget else command('/component/frida-server',['-l','unix:/ipc/frida.sock','-P','-C','--policy-softener=internal','-d','/ipc/frida-agent'],component_binary=STAGE/'host_component',ipc_root=self.ipc_root)
        self.server=subprocess.Popen(server_command,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            children=open(f'/proc/{self.server.pid}/task/{self.server.pid}/children').read().split()
            if children:
                self.server_pid=int(children[0]);break
            time.sleep(.05)
        if not self.server_pid:raise RuntimeError('Bionic server child missing')
        self.listener=socket.socket();self.listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        self.listener.bind(('127.0.0.1',self.port));self.listener.listen();self.listener.settimeout(.5)
        self.port=self.listener.getsockname()[1];self.address=f'127.0.0.1:{self.port}'
        self.thread=threading.Thread(target=self._accept,daemon=True);self.thread.start();time.sleep(.3)
        return self
    def _accept(self):
        while not self.stopping:
            try:client,_=self.listener.accept()
            except socket.timeout:continue
            except OSError:return
            client.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            threading.Thread(target=self._connection,args=(client,),daemon=True).start()
    def _connection(self,client):
        helper=subprocess.Popen(['nsenter','-t',str(self.server_pid),'-U','-n','--preserve-credentials','--',sys.executable,__file__,'--relay-tcp' if self.gadget else '--relay'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        self.relays.append(helper)
        def upload():
            try:
                while True:
                    data=client.recv(65536)
                    if not data:break
                    helper.stdin.write(data);helper.stdin.flush()
            except (OSError,ValueError):pass
            finally:
                try:helper.stdin.close()
                except OSError:pass
        thread=threading.Thread(target=upload,daemon=True);thread.start()
        try:
            while True:
                data=os.read(helper.stdout.fileno(),65536)
                if not data:break
                client.sendall(data)
        except OSError:pass
        finally:
            try:client.shutdown(socket.SHUT_RDWR)
            except OSError:pass
            client.close();helper.terminate();helper.wait()
    def component(self):
        with self.component_lock:return self._component()
    def _component(self):
        if self.gadget:return self.server_pid
        self.component_counter+=1
        log_path=STAGE/f'component-{os.getpid()}-{self.component_counter}.log'
        stream=log_path.open('w')
        process=subprocess.Popen(['nsenter','-t',str(self.server_pid),'-U','-m','-n','--root','--wd=/','--preserve-credentials','--',
            '/data/local/tmp/coc-native/android_native_host','/data/local/tmp/coc-native/lib/libg.so'],
            env=dict(os.environ,LD_LIBRARY_PATH='/apex/com.android.runtime/lib64/bionic:/apex/com.android.runtime/lib64:/apex/com.android.art/lib64:/extra/lib64:/system/lib64:/data/local/tmp/coc-native/lib'),
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+15;pid=None
        while time.monotonic()<deadline:
            text=log_path.read_text()
            if 'HOST_PID=' in text:pid=int(text.split('HOST_PID=')[1].splitlines()[0])
            if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in text:break
            if process.poll() is not None:raise RuntimeError(text)
            time.sleep(.05)
        else:raise RuntimeError('Host component initialization timeout')
        self.components.append((process,pid,stream))
        callback=getattr(self,'on_component',None)
        if callback:callback(pid)
        return pid
    def release_component(self,pid):
        for entry in self.components[:]:
            process,owned_pid,stream=entry
            if owned_pid!=pid:continue
            try:os.kill(owned_pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            process.wait(timeout=10);stream.close();self.components.remove(entry);return
    def close(self):
        self.stopping=True
        if hasattr(self,'listener'):self.listener.close()
        for process,pid,stream in self.components[:]:self.release_component(pid)
        if self.server_pid:
            try:os.kill(self.server_pid,signal.SIGTERM)
            except ProcessLookupError:pass
        if self.server:
            try:os.killpg(self.server.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            self.server.wait()
        for helper in self.relays:
            if helper.poll() is None:helper.terminate()
        if hasattr(self,'log'):self.log.close()
    def __enter__(self):
        try:return self.start()
        except BaseException:self.close();raise
    def __exit__(self,*exc):self.close()

if __name__=='__main__':
    if '--relay' in sys.argv or '--relay-tcp' in sys.argv:relay()
