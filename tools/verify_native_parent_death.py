"""Verify that abrupt loss of an owned sampler also stops its native engine."""
import argparse,hashlib,json,os,signal,subprocess,sys,time,uuid
from pathlib import Path

def child(path):
    import tools.host_bionic_service as module
    original=module.command
    def command(*args,**kwargs):
        kwargs['component_binary']=Path('android-runtime/host-bionic/host_component-parent-death').resolve()
        return original(*args,**kwargs)
    module.command=command
    with module.HostBionicService() as service:
        pid=service.component()
        path.write_text(json.dumps(dict(owner=os.getpid(),engine=pid,server=service.server_pid)))
        while True:time.sleep(1)

def alive(pid):
    try:return Path('/proc',str(pid),'stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False

def main():
    from training.process_rollout import _pidfd_open,_pidfd_signal
    root=Path('runs/layout-exploration-20261116');path=root/f'parent-death-{uuid.uuid4().hex}.json'
    owned=[];log=(root/'parent-death-test.log').open('ab')
    owner=subprocess.Popen([sys.executable,__file__,'--child',str(path)],stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+30
        while not path.exists() and owner.poll() is None and time.monotonic()<deadline:time.sleep(.1)
        assert path.exists(),'Native test worker did not become ready'
        ids=json.loads(path.read_text());assert ids['owner']==owner.pid
        for key in ('engine','server'):owned.append((key,ids[key],_pidfd_open(ids[key])))
        assert all(alive(pid) for key,pid,fd in owned)
        owner.kill();owner.wait(timeout=5);start=time.monotonic()
        while any(alive(pid) for key,pid,fd in owned) and time.monotonic()-start<5:time.sleep(.05)
        result=dict(passed=all(not alive(pid) for key,pid,fd in owned),seconds=time.monotonic()-start,
            engine_stopped=not alive(ids['engine']),server_stopped=not alive(ids['server']),owner_killed=True,
            candidate_sha256=hashlib.sha256(Path('android-runtime/host-bionic/host_component-parent-death').read_bytes()).hexdigest())
        assert result['passed'],result
        (root/'native-parent-death-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:
        if owner.poll() is None:owner.kill();owner.wait(timeout=5)
        for key,pid,fd in owned:
            if alive(pid):
                try:_pidfd_signal(fd,signal.SIGTERM)
                except ProcessLookupError:pass
            os.close(fd)
        path.unlink(missing_ok=True);log.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',type=Path);a=parser.parse_args()
    if a.child:child(a.child)
    else:main()
