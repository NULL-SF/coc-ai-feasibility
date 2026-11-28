"""Verify current service through an isolated, temporary real SSH -L tunnel.

Uses throwaway keys and a loopback-only unprivileged sshd. Does not change the
user's SSH keys/config or claim to measure their laptop/VSCode connection.
"""
import asyncio,json,os,pwd,socket,subprocess,tempfile,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def port():
 with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def wait_port(number,process):
 deadline=time.monotonic()+8
 while time.monotonic()<deadline:
  if process.poll() is not None:raise RuntimeError('Temporary SSH process exited')
  try:
   with socket.create_connection(('127.0.0.1',number),timeout=.2):return
  except OSError:time.sleep(.05)
 raise TimeoutError('Temporary SSH listener did not start')

def run():
 from playwright.async_api import async_playwright
 with tempfile.TemporaryDirectory(prefix='coc-forward-check-') as folder:
  tmp=Path(folder);ssh_port,forward_port=port(),port();user=pwd.getpwuid(os.getuid()).pw_name
  for name in ('host','client'):
   subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(tmp/name)],check=True)
  (tmp/'authorized_keys').write_text((tmp/'client.pub').read_text());(tmp/'authorized_keys').chmod(0o600)
  (tmp/'known_hosts').write_text(f'[127.0.0.1]:{ssh_port} '+(tmp/'host.pub').read_text())
  (tmp/'sshd_config').write_text(f'''Port {ssh_port}
ListenAddress 127.0.0.1
HostKey {tmp/'host'}
PidFile {tmp/'sshd.pid'}
AuthorizedKeysFile {tmp/'authorized_keys'}
StrictModes no
UsePAM no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers {user}
AllowTcpForwarding local
PermitOpen 127.0.0.1:8766
MaxSessions 0
LogLevel ERROR
''')
  sshd=ssh=None
  with (tmp/'sshd.log').open('w+') as daemon_log,(tmp/'ssh.log').open('w+') as client_log:
   try:
    sshd=subprocess.Popen(['/usr/sbin/sshd','-D','-e','-f',str(tmp/'sshd_config')],stdout=subprocess.DEVNULL,stderr=daemon_log)
    wait_port(ssh_port,sshd)
    ssh=subprocess.Popen(['ssh','-N','-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','StrictHostKeyChecking=yes','-o','IdentitiesOnly=yes','-o',f'UserKnownHostsFile={tmp/"known_hosts"}','-i',str(tmp/'client'),'-p',str(ssh_port),'-L',f'127.0.0.1:{forward_port}:127.0.0.1:8766',f'{user}@127.0.0.1'],stdout=subprocess.DEVNULL,stderr=client_log)
    wait_port(forward_port,ssh)
    base=f'http://127.0.0.1:{forward_port}'
    for path in ('/api/view-state','/api/configuration/townhalls','/api/scenario'):
     with urllib.request.urlopen(base+path,timeout=20) as r:
      assert 'application/json' in r.headers['Content-Type'];value=json.load(r)
      if path=='/api/view-state':assert value.get('error') is None and value.get('frame')
      if path=='/api/configuration/townhalls':assert value['townhalls']==list(range(1,19))
    with urllib.request.urlopen(base+'/api/video',timeout=20) as r:assert r.read(4)==b'COCF'
    async def browser_check():
     async with async_playwright() as p:
      browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
      await page.goto(base);await page.wait_for_function('frameMeta!==null && transportMode==="vp8" && !cameraBusy',timeout=60000)
      await page.wait_for_timeout(1000);assert not errors,errors
      assert await page.evaluate('performance.now()-window.lastFrameAt<2000')
      for path,condition in [('/configuration.html','report!==null'),('/editor.html','state!==null')]:
       await page.goto(base+path);await page.wait_for_function(condition,timeout=20000);assert not errors,errors
      await browser.close();return errors
    errors=asyncio.run(browser_check())
    report={'passed':True,'transport':'real SSH local forwarding via temporary loopback sshd','backend':'127.0.0.1:8766','json_endpoints':3,'video_magic_verified':True,'browser_pages':3,'vp8_frame_displayed':True,'browser_errors':errors,'user_vscode_link_directly_verified':False,'persistent_ssh_configuration_changed':False}
    (ROOT/'android-runtime/forwarding-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
   except Exception:
    for log in (daemon_log,client_log):log.flush();log.seek(0);print(log.read()[-1500:])
    raise
   finally:
    for process in (ssh,sshd):
     if process:
      process.terminate()
      try:process.wait(timeout=5)
      except subprocess.TimeoutExpired:process.kill();process.wait()
if __name__=='__main__':run()
