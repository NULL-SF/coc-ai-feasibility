"""Expand onto prepared dedicated guests once the user grants KVM access."""
import json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bootstrap_training_guests import setup
ROOT=Path(__file__).resolve().parents[1]

def main(root):
    marker=root/'guest-expansion.json'
    while True:
        settings_path=root/'runtime-settings.json'
        if settings_path.exists() and json.loads(settings_path.read_text()).get('backend')=='host-bionic':
            marker.write_text(json.dumps(dict(state='using_verified_host_bionic',note='Training uses independent host processes; dedicated Android guests are no longer queued'),indent=2));return
        if not os.access('/dev/kvm',os.R_OK|os.W_OK):
            marker.write_text(json.dumps(dict(state='waiting_for_kvm_access',required_command='sudo setfacl -m u:kemove:rw /dev/kvm'),indent=2));time.sleep(10);continue
        try:
            with ThreadPoolExecutor(max_workers=5) as executor:guests=list(executor.map(setup,range(5)))
            # Verify the original native engine on each new guest before routing
            # active study workers to it. No production emulator is touched.
            sys.path.insert(0,str(ROOT))
            from coc_battle import HeadlessBattle
            from training.curriculum import make_task
            from training.layout_exploration import random_full_plan
            import random
            def verify(guest):
                s,p=make_task();plan=random_full_plan(s,p,random.Random(38))
                with HeadlessBattle(guest['serial'],frida_address=guest['frida_address'],policy_observer=True,reuse_runtime=True, backend='android') as env:
                    env.reset(s,attack_options=p,army_plan=plan)
                    state=env.policy_state()
                    if not state['deployment_mask']:raise RuntimeError('Training guest native observation unavailable')
                    env.advance(8,[],endpoint_only=True)
                    return dict(serial=guest['serial'],step=env.frame['step'],passed=env.frame['step']==8)
            with ThreadPoolExecutor(max_workers=5) as executor:checks=list(executor.map(verify,guests))
            if not all(c['passed'] for c in checks):raise RuntimeError('Training guest verification failed')
            path=root/'runtime-settings.json';settings=json.loads(path.read_text())
            settings.update(rollout_workers=4,guests={f'cuda:{g["index"]}':dict(serial=g['serial'],frida_address=g['frida_address']) for g in guests},
                training_guest_expansion='dedicated guests verified; rollout workers switch at durable checkpoints')
            settings.pop('shared_guest_capacity',None)
            tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(settings,indent=2));tmp.replace(path)
            marker.write_text(json.dumps(dict(state='ready',guests=guests,checks=checks),indent=2));print('Dedicated guests verified and queued for training',flush=True);return
        except Exception as exc:
            marker.write_text(json.dumps(dict(state='retrying',error=repr(exc)),indent=2));print(repr(exc),flush=True);time.sleep(30)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
