"""Run the TH11 main scenario through original logic/views and export evidence."""
import argparse
import gzip
import hashlib
import json
import time
import traceback
from pathlib import Path
from engine_runtime import ROOT, OUT
from serve_original_battle import Battle
from original_mechanics_observer import attach


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=Path, default=OUT / 'th11-comprehensive.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'android-runtime/th11-visual')
    parser.add_argument('--max-steps', type=int, default=16000)
    parser.add_argument('--probe-hud', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = json.loads(args.scenario.read_text())
    report = {'official_client_reference': False, 'complete': False, 'error': None, 'captures': [],
              'scenario': str(args.scenario), 'scenario_sha256': hashlib.sha256(args.scenario.read_bytes()).hexdigest()}
    began = time.monotonic()
    b = Battle()
    original_progress = b.progress
    def progress(stage):
        print(stage, flush=True)
        original_progress(stage)
    b.progress = progress
    try:
        state = b.create(scenario)
        report['initial'] = state
        observer = attach(b.runtime)
        if args.probe_hud:
            hud = b.runtime.session.create_script("""const base=Process.getModuleByName('libg.so').base;rpc.exports={update(){let owner=base.add(0x194b618).readPointer();try{new NativeFunction(base.add(0x8956c0),'void',['pointer','float'],{exceptions:'steal'})(owner,.016);return {owner:owner.toString(),ok:true};}catch(e){return {owner:owner.toString(),ok:false,error:e.toString(),offset:e.context?e.context.pc.sub(base).toString():null};}}};""")
            hud.load()
            report['hud_probe'] = hud.exports_sync.update()
            print('HUD', report['hud_probe'], flush=True)
            if not report['hud_probe']['ok']:
                raise RuntimeError(report['hud_probe'])
            b.image()
        while True:
            step = b.env.step_index
            if step % 960 == 0 or b.frames[-1]['ended']:
                filename = f'frame-{step:05d}.jpg'
                (args.output / filename).write_bytes(b.jpeg)
                report['captures'].append(filename)
                print('step', step, 'destruction', b.frames[-1]['destruction'], 'commands', len(b.commands), flush=True)
            if b.frames[-1]['ended'] or step >= args.max_steps:
                break
            count = min(120, args.max_steps - step)
            actions = [dict(a, offset=a['step'] - step) for a in scenario['actions'] if step <= a['step'] < step + count]
            b.advance({'steps': count, 'actions': actions})
        report['complete'] = b.frames[-1]['ended']
        report['final'] = b.state()
        report['command_results'] = b.commands
        report['frames'] = len(b.frames)
        report['all_commands_accepted'] = len(b.commands) == len(scenario['actions']) and all(x['result'] == 0 for x in b.commands)
        report['native_mechanic_events'] = observer.exports_sync.events()
        with gzip.open(args.output / 'trace.json.gz', 'wt') as stream:
            json.dump({'scenario': scenario, 'frames': b.frames, 'commands': b.commands}, stream, separators=(',', ':'))
    except Exception as exc:
        report.update(error=b.error or str(exc), traceback=traceback.format_exc(), loading=b.loading)
    finally:
        report['seconds'] = time.monotonic() - began
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
        b.stop()
    print(json.dumps({k: v for k, v in report.items() if k not in ('initial', 'final', 'command_results')}, ensure_ascii=False, indent=2), flush=True)
    if report['error'] or not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
