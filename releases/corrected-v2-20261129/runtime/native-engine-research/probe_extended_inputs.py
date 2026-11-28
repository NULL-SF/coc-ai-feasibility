"""Fresh original Android component input probe, with owned-process cleanup."""
import argparse
import gzip
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from engine_runtime import ROOT, OUT
from android_native_bridge import AndroidNativeRuntime, SCRIPT
from battle_environment import BattleEnvironment
from extended_battle_inputs import make_home, make_avatar, fill_inventory
from original_battle_commands import queue
from original_battle_mode import load_original_attack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', type=Path)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mechanics', action='store_true')
    parser.add_argument('--snapshot-stride', type=int, choices=(1, 16), default=16)
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text())
    adb = [str(ROOT / 'android-runtime/sdk/platform-tools/adb'), '-s', 'emulator-5580']
    pid = None
    report = {'official_client_reference': False, 'scenario': scenario, 'error': None}
    began = time.monotonic()
    try:
        logpath = '/data/local/tmp/coc-native/extended-input-probe.log'
        subprocess.run(adb + ['shell', 'env LD_LIBRARY_PATH=/data/local/tmp/coc-native/lib /data/local/tmp/coc-native/android_native_host /data/local/tmp/coc-native/lib/libg.so > ' + logpath + ' 2>&1 < /dev/null &'], check=True)
        for _ in range(100):
            log = subprocess.check_output(adb + ['shell', 'cat', logpath], text=True)
            if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:
                break
            time.sleep(.1)
        pid = int(log.split('HOST_PID=')[1].splitlines()[0])
        initpath = args.output.with_suffix('.initialization.json')
        subprocess.run([sys.executable, str(Path(__file__).with_name('initialize_android_engine.py')), str(pid), '--output', str(initpath)], check=True)
        init = json.loads(initpath.read_text())
        if init['stage'] != 'ready':
            raise RuntimeError(init.get('error'))
        r = AndroidNativeRuntime(pid)
        env = BattleEnvironment.__new__(BattleEnvironment)
        env.runtime, env.scenario = r, scenario
        env.home = make_home(r, scenario['layout'])
        env.attacker = make_avatar(r, scenario.get('attacker'))
        env.defender = make_avatar(r, scenario.get('defender'))
        env.inventory = fill_inventory(r, env.attacker, scenario['army'] + scenario.get('spells', []) + scenario.get('heroes', []))
        env.mode = r.alloc(0x98)
        r.call(0x102da60, env.mode)
        report["mode_info"] = load_original_attack(r, env.mode, env.home, env.defender, env.attacker, scenario)
        env.level = r.read64(env.mode + 16)
        env.step_index = 0
        env.commands, env.queued, env.names = [], [], {}
        observer = r.session.create_script("""const b=Process.getModuleByName('libg.so').base;let results=[];Interceptor.attach(b.add(0xe06d9e),{onEnter(){results.push({pointer:this.context.r13.toString(),result:this.context.rax.toInt32()});}});rpc.exports={take(){return results;}};""")
        observer.load()
        mechanics = None
        if args.mechanics:
            from original_mechanics_observer import attach
            mechanics = attach(r)
        report['avatar_arrays'] = {}
        for label, avatar in [('attacker', env.attacker), ('defender', env.defender)]:
            report['avatar_arrays'][label] = {hex(off): env.integer(r.read64(avatar + off) + 12) for off in (0x18, 0x38, 0x1c8, 0x1d8)}
        manager = r.read64(env.level + 0x68)
        castle = r.read64(manager + 0x1b0)
        if castle:
            storage = r.call(0xf0f450, castle)
            if storage:
                report['castle_storage'] = {'housing': r.call(0xf77200, storage), 'pointer': hex(storage),
                                             'rows': env.integer(r.read64(storage + 0x18) + 12)}
        inventory = [dict(x, pointer=hex(x['pointer'])) for x in env.inventory]
        report['initial'] = r.rpc.observe(hex(env.level), hex(env.mode), hex(env.attacker), inventory, 0)
        report['frames'] = [report['initial']]
        report['checksums'] = [report['initial']['native_checksum']]
        batched = r.session.create_script('const api=(()=>{' + SCRIPT.replace('rpc.exports={', 'return {').replace('rpc.exports.call(', 'api.call(') + """})();
rpc.exports={advance(mode,level,attacker,inventory,start,count,stride){let frames=[],checksums=[],ended=false;for(let i=0;i<count;i++){api.call(0x102eb00,[mode]);let step=start+i+1;let checksum=Number(api.call(0x1031c60,[mode,'0','1','1']))>>>0;checksums.push(checksum);ended=!!ptr(level).add(0x40).readPointer().add(0x1ba).readU8();if(step%stride===0||ended||i===count-1)frames.push(api.observe(level,mode,attacker,inventory,step));if(ended)break;}return {frames,checksums,ended};}};""")
        batched.load()
        actions = {}
        for a in scenario.get('actions', []):
            actions.setdefault(a['step'], []).append(a)
        while env.step_index < args.steps:
            for action in actions.get(env.step_index, []):
                queue(env, action)
            boundary = min([s for s in actions if s > env.step_index] + [env.step_index + 240, args.steps])
            result = batched.exports_sync.advance(hex(env.mode), hex(env.level), hex(env.attacker), inventory, env.step_index, boundary - env.step_index, args.snapshot_stride)
            env.step_index += len(result['checksums'])
            report['checksums'].extend(result['checksums'])
            report['frames'].extend(result['frames'])
            if result['ended']:
                break
        report['queued'] = env.queued
        report['command_results'] = observer.exports_sync.take()
        if mechanics:
            report['native_mechanic_events'] = mechanics.exports_sync.events()
        report['final'] = report['frames'][-1]
    except Exception as exc:
        report.update(error=str(exc), traceback=traceback.format_exc())
    finally:
        report['seconds'] = time.monotonic() - began
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix == '.gz':
            with gzip.open(args.output, 'wt', compresslevel=1) as stream:
                json.dump(report, stream, separators=(',', ':'))
        else:
            args.output.write_text(json.dumps(report, indent=2))
        if pid:
            subprocess.run(adb + ['shell', 'kill', '-9', str(pid)], stdout=subprocess.DEVNULL)
    print(json.dumps({k: v for k, v in report.items() if k not in ('scenario', 'initial', 'frames', 'final', 'queued', 'checksums', 'command_results')}, indent=2))
    if report['error']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
