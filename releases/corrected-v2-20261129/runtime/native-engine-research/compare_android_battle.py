"""Cross-runtime component comparison; explicitly not a full-client oracle."""
import argparse
import gzip
import json
import traceback
from android_native_bridge import AndroidNativeRuntime
from battle_environment import BattleEnvironment
from engine_runtime import OUT

def main():
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int);parser.add_argument('--case',default='baseline');args=parser.parse_args()
    reference=json.load(gzip.open(OUT/'matrix'/f'{args.case}.run1.json.gz','rt'))
    report={'official_client_reference':False,'scope':'same original libg; Android/Bionic component versus historical Unicorn component trace',
            'frames_compared':0,'mismatches':[],'error':None,'frames':[]}
    try:
        runtime=AndroidNativeRuntime(args.pid)
        env=BattleEnvironment.from_initialized_runtime(reference['scenario'],runtime)
        actions={}
        for action in reference['scenario']['actions']:actions.setdefault(action['step'],[]).append(action)
        inventory=[dict(x,pointer=hex(x['pointer'])) for x in env.inventory]
        for expected in reference['frames']:
            frame=runtime.rpc.observe(hex(env.level),hex(env.mode),hex(env.attacker),inventory,env.step_index)
            if not report['frames']:
                slow=env.observe()
                if slow!=frame:raise RuntimeError('Fast reader disagrees with original Python reader')
            report['frames'].append(frame);report['frames_compared']+=1
            if frame!=expected:
                differences={k:{'android':frame[k],'unicorn':expected[k]} for k in frame if frame[k]!=expected[k]}
                if len(report['mismatches'])<5:report['mismatches'].append({'step':env.step_index,'differences':differences})
            if frame['ended']:break
            for action in actions.get(env.step_index,[]):env.queue(action)
            env.step()
        report['completed']=report['frames'][-1]['ended']
        report['all_frames_equal']=not report['mismatches'] and report['frames_compared']==len(reference['frames'])
    except Exception as exc:
        report['error']=str(exc);report['traceback']=traceback.format_exc()
    with gzip.open(OUT/f'android-{args.case}-comparison.json.gz','wt') as stream:json.dump(report,stream)
    summary={k:v for k,v in report.items() if k!='frames'}
    (OUT/f'android-{args.case}-comparison-summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
