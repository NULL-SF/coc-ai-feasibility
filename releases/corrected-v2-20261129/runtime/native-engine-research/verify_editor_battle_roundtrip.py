"""An exported original layout reloads without coordinate migration or lost ticks."""
import json
import sys
from engine_runtime import ROOT
sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle


def run():
    path=ROOT/'android-runtime/editor-browser-saved-scenario.json'
    scenario=json.loads(path.read_text())
    expected={o['id']:(o['x']*512,o['y']*512) for key in ('buildings','traps','heroFlags') for o in scenario['layout'][key]}
    trajectories=[]
    with HeadlessBattle() as battle:
        for _ in range(2):
            state=battle.reset(scenario)['state']
            actual={o['id']:(o['x_raw'],o['y_raw']) for o in state['entities'] if o['id'] in expected}
            assert actual==expected,'Original serialized coordinates migrated or changed on reload'
            result=battle.advance(200)
            assert len(result['frames'])==200 and len(result['packed_frames'])==200
            trajectories.append([state]+result['frames'])
    assert trajectories[0]==trajectories[1],'Original repeated trajectory differs'
    result={'passed':True,'native_objects_checked':len(expected),'ticks_per_run':200,
            'complete_frames_compared':201,'runs':2,'rendering':False,
            'original_coordinate_version':2,'repeated_migration':False,
            'official_client_equivalence_verified':False}
    (ROOT/'android-runtime/editor-battle-roundtrip-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':run()
