"""Real native snapshots, writer, offline decoder, corruption rejection."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coc_battle import HeadlessBattle
from coc_battle.dataset import EpisodeWriter,iter_episode_frames
from engine_runtime import ROOT,OUT
from probe_first_battle import SCENARIO

scenario=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
scenario['layout']=SCENARIO
with HeadlessBattle() as env:
    first=env.reset(scenario);expected=[first['state']]
    writer=EpisodeWriter(ROOT/'android-runtime/dataset-smoke',env)
    for _ in range(3):
        step=env.frame['step']
        actions=[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+8]
        batch=env.advance(8,actions);expected.extend(batch['frames']);writer.append(batch,decisions=actions)
    writer.finish(terminated=False,truncated=True,reason='verification_budget')
    assert list(iter_episode_frames(writer.path))==expected
    file=writer.path/'000001.bin.gz';original=file.read_bytes();file.write_bytes(original[:-1])
    try:list(iter_episode_frames(writer.path))
    except (ValueError,EOFError):pass
    else:raise AssertionError('Corrupt gzip accepted')
    file.write_bytes(original)
    assert list(iter_episode_frames(writer.path))==expected
    report={'passed':True,'frames_equal':len(expected),'corruption_rejected':True,'artifact':str(writer.path)}
    (ROOT/'android-runtime/dataset-roundtrip-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
