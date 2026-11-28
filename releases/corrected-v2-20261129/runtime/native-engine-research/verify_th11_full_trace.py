"""Compare production fast-reader full frames with original slow headless frames."""
import gzip
import hashlib
import json
import urllib.request
from engine_runtime import ROOT


reference = json.load(gzip.open(ROOT / 'android-runtime/th11-loaded-headless-full.json.gz', 'rt'))
actual = json.load(urllib.request.urlopen('http://127.0.0.1:8766/api/export', timeout=180))
assert actual['scenario']['id'] == 'th11-comprehensive'
assert actual['frames'] == reference['frames'], 'Complete per-step state mismatch'
assert len(actual['commands']) == 57 and all(c['result'] == 0 for c in actual['commands'])
result = {'passed': True, 'official_client_reference': False,
          'all_complete_frames_equal': True, 'frames': len(actual['frames']), 'accepted_commands': 57,
          'final_step': actual['frames'][-1]['step'], 'final_destruction': actual['frames'][-1]['destruction'],
          'scope': 'production browser full trace with native bulk observer versus fresh original slow-reader headless trace',
          'source_hashes': {name: hashlib.sha256((ROOT / 'native-engine-research' / name).read_bytes()).hexdigest()
                            for name in ['native_fast_observer.py', 'native_visual_stepper.py', 'serve_original_battle.py', 'extended_battle_inputs.py', 'extended_scenario.py', 'scenario_visual_resources.py']}}
(ROOT / 'android-runtime/th11-production-full-state-verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
