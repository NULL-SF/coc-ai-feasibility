"""Generate a bounded maximum-level draft for an existing legal composition."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from coc_battle.configuration import edit_defense

parser=argparse.ArgumentParser()
parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
args=parser.parse_args()
result=edit_defense(json.loads(args.input.read_text()),{'op':'maximize_levels'})
args.output.write_text(json.dumps(result['scenario'],ensure_ascii=False,indent=2)+'\n')
args.output.with_suffix('.audit.json').write_text(json.dumps(result['constraints'],ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'output':str(args.output),'known_bounds_passed':result['constraints']['known_bounds_passed'],
                  'training_eligible':False,'equipment_maximized':False}),flush=True)
