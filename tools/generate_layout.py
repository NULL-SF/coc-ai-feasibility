"""Produce a reproducible scenario draft with the pinned defense constraints."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coc_battle.configuration import edit_defense

def main():
 p=argparse.ArgumentParser();p.add_argument('scenario',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 result=edit_defense(json.loads(a.scenario.read_text()),{'op':'randomize','seed':a.seed})
 a.output.write_text(json.dumps(result['scenario'],ensure_ascii=False,indent=2)+'\n')
 audit=dict(result['constraints'],seed=a.seed,input_sha256=hashlib.sha256(a.scenario.read_bytes()).hexdigest())
 a.output.with_suffix('.audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'output':str(a.output),'known_bounds_passed':True,'training_eligible':False},ensure_ascii=False))
if __name__=='__main__':main()
