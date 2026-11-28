"""Compare inventory indexing with the archived pre-change implementation."""
import ast,hashlib,json,random,time,zipfile
from pathlib import Path
import coc_battle.spatial as spatial
from training.layout_tasks import task_from_record

def main():
    root=Path('runs/layout-exploration-20261116');reference=json.loads((root/'inventory-reference.json').read_text())
    with zipfile.ZipFile(reference['source_snapshot']) as archive:source=archive.read('coc_battle/spatial.py')
    assert hashlib.sha256(source).hexdigest()==reference['source_sha256']['coc_battle/spatial.py']
    tree=ast.parse(source);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SpatialObserver')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_items')
    namespace=dict(vars(spatial));exec(compile(ast.Module(body=[node],type_ignores=[]),'<archived-inventory-reference>','exec'),namespace)
    original=namespace['_items'];catalog=json.loads((root/'catalog.json').read_text());rng=random.Random(719)
    cases=[]
    for th in range(1,19):cases.extend([r for r in catalog['eligible'] if r['entry']['townhall']==th][:2])
    old_time=0.;new_time=0.;checked=0
    for i,row in enumerate(cases):
        s,p=task_from_record(row,96000+i);observer=spatial.SpatialObserver(s,p)
        options=[o for g in ('army','spells','heroes','reinforcements') for o in observer.context['attack_options'][g]]
        ids=[o['type_id'] for o in options]
        observer.scenario['army']=[dict(data=ident,count=rng.randrange(20)) for ident in ids[:10]]
        observer.scenario.setdefault('attacker',{})['alliance_units']=[dict(id=ident,cnt=rng.randrange(10)) for ident in ids[-10:]]
        observer.command_history=[dict(data=rng.choice(ids),kind=rng.choice(('hero','troop','reinforcement')),source=rng.choice(('army','donated')),result=rng.choice((0,0,1))) for _ in range(100)]
        rows=[dict(type_id=rng.choice(ids),team=rng.choice((0,1,None)),category=rng.choice(('unit','effect','building'))) for _ in range(500)]
        frame=dict(inventory=[dict(data=ident,count=rng.randrange(30)) for ident in ids])
        native=dict(donations=[dict(data=ident,count=rng.randrange(10)) for ident in ids[-8:]])
        for phase in ('draft','battle'):
            for native_state in (None,native):
                for actual in (None,frame):
                    expected=original(observer,actual,rows,native_state,phase)
                    result=observer._items(actual,rows,native_state,phase)
                    assert result==expected,(row['entry']['id'],phase)
                    for _ in range(10):
                        begin=time.perf_counter();original(observer,actual,rows,native_state,phase);old_time+=time.perf_counter()-begin
                        begin=time.perf_counter();observer._items(actual,rows,native_state,phase);new_time+=time.perf_counter()-begin
                    checked+=1
    result=dict(passed=True,cases=len(cases),identical_inventory_states=checked,reference_source_sha256=hashlib.sha256(source).hexdigest(),reference_seconds=old_time,indexed_seconds=new_time,speedup=old_time/new_time)
    (root/'inventory-index-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
