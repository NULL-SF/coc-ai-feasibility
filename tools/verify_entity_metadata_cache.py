"""Compare complete dynamic entity rows with the archived pre-cache encoder."""
import ast,hashlib,json,random,time,zipfile
from pathlib import Path
import coc_battle.spatial as spatial
from training.layout_tasks import task_from_record

def main():
    root=Path('runs/layout-exploration-20261116');ref=json.loads((root/'entity-metadata-reference.json').read_text())
    with zipfile.ZipFile(ref['source_snapshot']) as archive:source=archive.read('coc_battle/spatial.py')
    assert hashlib.sha256(source).hexdigest()==ref['source_sha256']['coc_battle/spatial.py']
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='SpatialObserver')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_row')
    namespace=dict(vars(spatial));exec(compile(ast.Module(body=[node],type_ignores=[]),'<archived-entity-encoder>','exec'),namespace);original=namespace['_row']
    catalog=json.loads((root/'catalog.json').read_text());cases=[];rng=random.Random(9914)
    for th in range(1,19):cases.extend([r for r in catalog['eligible'] if r['entry']['townhall']==th][:2])
    count=0;before=after=0.
    for case_index,record in enumerate(cases):
        s,p=task_from_record(record,99000+case_index);a=spatial.SpatialObserver(s,p);b=spatial.SpatialObserver(s,p)
        rows=a.build(phase='draft')['entities']
        for group in ('army','spells','heroes','reinforcements'):
            rows.extend(dict(type_id=option['type_id'],position=[1.5,2.25],level=option['level'],team=0,
                category='effect' if group=='spells' else 'unit',footprint=[1,1]) for option in a.context['attack_options'][group])
        rows+= [dict(type_id=0,position=[1,2],level=None,team=None,category='effect',footprint=[1,1])]
        for step in (0,8,16):
            for i,row in enumerate(rows):
                raw=dict(hp_raw=rng.randrange(10000),max_hp_raw=10000,attack_mode=rng.randrange(3),air_mode=bool(i%2),under_construction=bool(i%3==0),mini_level=i%4)
                if i%2:raw['ability_ready']=bool(i%3)
                x,y=row['position'];args=(raw,row['type_id'],x+(step/128 if row['category']=='unit' else 0),y,row['level'],row['team'],row['category'],row['footprint'],(case_index,i),dict(step=step))
                start=time.perf_counter();expected=original(a,*args);before+=time.perf_counter()-start
                start=time.perf_counter();actual=b._row(*args);after+=time.perf_counter()-start
                assert expected==actual,(record['entry']['id'],i,step)
                count+=1
    report=dict(passed=True,cases=len(cases),identical_dynamic_rows=count,reference_seconds=before,cached_seconds=after,
        row_encoder_speedup=before/after,cache_info=spatial._entity_metadata_features.cache_info()._asdict(),reference_sha256=hashlib.sha256(source).hexdigest())
    (root/'entity-metadata-cache-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
