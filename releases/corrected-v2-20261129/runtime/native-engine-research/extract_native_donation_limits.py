"""Query pinned original donation rules; never infer caps from recipient barracks.

e80500(data, castle_lvl0) is called by fa7010 with d55580(avatar).
d55580 reads avatar+158, populated from castle_lvl by d6f664..d6f6b0.
The resulting manifest is evidence, not certification of all special eligibility.
"""
import hashlib
import json
import sys
from engine_runtime import ROOT, OUT
from original_data_catalog import catalog
sys.path.insert(0, str(ROOT))
from coc_battle import HeadlessBattle


def main():
    units = list(catalog('characters'))
    castles = len(catalog('buildings')[1000014]['rows'])
    with HeadlessBattle(backend='android') as battle:
        battle.reset(json.loads((OUT/'th11-clan-war.json').read_text()))
        r = battle.runtime
        script = r.session.create_script(r'''
        const b=Process.getModuleByName('libg.so').base;
        const lookup=new NativeFunction(b.add(0xe875b0),'pointer',['int','int','int']);
        const eligible=new NativeFunction(b.add(0xe80290),'bool',['pointer']);
        const minimum=new NativeFunction(b.add(0xe80660),'int',['pointer']);
        const maximum=new NativeFunction(b.add(0xe80500),'int',['pointer','int']);
        rpc.exports={query(ids,castles){return ids.map(id=>{
          const p=lookup(id,3,3);if(p.isNull())throw Error('Missing original data '+id);
          return {id,can_donate:eligible(p),min_level0:minimum(p),
            max_level0_by_castle:Array.from({length:castles},(_,i)=>maximum(p,i))};
        });}};
        ''')
        script.load()
        rows = script.exports_sync.query(units, castles)
        # Prove the caller argument against the native avatar rather than a label.
        native_castle = r.call(0xd55580, battle.env.defender)
        assert native_castle == battle.env.scenario['defender']['castle_lvl']
        result = {'apk_version':'18.647.5','asset_version':'18.647.3',
            'source_entries':{'max':'0xe80500','min':'0xe80660','can_donate':'0xe80290',
                              'caller':'0xfa70b0','castle_getter':'0xd55580'},
            'castle_argument_verified':True,'castle_level0':native_castle,
            'special_eligibility_fully_verified':False,'units':rows,
            'source_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()}
        path=OUT/'native-donation-limits.json'
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'path':str(path),'units':len(rows),'castle_levels':castles,
                          'castle_argument_verified':True}),flush=True)


if __name__=='__main__':main()
