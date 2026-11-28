"""Full-profile stock, progression, capacities and import-bypass regressions."""
from copy import deepcopy
import json
from engine_runtime import OUT, ROOT
from full_configuration import choices, stock, POLICY, SUPPORTED
from defense_configuration import edit
from extended_scenario import validate_scenario


def run():
    source=json.loads((OUT/'th11-original-controls.json').read_text())
    rows=[];rejected=[]
    def reject(name, fn):
        try:fn()
        except ValueError as exc:rejected.append({'case':name,'error':str(exc)})
        else:raise AssertionError(name+' accepted')
    for th in SUPPORTED:
        result=edit(source,{'op':'full_configuration','defender_townhall':th,'attacker_townhall':th});s=result['scenario'];o=choices(th)
        assert s['configuration_policy']==POLICY and result['constraints']['known_bounds_passed']
        assert edit(s,{'op':'full_configuration'})['scenario']==s
        assert len(s['layout']['heroFlags'])==o['hero_slots']
        for group, expected in stock(th).items():
            from collections import Counter
            assert Counter(b['data'] for b in s['layout'][group])==expected
        assert all(b['level']==b['max_level'] for b in result['constraints']['objects'])
        assert all(h['level']==h['max_level'] for h in result['constraints']['heroes'])
        assert not s['actions'];validate_scenario(s)
        rows.append({'townhall':th,'buildings':len(s['layout']['buildings']),'traps':len(s['layout']['traps']),
                     'hero_slots':o['hero_slots'],'capacities':o['capacities']})
    s=edit(source,{'op':'full_configuration','defender_townhall':11,'attacker_townhall':11})['scenario']
    assert choices(11)['capacities']['army']==260 and choices(11)['capacities']['spells']==11
    assert 1000064 not in stock(3)['buildings'] and stock(4)['buildings'][1000064]==1
    assert all('Big Boy' not in o['name'] and not o['name'].startswith('Trap ') for o in choices(11)['army'])
    assert all(level==11 for level in s['attacker']['character_item_upgrades'][1::2])
    for op in [{'op':'level','group':'buildings','object_id':s['layout']['buildings'][0]['id'],'level':1},
               {'op':'hero_level','data':28000000,'level':1}]:reject('manual level forbidden',lambda op=op:edit(s,op))
    reject('army overflow',lambda:edit(s,{'op':'full_configuration','selection':{'army':[{'data':4000000,'count':261}]}}))
    reject('spell overflow',lambda:edit(s,{'op':'full_configuration','selection':{'spells':[{'data':26000002,'count':6}]}}))
    reject('TH11 locked troop',lambda:edit(s,{'op':'full_configuration','selection':{'army':[{'data':4000053,'count':1}]}}))
    reject('defender siege',lambda:edit(s,{'op':'full_configuration','selection':{'defender_reinforcements':[{'id':4000051,'cnt':1}]}}))
    reject('two siege machines',lambda:edit(s,{'op':'full_configuration','selection':{'attacker_reinforcements':[{'id':4000051,'cnt':2}]}}))
    reject('hero slots',lambda:edit(s,{'op':'full_configuration','selection':{'heroes':choices(11)['heroes']}}))
    reject('duplicate equipment',lambda:edit(s,{'op':'full_configuration','selection':{'equipment':{'28000000':[90000000,90000000]}}}))
    reject('beyond pinned townhall',lambda:edit(s,{'op':'full_configuration','townhall':SUPPORTED[-1]+1}))
    for name,mutate in [
        ('missing building',lambda v:v['layout']['buildings'].pop()),
        ('underlevel troop',lambda v:v['army'][0].update(level=1)),
        ('underlevel equipment',lambda v:v['attacker']['character_item_upgrades'].__setitem__(1,0)),
        ('attacker capacity spoof',lambda v:v['attacker'].update(castle_total=999)),
        ('empty ammunition',lambda v:next(b for b in v['layout']['buildings'] if b['data']==1000021).update(ammo=0))]:
        altered=deepcopy(s);mutate(altered);reject(name,lambda:validate_scenario(altered))
    assert stock(16)['buildings'][1000008]==3 and stock(16)['buildings'][1000009]==4
    assert 1000008 not in stock(17)['buildings'] and stock(17)['buildings'][1000009]==2
    assert 1000031 not in stock(17)['buildings']
    assert stock(18)['buildings'][1000011]==2 and stock(18)['buildings'][1000102]==2
    top=edit(source,{'op':'full_configuration','defender_townhall':18,'attacker_townhall':18})['scenario']
    assert 'wp_lvl' not in next(b for b in top['layout']['buildings'] if b['data']==1000001)
    assert all(g['m_pGuardianUpgradeLevel']==4 for g in top['layout']['guardian_manager']['m_pGuardians'])
    assert sum('minilvl' in b for b in top['layout']['buildings'])==59
    siege=next(o for o in choices(18)['army'] if o['siege'])
    own=edit(top,{'op':'full_configuration','selection':{'army':[{'data':4000000,'count':1},{'data':siege['data'],'count':3}]}})
    assert own['constraints']['known_bounds_passed']
    reject('own siege overflow',lambda:edit(top,{'op':'full_configuration','selection':{'army':[{'data':siege['data'],'count':4}]}}))
    for name,mutate in [('mini level omitted',lambda v:next(b for b in v['layout']['buildings'] if 'minilvl' in b).pop('minilvl')),
                        ('guardian underlevel',lambda v:v['layout']['guardian_manager']['m_pGuardians'][0].update(m_pGuardianUpgradeLevel=0))]:
        altered=deepcopy(top);mutate(altered);reject(name,lambda:validate_scenario(altered))
    before=[(b['data'],b['x'],b['y']) for g in ('buildings','traps','heroFlags') for b in s['layout'][g]]
    changed=edit(s,{'op':'full_configuration','selection':{'army':[{'data':4000000,'count':100}]}})['scenario']
    assert [(b['data'],b['x'],b['y']) for g in ('buildings','traps','heroFlags') for b in changed['layout'][g]]==before
    sampled=edit(s,{'op':'randomize','seed':456})['scenario'];validate_scenario(sampled)
    out={'passed':True,'townhalls':rows,'negative_cases':rejected,'composition_preserves_layout':True,
         'official_full_equivalence_verified':False,'training_started':False}
    (ROOT/'android-runtime/full-configuration-verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':True,'townhalls':len(rows),'negative_cases':len(rejected)}))
if __name__=='__main__':run()
