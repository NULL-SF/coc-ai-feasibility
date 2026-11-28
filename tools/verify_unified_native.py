"""Exercise the public unified adapter against owned original native sessions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from coc_battle.unified_actions import PROTOCOL
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService


def choose(obs,op,*,quantity=1,position=(1,24),**fields):
    options=[x for x in obs['legal_actions'] if x['choices'][0]['value']==op and all(any(t['field']==k and t['value']==v for t in x['choices']) for k,v in fields.items())]
    if not options:raise AssertionError(dict(op=op,fields=fields,available=[x['choices'] for x in obs['legal_actions']]))
    x=options[0];px,py=position;cx=int(px*2);cy=int(py*2)
    return dict(protocol=PROTOCOL,choices=[dict(field=t['field'],value=t['value']) for t in x['choices']],quantity=quantity,
                position=dict(cell=cy*100+cx,offset_x=int((px*2-cx)*256),offset_y=int((py*2-cy)*256)),field_active=x['field_active'])


def perform(battle,requests,wait=1):
    results=[];clock=battle.env.env.integer(battle.env.env.level+0x60)
    for op,fields in requests:
        o=battle.observation();results.append(battle.apply(o,choose(o,op,**fields)))
        clock+=1
        assert results[-1]['ticks']==1 and battle.env.env.integer(battle.env.env.level+0x60)==clock
    o=battle.observation();results.append(battle.apply(o,choose(o,'wait',quantity=wait)))
    return dict(ticks=sum(r['ticks'] for r in results),commands=[c for r in results for c in r['commands']],
                submitted=sum(r['submitted'] for r in results),terminated=results[-1]['terminated'],command_ticks=[r['ticks'] for r in results[:-1]])


def main():
    out=ROOT/'runs/unified-tick-v2-20261122';out.mkdir(exist_ok=True,parents=True)
    s,_=make_task();p=permanent_attack_profile(18);rows=[]
    def save(name,**values):
        rows.append(dict(name=name,passed=True,**values));(out/'native-progress.json').write_text(json.dumps(rows,indent=2)+'\n');print(name,'passed',flush=True)
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        # Real mixed command list, then a new decision exactly one tick later.
        b=UnifiedBattle(env,s,p,dict(army=[dict(type_id=4000000,count=12),dict(type_id=4000001,count=3)],spells=[dict(type_id=26000000,count=1)]))
        obs=b.observation();budget=obs['command_budget'];assert budget==10,budget
        result=perform(b,[('deploy_troop',dict(resource=4000000,quantity=4)),('deploy_troop',dict(resource=4000001,quantity=3)),('cast_spell',dict(resource=26000000,position=(24,24)))]);assert result['ticks']==4 and result['submitted']==8,result
        nextobs=b.observation();assert nextobs['context']['clock']==obs['context']['clock']+4
        save('three_actions_three_ticks_plus_wait',budget=budget,result=result,next_budget=nextobs['command_budget'])
        b=UnifiedBattle(env,dict(s,battle_mode='clan_war'),p,dict(army=[dict(type_id=4000000,count=6)],spells=[dict(type_id=26000000,count=1)]))
        result=perform(b,[('deploy_troop',dict(resource=4000000,quantity=4)),('cast_spell',dict(resource=26000000,position=(24,24)))])
        assert result['ticks']==3 and result['submitted']==5
        save('clan_war_one_tick_per_action',result=result)
        # No wrapper-only requirement for an own ordinary troop, full gear or pet.
        for name,plan,op,fields in (
            ('hero_only_no_equipment',dict(heroes=[dict(type_id=28000001,count=1)]),'deploy_hero',dict(resource=28000001)),
            ('spell_only',dict(spells=[dict(type_id=26000000,count=1)]),'cast_spell',dict(resource=26000000,position=(24,24))),
            ('donated_only',dict(reinforcements=[dict(type_id=4000000,count=3)]),'deploy_reinforcements',{})):
            b=UnifiedBattle(env,s,p,plan);o=b.observation();r=perform(b,[(op,fields)]);assert r['submitted']==1
            save(name,result=r)
        # Actual recall -> group enters the hand -> original 7654 -> group consumed.
        b=UnifiedBattle(env,s,p,dict(army=[dict(type_id=4000000,count=6)],spells=[dict(type_id=26000053,count=1)]))
        o=b.observation();perform(b,[('deploy_troop',dict(resource=4000000,quantity=4))],wait=16)
        units=[u for u in env.policy_state()['entities'] if u['data']==4000000 and u.get('team')==0]
        xy=(sum(u['x_raw'] for u in units)/len(units)/512,sum(u['y_raw'] for u in units)/len(units)/512)
        o=b.observation();perform(b,[('cast_spell',dict(resource=26000053,position=xy))],wait=80)
        o=b.observation();groups=[x for x in o['legal_actions'] if x['choices'][0]['value']=='redeploy_recalled'];assert groups
        r=perform(b,[('redeploy_recalled',{})]);assert r['commands'][0]['command_type']==7654
        assert not env.policy_state()['recalled_groups'];save('recall_hand_and_redeploy',result=r)
    report=dict(passed=True,engine_version='18.647.5',cases=rows)
    (out/'native-report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
