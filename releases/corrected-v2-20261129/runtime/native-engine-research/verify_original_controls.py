"""Verify actual original cards/touches, original commands, and retained logic states."""
import gzip
import hashlib
import json
from copy import deepcopy
from engine_runtime import ROOT, OUT


def click(b, x, y):
    return b.touch({'kind':'tap','x':x,'y':y,'battle_id':b.battle_id,'camera_revision':b.camera_revision})


def world_click(b, x, y):
    p=b.world_to_screen(b.projection(),{'x':x,'y':y})
    return click(b,p['x'],p['y'])


def card(b, data):
    return next(c for c in b.stepper.exports_sync.inspect_combat_hud()['cards'] if c['data']==data)


def card_click(b, data):
    c=card(b,data)
    x1,y1,x2,y2=c['bounds'];x=(x1+x2)/2;y=(y1+y2)/2
    if not 0<x<1280:raise AssertionError(f'Card needs native scroll: {data}, {c}')
    return click(b,x,y)


def run(b):
    report={'official_client_reference':False,'scope':'TH11 representative original CombatHUD and native mouse dispatch; all mechanism/level coverage not claimed',
            'actions':[],'error':None}
    try:
        assert b.original_controls and b.env.step_index==0
        before=b.observe()
        card_click(b,4000013)
        assert b.observe()==before
        world_click(b,1,24)
        report['actions'].append({'name':'troop','command':b.commands[-1]})
        assert b.commands[-1]['command_type']==7885 and b.commands[-1]['result']==0
        card_click(b,4000051);world_click(b,1,24)
        report['actions'].append({'name':'donated_siege','command':b.commands[-1]})
        assert b.commands[-1].get('source')=='donated' and b.commands[-1]['result']==0
        card_click(b,4000051)
        report['actions'].append({'name':'siege_unload','command':b.commands[-1]})
        assert b.commands[-1]['command_type']==7183 and b.commands[-1]['result']==0
        b.advance({'steps':120})
        born=[e for e in b.frames[-1]['entities'] if e['kind']==1 and e['data']==4000000]
        assert len(born)==5
        report['released_clan_troops']=len(born)
        for index,data in enumerate((28000000,28000001,28000002)):
            card_click(b,data);world_click(b,1,12+index*5)
            report['actions'].append({'name':'hero_deploy','command':b.commands[-1]})
            assert b.commands[-1]['command_type']==7641 and b.commands[-1]['data']==data and b.commands[-1]['result']==0
        b.advance({'steps':60})
        for data in (28000000,28000001,28000002):
            card_click(b,data)
            report['actions'].append({'name':'hero_ability','command':b.commands[-1]})
            assert b.commands[-1]['command_type']==7060 and b.commands[-1]['data']==data and b.commands[-1]['result']==0
        for data in (26000002,26000001):
            card_click(b,data);world_click(b,5,22)
            report['actions'].append({'name':'spell','command':b.commands[-1]})
            assert b.commands[-1]['command_type']==7739 and b.commands[-1]['data']==data and b.commands[-1]['result']==0
        b.advance({'steps':240})
        report['step']=b.env.step_index
        report['all_ticks_retained']=len(b.frames)==b.env.step_index+1==len(b.packed_frames)
        report['native_cards']=b.stepper.exports_sync.inspect_combat_hud()
        (ROOT/'android-runtime/original-controls-th11.jpg').write_bytes(b.jpeg)
        with gzip.open(ROOT/'android-runtime/original-controls-th11.json.gz','wt') as out:
            json.dump({'scenario':b.env.scenario,'frames':b.frames,'commands':b.commands},out,separators=(',',':'))
        report['passed']=True
    except Exception as exc:
        report['error']=str(exc);report['passed']=False
    report['source_sha256']={p:hashlib.sha256((ROOT/'native-engine-research'/p).read_bytes()).hexdigest() for p in
        ['original_combat_hud.py','original_combat_input.py','native_visual_stepper.py','serve_original_battle.py']}
    (ROOT/'android-runtime/original-controls-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ORIGINAL_CONTROLS_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('native_cards','source_sha256')}),flush=True)
    return report
