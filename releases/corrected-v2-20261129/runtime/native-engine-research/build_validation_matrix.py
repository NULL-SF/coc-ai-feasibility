"""Explicit representative scenarios; not an exhaustive Cartesian product."""
import copy
import json
from engine_runtime import OUT
from probe_first_battle import SCENARIO


def make(identifier, title, data=4000000, level=1, count=20, position=(16,24)):
    return {'id':identifier,'title':title,'army':[{'data':data,'level':level,'count':count}],
            'spells':[], 'actions':[{'step':i*4,'kind':'troop','data':data,'x':position[0],'y':position[1]} for i in range(count)],
            'max_steps':16000,'expected':'complete'}


def build():
    cases=[make('baseline','野蛮人1级·左侧')]
    for name,title,pos in [('right','右侧',(34,24)),('top','上侧',(25,15)),('bottom','下侧',(25,33)),('corner','角落',(6,6)),('fractional','半格',(16.5,24.5))]:
        cases.append(make('position-'+name,'位置·'+title,position=pos))
    for data,name,count in [(4000000,'野蛮人',20),(4000001,'弓箭手',20),(4000002,'哥布林',20),(4000003,'巨人',5),(4000005,'气球',5),(4000006,'法师',8),(4000008,'飞龙',2),(4000004,'炸弹人',8)]:
        for level in (1,3,5):
            if data==4000000 and level==1:continue
            s=make(f'troop-{data}-level-{level}',f'{name}{level}级',data,level,count)
            cases.append(s)
    mixed=make('mixed-healer','混合·野蛮人和天使',count=15)
    mixed['army'].append({'data':4000007,'level':1,'count':2})
    mixed['actions'] += [{'step':80+i*4,'kind':'troop','data':4000007,'x':16,'y':24} for i in range(2)]
    cases.append(mixed)
    for level in (3,5):
        s=make(f'defense-level-{level}',f'防御等级·大本营与加农炮{level}级')
        s['layout']=copy.deepcopy(SCENARIO)
        for b in s['layout']['buildings']:b['lvl']=level-1
        cases.append(s)
    for spell,name,pos,step in [(26000000,'闪电',(29,24),100),(26000001,'治疗',(26,24),200),(26000002,'狂暴',(24,24),100),(26000005,'冰冻',(29,24),100),(26000011,'急速',(22,24),100),(26000009,'毒药',(24,24),100)]:
        for level in (1,3):
            s=make(f'spell-{spell}-level-{level}',f'{name}{level}级')
            s['spells']=[{'data':spell,'level':level,'count':1}]
            s['actions'].append({'step':step,'kind':'spell','data':spell,'x':pos[0],'y':pos[1]})
            cases.append(s)
    wall_layout=copy.deepcopy(SCENARIO)
    tiles=sorted({(x,y) for x in range(19,25) for y in range(19,25) if x in (19,24) or y in (19,24)})
    for i,(x,y) in enumerate(tiles):wall_layout['buildings'].append({'id':500000002+i,'data':1000010,'lvl':2,'x':x,'y':y})
    for jump in (False,True):
        s=make('wall-jump' if jump else 'wall-control','围墙·跳跃法术' if jump else '围墙·无法术')
        s['layout']=wall_layout
        if jump:
            s['spells']=[{'data':26000003,'level':1,'count':1}]
            s['actions'].append({'step':100,'kind':'spell','data':26000003,'x':25,'y':25})
        cases.append(s)
    for name,pos in [('occupied',(24,24)),('out-of-bounds',(-1,24))]:
        s=make('reject-'+name,'无效下兵·'+name,count=1,position=pos)
        s.update(max_steps=128,expected='reject')
        cases.append(s)
    path=OUT/'matrix/scenarios';path.mkdir(parents=True,exist_ok=True)
    for s in cases:(path/(s['id']+'.json')).write_text(json.dumps(s,ensure_ascii=False,indent=2))
    (OUT/'matrix/manifest.json').write_text(json.dumps({'cases':cases,'repetitions':2,'official_reference':False,'comparison':'every subtick native GameMode checksum and observable state SHA256'},ensure_ascii=False,indent=2))
    print(len(cases),'scenarios')
    return cases

if __name__=='__main__':build()
