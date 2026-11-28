"""A complete saved-policy episode in a small fixture; no optimizer or training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'releases/current'))
sys.path.insert(0, str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/player/ai-demo.json')
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    import torch
    from policy import load_policy
    from training.curriculum import make_task
    from coc_battle.unified_draft import UnifiedDraft
    from coc_battle.unified_battle import UnifiedBattle
    from tools.host_bionic_service import HostBionicService
    from coc_battle import HeadlessBattle
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    checkpoint=ROOT/'releases/current/checkpoints/policy.pt'
    before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    began=time.monotonic();model=load_policy(args.device)
    scenario,profile=make_task();draft=UnifiedDraft(scenario,profile);journal=[]
    print('交付模型已加载。AI正在完成小场景配兵；这是完整推理演示，不是验证集评测。',flush=True)
    limit=sum(draft.builder.profile['capacities'].values())+4*profile['capacities']['hero_slots']+2
    for _ in range(limit):
        obs=draft.observation();action,_,_,_=model.act(obs)
        draft.apply(obs,action);journal.append({'phase':'draft','action':action})
        if draft.done:break
    if not draft.done:raise RuntimeError('配兵超出构造上限')
    print('配兵完成，进入原版引擎对战。每次决策均由模型生成……',flush=True)
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
            battle=UnifiedBattle(env,scenario,profile,draft.plan())
            while not env.frame['ended']:
                if env.frame['step']>=16000:raise RuntimeError('超出小场景模拟时间上限')
                obs=battle.observation();action,_,_,_=model.act(obs);result=battle.apply(obs,action)
                journal.append({'phase':'battle','tick':obs['context']['clock'],'action':action,'advanced_ticks':result['ticks']})
                if len(journal)%10==0:print('已决策%d次，当前模拟tick=%d' % (len(journal),env.frame['step']),flush=True)
            outcome=env.battle_outcome()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
    report={'completed':True,'scope':'Complete sampled policy episode on small synthetic fixture; not fixed validation set or quality benchmark','seed':args.seed,'device':args.device,'seconds':time.monotonic()-began,'outcome':outcome,'plan':draft.plan(),'actions':journal,'checkpoint_unchanged':True,'training_started':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('完成：%s星，摧毁率%s%%，耗时%.1f秒。\n完整动作记录：%s\n小场景成绩不能代替64阵型验证结果。' % (outcome['stars'],outcome['destruction'],report['seconds'],args.output),flush=True)


if __name__=='__main__':main()
