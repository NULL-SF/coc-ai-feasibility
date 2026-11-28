"""Plot fixed validation/test gains and learned composition capacity use."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(d):
    s=json.loads((d/'summary.json').read_text());before=json.loads((d/'evaluation-before.json').read_text());after=json.loads((d/f"evaluation-update-{s['updates']:03d}.json").read_text())
    tb=json.loads((d/'initial-test/evaluation.json').read_text());ta=json.loads((d/'evaluation-test.json').read_text())
    history=s['history'];fig,ax=plt.subplots(1,3,figsize=(14,4.2))
    x=[0]+[h['update'] for h in history];y=[before['mean_damage']]+[h['mean_damage'] for h in history]
    ax[0].axvspan(0,4,color='#e8edf2',label='Combat warmup');ax[0].plot(x,y,'o-',color='#176b9a',lw=2.3,label='Fixed validation (32)')
    ax[0].axhline(70,color='#75958a',ls='--',alpha=.8);ax[0].set(xlabel='PPO update',ylabel='Mean destruction (%)',ylim=(0,105),title='Shared-policy learning')
    ax[0].legend(frameon=False,fontsize=8,loc='lower right')
    labels=['Validation','Independent test'];a=[before['mean_damage'],tb['mean_damage']];b=[after['mean_damage'],ta['mean_damage']];pos=np.arange(2)
    ax[1].bar(pos-.18,a,width=.36,color='#b7c7d3',label='Initial');ax[1].bar(pos+.18,b,width=.36,color='#176b9a',label='Trained')
    for i in range(2):
        ax[1].text(i-.18,a[i]+2,f'{a[i]:.1f}',ha='center',fontsize=9);ax[1].text(i+.18,b[i]+2,f'{b[i]:.1f}',ha='center',fontsize=9)
    ax[1].set(xticks=pos,xticklabels=labels,ylim=(0,105),ylabel='Mean destruction (%)',title='Same evaluation protocol');ax[1].legend(frameon=False,fontsize=8)
    def population(r):return [sum(u['count'] for u in e['plan']['army']) for e in r['episodes']]
    ca=np.bincount(population(before),minlength=7)[1:7];cb=np.bincount(population(after),minlength=7)[1:7];q=np.arange(1,7)
    ax[2].bar(q-.18,ca,width=.36,color='#b7c7d3',label='Initial');ax[2].bar(q+.18,cb,width=.36,color='#176b9a',label='Trained')
    ax[2].set(xlabel='Army population selected (capacity 6)',ylabel='Validation episodes',xticks=q,title='Learned army planning');ax[2].legend(frameon=False,fontsize=8)
    for a in ax:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
    fig.suptitle('Original-engine two-troop curriculum | Shared backbone | GPU PPO',fontsize=12)
    fig.tight_layout();fig.savefig(d/'learning-results.png',dpi=180);plt.close(fig)
if __name__=='__main__':main(Path(sys.argv[1]))
