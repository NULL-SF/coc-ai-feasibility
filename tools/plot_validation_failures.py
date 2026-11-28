"""Plot fixed-validation strata from the inspectable failure-analysis JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    root=Path('runs/layout-exploration-20261116');data=json.loads((root/'validation-failure-analysis.json').read_text());fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    fields=[('mean_stars','Mean stars',3),('mean_damage','Destruction (%)',100),('three_star_rate','Three-star rate (%)',100),('zero_star_rate','Zero-star rate (%)',100)]
    colors={'long-baseline':'#4c78a8','long-multiscale':'#f58518','long-adaptive-baseline':'#54a24b','long-entity-relations':'#b279a2'}
    for ax,(field,title,maximum) in zip(axes.flat,fields):
        for run in data['runs']:
            groups=run['by_townhall'];xs=list(groups);values=[groups[x][field]*(100 if field.endswith('_rate') else 1) for x in xs]
            ax.plot(xs,values,'o-',label=run['run'].removeprefix('long-'),color=colors.get(run['run'],'#e45756'))
        ax.set(title=title,ylim=(0,maximum));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Full fixed validation: 97 layouts | strata sizes: 14, 26, 37, 20\nSelected checkpoints; independent test excluded',fontsize=12)
    fig.savefig(root/'validation-failure-analysis.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
