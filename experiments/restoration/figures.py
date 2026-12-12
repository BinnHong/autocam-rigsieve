"""Produce diagnostic figures directly from restoration and rescoring results."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from restoration.run import worst_sample_token
from restoration.stats import OUT, read

INK = '#173747'
MUTED = '#45616d'
GREEN = '#167769'
RED = '#a64334'
BLUE = '#39668d'
PAPER = '#f4f8fa'
GRID = '#dce6eb'
F = OUT/'figures'

def title(fig,text,sub):
    fig.text(.055,.925,text,color=INK,fontsize=18,weight='bold')
    fig.text(.055,.855,sub,color=MUTED,fontsize=10)

def style(axis):
    axis.set_facecolor(PAPER)
    axis.set_axisbelow(True)
    axis.grid(color=GRID,lw=.8,axis='y')
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0,labelcolor=MUTED)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)

def save(fig,name):
    fig.savefig(F/f'{name}.png',dpi=160,facecolor=fig.get_facecolor())
    plt.close(fig)

def worst_rows(file):
    worst_token = worst_sample_token()
    return [r for r in read(OUT/'restore'/file) if r['sample_token']==worst_token]

def recover(singles,pairs):
    by_index={int(r['add_1']):r for r in singles}
    order=list(sorted(by_index))
    singles_sorted=sorted(singles,key=lambda r:r['recovery_m'])
    values=[r['recovery_m'] for r in singles_sorted]
    mx=np.full((len(order),len(order)),np.nan)
    for r in pairs:
        a,b=[order.index(int(r[k])) for k in ('add_1','add_2')]
        mx[a,b]=mx[b,a]=r['recovery_m']
    fig, (left,right)=plt.subplots(1,2,figsize=(10.5,5.25),facecolor=PAPER,
                                   gridspec_kw={'width_ratios':[.83,1.17]})
    fig.subplots_adjust(left=.097,right=.91,bottom=.17,top=.765,wspace=.28)
    title(fig,'Restoring removed views changes FDE unevenly','Worst frame · 11 single additions and all 55 pairs · Positive values are recovery')
    style(left);style(right)
    left.grid(axis='x',color=GRID,lw=.7)
    left.barh(np.arange(len(values)),values,color=[GREEN if v>=0 else RED for v in values],height=.68)
    left.set_yticks(np.arange(len(values)),[str(int(r['add_1'])) for r in singles_sorted])
    left.axvline(0,color=MUTED,lw=1)
    delta = json.loads((OUT/'audit'/'worst_case_reproduction.json').read_text())['delta_fde_m']
    left.axvline(delta*.5, color=BLUE,ls=':',lw=1.2)
    left.set_xlabel('FDE recovery (m)')
    left.set_ylabel('View index')
    left.set_title('One view added',loc='left',color=INK,weight='bold',fontsize=11)
    cap=max(np.nanmax(np.abs(mx)),.01)
    image=right.imshow(mx,cmap='RdBu',norm=TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap),aspect='equal')
    right.set_xticks(range(len(order)),order)
    right.set_yticks(range(len(order)),order)
    right.set_title('Two views added',loc='left',color=INK,weight='bold',fontsize=11)
    for i in range(len(order)):
        for j in range(len(order)):
            v=mx[i,j]
            if i<j:
                right.text(j,i,f'{v:+.1f}',ha='center',va='center',fontsize=6,
                           color='white' if abs(v)>.60*cap else INK)
    cb=fig.colorbar(image,ax=right,fraction=.054,pad=.035)
    cb.set_label('FDE recovery (m)',color=MUTED,fontsize=8); cb.outline.set_visible(False)
    fig.text(.055,.048,f'Dotted line marks half of the original {delta:+.3f} m change. Added-view conditions keep 37 or 38 views.',
             color=MUTED,fontsize=8.6)
    save(fig,'view_recovery_heatmap')

def worst_trajectories(singles,pairs,swaps):
    data=np.load(OUT/'planner_analysis'/'worst_candidates.npz')
    t=np.arange(1,9)*.5
    gt=data['ground_truth']
    samples=[('Full 47',0, GREEN),('Fixed 36',1,RED)]
    for label,rows,color in [('Best add',singles,BLUE),('Best pair',pairs,'#8765a5'),('Best swap',swaps,'#92764d')]:
        selected=max(rows,key=lambda r:r['recovery_m'])
        samples.append((label,int(selected['condition_index']),color))
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),facecolor=PAPER)
    title(fig,'Candidate choice dominates the trajectory jump','Worst frame · The full-view choice is slot 6 and the fixed-view choice is slot 36')
    fig.subplots_adjust(left=.09,right=.95,top=.74,bottom=.20,wspace=.3)
    a,b=axes
    for ax in axes: style(ax); ax.set_xlabel('Prediction horizon (s)')
    a.plot(t,gt[:,0],color=MUTED,ls='--',lw=1.4,label='Ground truth')
    for label,index,color in samples:
        p=data['trajectory'][index,:,:2]
        a.plot(t,p[:,0],color=color,lw=2 if index<2 else 1.3,
               ls='-' if index<2 else '--',label=label)
        b.plot(t,np.linalg.norm(p-gt,axis=1),color=color,lw=2 if index<2 else 1.3,
               ls='-' if index<2 else '--')
    force=data['proposals'][1,6,:,:2]
    b.plot(t,np.linalg.norm(force-gt,axis=1),color=INK,lw=1.0,ls=':')
    a.set_ylabel('Forward position (m)');b.set_ylabel('Position error (m)')
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.5,.02),fontsize=8.5,frameon=False)
    b.text(.08,.9,'Dotted: 36 views, force slot 6',transform=b.transAxes,color=INK,fontsize=8)
    save(fig,'worst_case_trajectories')

def margins(primary,singles):
    worst_token = worst_sample_token()
    frame=[r for r in primary if r['method']=='Token-L2 Compiler']
    out=next(r for r in frame if r['sample_token']==worst_token)
    z=np.load(OUT/'planner_analysis'/'worst_candidates.npz')
    gap=z['fixed_gap'].ravel()
    proxy=z['approx_top2_proxy'].ravel()
    hist,axs=plt.subplots(1,2,figsize=(10.5,4.55),facecolor=PAPER)
    hist.subplots_adjust(left=.095,right=.95,bottom=.18,top=.745,wspace=.34)
    title(hist,'Top-two margin only partly explains the subset gap','Worst frame · Directly compare cells and evaluate the 11 possible single restorations')
    a,b=axs
    for ax in axs:style(ax)
    positive=(gap>0)
    a.scatter(proxy[positive],gap[positive],s=7,c=BLUE,alpha=.2,edgecolors='none')
    lim=max(gap[positive].max(),proxy[positive].max())
    a.plot([0,lim],[0,lim],ls=':',color=MUTED)
    a.set_xlabel('Top-2 predicted loss');a.set_ylabel('Actual 36-view loss')
    for r in singles:
        b.scatter(1000*r['base_l2_reduction'],r['recovery_m'],c=GREEN if r['recovery_m']>=0 else RED,s=27)
        b.annotate(str(int(r['add_1'])),(1000*r['base_l2_reduction'],r['recovery_m']),xytext=(3,4),textcoords='offset points',
                   color=MUTED,fontsize=7)
    b.axhline(0,color=MUTED,lw=.8)
    b.set_xlabel('Relative L2 regained (×10⁻³)');b.set_ylabel('FDE recovery (m)')
    save(hist,'margin_vs_recovery')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.55),facecolor=PAPER)
    fig.subplots_adjust(left=.093,right=.95,bottom=.18,top=.745,wspace=.34)
    title(fig,'Token fidelity and path accuracy answer different questions','Locked 36 views · 60 development frames and 40 previously viewed holdout frames')
    for ax,key,caption in zip(axes,('output_shift_m','delta_fde_m'),('Mean shift vs Full (m)','FDE change vs Full (m)')):
        style(ax)
        for split,color in [('dev',BLUE),('holdout',GREEN)]:
            g=[r for r in frame if r['split']==split]
            ax.scatter([r['relative_l2'] for r in g],[r[key] for r in g],s=18,c=color,alpha=.7,label=split.title())
        ax.scatter(out['relative_l2'],out[key],c=RED,s=52,marker='D',zorder=3)
        ax.axhline(0,color=MUTED,lw=.8)
        ax.set_xlabel('Relative token L2');ax.set_ylabel(caption)
        ax.legend(loc='best',frameon=False,fontsize=8)
    save(fig,'token_vs_delta_fde')
    # Raw normalized distributions for the same three predeclared holdout groups.
    agg=read(OUT/'pooling_analysis'/'subset_gap_stats.csv')
    diag=json.loads((OUT/'audit'/'diagnostic_frames.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.55),facecolor=PAPER)
    fig.subplots_adjust(left=.093,right=.95,bottom=.18,top=.745,wspace=.34)
    title(fig,'Gap distributions overlap across outcome groups','Previously viewed holdout · Five worse, five stable and five improved examples')
    for axis,rows,key,label in ((axes[0],frame,'tail_gap','Normalized mean of top 1% gap'),
                                 (axes[1],agg,'proxy_to_actual_gap_l2_ratio','Approximate / actual gap L2')):
        style(axis)
        for i,(kind,hue) in enumerate((('worse',RED),('stable',BLUE),('improved',GREEN))):
            vals=[r[key] for r in rows if diag.get(r['sample_token'])==kind]
            axis.scatter(np.full(len(vals),i)+np.linspace(-.23,.23,len(vals)),vals,c=hue,s=30)
        axis.set_xticks(range(3),('Worse','Stable','Improved'))
        axis.set_ylabel(label)
    save(fig,'gap_distribution')

def scorer():
    z=np.load(OUT/'planner_analysis'/'worst_candidates.npz')
    keys=[('p0_s0','P47 × S47'),('p0_s1','P47 × S36'),('p1_s0','P36 × S47'),('p1_s1','P36 × S36')]
    fig,ax=plt.subplots(figsize=(9.5,3.9),facecolor=PAPER)
    fig.subplots_adjust(left=.12,right=.95,bottom=.20,top=.752)
    title(fig,'Scorer input swaps isolate the rank reversal','Worst frame · Candidate source P and scorer token source S are independently varied')
    style(ax);ax.grid(axis='x',color=GRID)
    y=np.arange(4)
    values=[1000*float(z[k][6]-z[k][36]) for k,_ in keys]
    ax.barh(y,values,color=[GREEN if v>0 else RED for v in values],height=.55)
    for i,v in enumerate(values):
        ax.text(v+(.035 if v>0 else -.035),i,f'{v:+.3f}',ha='left' if v>0 else 'right',va='center',
                color=INK,fontsize=9)
    ax.set_xlim(-1.15,1.86)
    ax.set_yticks(y,[s for _,s in keys]);ax.invert_yaxis()
    ax.axvline(0,color=MUTED,lw=.9)
    ax.set_xlabel('Score(slot 6) – Score(slot 36), ×10⁻³')
    save(fig,'scorer_counterfactual')

def restore_scores():
    data=read(OUT/'pooling_analysis'/'restore_score_comparisons.csv')
    cases=[r for r in data if r['scope']=='dev']
    labels=['Winner-count','Margin mass','L2 regained','Tail gap regained','Deficit share']
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.55),facecolor=PAPER)
    fig.subplots_adjust(left=.18,right=.94,bottom=.19,top=.72,wspace=.34)
    title(fig,'None of the restoration scores reliably picks a better view','Development · 60 frames, six equally weighted scenes · Compare the same 11 possible additions')
    for ax in axes: style(ax)
    for i,r in enumerate(cases):
        c=BLUE if i in (0,2) else GREEN
        rho=r['scene_macro_within_frame_rho']
        lo,hi=[r[f'scene_macro_rho_ci_{k}'] for k in ('lo','hi')]
        axes[0].hlines(i,lo,hi,color=c,lw=2)
        axes[0].scatter([rho],[i],color=c,s=35,zorder=3)
        axes[1].barh(i,100*r['mean_top_recovery_m'],color=c,height=.52)
    for ax in axes: ax.axvline(0,color=MUTED,lw=.8)
    axes[0].set_yticks(range(len(labels)),labels)
    axes[1].set_yticks(range(len(labels)),['']*len(labels))
    for ax in axes: ax.set_ylim(len(labels)-.5,-.5)
    axes[0].set_xlabel('Within-frame Spearman, scene mean')
    axes[1].set_xlabel('Mean FDE recovery of top choice (cm)')
    fig.text(.055,.05,'Lines show paired scene-bootstrap intervals for the mean correlation. Negative recovery means the top choice worsened FDE.',
             color=MUTED,fontsize=8.4)
    save(fig,'restore_score_comparison')

def main():
    F.mkdir(exist_ok=True)
    singles=worst_rows('restore_single.csv')
    pairs=worst_rows('restore_pair.csv')
    swaps=worst_rows('swap_36.csv')
    primary=read(OUT/'pooling_analysis/primary_47_36.csv')
    recover(singles,pairs)
    worst_trajectories(singles,pairs,swaps)
    margins(primary,singles)
    scorer()
    restore_scores()

if __name__=='__main__':
    main()
