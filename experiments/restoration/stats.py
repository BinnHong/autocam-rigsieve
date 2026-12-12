"""Scene-aware statistics for the frozen interventions, with no learned selector."""
import csv
from collections import defaultdict
import json
from run_paths import study_dir

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = study_dir('restoration')
BOOTSTRAP_N = 4000
SEED = 42
VARS = ('relative_l2','coverage','tail_gap','max_gap','max_query_l2','margin_removed_mass_fraction')
TARGETS = ('output_shift_m','endpoint_shift_m','delta_fde_m')
RESTORE_SCORES = ('added_winner_count','added_margin_mass','base_l2_reduction','base_tail_reduction','added_deficit_share')

def read(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    ids = {'sample_token','scene','rig_id','split','kind','group','method','view_ids','view_id','source_camera','scope','metric','target','status'}
    def value(k,v):
        if k in ids:
            return v
        if not v: return None
        if v in ('True','False'): return v == 'True'
        return float(v)
    return [{k:value(k,v) for k,v in row.items()} for row in rows]

def write(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fields)
        writer.writeheader()
        writer.writerows(rows)

def groups(rows,*keys):
    d=defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d

def rho(rows,key,target,rank=True):
    x=np.asarray([r[key] for r in rows])
    y=np.asarray([r[target] for r in rows])
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return None
    if rank:
        x,y=rankdata(x),rankdata(y)
    return float(np.corrcoef(x,y)[0,1])

def bootstrap(vals):
    vals=np.asarray(vals)
    if len(vals)<2:
        return [None,None]
    rng=np.random.default_rng(SEED)
    mean=vals[rng.integers(0,len(vals),size=(BOOTSTRAP_N,len(vals)))].mean(axis=1)
    return list(map(float,np.quantile(mean,[.025,.975])))

def correlations(consolidated,primary,all_methods):
    result,per_scene=[],[]
    for split in ('dev','holdout'):
        fixed=[r for r in primary if r['split']==split and r['method']=='Token-L2 Compiler']
        all_rows=[r for r in consolidated if r['split']==split]
        datasets={'fixed36':fixed, 'locked_budgets_distinct_subsets':all_rows,
                  'locked_36_distinct_subsets':[r for r in all_rows if r['budget']==.75]}
        datasets.update({f'{m}:{int(100*b)}':values for (m,b),values in groups([r for r in all_methods if r['split']==split],'method','budget').items()})
        for subset,rows in datasets.items():
            scene_rows=groups(rows,'scene')
            for key in VARS:
                for target in TARGETS:
                    scene_cor={scene[0]:rho(g,key,target) for scene,g in scene_rows.items()}
                    scene_cor={k:v for k,v in scene_cor.items() if v is not None}
                    vals=list(scene_cor.values())
                    base={s[0]:rho(g,'relative_l2',target) for s,g in scene_rows.items()}
                    orient=-1 if key=='coverage' else 1
                    diff=[orient*v-base[k] for k,v in scene_cor.items() if base[k] is not None]
                    ci=bootstrap(vals)
                    paired=bootstrap(diff)
                    result.append({'split':split,'subset':subset,'metric':key,'target':target,
                       'conditions':len(rows),'frames':len({r['sample_token'] for r in rows}),'scenes':len(scene_cor),
                       'spearman_pooled':rho(rows,key,target),'pearson_pooled':rho(rows,key,target,rank=False),
                       'scene_macro_rho':float(np.mean(vals)) if vals else None,'scene_macro_ci_lo':ci[0],'scene_macro_ci_hi':ci[1],
                       'scene_macro_gain_vs_relative_l2_rho':float(np.mean(diff)) if diff else None,
                       'paired_scene_ci_lo':paired[0],'paired_scene_ci_hi':paired[1]})
                    if subset in ('fixed36','locked_budgets_distinct_subsets','locked_36_distinct_subsets'):
                        per_scene.extend({'split':split,'subset':subset,'scene':scene,'metric':key,
                                          'target':target,'spearman':v} for scene,v in scene_cor.items())
    write('pooling_analysis/metric_correlations.csv',result)
    write('pooling_analysis/scenewise_correlations.csv',per_scene)

def failure_detection(consolidated,primary):
    result=[]; detailed=[]
    for split in ('dev','holdout'):
        for subset,rows in [('fixed36',[r for r in primary if r['split']==split and r['method']=='Token-L2 Compiler']),
                           ('locked_budgets_distinct_subsets',[r for r in consolidated if r['split']==split]),
                            ('locked_36_distinct_subsets',[r for r in consolidated if r['split']==split and r['budget']==.75])]:
            targets=np.asarray([r['delta_fde_m']>1 for r in rows])
            pf=len({r['sample_token'] for r,t in zip(rows,targets) if t})
            ps=len({r['scene'] for r,t in zip(rows,targets) if t})
            ok=pf>=5 and ps>=3 and targets.sum()<len(rows)
            for key in (*VARS,'top2_score_gap'):
                orientation=-1 if key in ('coverage','top2_score_gap') else 1
                scores=np.asarray([r[key] for r in rows])*orientation
                if ok:
                    for (scene,),sr in groups(rows,'scene').items():
                        local=np.asarray([r['delta_fde_m']>1 for r in sr])
                        if local.all() or not local.any():
                            continue
                        ds=np.asarray([r[key] for r in sr])*orientation
                        ls=np.asarray([r['relative_l2'] for r in sr])
                        auc=float(roc_auc_score(local,ds))
                        ap=float(average_precision_score(local,ds))
                        frame_gains=[]
                        frame_aucs=[]
                        for _,fr in groups(sr,'sample_token').items():
                            y=np.asarray([r['delta_fde_m']>1 for r in fr])
                            if y.all() or not y.any():
                                continue
                            a=float(roc_auc_score(y,[orientation*r[key] for r in fr]))
                            frame_aucs.append(a)
                            frame_gains.append(a-float(roc_auc_score(y,[r['relative_l2'] for r in fr])))
                        detailed.append({'split':split,'subset':subset,'scene':scene,'metric':key,'n':len(sr),
                            'positive':int(local.sum()),'auroc':auc,'ap':ap,
                            'auroc_diff_vs_l2':auc-float(roc_auc_score(local,ls)),
                            'ap_diff_vs_l2':ap-float(average_precision_score(local,ls)),
                            'informative_frames':len(frame_gains),
                            'within_frame_auroc_scene_mean':float(np.mean(frame_aucs)) if frame_aucs else None,
                            'within_frame_auroc_diff_vs_l2':float(np.mean(frame_gains)) if frame_gains else None})
                result.append({'split':split,'subset':subset,'metric':key,'positive_conditions':int(targets.sum()),
                               'positive_frames':pf,'positive_scenes':ps,'conditions':len(rows),
                               'positive_rate':float(targets.mean()),'auroc':float(roc_auc_score(targets,scores)) if ok else None,
                               'average_precision':float(average_precision_score(targets,scores)) if ok else None,
                               'status':'exploratory' if ok else 'N/A: fewer than 5 positive frames or 3 positive scenes'})
    write('pooling_analysis/failure_detection.csv',result)
    write('pooling_analysis/failure_detection_by_scene.csv',detailed)
    paired=[]
    for k,rr in groups(detailed,'split','subset','metric').items():
        out=dict(zip(('split','subset','metric'),k))
        out['scenes']=len(rr)
        for key in ('auroc_diff_vs_l2','ap_diff_vs_l2','within_frame_auroc_diff_vs_l2'):
            values=[r[key] for r in rr if r[key] is not None]
            out[key]=float(np.mean(values)) if values else None
            out[key+'_lo'],out[key+'_hi']=bootstrap(values)
        out['informative_frames']=sum(r['informative_frames'] for r in rr)
        paired.append(out)
    write('pooling_analysis/failure_detection_paired.csv',paired)

def restores(single,primary):
    base={r['sample_token']:r for r in primary if r['method']=='Token-L2 Compiler'}
    by_frame=groups(single,'sample_token')
    frame_rows=[]
    for (token,),frame in by_frame.items():
        info=frame[0]
        ideal=max(frame,key=lambda r:r['recovery_m'])
        top=base[token]['delta_fde_m']
        for method in RESTORE_SCORES:
            chosen=max(frame,key=lambda r:(r[method],-r['add_1']))
            frame_rows.append({'sample_token':token,'scene':info['scene'],'rig_id':info['rig_id'],'split':info['split'],
              'category':info['group'],'metric':method,'rho':rho(frame,method,'recovery_m'),
              'top_view':int(chosen['add_1']),'top_recovery_m':chosen['recovery_m'],'oracle_best_recovery_m':ideal['recovery_m'],
              'oracle_best_view':int(ideal['add_1']),'random_mean_recovery_m':float(np.mean([r['recovery_m'] for r in frame])),
              'original_delta_fde_m':top,'num_improve':sum(r['recovery_m']>1e-6 for r in frame),
              'num_worsen':sum(r['recovery_m']<-1e-6 for r in frame),
              'best_recovers_half_initial_harm':ideal['recovery_m']>=.5*top if top>1 else None})
    write('pooling_analysis/restore_score_per_frame.csv',frame_rows)
    summaries,scene_rows=[],[]
    scopes={'dev':[r for r in frame_rows if r['split']=='dev'],
            'holdout_diagnostic':[r for r in frame_rows if r['split']=='holdout']}
    for scope,rows in scopes.items():
        by_metric=groups(rows,'metric')
        for m in RESTORE_SCORES:
            group=by_metric[(m,)]
            by_scene=groups(group,'scene')
            for scene, values in by_scene.items():
                vals=[r['rho'] for r in values if r['rho'] is not None]
                scene_rows.append({'scope':scope,'scene':scene[0],'metric':m,'frames':len(values),
                                   'mean_within_frame_rho':float(np.mean(vals)) if vals else None,
                                   'mean_top_recovery_m':float(np.mean([r['top_recovery_m'] for r in values]))})
            sd={k:float(np.mean([r['rho'] for r in v if r['rho'] is not None])) for k,v in by_scene.items()
                if any(r['rho'] is not None for r in v)}
            row={'scope':scope,'metric':m,'frames':len(group),'scenes':len(by_scene),
                 'scene_macro_within_frame_rho':float(np.mean(list(sd.values()))) if sd else None,
                 'scene_macro_rho_ci_lo':bootstrap(list(sd.values()))[0],'scene_macro_rho_ci_hi':bootstrap(list(sd.values()))[1],
                 'mean_top_recovery_m':float(np.mean([r['top_recovery_m'] for r in group])),
                 'median_top_recovery_m':float(np.median([r['top_recovery_m'] for r in group])),
                 'fraction_top_positive':float(np.mean([r['top_recovery_m']>1e-6 for r in group]))}
            for reference in ('added_winner_count','base_l2_reduction'):
                # Compare the same frames and bootstrap paired scene means.
                old={r['sample_token']:r for r in by_metric[(reference,)]}
                for k in ('rho','top_recovery_m'):
                    diffs=[]
                    for scene,values in by_scene.items():
                        ds=[r[k]-old[r['sample_token']][k] for r in values if r[k] is not None and old[r['sample_token']][k] is not None]
                        if ds:
                            diffs.append(float(np.mean(ds)))
                    lo,hi=bootstrap(diffs)
                    row[f'{k}_diff_vs_{reference}']=float(np.mean(diffs)) if diffs else None
                    row[f'{k}_diff_vs_{reference}_ci_lo']=lo
                    row[f'{k}_diff_vs_{reference}_ci_hi']=hi
            summaries.append(row)
    write('pooling_analysis/restore_score_comparisons.csv',summaries)
    write('pooling_analysis/restore_score_scene.csv',scene_rows)
    view_rows=[]
    for k,rr in groups(single,'split','rig_id','scene','add_1').items():
        view_rows.append(dict(zip(('split','rig_id','scene','view'),k),frames=len(rr),
                              recovery_mean_m=float(np.mean([x['recovery_m'] for x in rr])),
                              recovery_median_m=float(np.median([x['recovery_m'] for x in rr])),
                              improve_count=sum(x['recovery_m']>1e-6 for x in rr),
                              worsen_count=sum(x['recovery_m']<-1e-6 for x in rr)))
    write('restore/view_scene_recovery.csv',view_rows)
    one_metric=[r for r in frame_rows if r['metric']==RESTORE_SCORES[0]]
    return {scope:{'n':len(rows),'gt1m':sum(r['original_delta_fde_m']>1 for r in rows),
                   'gt1m_recovers_half_single':sum(r['best_recovers_half_initial_harm'] is True for r in rows),
                   'oracle_improve':sum(r['oracle_best_recovery_m']>1e-6 for r in rows),
                   'mean_best_recovery':float(np.mean([r['oracle_best_recovery_m'] for r in rows])),
                   'affected_scene_ids':sorted({r['scene'] for r in rows if r['original_delta_fde_m']>1})}
            for scope,rows in [('dev',[r for r in one_metric if r['split']=='dev']),
                               ('holdout_diagnostic',[r for r in one_metric if r['split']=='holdout'])]}

def planner_summary(primary):
    fixed=[r for r in primary if r['method']=='Token-L2 Compiler']
    rows=[]
    for keys, rr in groups(fixed,'split','scene').items():
        rows.append({'split':keys[0],'scene':keys[1],**switch_summary(rr)})
    write('planner_analysis/candidate_switch_by_scene.csv',rows)
    return {split:switch_summary([r for r in fixed if r['split']==split]) for split in ('dev','holdout')}

def switch_summary(rr):
    x={str(k):[r for r in rr if r['switch_full']==k] for k in (True,False)}
    return {'n':len(rr),'switched':len(x['True']),'margin_median':float(np.median([r['top2_score_gap'] for r in rr])),
            'by_switch':{k:{'n':len(g),'mean_delta_fde':float(np.mean([r['delta_fde_m'] for r in g])) if g else None,
                            'median_score_gap':float(np.median([r['top2_score_gap'] for r in g])) if g else None,
                            'gt1m':sum(r['delta_fde_m']>1 for r in g)} for k,g in x.items()}}

def switch_counts(primary, crossed):
    """Separate a change of winning query from a change of its trajectory."""
    fixed = [r for r in primary if r['method'] == 'Token-L2 Compiler']
    if len(fixed) != len({r['sample_token'] for r in fixed}):
        raise ValueError('Duplicate fixed-list prediction')
    by_frame = groups(crossed, 'split', 'sample_token')
    if set(by_frame) != {(r['split'], r['sample_token']) for r in fixed if r['switch_full']}:
        raise ValueError('Crossed predictions must cover exactly the switched frames')
    rows = []
    for split in ('dev', 'holdout'):
        frames = [r for r in fixed if r['split'] == split]
        changed = [r for r in frames if r['switch_full']]
        unchanged = [abs(r['delta_fde_m']) for r in frames if not r['switch_full']]
        counts = {'candidates_only': 0, 'scorer_only': 0, 'either_alone': 0, 'neither_alone': 0}
        for frame in changed:
            trials = by_frame[split, frame['sample_token']]
            winners = {(r['candidate_domain'], r['scorer_domain']): r['choice'] for r in trials}
            target = frame['fixed_choice']
            if (len(trials) != 4 or set(winners) != {(0, 0), (0, 1), (1, 0), (1, 1)}
                    or winners[0, 0] != frame['full_choice'] or winners[1, 1] != target):
                raise ValueError('Crossed scoring failed to reproduce the original predictions')
            # The mixed inputs can also select a third index. Count only the fixed-list winner.
            candidates, scorer = winners[1, 0] == target, winners[0, 1] == target
            category = {(True, False): 'candidates_only', (False, True): 'scorer_only',
                        (True, True): 'either_alone', (False, False): 'neither_alone'}
            counts[category[candidates, scorer]] += 1
        rows.append({'split': split, 'frames': len(frames), 'switches': len(changed),
                     'improved_on_switch': sum(r['delta_fde_m'] < 0 for r in changed),
                     'worse_on_switch': sum(r['delta_fde_m'] > 0 for r in changed),
                     'severe_on_switch': sum(r['delta_fde_m'] > 1 for r in changed),
                     'max_abs_delta_fde_no_switch_m': round(max(unchanged), 6) if unchanged else 'NA',
                     **counts})
    return rows


def main():
    primary=read(OUT/'pooling_analysis/primary_47_36.csv')
    baseline=read(OUT/'pooling_analysis/frozen_budgets.csv')
    single=read(OUT/'restore/restore_single.csv')
    crossed=read(OUT/'planner_analysis/all_switch_cross_scoring.csv')
    write('planner_analysis/switches.csv', switch_counts(primary, crossed))
    # Avoid repeating identical view subsets within each frame in the broad analysis.
    common=[r for r in primary if r['method']=='Token-L2 Compiler']+baseline
    dedup={}
    for r in common:
        dedup.setdefault((r['sample_token'],r['view_ids']),r)
    # Individual frozen-method correlation rows retain provenance even for shared subsets.
    correlations(list(dedup.values()),primary,common)
    failure_detection(list(dedup.values()),primary)
    write('pooling_analysis/analysis_sample_counts.csv',[{'split':split,'method_option_rows':sum(r['split']==split for r in common),
          'unique_frame_subset_rows':sum(r['split']==split for r in dedup.values())} for split in ('dev','holdout')])
    result={'restore':restores(single,primary),'planner':planner_summary(primary)}
    (OUT/'restoration_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    main()
