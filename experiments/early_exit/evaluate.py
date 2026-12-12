"""Offline stopping diagnostics. Policy replay accepts only current prefix observations."""
import csv
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from run_paths import prefix_input, study_dir
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = study_dir('early_exit')

def load(p):
    return json.loads(prefix_input(OUT, p).read_text())

def save(p,value):
    (OUT/p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def shade(p):
    return hashlib.sha256((OUT/p).read_bytes()).hexdigest()

def read(p):
    with prefix_input(OUT, p).open() as f:
        return list(csv.DictReader(f))

def write(p, rows):
    assert rows, p
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (OUT/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)

def groups(rows,*keys):
    g=defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g

def ids(r):
    return {k:r[k] for k in ('sample_token','scene','rig_id','split','fold','order_id','seed','k','record_id')}

def geom(a,b):
    return np.linalg.norm(a[...,:2]-b[...,:2],axis=-1)

def rank(scores):
    return np.lexsort((np.arange(len(scores)),-scores))

def transition(previous,current,arr,cfg):
    a,b=[int(r['record_id']) for r in (previous,current)]
    ar,br=rank(arr['scores'][a]),rank(arr['scores'][b])
    paths=arr['proposals']
    top_a,top_b=ar[:5],br[:5]
    d=geom(paths[a,top_a,None],paths[b,None,top_b])
    match_a,match_b=linear_sum_assignment(d.mean(-1))
    d=d[match_a,match_b]
    lim=cfg['thresholds']
    now_delta=geom(paths[b],arr['selected_paths'][a])
    closest=int(np.lexsort((np.arange(64),now_delta.mean(-1)))[0])
    moves=geom(arr['selected_paths'][a],arr['selected_paths'][b])
    common=len(set(top_a)&set(top_b))
    return {'previous_k':previous['k'],'added_k':current['k']-previous['k'],
            'previous_slot':int(ar[0]),'slot_switch':bool(ar[0]!=br[0]),
            'path_change_mean_m':float(moves.mean()),'path_change_end_m':float(moves[-1]),
            'top5_slot_jaccard':float(common/(10-common)),'top5_slot_overlap':float(common/5),
            'top5_geometric_overlap':float(((d.mean(-1)<=lim['mean_gap_m']) & (d[:,-1]<=lim['end_gap_m'])).mean()),
            'top5_mean_match_distance_m':float(d.mean()),
            'top5_pairs':';'.join(f'{top_a[i]}:{top_b[j]}' for i,j in zip(match_a,match_b)),
            'closest_prev_choice_slot':closest,'closest_prev_choice_rank':int(np.where(br==closest)[0][0]+1),
            'closest_prev_choice_mean_gap_m':float(now_delta[closest].mean()),
            'closest_prev_choice_endpoint_gap_m':float(now_delta[closest,-1]),
            'score_gap':float(arr['scores'][b,br[0]]-arr['scores'][b,br[1]]),
            'top1_score':float(arr['scores'][b,br[0]]),
            'score_std':float(arr['scores'][b].std()),
            'score_span':float(arr['scores'][b].max()-arr['scores'][b].min())}

@dataclass(frozen=True)
class Observation:
    """Only causal quantities from the run-stage prefix are exposed to replay."""
    k:int
    u:float | None
    e:float | None
    v:float | None
    switched:bool | None
    geometric_top5:float | None
    score_gap:float

@dataclass(frozen=True)
class Rule:
    family:str
    e:float
    u:float | None = None

    @property
    def name(self):
        return f'{self.family}:e={self.e:g}'+(f',u={self.u:g}' if self.u is not None else '')

def replay(observations,rule,return_trace=False):
    """Read one observation at a time and stop permanently at the first trigger."""
    streak=0
    trace=[]
    for current in observations:
        eligible=current.e is not None and current.e<=rule.e
        if rule.family!='A':
            eligible=eligible and current.u is not None and current.u<=rule.u
        streak=streak+1 if eligible else 0
        stop=current.k==47 or streak>=(2 if rule.family=='C' else 1)
        if return_trace:
            trace.append({'k':current.k,'u':current.u,'e':current.e,'v':current.v,
                          'switched':current.switched,'geometric_top5':current.geometric_top5,
                          'score_gap':current.score_gap,'streak':streak,
                          'decision':'forced_full' if current.k==47 else 'stop' if stop else 'continue'})
        if stop:
            return (current.k,trace) if return_trace else current.k
    raise ValueError('Exit observations require a final 47-view record')


def stages(records, array, truths, cfg):
    lim=cfg['thresholds']
    transitions,rich,observables,late=[],[],[],[]
    live,offline={},{}
    for (token,order),rows in groups(records,'sample_token','order_id').items():
        rows=sorted(rows,key=lambda r:r['k'])
        by={r['k']:r for r in rows}
        full=array['selected_paths'][by[47]['record_id']]
        target=np.asarray(truths[token])
        ref=geom(full,target)
        cur_group=[]
        last=None
        for r in rows:
            i=r['record_id']
            err=geom(array['selected_paths'][i],target)
            difference=geom(array['selected_paths'][i],full)
            full_dist=geom(array['proposals'][i],full)
            near=int(np.lexsort((np.arange(64),full_dist.mean(-1)))[0])
            order_rank=rank(array['scores'][i])
            best=float(geom(array['proposals'][i],target)[:,-1].min())
            valid_mean=float(difference.mean())<=lim['mean_gap_m']
            valid_end=float(difference[-1])<=lim['end_gap_m']
            db=float(err[-1]-ref[-1])
            z={'ade':float(err.mean()),'fde':float(err[-1]),'full_fde':float(ref[-1]),
               'delta_ade':float(err.mean()-ref.mean()),'delta_fde':db,
               'trajectory_mean_gap':float(difference.mean()),'trajectory_end_gap':float(difference[-1]),
               'acceptable':bool(valid_mean and valid_end and db<=lim['delta_fde_m']),
               'severe_degradation':bool(db>lim['severe_delta_fde_m']),
               'large_endpoint_disagreement':bool(difference[-1]>lim['large_endpoint_m']),
               'full_path_nearest_candidate':near,'full_path_nearest_candidate_rank':int(np.where(order_rank==near)[0][0]+1),
               'full_path_nearest_candidate_gap_m':float(full_dist[near].mean()),
               'full_path_nearest_candidate_end_gap_m':float(full_dist[near,-1]),
               'full_path_nearest_geometrically_close':bool(full_dist[near].mean()<=lim['mean_gap_m'] and full_dist[near,-1]<=lim['end_gap_m']),
               'diagnostic_best_candidate_fde':best}
            tr=transition(last,r,array,cfg) if last is not None else {}
            if last is not None:
                transitions.append({**ids(r),**tr,'selected_slot':r['selected_slot'],
                                    'prefix_token_change':r['prefix_token_change']})
            cur_group.append({**r,**z,**tr})
            last=r
        prefix={r['k']:r for r in cur_group}
        assert prefix[47]['acceptable'] and prefix[47]['delta_fde']==0
        live[(token,order)]=[]
        for r in cur_group:
            k=r['k']
            r['full_choice']=prefix[47]['selected_slot']
            r['late_flip']=False
            if k in cfg['K_run']:
                has_prev=k>24
                observation=Observation(k,r['prefix_token_change'] if has_prev else None,
                              r.get('path_change_end_m') if has_prev else None,
                              r.get('path_change_mean_m') if has_prev else None,r.get('slot_switch') if has_prev else None,
                              r.get('top5_geometric_overlap') if has_prev else None,r['top2_score_gap'])
                live[(token,order)].append(observation)
                observables.append({**ids(r),**vars(observation),
                             'missing_change_reason':'first run stage; no previous prediction' if not has_prev else ''})
                following=[v for v in cur_group if v['k']>k]
                distances=[float(geom(array['selected_paths'][v['record_id'],-1], array['selected_paths'][r['record_id'],-1])) for v in following]
                jump=max(distances,default=None)
                next_k=[v['k'] for v,d in zip(following,distances) if d>lim['large_endpoint_m']]
                stable=has_prev and observation.e<=.25 and observation.u<=.010
                late_flip=bool(stable and next_k)
                became_bad=r['acceptable'] and any(not v['acceptable'] for v in following)
                became_good=not r['acceptable'] and any(v['acceptable'] for v in following)
                r['late_flip']=late_flip
                r['future_large_endpoint_excursion']=bool(next_k)
                offline[(token,order,k)]={**ids(r),**{j:r[j] for j in ('ade','fde','full_fde','delta_ade','delta_fde',
                     'trajectory_mean_gap','trajectory_end_gap','acceptable','severe_degradation','large_endpoint_disagreement','late_flip')},
                     'future_large_endpoint_excursion':bool(next_k),'max_future_endpoint_excursion_m':jump,
                     'first_future_jump_k':next_k[0] if next_k else None,'small_change':stable,
                     'path_only_small':bool(has_prev and observation.e<=.25),
                     'path_only_late_flip':bool(has_prev and observation.e<=.25 and next_k),
                     'acceptable_then_unacceptable':became_bad,'unacceptable_then_acceptable':became_good}
                if late_flip or offline[(token,order,k)]['path_only_late_flip'] or became_bad or r['severe_degradation']:
                    late.append({**offline[(token,order,k)],'slot':r['selected_slot'],'full_slot':prefix[47]['selected_slot'],
                        'endpoint_change_from_previous_m':observation.e,'token_change_from_previous':observation.u,
                        'eventual_full_gap_m':r['trajectory_end_gap']})
        rich.extend(cur_group)
    write('candidate_transitions.csv',transitions)
    write('prefix_eval.csv',rich)
    write('observations.csv',observables)
    write('offline_labels.csv',list(offline.values()))
    write('late_flip_cases.csv',late)
    return rich,live,offline

def ci(rows,key,cfg):
    by_scene=groups(rows,'scene')
    vals=np.array([mean(r[key] for r in g) for g in by_scene.values()])
    if len(vals)<2:
        return [None,None]
    rng=np.random.default_rng(cfg['bootstrap']['seed'])
    a=vals[rng.integers(0,len(vals),(cfg['bootstrap']['n'],len(vals)))].mean(axis=1)
    return list(map(float,np.quantile(a,[.025,.975])))

def mechanics(rows,cfg):
    result=[]
    orderrows=rows+[dict(r,order_id='O3-mean') for r in rows if r['order_id'].startswith('O3')]
    for (split,oid,k),g in groups(orderrows,'split','order_id','k').items():
        scenes=groups(g,'scene')
        z={'split':split,'order_id':oid,'k':k,'frames':len({r['sample_token'] for r in g}),
           'scenes':len(scenes),'conditions':len(g)}
        for key in ('ade','fde','delta_ade','delta_fde','relative_token_l2','coverage','trajectory_mean_gap','trajectory_end_gap',
                    'acceptable','severe_degradation','late_flip','large_endpoint_disagreement','top2_score_gap'):
            z[key+'_mean']=mean([r[key] for r in g])
        # The random family aggregates seeds within the same frames/scenes.
        for key in ('delta_ade','delta_fde','trajectory_end_gap','relative_token_l2'):
            lo,hi=ci(g,key,cfg)
            z.update({key+'_lo':lo,key+'_hi':hi})
        for key in ('delta_ade','delta_fde'):
            values=[r[key] for r in g]
            z.update({key+'_median':float(np.median(values)),key+'_p95':float(np.quantile(values,.95)),key+'_max':max(values)})
        z['slot_switch_rate']=mean(r['slot_switch'] for r in g if 'slot_switch' in r) if k>12 else None
        z['scene_mean_fde_std']=float(np.std([mean(r['fde'] for r in group) for group in scenes.values()]))
        z['severe_cases']=sum(r['severe_degradation'] for r in g)
        if oid!='O3-mean':
            worse=max(g,key=lambda r:r['delta_fde'])
            z['worst_scene'],z['worst_frame']=worse['scene'],worse['sample_token']
        result.append(z)
    write('order_comparison.csv',result)
    scene=[]
    for (split,s,oid,k),g in groups(orderrows,'split','scene','order_id','k').items():
        scene.append({'split':split,'scene':s,'order_id':oid,'k':k,'frames':len({r['sample_token'] for r in g}),
                      'fde':mean(r['fde'] for r in g),'mean_delta_fde':mean(r['delta_fde'] for r in g),
                      'severe_cases':sum(r['severe_degradation'] for r in g),
                      'output_gap':mean(r['trajectory_end_gap'] for r in g)})
    write('scene_curves.csv',scene)
    return result

def signal_diagnostics(live,offline):
    rows=[]
    signals={'u':1,'e':1,'v':1,'switched':1,'geometric_top5':-1,'score_gap':-1}
    for (token,order),obs in live.items():
        for o in obs:
            if o.k==47:
                continue
            fmt={**offline[(token,order,o.k)],**vars(o)}
            rows.append(fmt)
    result=[]
    for (split,order,k),group in groups(rows,'split','order_id','k').items():
        for target in ('large_endpoint_disagreement','severe_degradation','future_large_endpoint_excursion'):
            for feature,direction in signals.items():
                chosen=[r for r in group if r[feature] is not None]
                y=[r[target] for r in chosen]
                x=[direction*float(r[feature]) for r in chosen]
                valid=0<sum(y)<len(y)
                result.append({'split':split,'order_id':order,'k':k,'feature':feature,'target':target,
                    'n':len(y),'positive':sum(y),'positive_scenes':len({r['scene'] for r in chosen if r[target]}),
                    'positive_rate':mean(y) if y else None,'auroc':float(roc_auc_score(y,x)) if valid else None,
                    'ap':float(average_precision_score(y,x)) if valid else None,
                    'missing_reason':'' if valid else ('first stage or unavailable signal' if not chosen else 'only one class')})
    write('signal_diagnostics.csv',result)

def thresholds(cfg):
    a=[Rule('A',e) for e in cfg['A_e_m']]
    return [*a,*(Rule(f,e,u) for f,e,u in product(('B','C'),cfg['A_e_m'],cfg['B_C_u']))]

def evaluate_exits(stops,offline):
    return [{**offline[(token,oid,k)],'calls':(24,30,36,42,47).index(k)+1,'early':k<47}
            for (token,oid),k in stops.items()]

def measures(rows,cfg):
    deltas=[r['delta_fde'] for r in rows]
    early=sum(r['early'] for r in rows)
    false=sum(r['early'] and not r['acceptable'] for r in rows)
    severe=sum(r['severe_degradation'] for r in rows)
    fde=mean(r['fde'] for r in rows)
    full=mean(r['full_fde'] for r in rows)
    views=[r['k'] for r in rows]
    return {'n':len(rows),'scene_n':len({r['scene'] for r in rows}),
            'mean_views':mean(views),'median_views':float(np.median(views)),'p95_views':float(np.quantile(views,.95)),
            'max_views':max(views),'mean_calls':mean(r['calls'] for r in rows),
            'view_reduction':1-mean(views)/47,'mean_ade':mean(r['ade'] for r in rows),'mean_fde':fde,
            'mean_delta_ade':mean(r['delta_ade'] for r in rows),'median_delta_ade':float(np.median([r['delta_ade'] for r in rows])),
            'p95_delta_ade':float(np.quantile([r['delta_ade'] for r in rows],.95)),'max_delta_ade':max(r['delta_ade'] for r in rows),
            'mean_delta_fde':mean(deltas),'relative_mean_fde_increase':(fde-full)/full if full else None,
            'median_delta_fde':float(np.median(deltas)),'p95_delta_fde':float(np.quantile(deltas,.95)), 'max_delta_fde':max(deltas),
            'mean_gap_m':mean(r['trajectory_mean_gap'] for r in rows),'mean_endpoint_gap_m':mean(r['trajectory_end_gap'] for r in rows),
            'delta_fde_ci_lo':ci(rows,'delta_fde',cfg)[0],'delta_fde_ci_hi':ci(rows,'delta_fde',cfg)[1],
            'early_count':early,'early_rate':early/len(rows),'false_stops':false,'false_stop_rate':false/len(rows),
            'conditional_false_stop_rate':false/early if early else None, 'severe_count':severe,
            'severe_rate':severe/len(rows),'large_endpoint_count':sum(r['large_endpoint_disagreement'] for r in rows),
            'exit_counts':{str(k):views.count(k) for k in cfg['K_run']}}

def fast_rank(rule,keys,live,offline):
    rows=[offline[key+(replay(live[key],rule),)] for key in keys]
    early=sum(r['k']<47 for r in rows)
    severe=sum(r['severe_degradation'] for r in rows)
    false=sum(r['k']<47 and not r['acceptable'] for r in rows)
    return severe,(false/early if early else 0),mean(r['k'] for r in rows),rule.e,rule.u or 0,{'C':0,'B':1,'A':2}[rule.family]

def fit(keys,rules,live,offline):
    return min(rules,key=lambda r:fast_rank(r,keys,live,offline))

def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def flatten(ind):
    return {**ind, 'exit_counts':json.dumps(ind['exit_counts'],sort_keys=True)}

def gate_tradeoff(summary,mix):
    # The mixture has equal expected views and no per-frame content dependence.
    eps=1e-10
    a=(summary['severe_rate'],summary['false_stop_rate'],summary['mean_fde'])
    b=(mix['severe_rate'],mix['false_stop_rate'],mix['mean_fde'])
    return all(i<=j+eps for i,j in zip(a,b)) and any(i<j-eps for i,j in zip(a,b))

def matched_mix(avg, keys, offline, cfg):
    k=np.asarray(cfg['K_run'])
    l=int(k[k<=avg][-1])
    h=int(k[k>=avg][0])
    a=0 if l==h else (avg-l)/(h-l)
    low=evaluate_exits({key:l for key in keys},offline)
    high=evaluate_exits({key:h for key in keys},offline)
    stats=[]
    for r,s in zip(low,high):
        stats.append({'scene':r['scene'],'fde':(1-a)*r['fde']+a*s['fde'],
                      'delta_fde':(1-a)*r['delta_fde']+a*s['delta_fde'],
                      'severe':(1-a)*r['severe_degradation']+a*s['severe_degradation'],
                      'false_stop':(1-a)*(l<47 and not r['acceptable'])+a*(h<47 and not s['acceptable'])})
    return {'low':l,'high':h,'prob_high':a,'avg':avg,'mean_fde':mean(r['fde'] for r in stats),
            'mean_delta_fde':mean(r['delta_fde'] for r in stats),'severe_rate':mean(r['severe'] for r in stats),
            'false_stop_rate':mean(r['false_stop'] for r in stats)}


def evaluate_policies(live,offline,cfg):
    rules=thresholds(cfg)
    basekeys=[key for key in live if key[1]==cfg['primary_order']]
    dev=[key for key in basekeys if offline[key+(47,)]['split']=='dev']
    hist=[key for key in basekeys if offline[key+(47,)]['split']=='holdout']
    scene_of=lambda key:offline[key+(47,)]['scene']
    scenes=sorted(set(map(scene_of,dev)))
    setups={family:[rule for rule in rules if rule.family==family] for family in ('A','B','C')}
    setups['joint']=rules
    fitted={}
    for family,menu in setups.items():
        fitted[family]={scene:fit([x for x in dev if scene_of(x)!=scene],menu,live,offline) for scene in scenes}
        fitted[family]['historical_fixed']=fit(dev,menu,live,offline)
    freeze={family:{k:{**vars(rule),'name':rule.name,'fit_scenes':[s for s in scenes if s!=k]}
                    for k,rule in m.items()} for family,m in fitted.items()}
    save('fold_rules.json',{'rules':freeze,'sha256':stable_hash(freeze),'historical_used_for_fit':False,
                              'risk_scope':'O1; already observed historical frames'})
    out,trace,risk,ret,frame_exits=[],[],[],{},[]
    for family in setups:
        for split,keys in [('dev',dev),('holdout',hist)]:
            stops={}
            for key in keys:
                fold=scene_of(key) if split=='dev' else 'historical_fixed'
                rule=fitted[family][fold]
                stopped,stream=replay(live[key],rule,True)
                trace.extend({'sample_token':key[0],'order_id':key[1],'fold':fold,'split':split,'family_trial':family,
                              'rule':rule.name,**v} for v in stream)
                stops[key]=stopped
            metrics=measures(evaluate_exits(stops,offline),cfg)
            mix=matched_mix(metrics['mean_views'],keys,offline,cfg)
            tradeoff=gate_tradeoff(metrics,mix)
            entry={'split':split,'policy':family,**metrics,'matched_mix':mix,'matched_tradeoff_better':tradeoff}
            out.append({**flatten(entry),'matched_mix':json.dumps(mix)})
            ret[(family,split)]=entry
            frame_exits.extend({**r,'policy':family} for r in evaluate_exits(stops,offline))
    for rule in rules:
        stops={key:replay(live[key],rule) for key in dev}
        m=measures(evaluate_exits(stops,offline),cfg)
        risk.append({'scope':'development grid only (descriptive, not cross-validated)','family':rule.family,'rule':rule.name,**flatten(m)})
    write('policy_trace.csv',trace)
    write('policy_exit_metrics.csv',out)
    write('policy_exit_frames.csv',frame_exits)
    write('risk_coverage.csv',risk)
    return ret,risk

def budget(live,offline,policies,cfg):
    oracle_trials=[]
    frontier=[]
    by=defaultdict(list)
    for key in live:
        token,order=key
        split=offline[key+(47,)]['split']
        by[(split,order)].append(key)
    for (split,order),keys in by.items():
        methods={f'Fixed {k}':{key:k for key in keys} for k in cfg['K_run']}
        for key in keys:
            stages=[offline[key+(k,)] for k in cfg['K_run']]
            endpoint=min(r['k'] for r in stages if r['acceptable'])
            suffix=next(r['k'] for i,r in enumerate(stages) if all(x['acceptable'] for x in stages[i:]))
            fde=min(r['k'] for r in stages if r['delta_fde']<=cfg['thresholds']['delta_fde_m'])
            assert endpoint<=suffix
            for method,k in [('Endpoint Oracle',endpoint),('Suffix-stable Oracle',suffix),('FDE-only Oracle',fde)]:
                methods.setdefault(method,{})[key]=k
                oracle_trials.extend({**r,'label':method} for r in evaluate_exits({key:k},offline))
        for label,stops in methods.items():
            rr=evaluate_exits(stops,offline)
            if label.startswith('Fixed'):
                rr=[{**r,'calls':1} for r in rr]
            frontier.append({'split':split,'order_id':order,'label':label,**flatten(measures(rr,cfg)),
                             'oracle_information':label.endswith('Oracle')})
    for (family,split),row in policies.items():
        frontier.append({'split':split,'order_id':cfg['primary_order'],'label':f'Observable {family}',
                         **flatten({k:v for k,v in row.items() if k not in ('split','policy','matched_mix')}),
                         'oracle_information':False})
        if family != 'joint':
            mix=row['matched_mix']
            frontier.append({'split':split,'order_id':cfg['primary_order'],'label':f'Matched mixture {family}',
                             'mean_views':mix['avg'],'mean_fde':mix['mean_fde'],
                             'mean_delta_fde':mix['mean_delta_fde'],'severe_rate':mix['severe_rate'],
                             'false_stop_rate':mix['false_stop_rate'],'mean_calls':1,
                             'n':row['n'],'scene_n':row['scene_n'],'oracle_information':False,
                             'mixture_weights':json.dumps({'low':mix['low'],'high':mix['high'],'prob_high':mix['prob_high']})})
    write('oracle_exit.csv',oracle_trials)
    write('budget_tradeoff.csv',frontier)
    return frontier

def gate(frontier, policies, offline, cfg):
    """Evaluate the original stopping criteria without choosing a new threshold."""
    primary = cfg['primary_order']
    status = load('status.json')
    replay_ok = status['exact_cached'] and status['direct_pass']
    ref = next(r for r in frontier if r['split'] == 'dev' and r['order_id'] == primary
               and r['label'] == 'Suffix-stable Oracle')
    severe = [r for (_, order, k), r in offline.items() if order == primary and k == 36
              and r['severe_degradation'] and r['split'] == 'dev']
    oracle_ok = ref['mean_views'] <= 36 and bool(severe)

    def accuracy(row):
        return (row['mean_views'] <= 36 and row['mean_delta_fde'] <= cfg['thresholds']['delta_fde_m']
                and row['relative_mean_fde_increase'] is not None
                and row['relative_mean_fde_increase'] <= cfg['thresholds']['relative_mean_fde_increase']
                and row['severe_count'] == 0)

    family = {}
    for rule in ('A', 'B', 'C'):
        dev, prior = policies[rule, 'dev'], policies[rule, 'holdout']
        family[rule] = {'development': dev, 'historical': prior,
                        'development_pass': accuracy(dev) and dev['matched_tradeoff_better'],
                        'historical_numeric_targets': accuracy(prior)}
    eligible = [rule for rule, result in family.items() if result['development_pass']]
    confirmed = [rule for rule in eligible if family[rule]['historical_numeric_targets']]
    if not replay_ok:
        decision = 'BLOCKED'
    elif not oracle_ok or not eligible:
        decision = 'NO-GO'
    else:
        decision = 'CONDITIONAL GO' if confirmed else 'HOLD'

    result = {
        'decision': decision, 'primary_order': primary,
        'replay': {'met': replay_ok, **status},
        'oracle': {'met': oracle_ok, 'development_suffix_mean_views': ref['mean_views'],
                   'development_suffix_max_views': ref['max_views'],
                   'development_fixed36_severe_cases': len(severe),
                   'development_fixed36_severe_scenes': len({r['scene'] for r in severe}),
                   'stretch_target_32_met': ref['mean_views'] <= 32},
        'development': {'met': bool(eligible), 'eligible_families': eligible},
        'historical': {'met': bool(confirmed) if eligible else None, 'eligible_families': confirmed,
                       'reason': 'No rule qualified on development' if not eligible else 'Evaluated without retuning'},
        'scope': 'Exploratory comparison on ten previously observed scenes.',
        'family_results': family,
        'joint_diagnostic': {split: policies['joint', split] for split in ('dev', 'holdout')},
    }
    save('decision.json', result)
    print(json.dumps({field: result[field] for field in
                      ('decision', 'oracle', 'development', 'historical')}, indent=2))


def main():
    cfg=load('config.yaml')
    assert load('provenance.json')['config_sha256']==shade('config.yaml')
    raw=read('prefix_records.csv')
    integer={'k','record_id','selected_slot','new_views'}
    floating={'prefix_token_change','relative_token_l2','coverage','top2_score_gap','selected_score'}
    records=[{k:(int(v) if k in integer else (float(v) if v else None) if k in floating else v) for k,v in r.items()} for r in raw]
    with np.load(prefix_input(OUT, 'candidates.npz')) as z:
        npz={k:z[k] for k in ('scores','selected_paths','proposals')}
    rows,live,offline=stages(records,npz,load('offline_ground_truth.json'),cfg)
    mechanics(rows,cfg)
    signal_diagnostics(live,offline)
    policies,_=evaluate_policies(live,offline,cfg)
    frontier=budget(live,offline,policies,cfg)
    gate(frontier,policies,offline,cfg)

if __name__=='__main__':
    main()
