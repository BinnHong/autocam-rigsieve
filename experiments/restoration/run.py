"""Diagnose path changes with fixed view lists and the original per-view token cache."""
# score_fixed adapts DrivoRLoRD.forward to rescore a supplied candidate set.
# LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.
# Adapted under Apache-2.0. See NOTICE.md and LICENSES/Apache-2.0.txt.
import argparse
from collections import defaultdict
from itertools import combinations, product
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from benchmark import direct_predict
from run_paths import study_dir
from compiler import array_digest
from extract import compare, save_json, write_csv
from holdout import PRIMARY, locked_inputs, select_entries
from nuscenes_mini import NuScenesMini
from oracle import trajectory_metrics
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner

ROOT = Path(__file__).resolve().parents[2]
SELECTION = study_dir('view_selection')
OUT = study_dir('restoration')
METRIC_NAMES = ('relative_l2', 'coverage', 'tail_gap', 'max_gap', 'gap_mean',
                'max_query_l2', 'top5_query_energy_share', 'margin_removed_mass_fraction')
ATOL, RTOL = 1e-5, 1e-4

def load_json(path):
    return json.loads(path.read_text())

def worst_sample_token():
    return load_json(SELECTION / 'worst_cases/budget_75.json')[0]['sample_token']

def verify_worst_replay(summary):
    """Check a reused replay against the selected case for the current run."""
    stored = load_json(SELECTION / 'worst_cases/budget_75.json')[0]
    if (stored['method'] != PRIMARY or stored['views_used'] != 36
            or summary['frame']['sample_token'] != stored['sample_token']
            or not np.isclose(summary['delta_fde_m'], stored['delta_fde_m'], atol=4e-4, rtol=0)):
        raise ValueError('Worst-frame replay does not match the current view selection')
    return stored['sample_token']

def csv_rows(path):
    with path.open() as reader:
        return list(csv.DictReader(reader))

def cpu_planner():
    return load_cpu_planner(PROJECT_ROOT / 'runs' / CHECKPOINT)

def get_cache(frame, profiles):
    parent = SELECTION / ('holdout/per_view_tokens' if frame['split']=='holdout' else 'per_view_tokens')
    cache = torch.load(parent/f'{frame["sample_token"]}.pt', weights_only=True, map_location='cpu')
    for key in ('scene', 'sample_token', 'rig_id', 'timestamp_us'):
        assert cache[key] == frame[key], key
    assert cache['checkpoint_sha256'] == CHECKPOINT_SHA256
    assert tuple(cache['camera_counts']) == tuple(profiles[frame['rig_id']]['counts_by_camera'].values())
    tokens = cache['view_tokens']
    assert tokens.dtype == torch.float32 and tuple(tokens.shape) == (47, 256, 384)
    assert torch.isfinite(tokens).all() and torch.isfinite(cache['ground_truth_xy']).all()
    assert torch.equal(tokens.amax(0,keepdim=True), cache['full_pooled'])
    return cache, parent/f'{frame["sample_token"]}.pt'

def pool(z, ids):
    # Reduction preserves the maxima of negative-valued cells.
    return np.maximum.reduce(z[list(ids)], axis=0)

def predict(planner, pooled, ego, batch=6):
    outputs, logs = defaultdict(list), defaultdict(list)
    def save_logits(_module, _args, result):
        for key, value in result.items():
            logs[key].append(value.cpu().numpy())
    with planner.scorer.register_forward_hook(save_logits):
        for group in torch.from_numpy(np.stack(pooled)).reshape(-1, 256, 384).split(batch):
            result = planner.predict_pooled(group, {k:v.expand(len(group),-1) for k,v in ego.items()})
            for key, value in result.items():
                outputs[key].append(value.cpu().numpy())
    out = {k:np.concatenate(v) for k,v in outputs.items()}
    out['subscore_names'] = np.asarray(list(logs))
    out['logits'] = np.stack([np.concatenate(v) for v in logs.values()],axis=-1)
    assert all(np.isfinite(out[k]).all() for k in ('proposals','pdm_score','trajectory','logits'))
    return out

def score_fixed(planner, pooled, proposals, ego):
    """Adapt LoRD DrivoRLoRD.forward to rescore fixed candidates (Apache-2.0, see NOTICE.md)."""
    vel, acc, cmd = [ego[k] for k in ('velocity', 'acceleration', 'command')]
    status = torch.cat([vel.new_zeros(1,3), vel, acc, cmd],dim=-1)
    ego_token = planner.hist_encoding(status)[:, None]
    paths = torch.from_numpy(proposals[None])
    scene_tokens = planner.token_proj(torch.from_numpy(pooled.reshape(1,256,384)))
    features = planner.scorer_attention(planner.pos_embed(paths.flatten(2)), scene_tokens) + ego_token
    prob = {k:v.sigmoid() for k,v in planner.scorer(features).items()}
    c = planner._config
    score = c.noc*prob['no_at_fault_collisions'].log() + c.dac*prob['drivable_area_compliance'].log() + c.ddc*prob['driving_direction_compliance'].log()
    score += (c.ttc*prob['time_to_collision_within_bound'] + c.ep*prob['ego_progress'] + c.comfort*prob['comfort']).log()
    return score[0].numpy()

def frame_key(frame):
    return {k:frame[k] for k in ('sample_token','scene','rig_id','split')}

def primary(manifests, rig, method=PRIMARY):
    return tuple(next(r['view_indices'] for r in manifests[rig][.75] if r['method']==method))

def audit(planner, profiles, frames, manifests):
    output = OUT/'audit'
    former = {(r['sample_token'],r['rig_id'],r['method']):r for r in csv_rows(SELECTION/'holdout_metrics.csv')
              if r['method']=='Full' or (r['method']==PRIMARY and float(r['budget_ratio'])==.75)}
    assert len(former)==80
    bench = load_json(SELECTION/'benchmark_env.json')
    bench_ids = set(bench['measured_sample_tokens'])
    stored = load_json(SELECTION/'worst_cases/budget_75.json')[0]
    worst_token = stored['sample_token']
    lock = load_json(SELECTION/'compiled_manifest_lock.json')
    rows, worst_data = [], {}
    paths = []
    for f in frames:
        cache,path = get_cache(f,profiles)
        paths.append({**frame_key(f), 'path':str(path.relative_to(ROOT)), 'bytes':path.stat().st_size,'sha256':array_digest(path)})
        if f['split']!='holdout':
            continue
        z = cache['view_tokens'].numpy().reshape(47,-1)
        full = cache['full_pooled'].numpy().ravel()
        fixed = pool(z,primary(manifests,f['rig_id']))
        pred = predict(planner,[full,fixed],cache['ego'],batch=1)
        np.testing.assert_allclose(pred['trajectory'][0],cache['full_path'].numpy()[0],atol=ATOL,rtol=RTOL)
        for i,(method,p) in enumerate(zip(('Full',PRIMARY),(full,fixed))):
            old = former[f['sample_token'],f['rig_id'],method]
            ade,fde = trajectory_metrics(pred['trajectory'][i],cache['ground_truth_xy'].numpy())
            gap = full-p
            current = {'ade_m':float(ade),'fde_m':float(fde),'relative_l2':float(np.linalg.norm(gap)/np.linalg.norm(full)),
                       'coverage':float(np.mean(gap<=ATOL+RTOL*np.abs(full)))}
            difference = {f'{k}_difference': v-float(old[k]) for k,v in current.items()}
            assert max(abs(d) for d in difference.values()) < 2e-4
            item = {**frame_key(f),'method':method,'timed_sample':f['sample_token'] in bench_ids,
                    'choice':int(pred['pdm_score'][i].argmax()),**current,**difference}
            rows.append(item)
            if f['sample_token']==worst_token:
                worst_data[method] = {**item,'path':pred['trajectory'][i].tolist()}
    f = next(f for f in frames if f['sample_token']==worst_token)
    cache,_ = get_cache(f,profiles)
    cv2.setNumThreads(1)
    ds = NuScenesMini(PROJECT_ROOT/'data/nuscenes-mini')
    raw_frame = next(v for v in ds.select_frames(100) if v.sample_token==worst_token)
    assert raw_frame.timestamp_us==f['timestamp_us'] and raw_frame.scene==f['scene']
    np.testing.assert_array_equal(raw_frame.ground_truth_xy,cache['ground_truth_xy'].numpy())
    from eval_nuscenes_oracle import ego_inputs
    for key,value in ego_inputs(raw_frame).items():
        torch.testing.assert_close(value,cache['ego'][key],atol=0,rtol=0)
    rig = f['rig_id']
    size = 36
    key = f'compiled_views_{rig}_{size:02}.json'
    direct_checks = {}
    for mode in ('Full', PRIMARY):
        p, result,timing = direct_predict(SELECTION,ds,planner,raw_frame,rig,47,size,lock['files_sha256'][key],mode,cache['ego'])
        ids = tuple(range(47)) if mode=='Full' else primary(manifests,rig)
        expected = cache['view_tokens'][list(ids)].amax(dim=0,keepdim=True)
        cached = planner.predict_pooled(expected,cache['ego'])
        checks = {name:compare(result[name],cached[name]) for name in ('trajectory','proposals','pdm_score')}
        checks['pooled'] = compare(p,expected)
        assert all(v['allclose'] for v in checks.values())
        assert int(result['pdm_score'].argmax())==int(cached['pdm_score'].argmax())
        direct_checks[mode] = {'checks':checks,'choice':int(result['pdm_score'].argmax()),'timing_diagnostic_ms':timing['total_ms']}
    deltas = []
    by_token = defaultdict(dict)
    for row in rows:
        by_token[row['sample_token']][row['method']] = row
    for key,methods in by_token.items():
        base, reduced = methods['Full'], methods[PRIMARY]
        deltas.append({**{k:base[k] for k in ('sample_token','scene','rig_id','timed_sample')},
                       'full_fde_m':base['fde_m'],'fixed_fde_m':reduced['fde_m'],'delta_fde_m':reduced['fde_m']-base['fde_m']})
    assert max(deltas,key=lambda v:v['delta_fde_m'])['sample_token']==worst_token
    groups = {'holdout_40':deltas,'timed_10':[d for d in deltas if d['timed_sample']]}
    groups['timed_other_9'] = [d for d in groups['timed_10'] if d['sample_token']!=worst_token]
    for scene in sorted({d['scene'] for d in deltas}):
        groups[scene] = [d for d in deltas if d['scene']==scene]
    summary = {}
    for key, group in groups.items():
        x = np.asarray([r['delta_fde_m'] for r in group])
        summary[key] = {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),'p95':float(np.quantile(x,.95)),
                        'max':float(x.max()),'gt_1m':int((x>1).sum()),'worse':int((x>1e-6).sum())}
    # Predeclared categories, disjoint, each fixed before intervention results exist.
    top = sorted(deltas,key=lambda r:(-r['delta_fde_m'],r['sample_token']))[:5]
    lower = sorted(deltas,key=lambda r:(r['delta_fde_m'],r['sample_token']))[:5]
    other = sorted([r for r in deltas if r not in top+lower],key=lambda r:(abs(r['delta_fde_m']),r['sample_token']))
    groups_out = {}
    for category, ranking in [('worse',top),('stable',other),('improved',lower)]:
        if category=='stable':
            diversified = list({r['scene']:r for r in reversed(ranking)}.values())
            diversified.sort(key=lambda r: (abs(r['delta_fde_m']),r['sample_token']))
            ranking = diversified + [r for r in ranking if r not in diversified]
        for row in ranking[:5]:
            groups_out[row['sample_token']] = category
    save_json(output/'audit_manifest.json',{'checkpoint_sha256':CHECKPOINT_SHA256,'lock':lock,'cache_files':paths,
               'cache_bytes':sum(p['bytes'] for p in paths),'upstream_commit':load_json(SELECTION/'baseline_manifest.json')['upstream_sha'],
               'selection_scope':load_json(SELECTION/'baseline_manifest.json'),'planner_eval':not planner.training,
               'trainable_parameters':sum(p.numel() for p in planner.parameters() if p.requires_grad),
               'python':__import__('sys').version,'pytorch':str(torch.__version__),'threads':torch.get_num_threads(),
               'benchmark_ids':bench['measured_sample_tokens'],'manifest_verified':True,
               'pixel_masks':{k:{'sha256':array_digest(SELECTION/v['pixel_masks']),
                                  'all_views_active':all(t['active'] for t in v['views'])} for k,v in profiles.items()}})
    write_csv(output/'selection_reproduction.csv',rows)
    write_csv(output/'selection_deltas.csv',deltas)
    save_json(output/'audit_summary.json',summary)
    save_json(output/'diagnostic_frames.json',groups_out)
    save_json(output/'worst_case_reproduction.json',{'frame':f,'predictions':worst_data,
               'gt_path':cache['ground_truth_xy'].tolist(),'ego':{k:v.tolist() for k,v in cache['ego'].items()},
               'direct_parity':direct_checks,'delta_fde_m':worst_data[PRIMARY]['fde_m']-worst_data['Full']['fde_m']})
    print('Replay matched for 40 frames and two direct worst-frame paths; ΔFDE',
          worst_data[PRIMARY]['fde_m']-worst_data['Full']['fde_m'],flush=True)
    return groups_out

def describe_gap(full, candidates, mass, selections):
    gap = full[None]-np.stack(candidates)
    assert gap.min()>=0.0
    per_query = np.linalg.norm(gap.reshape(-1,256,384),axis=-1)
    query_sq = np.square(per_query)
    scale = max(float(np.sqrt(np.mean(full*full))),1e-12)
    size = int(np.ceil(full.size*.01))
    output = dict(
        relative_l2=np.linalg.norm(gap,axis=1)/np.linalg.norm(full),
        coverage=(gap<=ATOL+RTOL*np.abs(full)).mean(axis=1),
        tail_gap=np.partition(gap,-size,axis=1)[:,-size:].mean(axis=1)/scale,
        max_gap=gap.max(axis=1)/scale, gap_mean=gap.mean(axis=1)/scale,
        max_query_l2=per_query.max(axis=1),
        top5_query_energy_share=np.partition(query_sq,-5,axis=1)[:,-5:].sum(axis=1)/np.maximum(query_sq.sum(axis=1),1e-30),
        margin_removed_mass_fraction=[(mass.sum()-mass[list(s)].sum())/max(mass.sum(),1e-30) for s in selections])
    return output, per_query

def build_conditions(f,z,full,manifests,deep,worst_token):
    # Replays the existing, locked comparisons. Put the full and fixed lists first.
    selected=primary(manifests,f['rig_id'])
    all_ids=tuple(range(47))
    removed=tuple(sorted(set(all_ids)-set(selected)))
    cond=[('primary','Full',1.0,None,all_ids,(),None),('primary',PRIMARY,.75,None,selected,(),None)]
    for method,budget,seed,ids in select_entries(manifests[f['rig_id']],z,full):
        if method=='Full' or (method==PRIMARY and budget==.75):
            continue
        cond.append(('baseline',method,budget,seed,tuple(sorted(ids)),(),None))
    if deep:
        for v in removed:
            cond.append(('single','restore',None,None,tuple(sorted((*selected,v))),(v,),None))
        for v in all_ids:
            cond.append(('loo','full_leave_one_out',None,None,tuple(i for i in all_ids if i!=v),(),v))
    if f['sample_token']==worst_token:
        for a,b in combinations(removed,2):
            cond.append(('pair','restore_pair',None,None,tuple(sorted((*selected,a,b))),(a,b),None))
        for retained,restored in product(selected,removed):
            ids=tuple(sorted((set(selected)-{retained})|{restored}))
            cond.append(('swap','swap_36',None,None,ids,(restored,),retained))
    return cond, selected

def cross_scores(planner, full, fixed, pred, gt):
    rows, saved = [], {}
    for proposal_domain, p in enumerate((full,fixed)):
        proposals = pred['proposals'][proposal_domain]
        for score_domain, score_p in enumerate((full,fixed)):
            scores = score_fixed(planner,score_p,proposals,gt['ego'])
            if proposal_domain==score_domain:
                np.testing.assert_allclose(scores,pred['pdm_score'][proposal_domain],atol=ATOL,rtol=RTOL)
                assert int(scores.argmax())==int(pred['pdm_score'][proposal_domain].argmax())
            choice = int(scores.argmax())
            path = proposals[choice]
            ade,fde = trajectory_metrics(path,gt['ground_truth_xy'].numpy())
            rows.append({'candidate_tokens':('full','fixed')[proposal_domain],
                         'scorer_tokens':('full','fixed')[score_domain],'choice':choice,
                         'ade_m':float(ade),'fde_m':float(fde),'path':path.tolist(),
                         'top2_gap':float(-np.diff(np.sort(scores)[-2:][::-1])[0])})
            saved[f'p{proposal_domain}_s{score_domain}'] = scores
    return rows,saved

def analysis(planner,profiles,frames,manifests,diag):
    worst_token = worst_sample_token()
    traces, viewstats, query_items, plannermap = defaultdict(list), [], [], {}
    saved_worst, worst_extra = None, None
    for fi,f in enumerate(frames,1):
        cache,_ = get_cache(f,profiles)
        z=cache['view_tokens'].numpy().reshape(47,-1)
        full=cache['full_pooled'].numpy().ravel()
        target=cache['ground_truth_xy'].numpy()
        deep=f['split']=='dev' or f['sample_token'] in diag
        cond, selected=build_conditions(f,z,full,manifests,deep,worst_token)
        dedup=list(dict.fromkeys(c[4] for c in cond))
        lookup={v:k for k,v in enumerate(dedup)}
        assert dedup[0]==tuple(range(47)) and dedup[1]==selected
        full_values, high_ids = torch.from_numpy(z).topk(2,dim=0)
        margin=(full_values[0]-full_values[1]).numpy()
        winner=high_ids[0].numpy()
        all_winners=z==full
        winner_counts=all_winners.sum(axis=0)
        share=(all_winners/winner_counts).sum(axis=1)
        mass=np.bincount(winner,weights=margin,minlength=47)
        base=pool(z,selected)
        taken=np.isin(winner,selected)
        base_gap=full-base
        norm_max=float(np.linalg.norm(full))
        rss=base_gap*base_gap
        for view in profiles[f['rig_id']]['views']:
            v=view['tile_index']
            loss=np.where(winner==v,margin,0)
            after=np.maximum(base,z[v])
            viewstats.append({**frame_key(f),'view_id':view['view_id'],'view':v,'source_camera':view['source_camera_id'],
                'yaw_deg':view['yaw_deg'],'pitch_deg':view['pitch_deg'],'selected':v in selected,
                'winner_count':float(share[v]),'margin_mass':float(mass[v]),
                'margin_mass_fraction':float(mass[v]/max(mass.sum(),1e-30)),
                'single_remove_l2':float(np.linalg.norm(loss)/norm_max),
                'base_deficit_squared_share':float(rss[winner==v].sum()/max(rss.sum(),1e-30)),
                'base_gap_drop_l2':float(np.linalg.norm(base_gap)/norm_max-np.linalg.norm(full-after)/norm_max)})
        pools=[full,base]
        for ids in dedup[2:]:
            if len(ids)==46:
                v=next(i for i in range(47) if i not in ids)
                p=np.where(winner==v,full_values[1].numpy(),full)
            elif len(ids)>36 and set(selected).issubset(ids):
                p=base.copy()
                for v in sorted(set(ids)-set(selected)):
                    p=np.maximum(p,z[v])
            else:
                p=pool(z,ids)
            pools.append(p)
        metric, per_query = describe_gap(full,pools,mass,dedup)
        pred=predict(planner,pools,cache['ego'])
        # Full and fixed tolerances checked against the cache audit and saved path.
        np.testing.assert_allclose(pred['trajectory'][0],cache['full_path'].numpy()[0],atol=ATOL,rtol=RTOL)
        ade,fde=trajectory_metrics(pred['trajectory'],target)
        pathshift=np.linalg.norm(pred['trajectory'][...,:2]-pred['trajectory'][0,...,:2],axis=-1)
        qpath=pred['proposals']
        candidate_shift=np.linalg.norm(qpath[...,:2]-qpath[0,...,:2],axis=-1)
        score=pred['pdm_score']
        choice=score.argmax(axis=1)
        score2=np.sort(score,axis=1)[:,-2:]
        pathfdes=np.linalg.norm(qpath[:,:,-1,:2]-target[-1],axis=-1)
        fix_full_idx=pathfdes[:,choice[0]]-fde[0]
        rescore_own=fde-pathfdes[:,choice[0]]
        assert np.allclose(fix_full_idx+rescore_own,fde-fde[0],atol=1e-9)
        subsets_summary=[]
        prefix=frame_key(f)
        for kind,method,budget,seed,ids,restored,removed in cond:
            n=lookup[ids]
            vstats=[viewstats[-47+v] for v in restored]
            row={**prefix,'group':diag.get(f['sample_token'],''),'kind':kind,'method':method,
                 'budget':budget,'seed':seed,'views':len(ids),'add_1':restored[0] if restored else None,
                 'add_2':restored[1] if len(restored)>1 else None,'remove':removed,
                 'view_ids':';'.join(map(str,ids)),'condition_index':n,
                 **{key:float(metric[key][n]) for key in METRIC_NAMES},
                 'added_winner_count':sum(r['winner_count'] for r in vstats),
                 'added_margin_mass':sum(r['margin_mass'] for r in vstats),
                 'added_deficit_share':sum(r['base_deficit_squared_share'] for r in vstats),
                 'base_l2_reduction':float(metric['relative_l2'][1]-metric['relative_l2'][n]),
                 'base_tail_reduction':float(metric['tail_gap'][1]-metric['tail_gap'][n]),
                 'output_shift_m':float(pathshift[n].mean()),'endpoint_shift_m':float(pathshift[n,-1]),
                 'ade_m':float(ade[n]),'fde_m':float(fde[n]),'delta_fde_m':float(fde[n]-fde[0]),
                 'recovery_m':float(fde[1]-fde[n]),
                 'choice':int(choice[n]),'full_choice':int(choice[0]),'fixed_choice':int(choice[1]),
                 'switch_full':bool(choice[n]!=choice[0]),'switch_fixed':bool(choice[n]!=choice[1]),
                 'top2_score_gap':float(score2[n,1]-score2[n,0]),'full_choice_score':float(score[n,choice[0]]),
                 'full_choice_rank':int(1+(score[n]>score[n,choice[0]]).sum()),
                 'fixed_choice_score':float(score[n,choice[1]]),
                 'selected_end_x':float(pred['trajectory'][n,-1,0]),'selected_end_y':float(pred['trajectory'][n,-1,1]),
                 'same_anchor_full_choice_shift_m':float(candidate_shift[n,choice[0]].mean()),
                 'same_anchor_full_choice_end_shift_m':float(candidate_shift[n,choice[0],-1]),
                 'same_anchor_fixed_choice_end_shift_m':float(candidate_shift[n,choice[1],-1]),
                 'mean_candidate_shift_m':float(candidate_shift[n].mean()),
                 'generation_at_full_choice_delta_fde_m':float(fix_full_idx[n]),
                 'switch_at_fixed_candidates_delta_fde_m':float(rescore_own[n]),
                 'posthoc_best_proposal_fde_m':float(pathfdes[n].min())}
            if f['sample_token']==worst_token:
                failure = float(fde[1]-fde[0])
                row['worst_recovery_fraction'] = float((fde[1]-fde[n])/failure)
            else:
                row['worst_recovery_fraction'] = None
            traces[kind].append(row)
            subsets_summary.append(row)
        query_items.append({'sample_token':f['sample_token'],'full_minus_fixed_query_l2':per_query[1]})
        plannermap[f['sample_token']]={k:pred[k][:2] for k in ('proposals','pdm_score','trajectory','logits')}
        if f['sample_token']==worst_token:
            singles = {r['add_1']:r['recovery_m'] for r in subsets_summary if r['kind']=='single'}
            for row in traces['pair']:
                predicted_additive=singles[row['add_1']]+singles[row['add_2']]
                row['single_effects_sum_m']=predicted_additive
                row['interaction_m']=row['recovery_m']-predicted_additive
            cross,scores=cross_scores(planner,full,base,pred,cache)
            nearest=[]
            for original, candidate in product(range(2),repeat=2):
                if original==candidate:
                    continue
                gap=np.linalg.norm(qpath[candidate,:,:,:2]-qpath[original,choice[original],:,:2],axis=-1).mean(axis=-1)
                order=np.argsort(gap)
                nearest.append({'original_domain':original,'candidate_domain':candidate,'original_choice':int(choice[original]),
                                'matched_candidate':int(order[0]),'mean_path_gap_m':float(gap[order[0]]),
                                'runner_up_path_gap_m':float(gap[order[1]])})
            saved_worst={**pred,**scores,'token':worst_token,'ground_truth':target,'query_l2':per_query,
                         'fixed_gap':(full-base).reshape(256,384),'full_margin':margin.reshape(256,384),
                         'approx_top2_proxy':np.where(taken,0,margin).reshape(256,384),
                         'query_restored_by_single':np.stack([np.linalg.norm(
                            (base_gap-(full-pools[r['condition_index']])).reshape(256,384),axis=1)
                            for r in subsets_summary if r['kind']=='single'])}
            worst_extra={'scorer_cross_input':cross,'nearest_path_crosscheck':nearest,
                         'candidate_identity':'64 learned proposal queries with stable slot IDs; same-slot paths may move.',
                         'gt_is_used_for_diagnostic_metrics_only':True}
            save_json(OUT/'planner_analysis'/'worst_planner.json',worst_extra)
            np.savez_compressed(OUT/'planner_analysis'/'worst_candidates.npz',**saved_worst)
        if fi%10==0 or f['sample_token']==worst_token:
            print(f'Restoration {fi}/100 frames; {sum(map(len,traces.values()))} conditions',flush=True)
    sections={'primary':('pooling_analysis','primary_47_36'), 'baseline':('pooling_analysis','frozen_budgets'),
              'single':('restore','restore_single'),'pair':('restore','restore_pair'),
              'swap':('restore','swap_36'),'loo':('restore','full_leave_one_out')}
    for kind,(folder,name) in sections.items():
        write_csv(OUT/folder/f'{name}.csv',traces[kind])
    write_csv(OUT/'planner_analysis'/'candidate_switch.csv',traces['primary'])
    write_csv(OUT/'pooling_analysis'/'margin_stats.csv',viewstats)
    np.savez_compressed(OUT/'pooling_analysis'/'per_query_gap.npz',
                        sample_tokens=np.asarray([v['sample_token'] for v in query_items]),
                        full_minus_fixed=np.stack([v['full_minus_fixed_query_l2'] for v in query_items]))
    np.savez_compressed(OUT/'planner_analysis'/'all_primary_candidates.npz',sample_tokens=np.asarray(list(plannermap)),
                        subscore_names=saved_worst['subscore_names'],
                        **{k:np.stack([v[k] for v in plannermap.values()]) for k in next(iter(plannermap.values()))})
    save_json(OUT/'provenance'/'counts.json',{k:len(v) for k,v in traces.items()})
    print('Core experiments complete.',flush=True)

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--skip-audit',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    start=perf_counter()
    config,profiles,frames,manifests=locked_inputs(SELECTION)
    for name in ("audit", "restore", "pooling_analysis", "planner_analysis", "provenance"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    planner=cpu_planner()
    print(f'Offline CPU torch {torch.__version__} threads={torch.get_num_threads()}',flush=True)
    if args.skip_audit:
        summary=load_json(OUT/'audit'/'worst_case_reproduction.json')
        verify_worst_replay(summary)
        diag=load_json(OUT/'audit'/'diagnostic_frames.json')
    else:
        diag=audit(planner,profiles,frames,manifests)
    if not args.audit_only:
        analysis(planner,profiles,frames,manifests,diag)
    print(f'wall time {perf_counter()-start:.1f}s',flush=True)

if __name__=='__main__':
    main()
