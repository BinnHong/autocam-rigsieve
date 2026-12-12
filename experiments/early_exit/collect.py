"""Fixed-order progressive max pooling and minimal direct smoke test."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import cv2
import numpy as np
import torch

from benchmark import render_selected
from compiler import geometry_order
from extract import compare, save_json, write_csv
from holdout import locked_inputs
from nuscenes_mini import NuScenesMini
from restoration.run import SELECTION, OUT as RESTORATION, verify_worst_replay, cpu_planner, get_cache, primary, pool, frame_key
from smoke_rigsieve import PROJECT_ROOT
from run_paths import study_dir

OUT = study_dir('early_exit')


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def orders_for(profile_id, profile, manifests, config):
    kept = primary(manifests, profile_id)
    rest = sorted(set(range(47))-set(kept))
    orders = {'O1': [*sorted(kept), *rest], 'O2': geometry_order(profile, 4096)}
    entropy = int(hashlib.sha256(profile_id.encode()).hexdigest()[-8:], 16)
    for seed in config['random_seeds']:
        orders[f'O3-{seed}'] = np.random.default_rng([seed, entropy]).permutation(47).tolist()
    for order in orders.values():
        assert sorted(order) == list(range(47))
    assert set(orders['O1'][:36]) == set(kept)
    return orders


def prefix_measure(z, order, stages):
    """Read only new cached views in order, without 0 padding."""
    pooled = None
    former = 0
    for k in stages:
        new = order[former:k]
        assert len(new) == k-former and all(v not in order[:former] for v in new)
        added = pool(z, new)
        pooled = added if pooled is None else np.maximum(pooled, added)
        yield k, new, pooled
        former = k


def planner_call(planner, pooled, ego, capture=False):
    received = {}
    def hook(_module, args):
        received['scorer_input'] = args[0][0].cpu().numpy()
    def outputs(_module, _args, output):
        received['scorer_logits'] = np.stack([v[0].cpu().numpy() for v in output.values()],axis=-1)
        received['subscores'] = list(output)
    tensor = torch.from_numpy(pooled.reshape(1,256,384))
    if capture:
        with (planner.scorer.register_forward_pre_hook(hook), planner.scorer.register_forward_hook(outputs)):
            data = planner.predict_pooled(tensor,ego)
    else:
        data = planner.predict_pooled(tensor,ego)
    for key,t in data.items():
        assert torch.isfinite(t).all()
        received[key] = t[0].cpu().numpy()
    assert received['proposals'].shape==(64,8,3) and received['pdm_score'].shape==(64,)
    received['slot']=int(received['pdm_score'].argmax())
    assert np.array_equal(received['trajectory'],received['proposals'][received['slot']])
    return received


def direct_smoke(planner, frame, profiles, orders, cfg):
    ds=NuScenesMini(PROJECT_ROOT/'data/nuscenes-mini')
    raw=next(f for f in ds.select_frames(100) if f.sample_token==frame['sample_token'])
    cache,_=get_cache(frame,profiles)
    np.testing.assert_array_equal(raw.ground_truth_xy,cache['ground_truth_xy'].numpy())
    from eval_nuscenes_oracle import ego_inputs
    for key,value in ego_inputs(raw).items():
        torch.testing.assert_close(value,cache['ego'][key],atol=0,rtol=0)
    cameras=ds.load_cameras(raw,float(planner._config.ray_origin_height_above_road))
    z=cache['view_tokens'].numpy().reshape(47,-1)
    cumulative=None
    rows=[]
    order=orders[frame['rig_id']]['O1']
    processed=set()
    for k,new,pooled_cache in prefix_measure(z,order,cfg['K_run']):
        assert not set(new)&processed
        images,rays,_=render_selected(cameras,planner._config,set(new))
        assert len(images)==len(new)
        vit=planner.hist_image_model.forward_features(images)['x_norm_patchtokens']
        token=planner.hist_tokenizer(vit,rays,merge_views=-1)
        view_check=compare(token,torch.from_numpy(z[sorted(new)].reshape(-1,256,384)),atol=cfg['pooled_direct_atol'])
        new_pool=token.amax(0).numpy().ravel()
        cumulative=new_pool if cumulative is None else np.maximum(cumulative,new_pool)
        processed.update(new)
        direct=planner_call(planner,cumulative,cache['ego'])
        base=planner_call(planner,pooled_cache,cache['ego'])
        token_check=compare(torch.from_numpy(cumulative),pooled_cache,atol=cfg['pooled_direct_atol'])
        traj=compare(torch.from_numpy(direct['trajectory']),base['trajectory'],atol=cfg['trajectory_atol'])
        scores=compare(torch.from_numpy(direct['pdm_score']),base['pdm_score'],atol=cfg['trajectory_atol'])
        row={**frame_key(frame),'order_id':'O1','k':k,'newly_added_ids':';'.join(map(str,new)),'newly_encoded_count':len(new),
             'processed_count':len(processed),'token_max_abs':token_check['max_abs'],'raw_new_view_token_max_abs':view_check['max_abs'],
             'path_max_abs':traj['max_abs'],'score_max_abs':scores['max_abs'],'direct_slot':direct['slot'],'cache_slot':base['slot'],
             'parity':view_check['allclose'] and token_check['allclose'] and traj['allclose'] and scores['allclose']
             and direct['slot']==base['slot']}
        rows.append(row)
    write_csv(OUT/'direct_smoke.csv',rows)
    return rows


@torch.inference_mode()
def main():
    start=perf_counter()
    (OUT / "orders").mkdir(parents=True, exist_ok=True)
    config_path = OUT / "config.yaml"
    if not config_path.exists():
        config_path.write_bytes(Path(__file__).with_name("config.yaml").read_bytes())
    cfg = read_json(config_path)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['bootstrap']['seed'])
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    _,profiles,frames,manifests=locked_inputs(SELECTION)
    audit=read_json(RESTORATION/'audit'/'audit_manifest.json')
    expected_hashes={row['sample_token']:row['sha256'] for row in audit['cache_files']}
    worst=read_json(RESTORATION/'audit'/'worst_case_reproduction.json')
    worst_token = verify_worst_replay(worst)
    upstream=PROJECT_ROOT/'external/lord'
    commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    assert commit==audit['upstream_commit']
    orders = {rig:orders_for(rig,profile,manifests,cfg) for rig,profile in profiles.items()}
    for rig,bundle in orders.items():
        for condition,ids in bundle.items():
            v=profiles[rig]['views']
            save_json(OUT/'orders'/f'{rig}_{condition}.json',{'rig_id':rig,'order_id':condition,'seed':int(condition.split('-')[1]) if condition.startswith('O3') else None,
                      'view_indices':ids,'view_ids':[v[i]['view_id'] for i in ids],
                      'prefixes':{str(k):[v[i]['view_id'] for i in ids[:k]] for k in cfg['K']},'config_sha256':sha(OUT/'config.yaml')})
    planner=cpu_planner()
    invariants={'python':platform.python_version(),'pytorch':str(torch.__version__),'threads':torch.get_num_threads(),
             'upstream_commit':commit,'checkpoint_sha256':audit['checkpoint_sha256'],'cache_count':len(expected_hashes),
             'cache_bytes':audit['cache_bytes'],'split_sha256':sha(SELECTION/'dataset_split.json'),
             'restoration_audit_sha256':sha(RESTORATION/'audit/audit_manifest.json'),
             'manifest_lock_sha256':sha(SELECTION/'compiled_manifest_lock.json'),'config_sha256':sha(OUT/'config.yaml'),
             'orders_sha256':{p.name:sha(p) for p in sorted((OUT/'orders').glob('*.json'))},
             'training':planner.training,'trainable_parameters':sum(p.numel() for p in planner.parameters() if p.requires_grad),
             'scorer_direction':'larger is better; argmax (first index on tie)','checkpoint_loaded_from_local':True}
    save_json(OUT/'provenance.json',invariants)
    smoke=direct_smoke(planner,next(r for r in frames if r['sample_token']==worst_token),profiles,orders,cfg)
    if not all(r['parity'] for r in smoke):
        print('Minimal direct parity discrepancy; inspect direct_smoke.csv',flush=True)
    else:
        print('Direct smoke passed, 24→30→36→42→47; each view encoded once.',flush=True)

    records, audit, candidates, score_vals, raw_logits, paths = [],[],[],[],[],[]
    scorer_inputs=None
    raw_path=OUT/'scorer_inputs.npy'
    with np.load(RESTORATION/'planner_analysis/all_primary_candidates.npz') as prior:
        old={k:prior[k] for k in ('sample_tokens','trajectory','pdm_score')}
    old_index={id:i for i,id in enumerate(old['sample_tokens'])}
    gt_export={}
    for fi,f in enumerate(frames,1):
        cache,cache_file=get_cache(f,profiles)
        assert sha(cache_file)==expected_hashes[f['sample_token']]
        z=cache['view_tokens'].numpy().reshape(47,-1)
        full=cache['full_pooled'].numpy().ravel()
        gt_export[f['sample_token']]=cache['ground_truth_xy'].tolist()
        existing=old_index[f['sample_token']]
        predictions={}
        for oid,order in orders[f['rig_id']].items():
            prev_p=None
            for k,new,pp in prefix_measure(z,order,cfg['K']):
                ids=tuple(sorted(order[:k]))
                assert np.isfinite(pp).all()
                exact=np.array_equal(pp,pool(z,ids))
                monotone=prev_p is None or np.all(pp>=prev_p)
                assert exact and monotone
                if ids not in predictions:
                    predictions[ids]=planner_call(planner,pp,cache['ego'],capture=True)
                run=predictions[ids]
                case=len(records)
                if scorer_inputs is None:
                    scorer_inputs=np.lib.format.open_memmap(raw_path,mode='w+',dtype=np.float32,
                        shape=(100*5*len(cfg['K']),*run['scorer_input'].shape))
                scorer_inputs[case]=run['scorer_input']
                scores=run['pdm_score']
                ranked=np.lexsort((np.arange(64),-scores))
                choice=int(ranked[0])
                old_error=None
                if k==47 or (oid=='O1' and k==36):
                    at=0 if k==47 else 1
                    old_error=float(abs(run['trajectory']-old['trajectory'][existing,at]).max())
                    np.testing.assert_allclose(run['trajectory'],old['trajectory'][existing,at],atol=cfg['trajectory_atol'],rtol=cfg['rtol'])
                    assert run['slot']==int(old['pdm_score'][existing,at].argmax())
                    if k==47:
                        assert np.array_equal(pp,full)
                        assert np.array_equal(run['trajectory'],cache['full_path'].numpy()[0])
                rec={**frame_key(f),'fold':f['scene'] if f['split']=='dev' else 'historical',
                     'order_id':oid,'seed':int(oid.split('-')[1]) if oid.startswith('O3') else None,'k':k,
                     'record_id':case,'selected_slot':choice,'top2_score_gap':float(scores[ranked[0]]-scores[ranked[1]]),
                     'selected_score':float(scores[choice]),'view_ids':';'.join(map(str,order[:k])),
                     'newly_added_ids':';'.join(map(str,new)),'new_views':len(new),
                     'prefix_token_change':None if prev_p is None else float(np.linalg.norm(pp-prev_p)/max(np.linalg.norm(pp),1e-12)),
                     'relative_token_l2':float(np.linalg.norm(full-pp)/max(np.linalg.norm(full),1e-12)),
                     'coverage':float(np.mean((full-pp)<=1e-5+1e-4*np.abs(full)))}
                records.append(rec)
                audit.append({**frame_key(f),'order_id':oid,'k':k,'incremental_exact':exact,'monotone':bool(monotone),
                              'restoration_trajectory_max_abs':old_error})
                candidates.append(run['proposals']);score_vals.append(scores);raw_logits.append(run['scorer_logits']);paths.append(run['trajectory'])
                prev_p=pp
        if fi%10==0:
            print(f'Cached prefixes {fi}/100 frames; {perf_counter()-start:.1f}s',flush=True)
    scorer_inputs.flush()
    write_csv(OUT/'prefix_records.csv',records)
    write_csv(OUT/'incremental_audit.csv',audit)
    np.savez_compressed(OUT/'candidates.npz',proposals=np.stack(candidates),scores=np.stack(score_vals),
                        selected_paths=np.stack(paths),scorer_logits=np.stack(raw_logits),subscore_names=np.asarray(run['subscores']))
    save_json(OUT/'offline_ground_truth.json',gt_export)
    save_json(OUT/'status.json',{'records':len(records),'frames':len(frames),'exact_cached':all(r['incremental_exact'] for r in audit),
                                   'direct_pass':all(r['parity'] for r in smoke),
                                   'max_direct_token_difference':max(r['token_max_abs'] for r in smoke),
                                   'max_direct_trajectory_difference':max(r['path_max_abs'] for r in smoke),
                                   'max_restoration_xy_heading_difference':max(r['restoration_trajectory_max_abs'] for r in audit if r['restoration_trajectory_max_abs'] is not None),
                                   'wall_s':perf_counter()-start})
    print('Prefix collection complete.',flush=True)

if __name__=='__main__':
    main()
