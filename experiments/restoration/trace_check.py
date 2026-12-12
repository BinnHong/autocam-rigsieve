"""Verify worst-frame interventions at batch one and test cross-input scoring at switches."""
import numpy as np
import torch

from restoration.run import (OUT, SELECTION, PRIMARY, cpu_planner, csv_rows, frame_key, get_cache, pool,
                             predict, save_json, score_fixed, worst_sample_token, write_csv)
from holdout import locked_inputs
from oracle import trajectory_metrics

def choice_rows(folder,name):
    return csv_rows(OUT/folder/f'{name}.csv')

@torch.inference_mode()
def main():
    worst_token = worst_sample_token()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    _,profiles,frames,manifests=locked_inputs(SELECTION)
    frame_by_id={f['sample_token']:f for f in frames}
    primary=choice_rows('pooling_analysis','primary_47_36')
    by_full={(r['sample_token'],r['method']):r for r in primary}
    planner=cpu_planner()
    worst=frame_by_id[worst_token]
    cache,_=get_cache(worst,profiles)
    z=cache['view_tokens'].numpy().reshape(47,-1)
    gt=cache['ground_truth_xy'].numpy()
    batches=[]
    worst_npz=np.load(OUT/'planner_analysis'/'worst_candidates.npz')
    rows=[r for name in ('restore_single','restore_pair','swap_36','full_leave_one_out')
          for r in choice_rows('restore',name) if r['sample_token']==worst_token]
    ids=[tuple(map(int,r['view_ids'].split(';'))) for r in rows]
    replay=predict(planner,[pool(z,k) for k in ids],cache['ego'],batch=1)
    for i,row in enumerate(rows):
        idx=int(row['condition_index'])
        score_ref=worst_npz['pdm_score'][idx]
        new_choice=int(replay['pdm_score'][i].argmax())
        selected=int(row['choice'])
        ade,fde=trajectory_metrics(replay['trajectory'][i],gt)
        same=new_choice==selected
        batches.append({'kind':row['kind'],'condition_index':idx,'view_add_1':row['add_1'],'view_add_2':row['add_2'],
                        'view_remove':row['remove'],'batch6_choice':selected,'batch1_choice':new_choice,
                        'same_choice':same,'max_abs_score_difference':float(np.max(np.abs(replay['pdm_score'][i]-score_ref))),
                        'fde_difference_m':float(fde)-float(row['fde_m'])})
        if not same:
            print('batch decision differs',batches[-1],flush=True)
    write_csv(OUT/'planner_analysis'/'worst_batch1_intervention_parity.csv',batches)
    switched=[r for r in primary if r['method']==PRIMARY and r['switch_full']=='True']
    crossed=[]
    for r in switched:
        token=r['sample_token']; f=frame_by_id[token]
        cache,_=get_cache(f,profiles)
        z=cache['view_tokens'].numpy().reshape(47,-1)
        pools=(cache['full_pooled'].numpy().ravel(),pool(z,list(map(int,r['view_ids'].split(';')))))
        pred=predict(planner,pools,cache['ego'],batch=1)
        i_full=int(pred['pdm_score'][0].argmax())
        i_fixed=int(pred['pdm_score'][1].argmax())
        assert i_full==int(by_full[token,'Full']['choice']) and i_fixed==int(r['choice'])
        for candidate,score_context in ((0,0),(0,1),(1,0),(1,1)):
            sc=score_fixed(planner,pools[score_context],pred['proposals'][candidate],cache['ego'])
            rank=int(sc.argmax())
            ade,fde=trajectory_metrics(pred['proposals'][candidate,rank],cache['ground_truth_xy'].numpy())
            crossed.append({**frame_key(f),'native_delta_fde_m':float(r['delta_fde_m']),
                            'candidate_domain':candidate,'scorer_domain':score_context,'choice':rank,
                            'full_choice':i_full,'fixed_choice':i_fixed,'ade_m':float(ade),'fde_m':float(fde)})
    write_csv(OUT/'planner_analysis'/'all_switch_cross_scoring.csv',crossed)
    slot_rows=[]
    for d in (0,1):
        for i in range(64):
            full=worst_npz['proposals'][d,i]
            logits=worst_npz['logits'][d,i]
            ade,fde=trajectory_metrics(full,gt)
            row={'tokens':('full','fixed')[d],'proposal_index':i,'score':float(worst_npz['pdm_score'][d,i]),
                 'selected':i==int(worst_npz['pdm_score'][d].argmax()),'end_x_m':float(full[-1,0]),
                 'end_y_m':float(full[-1,1]),'diagnostic_ade_m':float(ade),'diagnostic_fde_m':float(fde)}
            for name,v in zip(worst_npz['subscore_names'],logits):
                row['logit_'+str(name)]=float(v)
                row['sigmoid_'+str(name)]=float(1.0/(1.0+np.exp(-float(v))))
            slot_rows.append(row)
    write_csv(OUT/'planner_analysis'/'worst_candidate_scores.csv',slot_rows)
    save_json(OUT/'planner_analysis'/'batch1_intervention_parity.json',
              {'conditions':len(batches),'identical_argmax':sum(r['same_choice'] for r in batches),
               'max_abs_score_difference':max(r['max_abs_score_difference'] for r in batches),
               'max_abs_fde_difference':max(abs(r['fde_difference_m']) for r in batches),
               'switch_cross_scoring_frames':len(switched)})
    print(f'Batch-1 checked {len(batches)} worst interventions and {len(switched)} switched frames.',flush=True)

if __name__=='__main__':
    main()
