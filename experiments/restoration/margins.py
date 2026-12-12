"""Independent audit of top-two approximation error on every fixed 36-view frame."""
import numpy as np
import torch
from restoration.run import get_cache, primary, frame_key, SELECTION, OUT, worst_sample_token, pool
from holdout import locked_inputs
from extract import write_csv

@torch.inference_mode()
def main():
    worst_token = worst_sample_token()
    torch.set_num_threads(2)
    _, profiles, frames, manifests=locked_inputs(SELECTION)
    rows=[]; dropped=[]
    for frame in frames:
        cache,_=get_cache(frame,profiles)
        z=cache['view_tokens'].numpy().reshape(47,-1)
        selected=primary(manifests,frame['rig_id'])
        val,indices=torch.from_numpy(z).topk(2,dim=0)
        v=val.numpy(); indices=indices.numpy()
        removed1=~np.isin(indices[0],selected)
        removed2=~np.isin(indices[1],selected)
        margin=v[0]-v[1]
        gap=v[0]-pool(z,selected)
        proxy=np.where(removed1,margin,0)
        assert np.all(gap>=proxy)
        nonzero=gap>0
        numerator=np.linalg.norm(proxy)
        denominator=np.linalg.norm(gap)
        assert np.array_equal(gap[~(removed1 & removed2)],proxy[~(removed1 & removed2)])
        rows.append({**frame_key(frame),'elements':len(gap),'valid_gap_elements':int(nonzero.sum()),
                    'tie_fraction':float((margin==0).mean()),'top_both_removed_count':int((removed1 & removed2).sum()),
                    'strict_proxy_under_count':int((gap>proxy).sum()),
                    'proxy_missed_positive_count':int(((proxy==0)&nonzero).sum()),
                    'proxy_to_actual_gap_l2_ratio':float(numerator/max(denominator,1e-12)),
                    'strict_under_gap_energy_share':float(np.square(gap[gap>proxy]).sum()/max(denominator**2,1e-12)),
                    'full_margin_mass':float(margin.sum()),
                    'tail_signed_gap_norm':float(denominator),'margin_gap_pearson_positive':
                         float(np.corrcoef(proxy[nonzero],gap[nonzero])[0,1]) if nonzero.sum()>2 and np.ptp(proxy[nonzero])>0 else None})
        if frame['sample_token']==worst_token:
            for i in range(47):
                true=pool(z,[j for j in range(47) if i!=j])
                inferred=v[0]-np.where(indices[0]==i,v[1],v[0])
                exact=v[0]-true
                assert np.array_equal(exact,inferred)
                dropped.append({'view':i,'view_id':profiles[frame['rig_id']]['views'][i]['view_id'],
                                'max_abs_residual':float(np.abs(exact-inferred).max()),
                                'lost_elements':int((exact>0).sum())})
    write_csv(OUT/'pooling_analysis'/'subset_gap_stats.csv',rows)
    write_csv(OUT/'pooling_analysis'/'worst_margin_loo_identity.csv',dropped)
    print(f'Checked exact worst-frame LOO identity at {len(dropped)} views and top-two proxy in {len(rows)} frames.')

if __name__=='__main__':
    main()
