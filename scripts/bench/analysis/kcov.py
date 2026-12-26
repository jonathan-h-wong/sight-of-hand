import pandas as pd, boto3, io, numpy as np, sys
from scipy.stats import spearmanr, mannwhitneyu
def auc(b,s): return mannwhitneyu(s[b],s[~b]).statistic/(b.sum()*(~b).sum())
s3=boto3.client('s3'); E=[]
for i in range(5):
    try: E.append(pd.read_parquet(io.BytesIO(s3.get_object(Bucket='xray-hands',Key=f'work/b0/jobs/k16_dex_{i}/out/eval_m3k16_learned/rows.parquet')['Body'].read())))
    except Exception as ex: print('shard',i,'missing')
e=pd.concat(E); r=e[e.part=='rho'].drop_duplicates('key').set_index('key'); g=r.rho_gt
Lg=np.log(r[[f'rho_seed{q}' for q in range(16)]]); print('n =',len(r))
rows=[]
for K in [1,2,4,8,16]:
    m=Lg.iloc[:,:K].mean(axis=1); err=(np.exp(m)/g-1).abs()*100
    sp=Lg.iloc[:,:K].std(axis=1) if K>1 else None
    rows.append({'K':K,'median err %':err.median(),'mean':err.mean(),'p90':err.quantile(.9),'>4%':(err>4).mean(),
                 'spread AUROC(>4%)':auc((err>4).values,sp.values) if sp is not None else np.nan})
# median over seeds instead of mean (robust)
med=(np.exp(Lg.median(axis=1))/g-1).abs()*100
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(f'K=16 median-of-seeds: median {med.median():.3f} mean {med.mean():.3f}')
print(f'vote (head on 16-vote shape): median {((r.rho_learned/g-1).abs()*100).median():.3f}')
