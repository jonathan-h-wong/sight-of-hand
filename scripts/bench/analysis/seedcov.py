import pandas as pd, boto3, io, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
def auc(b,s): return mannwhitneyu(s[b],s[~b]).statistic/(b.sum()*(~b).sum())
s3=boto3.client('s3'); S='/tmp/claude-0/s/649528628455/scratchpad'
e=pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket='xray-hands',Key=f'work/b0/jobs/seed_dex_{i}/out/eval_m3v2seed_learned/rows.parquet')['Body'].read())) for i in [0,1]])
r=e[e.part=='rho'].drop_duplicates('key').set_index('key')
sc=[f'rho_seed{q}' for q in range(4)]; R=r[sc]; g=r.rho_gt
L=np.log(R); spread=L.std(axis=1)*100; mean_rho=np.exp(L.mean(axis=1))
e_seed0=(R.rho_seed0/g-1).abs()*100; e_mean=(mean_rho/g-1).abs()*100; e_vote=(r.rho_learned/g-1).abs()*100
print(f'n={len(r)} | median rho err: seed0 {e_seed0.median():.2f}  4-seed mean {e_mean.median():.2f}  vote {e_vote.median():.2f} | mean: {e_seed0.mean():.2f} / {e_mean.mean():.2f} / {e_vote.mean():.2f}')
o=pd.read_parquet(f'{S}/lcd_m3/scores_v2/rows.parquet'); o=o[o.row=='m3v2_learned'].set_index('key')
h=pd.read_parquet(f'{S}/lcd_m3/scores/rows.parquet'); h=h[h.row=='hort'].set_index('key')
rl=pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket='xray-hands',Key=f'work/b0/jobs/bench_m3v2_learned_{i}/out/eval_m3v2_learned/rows.parquet')['Body'].read())) for i in range(4)])
rl=rl[rl.part=='rho'].drop_duplicates('key').set_index('key')
k=r.index.intersection(o.index).intersection(h.index).intersection(rl.index)
err=(rl.loc[k,'rho_used']/rl.loc[k,'rho_gt']-1).abs()*100   # error of the scored headline row
sel={'sigma (headline)':rl.loc[k,'log_sigma'],'seed spread':spread[k],'|headline - 4-seed mean|':np.abs(np.log(rl.loc[k,'rho_used']/mean_rho[k]))}
bad=(err>4).values
for n,s in sel.items(): print(f'{n:26s} spearman {spearmanr(s,err)[0]:.2f}  AUROC(>4%) {auc(bad,s.values):.2f}  AUROC(>2%) {auc((err>2).values,s.values):.2f}')
rows=[]
for n,s in sel.items():
    for cov in [1,.9,.8,.7,.6,.5]:
        kk=s.sort_values().index[:int(round(cov*len(k)))]; oo,hh=o.loc[kk],h.loc[kk]
        rows.append({'selector':n,'cov':f'{cov:.0%}','rho err med':err[kk].median(),'>4%':(err[kk]>4).mean(),'ours CD med':oo['obj/cd'].median(),'HORT':hh['obj/cd'].median(),'ours CD mean':oo['obj/cd'].mean(),'HORT mean':hh['obj/cd'].mean(),'ours F@5':oo['obj/f@5'].mean(),'HORT F@5':hh['obj/f@5'].mean(),'win':(oo['obj/cd']<hh['obj/cd']).mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
comb=(sel['sigma (headline)'].rank()+sel['seed spread'].rank())
print(f'sigma+spread rank  spearman {spearmanr(comb,err)[0]:.2f}  AUROC(>4%) {auc(bad,comb.values):.2f}')
for cov in [.8,.7,.6,.5]:
    kk=comb.sort_values().index[:int(round(cov*len(k)))]; oo,hh=o.loc[kk],h.loc[kk]
    print(f'combined {cov:.0%}: ours CD med {oo["obj/cd"].median():.2f} vs {hh["obj/cd"].median():.2f}, mean {oo["obj/cd"].mean():.2f} vs {hh["obj/cd"].mean():.2f}, F@5 {oo["obj/f@5"].mean():.2f} vs {hh["obj/f@5"].mean():.2f}, contact {oo["contact_obj/f@5"].mean():.2f} vs {hh["contact_obj/f@5"].mean():.2f}, MPJPE {oo["hand/mpjpe"].median():.2f} vs {hh["hand/mpjpe"].median():.2f}')
