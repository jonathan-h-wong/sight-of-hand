import pandas as pd, boto3, io, numpy as np
s3=boto3.client('s3'); S='/tmp/claude-0/s/649528628455/scratchpad'
def rho(jobs,sub):
    e=pd.concat([pd.read_parquet(io.BytesIO(s3.get_object(Bucket='xray-hands',Key=f'work/b0/jobs/{j}/out/{sub}/rows.parquet')['Body'].read())) for j in jobs])
    return e[e.part=='rho'].drop_duplicates('key').set_index('key')
def sc(f,row):
    r=pd.read_parquet(f); return r[r.row==row].set_index('key')
sets={'DexYCB':(rho([f'bench_m3v2_learned_{i}' for i in range(4)],'eval_m3v2_learned'),sc(f'{S}/lcd_m3/scores_v2/rows.parquet','m3v2_learned'),sc(f'{S}/lcd_m3/scores/rows.parquet','hort')),
      'OakInk':(rho([f'm3hb2_oakink_{i}' for i in range(3)],'eval_oakink_learned'),sc(f'{S}/hb2/oakink/scores/rows.parquet','ours'),sc(f'{S}/hb2/oakink/scores/rows.parquet','hort'))}
for n,(r,o,h) in sets.items():
    sig=[c for c in r.columns if 'sigma' in c]; print('==',n,'sigma cols',sig)
    k=r.index.intersection(o.index).intersection(h.index)
    s=r.loc[k,sig[0]]; err=(r.loc[k,'rho_used']/r.loc[k,'rho_gt']-1).abs()*100
    from scipy.stats import spearmanr
    print('spearman(sigma, rho err) = %.2f' % spearmanr(s,err)[0])
    rows=[]
    for cov in [1.0,0.9,0.8,0.7,0.6,0.5]:
        kk=s.sort_values().index[:int(round(cov*len(k)))]
        oo,hh=o.loc[kk],h.loc[kk]
        rows.append({'coverage':f'{cov:.0%}','n':len(kk),'rho err med':err[kk].median(),'ours CD med':oo['obj/cd'].median(),'HORT CD med':hh['obj/cd'].median(),'ours CD mean':oo['obj/cd'].mean(),'HORT CD mean':hh['obj/cd'].mean(),'ours F@5':oo['obj/f@5'].mean(),'HORT F@5':hh['obj/f@5'].mean(),'ours better':(oo['obj/cd']<hh['obj/cd']).mean(),'ours MPJPE':oo['hand/mpjpe'].median(),'HORT MPJPE':hh['hand/mpjpe'].median()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    # are rejected frames hard for HORT too?
    rej=s.sort_values().index[int(0.8*len(k)):]; acc=s.sort_values().index[:int(0.8*len(k))]
    print('HORT CD med on accepted 80%%: %.2f, on rejected 20%%: %.2f' % (h.loc[acc,'obj/cd'].median(),h.loc[rej,'obj/cd'].median()))
