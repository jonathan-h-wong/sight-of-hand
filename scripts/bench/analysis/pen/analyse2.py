import numpy as np, pandas as pd, glob, os
R = pd.concat([pd.read_parquet(f) for f in glob.glob('../ix2/ctrl_*.parquet')])
R = R[R.part == 'rho'].drop_duplicates('key').set_index('key')
TOL = 3.0  # mm: penetration below this is within generated-shape noise (2 voxels)
rows, curves_t, curves_p = [], [], []
offs = np.arange(-6, 6.5, 0.5) / 100
for f in glob.glob('res/*.npy'):
    k = os.path.basename(f)[:-4]; a = np.load(f)
    s, pf, pm, gap, pmean = a.T; x = np.log(s)
    st = R.rho_gt[k] / R.rho_used[k]; lt = np.log(st)
    I = lambda col, at: np.interp(at, x, col)
    inr = abs(lt) <= 0.075
    ok = pm <= TOL
    def nearest(mask, centre=0.0):
        return s[mask][np.argmin(abs(x[mask] - centre))] if mask.any() else np.nan
    win = abs(x) <= 0.04
    smin = s[win][np.argmin(pm[win] + 0.01 * abs(x[win]) * 100)]  # least penetration within +-4% (ties -> nearest)
    rows.append(dict(key=k, err=100 * abs(1 / st - 1), lt=lt, inr=inr, pm1=pm[np.argmin(abs(x))], pf1=pf[np.argmin(abs(x))],
                     gap1=gap[np.argmin(abs(x))], pmt=I(pm, lt) if inr else np.nan, pft=I(pf, lt) if inr else np.nan,
                     s_ok=nearest(ok), s_min=smin, st=st, feas=ok[win].mean()))
    if inr: curves_t.append([I(pm, lt + o) for o in offs])
    curves_p.append([I(pm, o) for o in offs])
D = pd.DataFrame(rows)
for c in ['s_ok', 's_min']: D['err_' + c] = 100 * abs(D[c] / D.st - 1)
print(f'frames {len(D)}; truth within +-7.5% of prediction: {100*D.inr.mean():.0f}%')
print(f'max penetration depth (mm) median / p75 / p90 / share > {TOL:.0f} mm / share > 8 mm:')
for nm, c in [('predicted placement', D.pm1), ('true placement', D.pmt.dropna())]:
    print(f'  {nm:20s} {c.median():5.1f} / {c.quantile(.75):5.1f} / {c.quantile(.9):5.1f} / {100*(c>TOL).mean():3.0f}% / {100*(c>8).mean():3.0f}%')
print('median max penetration (mm) vs object depth offset (%):')
print('  offset      ', ' '.join(f'{o*100:5.1f}' for o in offs[::2]))
print('  from truth  ', ' '.join(f'{v:5.1f}' for v in np.median(curves_t, 0)[::2]))
print('  from predict', ' '.join(f'{v:5.1f}' for v in np.median(curves_p, 0)[::2]))
print('by rho error bin: n, pred pen>3mm, pred pen>8mm, truth pen>3mm, pred pen <= truth pen')
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 100)]:
    x = D[(D.err >= lo) & (D.err < hi)]
    print(f'  {lo}-{hi}%: n={len(x):3d}  {100*(x.pm1>TOL).mean():3.0f}%  {100*(x.pm1>8).mean():3.0f}%  {100*(x.pmt>TOL).mean():3.0f}%  {100*(x.pm1<=x.pmt+0.5).mean():3.0f}%')
print('rho error (median / mean / >4%):')
for nm, c in [('head', 'err'), ('nearest penetration-free (<=3 mm)', 'err_s_ok'), ('least penetration within +-4%', 'err_s_min')]:
    print(f'  {nm:36s} {D[c].median():.2f} / {D[c].mean():.2f} / {100*(D[c]>4).mean():.0f}%   n={D[c].notna().sum()}')
print(f'share of the +-4% window that is penetration-free: median {100*D.feas.median():.0f}%')
D.to_csv('pen_summary2.csv', index=False)
