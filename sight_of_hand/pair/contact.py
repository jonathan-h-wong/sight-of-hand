"""Contact-region surface scores: the F-score restricted to where the hand and object touch.

The GT contact region of a part is its GT surface samples within --band (5 mm) of the other part's GT surface. For a
predicted surface of that part (samples P) and the part's GT samples G, with C = G in the contact region:
  recall@tau     share of C with a predicted sample within tau
  precision@tau  among the predicted samples whose nearest GT sample is in C, the share within tau of G
  f@tau          harmonic mean; err_mm = mean distance from C to P (contact chamfer, GT side)
Everything in mm. Frames without contact (C empty) give NaN.
"""
import numpy as np
from scipy.spatial import cKDTree

TAUS = (1.0, 2.0, 5.0)


def contact_mask(G, G_other, band=5.0):
    return cKDTree(G_other).query(G)[0] < band


def contact_scores(P, G, in_contact, taus=TAUS, prefix="contact/"):
    out = {f"{prefix}n": int(in_contact.sum())}
    if not in_contact.any() or len(P) == 0:
        for t in taus:
            out.update({f"{prefix}f@{t:g}": np.nan, f"{prefix}precision@{t:g}": np.nan, f"{prefix}recall@{t:g}": np.nan})
        out[f"{prefix}err_mm"] = np.nan
        return out
    C = G[in_contact]
    d_c = cKDTree(P).query(C)[0]
    d_p, j = cKDTree(G).query(P)
    near = in_contact[j]
    out[f"{prefix}err_mm"] = float(d_c.mean())
    for t in taus:
        r = float((d_c <= t).mean())
        p = float((d_p[near] <= t).mean()) if near.any() else 0.0
        out.update({f"{prefix}f@{t:g}": 2 * p * r / (p + r) if p + r else 0.0, f"{prefix}precision@{t:g}": p,
                    f"{prefix}recall@{t:g}": r})
    return out
