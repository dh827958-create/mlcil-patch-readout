# shared helpers (metrics, ridge). Imported by the workers and the main notebook.
import numpy as np, torch
from scipy.stats import rankdata

def ap_per_class(scores, labels, valid=None):
    """AP per class; entries with valid=False are dropped (excluded positives, NOT counted as negatives).
    NaN for a class without positives (or without negatives) among the valid entries."""
    C = scores.shape[1]; out = np.full(C, np.nan)
    for c in range(C):
        s, y = scores[:, c], labels[:, c].astype(bool)
        if valid is not None: m = valid[:, c]; s, y = s[m], y[m]
        npos = int(y.sum())
        if npos == 0 or npos == len(y): continue
        yy = y[np.argsort(-s, kind="stable")]
        out[c] = (np.cumsum(yy) / np.arange(1, len(yy) + 1))[yy].sum() / npos
    return out

def auroc_per_class(scores, labels, valid=None):
    C = scores.shape[1]; out = np.full(C, np.nan)
    for c in range(C):
        s, y = scores[:, c], labels[:, c].astype(bool)
        if valid is not None: m = valid[:, c]; s, y = s[m], y[m]
        npos, nneg = int(y.sum()), int((~y).sum())
        if npos == 0 or nneg == 0: continue
        r = rankdata(s)                                   # ties -> average rank
        out[c] = (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return out

def mAP(scores, labels, valid=None): return float(np.nanmean(ap_per_class(scores, labels, valid)) * 100)

class Ridge:
    """Closed-form centred ridge (intercept by centring X and Y). One eigendecomposition serves every lambda.
    lambda is relative: lam = r * trace(G)/d."""
    def __init__(self, X, Y, dtype=torch.float64):
        self.mx = X.mean(0, keepdim=True); self.my = Y.mean(0, keepdim=True)
        Xc = (X - self.mx).to(dtype); G = Xc.T @ Xc
        self.scale = (torch.trace(G) / G.shape[0]).item()
        self.ev, self.V = torch.linalg.eigh(G); self.B = self.V.T @ (Xc.T @ (Y - self.my).to(dtype))
        del Xc, G
    def W(self, r): return (self.V @ (self.B / (self.ev + r * self.scale)[:, None])).float()
    def predict(self, X, W): return (X - self.mx) @ W + self.my

def zscore(s):
    # label-free per-class z-score over the scored set itself (holdout during selection, val at the end);
    # avoids the in-sample bias of train scores for high-dimensional RP ridge. Used only for fusion (6).
    return (s - s.mean(0, keepdims=True)) / (s.std(0, keepdims=True) + 1e-8)

# ---- shared by NB4 (union test) and NB5 (unseen-val confirmation) ----
def make_groups(L, nobj, area, largest):
    """Same group definitions as NB2. Image attribute (nobj): restrict positives AND negatives.
    Pair attribute (area, not-largest): positives outside the group are DROPPED, all negatives kept."""
    C = L.shape[1]; pos = L.astype(bool); neg = ~pos; G = {"all": (None, None)}
    for g, m in [("nobj_1", nobj == 1), ("nobj_2-3", (nobj >= 2) & (nobj <= 3)), ("nobj_4+", nobj >= 4)]: G[g] = (m, None)
    for g, inb in [("area_small", area < 32 ** 2), ("area_medium", (area >= 32 ** 2) & (area < 96 ** 2)), ("area_large", area >= 96 ** 2)]:
        G[g] = (None, neg | (pos & inb))
    G["not_largest"] = (None, neg | (pos & (largest[:, None] != np.arange(C)[None])))
    return G

def evaluate(s, L, groups):
    out = {}
    for g, (rows, valid) in groups.items():
        ss, ll, vv = (s, L, valid) if rows is None else (s[rows], L[rows], None)
        ap = ap_per_class(ss, ll, vv); au = auroc_per_class(ss, ll, vv)
        out[g] = {"mAP": float(np.nanmean(ap) * 100), "AUROC": float(np.nanmean(au) * 100), "n_classes": int((~np.isnan(ap)).sum())}
    return out

def prec_at_recall(s, L, r):
    """per-class precision at the first rank where recall >= r, averaged over classes (false-alarm check)."""
    out = []
    for c in range(L.shape[1]):
        y = L[:, c].astype(bool); npos = y.sum()
        if npos == 0: continue
        tp = np.cumsum(y[np.argsort(-s[:, c], kind="stable")]); i = int(np.argmax(tp >= r * npos))
        out.append(tp[i] / (i + 1))
    return float(np.mean(out) * 100)

def platt_fit(z, y, iters=100, l2=1e-3):
    """per-class Platt scaling p = sigmoid(a z + b), Newton/IRLS on the two parameters (vectorised over classes)."""
    z = z.astype(np.float64); y = y.astype(np.float64); C = z.shape[1]; a = np.ones(C); b = np.zeros(C)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * z + b))); w = p * (1 - p); e = p - y
        ga = (e * z).sum(0) + l2 * a; gb = e.sum(0) + l2 * b
        haa = (w * z * z).sum(0) + l2; hab = (w * z).sum(0); hbb = w.sum(0) + l2
        det = haa * hbb - hab ** 2
        da = (hbb * ga - hab * gb) / det; db = (haa * gb - hab * ga) / det
        a -= np.clip(da, -5, 5); b -= np.clip(db, -5, 5)
    return a, b

def platt_apply(z, a, b): return 1 / (1 + np.exp(-(a * z + b)))
