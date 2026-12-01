# RUN 15 helpers for the L[RP 8192] readout from stored patch tokens (RUN 10 code, several seeds of the projection at once).
# Seed s: R_s = randn(DM, D3) from torch.Generator(device).manual_seed(s * 100003 + D3); s = 0 is the projection of Runs 7-12 (same numbers as RUN 10).
# Expects in the caller's globals: torch, np, DEVS, dv, DM, D3, NPI, C, EPSG, KS, mAP, threading.
def rps(d, dev, s): g = torch.Generator(device=dev).manual_seed(int(s) * 100003 + int(d)); return torch.randn(DM, d, generator=g, device=dev)
def stats_rp(st, pos, Y, seeds):
    """fp64 sums of h = ReLU(p R_s) over the given store positions (RUN 10 l_stats, rp part only), split over the GPUs (one thread each)."""
    parts = np.array_split(np.asarray(pos), len(DEVS)); res = [None] * len(DEVS)
    def work(i):
        d = DEVS[i]; Rs = {s: rps(D3, d, s) for s in seeds}; z = lambda *s_: torch.zeros(*s_, dtype=torch.float64, device=d); a = {"nP": 0.0, "cn": z(C)}
        for s in seeds: a.update({f"sh{s}": z(D3), f"shh{s}": z(D3, D3), f"cph{s}": z(C, D3)})
        for b0 in range(0, len(parts[i]), 32):
            js = parts[i][b0:b0 + 32]; p = torch.from_numpy(st.patches(js)).to(d).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=d); b = len(js); X = p.reshape(-1, DM)
            a["nP"] += X.shape[0]; a["cn"] += y.sum(0)
            for s, R in Rs.items():
                h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double(); a[f"sh{s}"] += hs.sum(0); a[f"shh{s}"] += (h.T @ h).double(); a[f"cph{s}"] += y.T @ hs; del h
            del X, p
        res[i] = a
    th = [threading.Thread(target=work, args=(i,)) for i in range(len(DEVS))]; [x.start() for x in th]; [x.join() for x in th]
    out = {}
    for k in res[0]:
        out[k] = sum((r[k].to(dv) if torch.is_tensor(r[k]) else r[k]) for r in res)
        for r in res: r[k] = None
    return out
def heads_rp(S_, seeds):
    """L weights (D3 x len(EPSG)*C, fp64) of every seed, every eps of the grid (RUN 10 heads(), rp part)."""
    nP = float(S_["nP"]); cn = S_["cn"].clamp(min=1); W = {}
    for s in seeds:
        mh = S_[f"sh{s}"] / nP; Sh = S_[f"shh{s}"] / nP - torch.outer(mh, mh); W[s] = lw(Sh, S_[f"cph{s}"] / (NPI * cn)[:, None] - mh[None]); del Sh
    return W
def score_rp(st, pos, WS):
    """top-k mean scores (k = 1, 3) of every seed / every column of WS[s], on GPU 0 (RUN 10 score_heads, rp part)."""
    out = {(s, kk): [] for s in WS for kk in KS}; Rm = {s: rps(D3, dv, s) for s in WS}; Wf = {s: W.float() for s, W in WS.items()}
    for b0 in range(0, len(pos), 32):
        p = torch.from_numpy(st.patches(pos[b0:b0 + 32])).to(dv).float()
        for s in WS:
            top = (torch.relu(p @ Rm[s]) @ Wf[s]).topk(3, dim=1).values; out[(s, 1)].append(top[:, 0].cpu().numpy()); out[(s, 3)].append(top.mean(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
def select_ek(sc, s, Yh):
    """eps, k of seed s on the holdout (max mAP over the grid; RUN 10 rule). Returns (eps index, k, hold mAP, candidates)."""
    cand = {(e, kk): mAP(sc[(s, kk)][:, i * C:(i + 1) * C], Yh) for i, e in enumerate(EPSG) for kk in KS}; (e, kk) = max(cand, key=cand.get); return EPSG.index(e), kk, cand[(e, kk)], cand
