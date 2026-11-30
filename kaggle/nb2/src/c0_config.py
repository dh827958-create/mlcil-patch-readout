# === NB2 config: the only cell that differs between the three notebooks ===
BACKBONE = "dino"            # "dino" | "sup" | "mae"
SEEDS = [0, 1, 2]            # seed -> random projection matrices AND the 90/10 fit/holdout split of train
HOLDOUT_FRAC = 0.10          # every hyper-parameter (lambda, eps, k, alpha, variant) is chosen here; never on val
RP_DIMS = [2048, 10000]      # RanPAC-style random projection + ReLU for method (1)
R_LAM = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # ridge lambda = r * trace(G)/d (relative to mean eigenvalue)
R_EPS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # method (4) eps = r * trace(S_T)/d, same relative scale
# grids extended down to 1e-7: the first run (grid from 1e-5) chose eps at the lower edge (results kept in out_grid1e-5/)
TOPK = [1, 3, 5, 10]
ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
PATCH_DIMS = None            # None -> [PCA dim, 128] (main, sensitivity: first 128 PCA components)
RUN_M3 = True                # (3) CLS RP-1536
RUN_M5 = True                # (5) centred patch ridge (identical to (4) with full labels; kept as a cross-check)
RUN_M7 = True                # (7) stacked ridge on the (6) evidence vector
RUN_M8A = True               # (8a) z(CLS ridge) + w1 z(mean-patch ridge) + w2 z(patch top-k); w1, w2 shared by all classes
