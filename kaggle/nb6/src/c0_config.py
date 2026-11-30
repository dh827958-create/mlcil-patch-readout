# === NB6 config: continual U4 (MLCIL, KRT/L3A protocol) on the 20k train subset, 448 px features of NB1-448 ===
BACKBONE = "dino"            # "dino" | "sup"
SEEDS = [0, 1, 2]            # seed -> 80/20 split of every task's images (holdout for z statistics and b)
HOLDOUT_FRAC = 0.20
PROTOCOLS = {                # class index = alphabetical order of names (KRT/L3A coco_loader). B0-C10 is a DERIVED setting.
    "B40-C10": [list(range(0, 40))] + [list(range(40 + 10 * i, 50 + 10 * i)) for i in range(4)],
    "B0-C10": [list(range(10 * i, 10 * i + 10)) for i in range(8)],
}
PL_THRESHOLDS = [0.7]        # G-pl pseudo-label thresholds on the previous G's ridge output (L3A: 0.7). More can be added.
B_GRID = [round(-5 + 0.25 * i, 2) for i in range(41)]
TOPK = [1, 3, 5, 10]
# k, eps (relative r), lambda (relative r) per seed are read from NB4's frozen.json and kept fixed over all tasks.
# unused here (shared setup cell expects them)
RP_DIMS, R_LAM, R_EPS, ALPHAS, PATCH_DIMS = [], [], [], [], None
RESULT_TAG = "nb6"
