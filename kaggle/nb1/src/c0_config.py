# === NB1 config: the only cell that differs between the three notebooks ===
BACKBONE = "dino"      # "dino" | "sup" | "mae"
N_TRAIN = 20000        # None = all eligible train2014 images (phase 2: no code change needed)
N_VAL = 10000          # None = all eligible val2014 images
SUBSET_SEED = 0        # decision 4: one fixed subset (seed 0); seeds for RP / holdout live in NB2
PCA_DIM = 256          # decision: PCA-256 (NB2 also uses the first 128 components for sensitivity)
PCA_FIT_IMGS = 2000    # PCA is fitted on patches of this many TRAIN images only (never val)
IMG_SIZE = 224         # decision 3: stretch to 224x224, no crop (448 noted for later, not this run)
BATCH = 128            # per GPU; halved automatically on OOM
GPU_IDS = [0, 1]       # GPUs used by this pipeline (one worker process per GPU)
