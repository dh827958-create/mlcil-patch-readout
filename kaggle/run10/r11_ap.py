# Attentive probe of RUN 11 with a size knob: optional linear input projection 768 -> d (applied to CLS and patch tokens), then the same block as RUN 10
# (LayerNorm on the tokens, h-head cross-attention from one learned query, residual, LayerNorm + MLP with GELU (hidden = mlp * d) + residual, final
# LayerNorm, linear 80 classes). d = 768 with mlp = 4 and no projection is exactly the RUN 10 model (AP-L).
import torch, torch.nn as nn
class APx(nn.Module):
    def __init__(s, din=768, d=768, h=12, C=80, mlp=4.0):
        super().__init__(); s.proj = nn.Linear(din, d) if d != din else nn.Identity(); s.q = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(s.q, std=0.02)
        s.ln_kv = nn.LayerNorm(d); s.attn = nn.MultiheadAttention(d, h, batch_first=True)
        s.ln2 = nn.LayerNorm(d) if mlp else None; s.mlp = nn.Sequential(nn.Linear(d, int(mlp * d)), nn.GELU(), nn.Linear(int(mlp * d), d)) if mlp else None
        s.ln_out = nn.LayerNorm(d); s.head = nn.Linear(d, C)
    def forward(s, cls, patches):
        kv = s.ln_kv(s.proj(torch.cat([cls[:, None], patches], 1))); q = s.q.expand(len(kv), -1, -1)
        z = q + s.attn(q, kv, kv, need_weights=False)[0]
        if s.mlp is not None: z = z + s.mlp(s.ln2(z))
        return s.head(s.ln_out(z[:, 0]))
CFG11 = {"AP-S": dict(d=256, h=4, mlp=1.5), "AP-M": dict(d=384, h=6, mlp=2.0), "AP-L": dict(d=768, h=12, mlp=4.0)}
