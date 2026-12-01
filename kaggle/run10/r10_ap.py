# Attentive probe (RUN 10): one learned query, one standard cross-attention block over [CLS, patch tokens] of the frozen backbone
# (LayerNorm on the tokens, 12-head attention, residual, LayerNorm + MLP x4 with GELU, residual), final LayerNorm, linear 80 classes.
import torch, torch.nn as nn
class AP(nn.Module):
    def __init__(s, d=768, h=12, C=80):
        super().__init__(); s.q = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(s.q, std=0.02)
        s.ln_kv = nn.LayerNorm(d); s.attn = nn.MultiheadAttention(d, h, batch_first=True); s.ln2 = nn.LayerNorm(d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.ln_out = nn.LayerNorm(d); s.head = nn.Linear(d, C)
    def forward(s, cls, patches):
        kv = s.ln_kv(torch.cat([cls[:, None], patches], 1)); q = s.q.expand(len(kv), -1, -1)
        z = q + s.attn(q, kv, kv, need_weights=False)[0]; z = z + s.mlp(s.ln2(z)); return s.head(s.ln_out(z[:, 0]))
