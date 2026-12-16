import torch
import torch.nn as nn
import torch.nn.functional as F


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class CNN(nn.Module):
    """Log-mel CNN (stage 1). Input (B, F, T) normalised log-mel."""

    def __init__(self, n_cls=3, ch=(16, 32, 64, 128), drop=0.3):
        super().__init__()
        layers, i = [], 1
        for o in ch:
            layers.append(block(i, o))
            i = o
        self.body = nn.Sequential(*layers)
        self.dim = 2 * ch[-1]
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(self.dim, n_cls)

    def embed(self, x):
        h = self.body(x.unsqueeze(1)).mean(2)          # (B, C, T')
        return torch.cat([h.mean(2), h.amax(2)], 1)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))


class CausalBlock(nn.Module):
    def __init__(self, c, d, k=3):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv1 = nn.Conv1d(c, c, k, dilation=d)
        self.conv2 = nn.Conv1d(c, c, 1)
        self.norm = nn.BatchNorm1d(c)

    def forward(self, x):
        h = self.conv1(F.pad(x, (self.pad, 0)))
        return x + self.conv2(F.gelu(self.norm(h)))


class CausalTCN(nn.Module):
    """Streaming variant (stage 5): causal dilated 1-D convs over log-mel frames. Each output frame
    depends only on past frames; the recording score is the running mean of frame probabilities."""

    def __init__(self, n_mels=64, c=96, dil=(1, 2, 4, 8, 16, 32), n_cls=3):
        super().__init__()
        self.inp = nn.Conv1d(n_mels, c, 1)
        self.blocks = nn.Sequential(*[CausalBlock(c, d) for d in dil])
        self.out = nn.Conv1d(c, n_cls, 1)
        self.receptive = 1 + 2 * sum(dil)

    def frames(self, x):
        return self.out(self.blocks(self.inp(x)))      # (B, n_cls, T)

    def forward(self, x):
        return self.frames(x).mean(2)


class ASTClassifier(nn.Module):
    """AudioSet-pretrained AST encoder (stage 2) on 4-s crops: position embeddings are sliced from
    the 1024-frame checkpoint to the crop length, as in the AST paper's short-input setting."""

    NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def __init__(self, n_frames=400, n_cls=3, ckpt=True):
        super().__init__()
        from transformers import ASTConfig, ASTModel
        cfg = ASTConfig.from_pretrained(self.NAME)
        full = ASTModel.from_pretrained(self.NAME) if ckpt else ASTModel(cfg)
        cfg.max_length = n_frames
        self.enc = ASTModel(cfg)
        sd = full.state_dict()
        pe = sd["embeddings.position_embeddings"]                 # (1, 2 + f*t, D)
        f_dim, t_full = full.embeddings.get_shape(ASTConfig.from_pretrained(self.NAME))
        _, t_new = self.enc.embeddings.get_shape(cfg)
        patches = pe[:, 2:].reshape(1, f_dim, t_full, -1)[:, :, :t_new].reshape(1, f_dim * t_new, -1)
        sd["embeddings.position_embeddings"] = torch.cat([pe[:, :2], patches], 1)
        self.enc.load_state_dict(sd)
        self.dim = cfg.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(self.dim), nn.Dropout(0.2), nn.Linear(self.dim, n_cls))

    def embed(self, x):                      # x (B, 128, T) -> AST wants (B, T, 128)
        return self.enc(input_values=x.transpose(1, 2)).pooler_output

    def forward(self, x):
        return self.head(self.embed(x))


class SiteFusion(nn.Module):
    """Stage 3: shared recording encoder + auscultation-site embedding + gated attention pooling
    over all recordings of a patient (Ilse et al. 2018). Outputs patient-level logits."""

    def __init__(self, encoder, n_locs=5, d=128, n_cls=3):
        super().__init__()
        self.enc = encoder
        self.proj = nn.Sequential(nn.Linear(encoder.dim, d), nn.GELU(), nn.Dropout(0.2))
        self.loc = nn.Embedding(n_locs, d)
        self.att_v, self.att_u, self.att_w = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(64, 1)
        self.head = nn.Linear(d, n_cls)

    def pool(self, e, loc, mask):
        """e (B, R, E) recording embeddings, loc (B, R), mask (B, R) bool."""
        h = self.proj(e) + self.loc(loc)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        a = a.masked_fill(~mask, float("-inf")).softmax(1)
        return self.head((a.unsqueeze(-1) * h).sum(1)), a

    def forward(self, x, loc, mask):
        e_real = self.enc.embed(x[mask])               # padding slots never reach BatchNorm
        e = e_real.new_zeros(*mask.shape, e_real.shape[-1])
        e[mask] = e_real
        return self.pool(e, loc, mask)[0]


def n_params(m):
    return sum(p.numel() for p in m.parameters())
