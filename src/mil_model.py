import torch, torch.nn as nn


class MIL(nn.Module):
    def __init__(self, nf, dm=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nf, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, dm), nn.ReLU())
        self.att_v = nn.Linear(dm, 32); self.att_u = nn.Linear(dm, 32); self.att_w = nn.Linear(32, 1)
        self.head = nn.Sequential(nn.Linear(3 * dm + 1, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x, m):
        h = self.enc(x); a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1).masked_fill(~m, -1e4)
        a = torch.softmax(a, -1).unsqueeze(-1); att = (a * h).sum(1)
        mf = m.unsqueeze(-1).float(); mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1); mx = h.masked_fill(~m.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([att, mean, mx, torch.log1p(mf.sum(1)) / 5], -1)).squeeze(-1)


