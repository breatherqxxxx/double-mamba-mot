# src/tracker/appearance_mamba.py
import torch, torch.nn as nn
from collections import deque

class AppMambaModel(nn.Module):
    def __init__(self, embed_dim=512, hidden=256, d_state=16, d_conv=4, expand=2):
        super().__init__()
        try:
            from mamba_ssm import Mamba
            self.use_gru = False
            self.inp = nn.Linear(embed_dim, hidden)
            self.core = Mamba(d_model=hidden, d_state=d_state, d_conv=d_conv, expand=expand)
            self.out = nn.Linear(hidden, embed_dim)
        except Exception:
            self.use_gru = True
            self.inp = nn.Linear(embed_dim, hidden)
            self.core = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
            self.out = nn.Linear(hidden, embed_dim)

    def forward(self, x):  # x: [B,L,D]
        z = self.inp(x)
        if self.use_gru:
            z,_ = self.core(z)
        else:
            z = self.core(z)
        y = self.out(z[:, -1, :])
        return y

class AppearanceMambaPredictor:
    def __init__(self, weights_path, embed_dim=512, seq_len=8, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seq_len = seq_len
        self.net = AppMambaModel(embed_dim=embed_dim).to(self.device).eval()
        sd = torch.load(weights_path, map_location=self.device)
        self.net.load_state_dict(sd, strict=True)

    @torch.no_grad()
    def predict_next(self, track_emb_seq):  # list / np.array shape [<=L, D]
        import numpy as np
        arr = np.array(track_emb_seq, dtype=np.float32)
        if arr.shape[0] == 0: return None
        if arr.shape[0] < self.seq_len:
            pad = np.repeat(arr[:1], self.seq_len - arr.shape[0], axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        else:
            arr = arr[-self.seq_len:]
        ten = torch.from_numpy(arr).unsqueeze(0).to(self.device)  # [1,L,D]
        pred = self.net(ten).squeeze(0).detach().cpu().numpy()     # [D]
        return pred
