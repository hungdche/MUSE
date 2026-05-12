import math
import os

import torch
import torch.nn as nn

# Repo-relative default; can be overridden by passing `ronin_ckpt_path` to the
# constructor or by setting the `RONIN_LSTM_CKPT_PATH` env var.
_DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ronin_lstm",
    "checkpoints",
    "ronin_lstm_checkpoint.pt",
)
DEFAULT_RONIN_LSTM_CKPT_PATH = os.environ.get("RONIN_LSTM_CKPT_PATH", _DEFAULT)


def _seed_proj_(linear: nn.Linear, seed: int) -> None:
    """Re-initialise nn.Linear with PyTorch's default Uniform(-b, b) bound where
    b = 1/sqrt(in_features), but using an isolated Generator so the result is
    machine- and call-order-independent."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    bound = 1.0 / math.sqrt(linear.in_features)
    with torch.no_grad():
        linear.weight.copy_(
            torch.empty_like(linear.weight, device="cpu").uniform_(-bound, bound, generator=gen)
        )
        if linear.bias is not None:
            linear.bias.copy_(
                torch.empty_like(linear.bias, device="cpu").uniform_(-bound, bound, generator=gen)
            )


class RoninLSTM(nn.Module):
    """RoNIN-style BilinearLSTM IMU feature extractor.

    Architecture matches the saved checkpoint (BilinearLSTMSeqNetwork):
        bilinear: nn.Bilinear(6, 6, 24)   - bilinear expansion of 6-axis IMU
        lstm:     nn.LSTM(30, 100, 3)     - on concat(raw, bilinear) = 30-dim
        proj:     nn.Linear(100, 128)     - new layer for 128-dim output (random init)

    Loads bilinear + lstm weights from the pretrained checkpoint; the final
    proj layer is the only random-initialized piece (ckpt has no 100->128
    head). The unrelated linear1/linear2 in the ckpt (which were the
    original 2-D motion regressor) are skipped.
    """

    def __init__(self, ronin_ckpt_path=DEFAULT_RONIN_LSTM_CKPT_PATH, proj_seed=0):
        super(RoninLSTM, self).__init__()
        self.input_dim = 6
        self.bilinear_dim = 24
        self.hidden_dim = 100
        self.num_layers = 3
        self.bilinear = nn.Bilinear(self.input_dim, self.input_dim, self.bilinear_dim)
        self.lstm = nn.LSTM(
            self.input_dim + self.bilinear_dim,
            self.hidden_dim,
            self.num_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.proj = nn.Linear(self.hidden_dim, 128)

        # Load matching pretrained weights (bilinear + lstm.*).
        checkpoint = torch.load(ronin_ckpt_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        own = self.state_dict()
        filtered_dict = {
            k: v for k, v in state_dict.items()
            if k in own and tuple(v.shape) == tuple(own[k].shape)
        }
        self.load_state_dict(filtered_dict, strict=False)

        loaded = len(filtered_dict)
        expected = len(own)
        ignored = len(state_dict) - loaded
        print(
            f"[RoninLSTM] loaded {loaded}/{expected} params from {ronin_ckpt_path}; "
            f"{expected - loaded} random-init (proj head), {ignored} checkpoint keys ignored"
        )

        # proj has no pretrained weights → re-init from a dedicated generator so
        # the values don't depend on the global RNG state at construction time.
        _seed_proj_(self.proj, proj_seed)

    def forward(self, imu_sequence):
        """
        imu_sequence: [B, seq_len, 6]
        Returns: [B, 128] feature vector (pooled from time)
        """
        bilinear_feat = self.bilinear(imu_sequence, imu_sequence)      # [B, seq_len, 24]
        combined = torch.cat([imu_sequence, bilinear_feat], dim=-1)    # [B, seq_len, 30]
        out, _ = self.lstm(combined)                                   # [B, seq_len, 100]
        feat_seq = self.proj(out)                                      # [B, seq_len, 128]
        feat_avg = torch.mean(feat_seq, dim=1)                         # [B, 128]
        return feat_avg