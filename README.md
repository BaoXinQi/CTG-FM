# CTG-FM

CTG-FM is a 263,016-parameter encoder for intrapartum cardiotocography. It takes synchronized fetal heart rate (FHR) and uterine activity (TOCO) sampled at 1 Hz and produces a 96-dimensional vector for each 16-second interval. These vectors can be pooled to represent a recording or used in sequence for tasks such as deceleration localization. The checkpoints contain the pretrained encoder weights. Predicting an outcome or detecting an event requires a task-specific head.

## Paper

Xinqi Bao, Max Gordon, Sophia Brismar Wendel, and Saikat Chatterjee. *CTG-FM: A Foundation Model for Intrapartum Cardiotocography Analysis*. [arXiv:2612.12089](https://arxiv.org/abs/2612.12089), 2026.

## Model license

Both pretrained checkpoints in `models/` are licensed under [CC BY-NC 4.0](LICENSE). You may use, fine-tune, and share the weights for noncommercial purposes. When sharing the weights or a fine-tuned version, credit the CTG-FM authors, link to the license, and indicate any changes.

Commercial use requires a separate license. For inquiries, contact [Xinqi Bao](mailto:xba@kth.se).

## Choose a checkpoint

| PyTorch weights | Pretraining recordings | Use in the study |
|---|---:|---|
| [STHLM training split](models/ctg-fm-sthlm-train21607.pt) | 21,607 | Internal evaluation in Stockholm. Pretraining used only the training split, with mothers grouped across deliveries for splitting. |
| [Full STHLM cohort](models/ctg-fm-sthlm-full30871.pt) | 30,871 | Transfer to the external CTU-UHB and Lille datasets. Pretraining included the Stockholm training, validation and test recordings (21,607 + 4,632 + 4,632). Choose this checkpoint for work on an independent cohort. |

Both runs used Stockholm waveforms without outcome labels. The study ran seeds 51, 52 and 53. Each download contains the final student encoder from seed 51, epoch 12. Reported multi-seed results include the other runs.

## Model and pretraining

Two 1-D convolutions embed the signals into patches. A depthwise positional convolution precedes three bidirectional Transformer blocks, each with a width of 96, four attention heads, a feed-forward width of 192 and dropout of 0.1. The representation at a given time uses context from both earlier and later in the input window.

Each pretraining crop contained 1,024 seconds (17 min 4 s), giving 64 patches. About 35% of eligible FHR patch groups were masked, with up to four adjacent patches per group. A patch was eligible if at least eight of its 16 seconds contained observed FHR. The student saw the remaining FHR and the aligned TOCO. A two-layer predictor estimated the unmasked FHR features from an exponential-moving-average teacher (momentum 0.995). Smooth L1 loss was evaluated at masked positions. Both runs used AdamW for 12 epochs, a batch size of 96, a peak learning rate of 0.0005, weight decay of 0.0001, and a one-epoch warm-up followed by cosine decay.

## Run the encoder

Run the following Python block from the repository root with PyTorch 2.x. It includes the encoder definition and a synthetic input so that either checkpoint can be tried directly.

For your own data, supply a float tensor of shape `[batch, 2, seconds]` in channel order FHR (beats/min), TOCO (monitor units), and a Boolean observation mask of the same shape. Mark missing or padded seconds separately for each channel before standardization. Use the fixed Stockholm training-set means and standard deviations shown below with both checkpoints. At inference, the artificial FHR mask is off. A patch is valid if either signal was observed for at least one second.

```python
import torch
from torch import nn
from torch.nn import functional as F


class CTGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 96, kernel_size=16, stride=16),
        )
        self.position = nn.Conv1d(96, 96, kernel_size=7, padding=3, groups=96)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=96, nhead=4, dim_feedforward=192, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(3)
        )
        self.norm = nn.LayerNorm(96)

    def encode_tokens(self, x, fhr_obs, toco_obs):
        # x contains standardized FHR and TOCO. Both masks are Boolean.
        n_pad = (-x.shape[-1]) % 16
        valid = F.pad(fhr_obs | toco_obs, (0, n_pad)).unfold(-1, 16, 16).any(-1)
        zeros = torch.zeros_like(fhr_obs)
        channels = torch.stack((
            x[:, 0].masked_fill(~fhr_obs, 0), x[:, 1].masked_fill(~toco_obs, 0),
            fhr_obs, toco_obs, zeros, zeros,
        ), dim=1)
        features = self.frontend(F.pad(channels, (0, n_pad)))
        features = features.masked_fill(~valid[:, None], 0)
        tokens = (features + self.position(features)).transpose(1, 2)
        attention_valid = valid.clone()
        attention_valid[:, 0] |= ~valid.any(1)
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=~attention_valid)
        return self.norm(tokens).masked_fill(~valid.unsqueeze(-1), 0), valid

    def forward(self, x, fhr_obs, toco_obs):
        tokens, valid = self.encode_tokens(x, fhr_obs, toco_obs)
        return tokens.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


checkpoint = "models/ctg-fm-sthlm-full30871.pt"
model = CTGEncoder()
weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
model.load_state_dict(weights, strict=True)
model.eval()

seconds = torch.arange(1024, dtype=torch.float32)
fhr = 140 + 4 * torch.sin(seconds / 7)
toco = 25 + 20 * torch.cos(seconds / 45)
raw = torch.stack((fhr, toco)).unsqueeze(0)
raw[:, 0, 100:120] = float("nan")  # one gap in FHR
observed = torch.isfinite(raw)     # the synthetic example uses NaN for missing
mean = raw.new_tensor([134.7879638671875, 33.21388244628906]).view(1, 2, 1)
std = raw.new_tensor([22.54994010925293, 27.77593421936035]).view(1, 2, 1)
x = ((raw - mean) / std).masked_fill(~observed, 0)

with torch.inference_mode():
    tokens, valid = model.encode_tokens(x, observed[:, 0], observed[:, 1])
    pooled = model(x, observed[:, 0], observed[:, 1])
print(tokens.shape, valid.shape, pooled.shape)  # [1, 64, 96], [1, 64], [1, 96]
```

<details>
<summary>Verify the downloaded weights (SHA-256)</summary>

| File | SHA-256 |
|---|---|
| `ctg-fm-sthlm-train21607.pt` | `fccbe5843f1a426468d1518469906b025569ce7067a61ec69a3dfb2b4182f213` |
| `ctg-fm-sthlm-full30871.pt` | `f8dff7a013c1497ad47c3a1d72ac4781eda94532cef056e4321bf72768a3e983` |

</details>
