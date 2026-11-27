# na bazie: https://github.com/sail-sg/poolformer  (Yu et al., CVPR 2022)
import torch
import torch.nn as nn
from torchvision.ops import StochasticDepth

URL = "https://github.com/sail-sg/poolformer/releases/download/v1.0/poolformer_s12.pth.tar"
LAYER_SCALE_INIT = 1e-5


class PatchEmbed(nn.Module):
    def __init__(self, k, stride, pad, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, k, stride, pad)

    def forward(self, x):
        return self.proj(x)


class Pooling(nn.Module):
    """AP'(x) = AvgPool_{3x3}(x) - x.
    count_include_pad=False jak w oficjalnej implementacji (na którą trenowano checkpoint):
    na brzegach dzielimy przez liczbę realnych pikseli, nie przez 9."""
    def __init__(self, k=3):
        super().__init__()
        self.pool = nn.AvgPool2d(k, stride=1, padding=k // 2, count_include_pad=False)

    def forward(self, x):
        return self.pool(x) - x


class Mlp(nn.Module):
    """Oficjalna nazwa modułu to `mlp` (klucze mlp.fc1 / mlp.fc2): fc1 -> GELU -> Dropout -> fc2 -> Dropout."""
    def __init__(self, dim, ratio=4, drop=0.0):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, dim * ratio, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(dim * ratio, dim, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Block(nn.Module):
    def __init__(self, dim, drop_path=0.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)          # LN
        self.norm2 = nn.GroupNorm(1, dim)
        self.token_mixer = Pooling()
        self.mlp = Mlp(dim, 4, drop)
        self.drop_path = StochasticDepth(drop_path, "row")
        self.layer_scale_1 = nn.Parameter(LAYER_SCALE_INIT * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(LAYER_SCALE_INIT * torch.ones(dim))

    def forward(self, x):
        ls1 = self.layer_scale_1[:, None, None]
        ls2 = self.layer_scale_2[:, None, None]
        x = x + self.drop_path(ls1 * self.token_mixer(self.norm1(x)))
        x = x + self.drop_path(ls2 * self.mlp(self.norm2(x)))
        return x


class PoolFormerS12(nn.Module):         # wyjścia: H/4, H/8, H/16, H/32
    layers, dims = (2, 2, 6, 2), (64, 128, 320, 512)     # oficjalne PoolFormer-S12
    out_indices = (0, 2, 4, 6)

    def __init__(self, drop_path_rate=0.1, drop=0.0):
        super().__init__()
        L, D, total = self.layers, self.dims, sum(self.layers)
        self.patch_embed = PatchEmbed(7, 4, 2, 3, D[0])
        net = []
        for i in range(4):
            dpr = [drop_path_rate * (j + sum(L[:i])) / (total - 1) for j in range(L[i])]
            net.append(nn.Sequential(*[Block(D[i], p, drop) for p in dpr]))
            if i < 3:                                   # downsampling tylko po stopniach 1, 2, 3
                net.append(PatchEmbed(3, 2, 1, D[i], D[i + 1]))
        self.network = nn.ModuleList(net)

        for i in self.out_indices:                      # normalizacja wyjść (losowo inicjalizowana - brak w checkpoincie klasyfikacyjnym)
            self.add_module(f"norm{i}", nn.GroupNorm(1, D[i // 2]))

    def forward(self, x):
        x, outs = self.patch_embed(x), []
        for idx, blk in enumerate(self.network):
            x = blk(x)
            if idx in self.out_indices:
                outs.append(getattr(self, f"norm{idx}")(x))
        return outs


def load_pretrained(model):
    """Wczytuje oficjalne wagi ImageNet do backbone'u (pomija head klasyfikatora)."""
    ckpt = torch.hub.load_state_dict_from_url(URL, map_location="cpu")
    for k in ("state_dict", "model"):
        if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
            ckpt = ckpt[k]
            break
    own = model.state_dict()
    ok = {k: v for k, v in ckpt.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    missing = [k for k in own if k not in ok]
    assert all(k.startswith("norm") for k in missing), f"brak w checkpoincie poza normami wyjść: {missing}"
    print(f"PoolFormer pretrained: wczytano {len(ok)}/{len(own)} tensorów (normy wyjść: init losowy)")
    return model