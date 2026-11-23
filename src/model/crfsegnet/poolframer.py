
#na bazie: https://github.com/sail-sg/poolformer  (Yu et al., CVPR 2022)
import torch, torch.nn as nn
from torchvision.ops import StochasticDepth

URL = "https://github.com/sail-sg/poolformer/releases/download/v1.0/poolformer_s12.pth.tar"

import torch
import torch.nn as nn
from torchvision.ops import StochasticDepth


class PatchEmbed(nn.Module):
    def __init__(self, k, stride, pad, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, k, stride, pad)

    def forward(self, x):
        return self.proj(x)


class Pooling(nn.Module):
    """AP'(x) = AvgPool_{KxK}(x) - x   (wzór 3, dzielenie przez K*K)"""
    def __init__(self, k=3):
        super().__init__()
        self.pool = nn.AvgPool2d(k, stride=1, padding=k // 2, count_include_pad=True)

    def forward(self, x):
        return self.pool(x) - x


class FFN(nn.Module):
    """FFN = fc(GELU(Dropout(fc(Dropout(x)))))"""
    def __init__(self, dim, ratio=4, drop=0.1):
        super().__init__()
        self.drop1 = nn.Dropout(drop)
        self.fc1 = nn.Conv2d(dim, dim * ratio, 1)
        self.act = nn.GELU()
        self.drop2 = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(dim * ratio, dim, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.fc1(self.drop1(x))
        return self.fc2(self.drop2(self.act(x)))


class Block(nn.Module):
    def __init__(self, dim, drop_path=0.0, pool_size=3, mlp_ratio=4, drop=0.1):
        super().__init__()  
        self.norm1 = nn.GroupNorm(1, dim)          #LN
        self.norm2 = nn.GroupNorm(1, dim)
        self.token_mixer = Pooling(pool_size)
        self.ffn = FFN(dim, mlp_ratio, drop)
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x):
        y = x + self.drop_path(self.token_mixer(self.norm1(x)))   #Y = DropPath(AP'(LN(X))) + X
        z = y + self.drop_path(self.ffn(self.norm2(y)))           #Z = DropPath(FFN(LN(Y))) + Y
        return z


class PoolFormerS12(nn.Module):         # H/4, H/8, H/16, H/32
    layers, dims = (4, 2, 2, 2), (64, 128, 320, 512)
    out_indices = (0, 2, 4, 6)

    def __init__(self, drop_path_rate=0.1, drop=0.1, pool_size=3):
        super().__init__()
        L, D, total = self.layers, self.dims, sum(self.layers)
        self.patch_embed = PatchEmbed(7, 4, 2, 3, D[0])
        net = []
        for i in range(4):
            dpr = [drop_path_rate * (j + sum(L[:i])) / (total - 1) for j in range(L[i])]
            net.append(nn.Sequential(*[Block(D[i], p, pool_size, 4, drop) for p in dpr]))
            if i < 3:                                   #downsampling tylko po stopniach 1, 2, 3
                net.append(PatchEmbed(3, 2, 1, D[i], D[i + 1]))
        self.network = nn.ModuleList(net)

        for i in self.out_indices:                      #normalizacja wyjść
            self.add_module(f"norm{i}", nn.GroupNorm(1, D[i // 2]))

    def forward(self, x):
        x, outs = self.patch_embed(x), []
        for idx, blk in enumerate(self.network):
            x = blk(x)
            if idx in self.out_indices:
                outs.append(getattr(self, f"norm{idx}")(x))
        return outs