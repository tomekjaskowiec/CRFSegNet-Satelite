import torch.nn as nn
import torch.nn.functional as F

from .fpn import FPN, conv_bn_relu
from .poolformer import PoolFormerS12, load_pretrained
from .ppm import MPFFM


class AuxFCN(nn.Module):
    def __init__(self, ch, n_cls):
        super().__init__()
        self.net = nn.Sequential(conv_bn_relu(ch, ch // 2, 3), nn.Dropout2d(0.1), nn.Conv2d(ch // 2, n_cls, 1))

    def forward(self, x):
        return self.net(x)


class CRFSegNet(nn.Module):
    def __init__(self, n_cls, ch=256, pretrained=True, drop_path_rate=0.1, drop=0.0):
        super().__init__()
        self.backbone = PoolFormerS12(drop_path_rate=drop_path_rate, drop=drop)
        if pretrained:
            load_pretrained(self.backbone)
        self.neck = FPN(out_channels=ch)
        self.decoder = MPFFM(ch, n_cls)
        self.aux = AuxFCN(ch, n_cls)

    def forward(self, x):
        size = x.shape[2:]
        f = self.neck(self.backbone(x))
        out = F.interpolate(self.decoder(f), size=size, mode="bilinear", align_corners=False)
        if self.training:                       
            aux = F.interpolate(self.aux(f[0]), size=size, mode="bilinear", align_corners=False)
            return out, aux
        return out