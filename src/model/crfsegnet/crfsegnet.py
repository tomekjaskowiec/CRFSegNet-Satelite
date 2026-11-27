import torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
from .poolframer import PoolFormerS12, load_pretrained
from .fpn import FPN, conv_bn_relu
from .ppm import MPFFM

class AuxFCN(nn.Module):                       
    def __init__(self, ch=256, n_cls=7):
        super().__init__()
        self.net = nn.Sequential(conv_bn_relu(ch, ch // 2, 3), nn.Dropout2d(0.1), nn.Conv2d(ch // 2, n_cls, 1))
    def forward(self, x): return self.net(x)

class CRFSegNet(nn.Module):
    def __init__(self, n_cls=7, ch=256, pretrained=True, drop_path_rate=0.1, drop=0.0):
        super().__init__()
        self.backbone = PoolFormerS12(drop_path_rate=drop_path_rate, drop=drop)
        if pretrained:
            load_pretrained(self.backbone)
        self.neck = FPN(out_channels=ch)
        self.decoder = MPFFM(ch=ch, n_levels=4, n_cls=n_cls)
        self.aux = AuxFCN(ch, n_cls)

    def forward(self, x):
        size = x.shape[2:]
        f = self.neck(self.backbone(x))
        out = F.interpolate(self.decoder(f), size=size, mode="bilinear", align_corners=False)
        if self.training:
            aux = F.interpolate(self.aux(f[0]), size=size, mode="bilinear", align_corners=False)
            return out, aux
        return out

class CRFSegLoss(nn.Module):                   
    def __init__(self, ignore_index=255, alpha=3.0, w_aux=0.4):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=ignore_index)
        self.alpha, self.w_aux = alpha, w_aux
    def forward(self, out, aux, y):
        return self.ce(out, y) + self.alpha * self.dice(out, y) + self.w_aux * self.ce(aux, y)