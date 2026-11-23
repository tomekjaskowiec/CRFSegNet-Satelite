
import torch, torch.nn as nn, torch.nn.functional as F

def conv_bn_relu(cin, cout, k):          
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class PPM(nn.Module):
    def __init__(self, cin=256, cout=256, scales=(1, 3, 4, 6)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(s), conv_bn_relu(cin, cout, 1)) for s in scales])
        self.bottleneck = conv_bn_relu(cin + len(scales) * cout, cout, 3)

    def forward(self, x):
        ups = [F.interpolate(b(x), size=x.shape[2:], mode="bilinear", align_corners=False)
               for b in self.branches]
        return self.bottleneck(torch.cat([x] + ups, dim=1))

class MPFFM(nn.Module):                             #dekoder
    def __init__(self, ch=256, n_levels=4, n_cls=7):
        super().__init__()
        self.ppm = PPM(ch, ch)
        self.lateral = nn.ModuleList([conv_bn_relu(ch, ch, 1) for _ in range(n_levels - 1)])
        self.smooth = nn.ModuleList([conv_bn_relu(ch, ch, 3) for _ in range(n_levels - 1)])
        self.fuse = conv_bn_relu(n_levels * ch, ch, 3)
        self.classifier = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(ch, n_cls, 1))

    def forward(self, feats):                     
        x = [lat(f) for lat, f in zip(self.lateral, feats[:-1])] + [self.ppm(feats[-1])]
        for i in range(len(x) - 1, 0, -1):        
            x[i - 1] = x[i - 1] + F.interpolate(x[i], size=x[i - 1].shape[2:], mode="bilinear", align_corners=False)
        x = [self.smooth[i](x[i]) for i in range(len(x) - 1)] + [x[-1]]
        x = [x[0]] + [F.interpolate(m, size=x[0].shape[2:], mode="bilinear", align_corners=False) for m in x[1:]]
        return self.classifier(self.fuse(torch.cat(x, dim=1)))   # (B, n_cls, H/4, W/4)