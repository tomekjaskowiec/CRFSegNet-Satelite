import torch, torch.nn as nn, torch.nn.functional as F

def conv_bn_relu(cin, cout, k):         
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class FPN(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), out_channels=256):
        super().__init__()
        #konwulsja boczna -> wyrównanie liczby kanałów z poolframera do laczenia w piramidzie za pomocą relu, konwuslji 
        self.lateral = nn.ModuleList([conv_bn_relu(c, out_channels, 1) for c in in_channels])
        # 3x3 po dodaniu: wygładzenie (jeden na każdy poziom)
        self.smooth = nn.ModuleList([conv_bn_relu(out_channels, out_channels, 3) for _ in in_channels])

    def forward(self, feats):            # feats: lista 4 map z backbone'u (od H/4 do H/32)
        x = [lat(f) for lat, f in zip(self.lateral, feats)]
        # od najgłębszego poziomu w górę: powiększ i dodaj do poziomu płytszego
        for i in range(len(x) - 1, 0, -1):
            x[i - 1] = x[i - 1] + F.interpolate(x[i], size=x[i - 1].shape[2:], mode="nearest")
        return [s(m) for s, m in zip(self.smooth, x)]   # 4mapy po 256 kanałów