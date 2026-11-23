from .crfsegnet import CRFSegNet


def build_model(mcfg):
    """Buduje CRFSegNet z sekcji `model` configu.
    klucze: classes (wymagane), in_channels (tylko 3), ch (domyślnie 256), pretrained (domyślnie True)
    """
    if mcfg.get("in_channels", 3) != 3:
        raise ValueError("CRFSegNet (PoolFormer-S12) obsługuje tylko 3 kanały wejściowe")
    return CRFSegNet(
    n_cls=mcfg["classes"],
    ch=mcfg.get("ch", 256),
    pretrained=mcfg.get("pretrained", True)
)