from .crfsegnet import CRFSegNet


def build_model(mcfg):
    """Buduje model z sekcji `model` configu.
    arch: "crfsegnet" (domyślnie), "unet", "deeplabv3plus" (smp; encoder: np. resnet34 / resnet50).
    wspólne klucze: classes (wymagane), in_channels (tylko 3), pretrained (domyślnie True)
    crfsegnet: ch (256), drop_path_rate (0.1), drop (0.0)
    """
    if mcfg.get("in_channels", 3) != 3:
        raise ValueError("obsługiwane tylko 3 kanały wejściowe")
    arch = mcfg.get("arch", "crfsegnet").lower()
    if arch == "crfsegnet":
        return CRFSegNet(
            n_cls=mcfg["classes"],
            ch=mcfg.get("ch", 256),
            pretrained=mcfg.get("pretrained", True),
            drop_path_rate=mcfg.get("drop_path_rate", 0.1),
            drop=mcfg.get("drop", 0.0),
        )
    import segmentation_models_pytorch as smp
    kw = dict(encoder_name=mcfg.get("encoder", "resnet34"),
              encoder_weights="imagenet" if mcfg.get("pretrained", True) else None,
              in_channels=3, classes=mcfg["classes"])
    if arch == "unet":
        return smp.Unet(**kw)
    if arch in ("deeplabv3plus", "deeplabv3+"):
        return smp.DeepLabV3Plus(**kw)
    raise ValueError(f"Nieznana architektura: {arch}")