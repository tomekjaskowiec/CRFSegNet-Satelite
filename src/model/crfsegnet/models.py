from src.datasets import NUM_CLASSES

from .crfsegnet import CRFSegNet


def build_model(mcfg):
    """Buduje model z sekcji `model` configu.
    arch: "crfsegnet" (domyślnie), "unet", "deeplabv3plus" (smp; encoder: np. resnet34 / resnet50)
    wspólne: pretrained (domyślnie True); crfsegnet: ch (256), drop_path_rate (0.1), drop (0.0)
    """
    arch = mcfg.get("arch", "crfsegnet").lower()
    pretrained = mcfg.get("pretrained", True)
    if arch == "crfsegnet":
        return CRFSegNet(NUM_CLASSES, ch=mcfg.get("ch", 256), pretrained=pretrained,
                         drop_path_rate=mcfg.get("drop_path_rate", 0.1), drop=mcfg.get("drop", 0.0))
    import segmentation_models_pytorch as smp
    baselines = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus}
    if arch not in baselines:
        raise ValueError(f"Nieznana architektura: {arch}")
    return baselines[arch](encoder_name=mcfg.get("encoder", "resnet34"),
                           encoder_weights="imagenet" if pretrained else None,
                           in_channels=3, classes=NUM_CLASSES)