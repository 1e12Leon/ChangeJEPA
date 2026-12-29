import torch
from torchvision.transforms import v2


def patch_environment():
    for name in (
        "CenterCrop",
        "ColorJitter",
        "GaussianBlur",
        "Normalize",
        "RandomAdjustSharpness",
        "RandomAffine",
        "RandomAutocontrast",
        "RandomChannelPermutation",
        "RandomCrop",
        "RandomEqualize",
        "RandomErasing",
        "RandomGrayscale",
        "RandomHorizontalFlip",
        "RandomInvert",
        "RandomPerspective",
        "RandomPosterize",
        "RandomResizedCrop",
        "RandomRotation",
        "RandomSolarize",
        "RandomVerticalFlip",
        "Resize",
        "ToDtype",
    ):
        cls = getattr(v2, name, None)
        if cls is not None and not hasattr(cls, "transform") and hasattr(cls, "_transform"):
            cls.transform = lambda self, inpt, params: self._transform(inpt, params)

    if not hasattr(v2, "GaussianNoise"):
        # stable_pretraining 0.1.7 references torchvision.transforms.v2.GaussianNoise,
        # which is absent from the torch/torchvision pair used by the V-JEPA base image.
        class _GaussianNoiseShim:
            def __init__(self, mean=0.0, sigma=0.1):
                self.mean = mean
                self.sigma = sigma

            def make_params(self, flat_inputs):
                return {}

            def transform(self, inpt, params):
                return inpt + torch.randn_like(inpt) * self.sigma + self.mean

        v2.GaussianNoise = _GaussianNoiseShim

    if not hasattr(v2, "RGB"):

        class _RGBShim:
            def __init__(self):
                pass

        v2.RGB = _RGBShim

    import transformers

    if not hasattr(transformers, "TimmWrapperModel"):

        class _TimmWrapperModelShim(torch.nn.Module):
            pass

        transformers.TimmWrapperModel = _TimmWrapperModelShim
