from monai.transforms import Rand3DRotate, Rand3DAffine, RandFlip

def get_augmentation_transforms(config):
    return [
        Rand3DRotate(degrees=config['augmentation']['rotation_range'], prob=0.5),
        Rand3DAffine(
            scale_range=config['augmentation']['scale_range'],
            translate_range=config['augmentation']['translation_range'],
            prob=0.5
        ),
        RandFlip(spatial_axis=0, prob=config['augmentation']['flip_prob']),
    ]