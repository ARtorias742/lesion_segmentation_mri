from monai.data import Dataset, DataLoader
from monai.transforms import LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, NormalizeIntensityd
import os

def get_data_loaders(config):
    data_dir = config['data']['data_dir']
    image_dir = os.path.join(data_dir, 'train', config['data']['image_dir'])
    mask_dir = os.path.join(data_dir, 'train', config['data']['mask_dir'])
    val_image_dir = os.path.join(data_dir, 'val', config['data']['image_dir'])
    val_mask_dir = os.path.join(data_dir, 'val', config['data']['mask_dir'])

    train_files = [{"image": os.path.join(image_dir, img), "label": os.path.join(mask_dir, msk)}
                   for img, msk in zip(os.listdir(image_dir), os.listdir(mask_dir))]
    val_files = [{"image": os.path.join(val_image_dir, img), "label": os.path.join(val_mask_dir, msk)}
                 for img, msk in zip(os.listdir(val_image_dir), os.listdir(val_mask_dir))]

    train_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0)),
        NormalizeIntensityd(keys="image", nonzero=True),
    ]

    val_transforms = train_transforms  # Same transforms for validation

    train_ds = Dataset(data=train_files, transform=train_transforms)
    val_ds = Dataset(data=val_files, transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['data']['batch_size'], shuffle=False)

    return train_loader, val_loader