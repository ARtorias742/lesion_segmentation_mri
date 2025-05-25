import torch
import torch.nn as nn
import yaml
from tqdm import tqdm
from src.models.unet import UNet3D
from src.utils.data_loading import get_data_loaders
from src.utils.augmentation import get_augmentation_transforms
from src.utils.metrics import compute_dice

def train(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data
    train_loader, val_loader = get_data_loaders(config)
    aug_transforms = get_augmentation_transforms(config)
    
    # Model
    model = UNet3D(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        features=config['model']['features']
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    # Training loop
    for epoch in range(config['training']['epochs']):
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            
            # Apply augmentation
            for transform in aug_transforms:
                images = transform(images)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_dice = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                outputs = model(images)
                val_dice += compute_dice(outputs, labels)
        
        val_dice /= len(val_loader)
        
        print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Dice: {val_dice:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % config['training']['save_freq'] == 0:
            torch.save(model.state_dict(), f"{config['training']['checkpoint_dir']}/model_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    train(config)