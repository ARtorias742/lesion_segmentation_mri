import torch
import yaml
from src.models.unet import UNet3D
from src.utils.data_loading import get_data_loaders
from src.utils.metrics import compute_dice
import matplotlib.pyplot as plt
import os

def evaluate(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = UNet3D(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        features=config['model']['features']
    ).to(device)
    model.load_state_dict(torch.load(f"{config['training']['checkpoint_dir']}/model_epoch_{config['training']['epochs']}.pth"))
    model.eval()
    
    # Data
    _, val_loader = get_data_loaders(config)
    
    # Evaluate
    dice_scores = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            dice = compute_dice(outputs, labels)
            dice_scores.append(dice)
            
            # Visualize one sample
            pred = (outputs > 0.5).float().cpu().numpy()[0, 0]
            label = labels.cpu().numpy()[0, 0]
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.title("Prediction")
            plt.imshow(pred[:, :, pred.shape[2]//2], cmap="gray")
            plt.subplot(1, 2, 2)
            plt.title("Ground Truth")
            plt.imshow(label[:, :, label.shape[2]//2], cmap="gray")
            plt.savefig(f"{config['evaluation']['output_dir']}/sample_{len(dice_scores)}.png")
            plt.close()
    
    avg_dice = sum(dice_scores) / len(dice_scores)
    print(f"Average Dice Score: {avg_dice:.4f}")
    
    # Save results
    with open(f"{config['evaluation']['output_dir']}/results.txt", "w") as f:
        f.write(f"Average Dice Score: {avg_dice:.4f}\n")

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    evaluate(config)