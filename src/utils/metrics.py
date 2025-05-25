from monai.metrics import DiceMetric
import torch

def compute_dice(pred, target):
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    pred = (pred > 0.5).float()  # Binarize predictions
    dice_score = dice_metric(pred, target)
    return dice_score.item()