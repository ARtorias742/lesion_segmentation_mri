# Automated Lesion Segmentation in MRI

This project implements a 3D U-Net for lesion segmentation in MRI scans using PyTorch and MONAI. It supports data augmentation and evaluation using the Dice coefficient.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model:
    ```bash
    python src/train.py
    ```

3. Evaluate the model:
    ```bash
    python src/evaluate.py
    ```


