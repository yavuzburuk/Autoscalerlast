import os
import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

# Importing your custom utilities
from utils import (
    PairedNPYDataset,
    npy_loader
)

def prepare_datasets(root_in="/content/mels_input", root_out="/content/mels_output", train_ratio=0.8):
    # Detect optimal workers for the current environment
    num_cpus = os.cpu_count()
    workers = max(1, num_cpus - 1) if num_cpus else 2
    print(f"Detected {num_cpus} CPUs. Using {workers} workers for loading.")

    # 1. Initialize dataset with basic Tensor conversion
    dataset = PairedNPYDataset(
        input_root=root_in,
        target_root=root_out,
        transform_x=transforms.ToTensor(),
        transform_y=transforms.ToTensor(),
        pairing="path",
        missing="skip"
    )

    if len(dataset) == 0:
        raise ValueError(f"No paired files found. Check {root_in}")

    print(f"Step 1: Calculating Statistics for {len(dataset)} pairs...")
    
    # 2. Efficient Stats Calculation
    stats_loader = DataLoader(dataset, batch_size=128, num_workers=workers, pin_memory=True)
    
    sum_in, sum_sq_in = 0.0, 0.0
    sum_out, sum_sq_out = 0.0, 0.0
    total_pixels = 0

    with torch.no_grad():
        for x, y in tqdm(stats_loader, desc="Computing Stats"):
            # x shape: [B, C, H, W]
            n = x.numel()
            sum_in += x.sum().item()
            sum_sq_in += (x**2).sum().item()
            
            sum_out += y.sum().item()
            sum_sq_out += (y**2).sum().item()
            
            total_pixels += n

    # Final Mean/Std calculation
    mean_in = sum_in / total_pixels
    std_in = np.sqrt((sum_sq_in / total_pixels) - (mean_in**2))
    
    mean_out = sum_out / total_pixels
    std_out = np.sqrt((sum_sq_out / total_pixels) - (mean_out**2))

    print(f"\nInput  -> Mean: {mean_in:.4f}, Std: {std_in:.4f}")
    print(f"Output -> Mean: {mean_out:.4f}, Std: {std_out:.4f}")

    # 3. Apply final transforms (Updating the existing dataset object)
    dataset.transform_x = transforms.Compose([
        transforms.ToTensor(),
        #transforms.Normalize([mean_in], [std_in])
    ])
    dataset.transform_y = transforms.Compose([
        transforms.ToTensor(),
        #transforms.Normalize([mean_out], [std_out])
    ])

    # 4. Train/Val Split
    n_train = int(len(dataset) * train_ratio)
    n_val = len(dataset) - n_train
    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)

    return train_ds, val_ds, workers

def main():
    INPUT_PATH = "/content/mels_input"
    OUTPUT_PATH = "/content/mels_output"

    try:
        train_ds, val_ds, optimal_workers = prepare_datasets(INPUT_PATH, OUTPUT_PATH)

        # Using optimal_workers here prevents the UserWarning
        trainloader = DataLoader(
            train_ds, batch_size=128, shuffle=True, 
            num_workers=optimal_workers, pin_memory=True
        )
        testloader = DataLoader(
            val_ds, batch_size=128, shuffle=False, 
            num_workers=optimal_workers, pin_memory=True
        )

        print("-" * 30)
        print(f"Dataloaders Ready | Train: {len(train_ds)} | Val: {len(val_ds)}")
        
        # Quick verification
        x, y = next(iter(trainloader))
        print(f"Batch Tensors -> Input: {x.shape}, Output: {y.shape}")

    except Exception as e:
        print(f"\n[Error] Pipeline setup failed: {e}")

if __name__ == "__main__":
    main()