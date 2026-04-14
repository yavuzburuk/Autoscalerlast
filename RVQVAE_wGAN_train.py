import os
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup
import torchvision.models as models

# Import your custom modules
from utils import ConvolutionalResidualVQVAE
from autoscaler_dataset import prepare_datasets

# --- 1. ENHANCED LOSS MODULES ---

class PerceptualLoss(nn.Module):
    """Uses VGG16 feature maps to ensure structural and texture similarity."""
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        # Sliced into sequential blocks to avoid channel mismatch errors
        self.slice1 = nn.Sequential(*vgg[:4])   # Out: 64 channels
        self.slice2 = nn.Sequential(*vgg[4:9])  # Out: 128 channels
        self.slice3 = nn.Sequential(*vgg[9:16]) # Out: 256 channels
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x, y):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)
        
        # Sequential processing to match VGG architecture
        h1_x = self.slice1(x)
        h2_x = self.slice2(h1_x)
        h3_x = self.slice3(h2_x)

        h1_y = self.slice1(y)
        h2_y = self.slice2(h1_y)
        h3_y = self.slice3(h2_y)
        
        return (torch.mean(torch.abs(h1_x - h1_y)) + 
                torch.mean(torch.abs(h2_x - h2_y)) + 
                torch.mean(torch.abs(h3_x - h3_y)))

class SpectralConvergenceLoss(nn.Module):
    """Measures the Frobenius norm ratio between spectrogram magnitudes."""
    def forward(self, x, y):
        return torch.norm(y - x, p="fro") / torch.norm(y, p="fro")

class AudioSensitiveDiscriminator(nn.Module):
    """Discriminator using rectangular kernels to capture time/freq features."""
    def __init__(self, in_channels=1):
        super().__init__()
        def block(in_f, out_f, kernel=(4, 4), stride=(2, 2)):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel, stride, padding=1, bias=False),
                nn.BatchNorm2d(out_f),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.model = nn.Sequential(
            block(in_channels, 64, kernel=(5, 3), stride=(2, 1)), 
            block(64, 128, kernel=(3, 5), stride=(1, 2)),
            block(128, 256, kernel=(4, 4), stride=(2, 2)),
            nn.Conv2d(256, 1, 4, 1, 1)
        )

    def forward(self, x):
        return self.model(x)

# --- 2. MAIN TRAINING LOOP ---

def main():
    parser = argparse.ArgumentParser(description="RVQVAE GAN Training Script")
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE_wGANnonorm")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--iterations", type=int, default=100000)
    
    # Architecture Params
    parser.add_argument("--codebook_size", type=int, default=1024)
    parser.add_argument("--num_quantizers", type=int, default=8)
    parser.add_argument("--latent_channels", type=int, default=64)

    # Loss Weights
    parser.add_argument("--lambda_l1", type=float, default=10.0)
    parser.add_argument("--lambda_perc", type=float, default=1.0)
    parser.add_argument("--lambda_sc", type=float, default=1.0)
    parser.add_argument("--lambda_adv", type=float, default=0.1)

    args = parser.parse_args()

    # Setup directories
    ckpt_dir = os.path.join(args.project_dir, "best_rvqvae")
    os.makedirs(ckpt_dir, exist_ok=True)

    accelerator = Accelerator(project_dir=args.project_dir, gradient_accumulation_steps=4)
    
    # Data Loading
    input_path, output_path = "/content/mels_input", "/content/mels_output"
    train_ds, val_ds, optimal_workers = prepare_datasets(input_path, output_path)
    trainloader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=optimal_workers)
    testloader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=optimal_workers)

    # Model Initialization
    model = ConvolutionalResidualVQVAE(
        in_channels=1, start_dim=64, dim_mults=(1, 2, 4),
        latent_channels=args.latent_channels, 
        codebook_size=args.codebook_size, 
        num_quantizers=args.num_quantizers
    )
    discriminator = AudioSensitiveDiscriminator()
    perceptual_fn, spectral_fn = PerceptualLoss(), SpectralConvergenceLoss()

    # Optimizers & Scheduler
    opt_g = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.5, 0.9))
    opt_d = optim.AdamW(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.9))
    scheduler_g = get_cosine_schedule_with_warmup(opt_g, num_warmup_steps=500, num_training_steps=args.iterations)

    # Prepare for Accelerator
    model, discriminator, opt_g, opt_d, trainloader, testloader, scheduler_g = accelerator.prepare(
        model, discriminator, opt_g, opt_d, trainloader, testloader, scheduler_g
    )
    perceptual_fn, spectral_fn = perceptual_fn.to(accelerator.device), spectral_fn.to(accelerator.device)

    # Training State Management
    completed_steps, best_eval_loss = 0, float("inf")
    history = {"steps": [], "train_loss": [], "eval_loss": []}
    current_train_losses = []

    # --- RESUME LOGIC ---
    if args.resume and os.path.exists(os.path.join(ckpt_dir, "training_state.json")):
        accelerator.print(f"Resuming state from {ckpt_dir}...")
        accelerator.load_state(ckpt_dir)
        with open(os.path.join(ckpt_dir, "training_state.json"), "r") as f:
            state = json.load(f)
            completed_steps = state.get("completed_steps", 0)
            best_eval_loss = state.get("best_eval_loss", float("inf"))
        
        # Load history if exists
        history_path = os.path.join(args.project_dir, "loss_history.json")
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)

    progress_bar = tqdm(range(args.iterations), initial=completed_steps, disable=not accelerator.is_local_main_process)
    
    while completed_steps < args.iterations:
        model.train()
        for images_in, images_out in trainloader:
            
            # --- 1. TRAIN DISCRIMINATOR ---
            with accelerator.accumulate(discriminator):
                _, _, decoded, _, _ = model(images_in)
                loss_d = torch.mean(nn.ReLU()(1.0 - discriminator(images_out))) + \
                         torch.mean(nn.ReLU()(1.0 + discriminator(decoded.detach())))
                accelerator.backward(loss_d)
                opt_d.step()
                opt_d.zero_grad(set_to_none=True)

            # --- 2. TRAIN GENERATOR (RVQVAE) ---
            with accelerator.accumulate(model):
                _, _, decoded, cb_loss, commit_loss = model(images_in)
                l1 = torch.mean(torch.abs(images_out - decoded))
                p_loss = perceptual_fn(decoded, images_out)
                sc_loss = spectral_fn(decoded, images_out)
                adv_loss = -torch.mean(discriminator(decoded))
                
                total_loss = (args.lambda_l1 * l1 + 
                              args.lambda_perc * p_loss + 
                              args.lambda_sc * sc_loss + 
                              args.lambda_adv * adv_loss + 
                              cb_loss + 0.25 * commit_loss)
                
                accelerator.backward(total_loss)
                opt_g.step()
                scheduler_g.step()
                opt_g.zero_grad(set_to_none=True)
                current_train_losses.append(total_loss.item())

            if accelerator.sync_gradients:
                completed_steps += 1
                progress_bar.update(1)
                
                if completed_steps % 1000 == 0:
                    model.eval()
                    eval_losses = []
                    with torch.no_grad():
                        for v_in, v_out in testloader:
                            _, _, v_dec, _, _ = model(v_in)
                            eval_losses.append(torch.mean(torch.abs(v_out - v_dec)).item())
                    
                    avg_train = np.mean(current_train_losses) if current_train_losses else 0
                    avg_eval = np.mean(eval_losses)
                    
                    if accelerator.is_main_process:
                        history["steps"].append(completed_steps)
                        history["train_loss"].append(float(avg_train))
                        history["eval_loss"].append(float(avg_eval))
                        
                        # Save Logs
                        with open(os.path.join(args.project_dir, "loss_history.json"), "w") as f:
                            json.dump(history, f, indent=4)

                        # Save Best or Baseline
                        if avg_eval < best_eval_loss or completed_steps == 1000:
                            best_eval_loss = avg_eval
                            unwrapped = accelerator.unwrap_model(model)
                            torch.save(unwrapped.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
                            
                            # Save state AND architecture params for inference auto-config
                            with open(os.path.join(ckpt_dir, "training_state.json"), "w") as f:
                                json.dump({
                                    "completed_steps": completed_steps,
                                    "best_eval_loss": best_eval_loss,
                                    "codebook_size": args.codebook_size,
                                    "num_quantizers": args.num_quantizers,
                                    "latent_channels": args.latent_channels
                                }, f, indent=4)
                            
                            # Save Accelerator state (Optimizers, Schedulers)
                            accelerator.save_state(ckpt_dir)
                            print(f"\n[INFO] Checkpoint saved at step {completed_steps}")
                    
                    current_train_losses = []
                    model.train()

if __name__ == "__main__":
    main()