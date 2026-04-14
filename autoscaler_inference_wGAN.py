import os
import torch
import json
import random
import shutil
import argparse
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from huggingface_hub import hf_hub_download
import bigvgan
from utils import ConvolutionalResidualVQVAE
from autoscaler_dataset import prepare_datasets

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def denormalize(tensor, mean, std):
    return tensor * std + mean

def main():
    # --- 1. CLI ARGUMENTS ---
    parser = argparse.ArgumentParser(description="RVQVAE Inference Script")
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE_wGAN/", help="Root project directory")
    parser.add_argument("--checkpoint_name", type=str, default="best_rvqvae", help="Folder name inside project_dir containing the .bin")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of random samples to process")
    
    # Architecture Params (Used as fallbacks if JSON is missing)
    parser.add_argument("--codebook_size", type=int, default=1024)
    parser.add_argument("--num_quantizers", type=int, default=8)
    parser.add_argument("--latent_channels", type=int, default=64)
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(args.project_dir, args.checkpoint_name)
    
    # --- NEW: AUTO-CONFIG FROM JSON ---
    state_path = os.path.join(checkpoint_path, "training_state.json")
    if os.path.exists(state_path):
        print(f"Loading architecture config from {state_path}...")
        with open(state_path, "r") as f:
            saved_state = json.load(f)
            # Update args with saved values if they exist
            args.codebook_size = saved_state.get("codebook_size", args.codebook_size)
            args.num_quantizers = saved_state.get("num_quantizers", args.num_quantizers)
            args.latent_channels = saved_state.get("latent_channels", args.latent_channels)
            print(f"Configured: Codebook={args.codebook_size}, Quantizers={args.num_quantizers}, Latents={args.latent_channels}")

    results_dir = os.path.join(args.project_dir, "inference_results")
    if os.path.exists(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)

    # --- 2. LOAD BIGVGAN v2 ---
    print("Loading BigVGAN v2...")
    repo_id = "nvidia/bigvgan_v2_44khz_128band_512x"
    config_file = hf_hub_download(repo_id=repo_id, filename="config.json")
    model_file = hf_hub_download(repo_id=repo_id, filename="bigvgan_generator.pt")

    with open(config_file, 'r') as f:
        config_object = AttrDict(json.load(f))
    
    vocoder = bigvgan.BigVGAN(config_object)
    state_dict = torch.load(model_file, map_location='cpu')
    vocoder.load_state_dict(state_dict["generator"])
    vocoder.remove_weight_norm()
    vocoder = vocoder.eval().to(device)

    # --- 3. RVQVAE SETUP ---
    model_params = {
        "start_dim": 64, 
        "dim_mults": (1, 2, 4), 
        "latent_channels": args.latent_channels, 
        "codebook_size": args.codebook_size, 
        "num_quantizers": args.num_quantizers
    }
    
    train_ds, val_ds, _ = prepare_datasets("/content/mels_input", "/content/mels_output")
    mean_out = train_ds.dataset.transform_y.transforms[1].mean[0]
    std_out = train_ds.dataset.transform_y.transforms[1].std[0]

    model = ConvolutionalResidualVQVAE(**model_params).to(device)
    model.load_state_dict(torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"), map_location=device))
    model.eval()

    # --- 4. INFERENCE LOOP ---
    indices = random.sample(range(len(val_ds)), min(args.num_samples, len(val_ds)))
    for i, idx in enumerate(indices):
        img_in, img_gt = val_ds[idx]
        with torch.no_grad():
            _, _, decoded, _, _ = model(img_in.unsqueeze(0).to(device))
            
            pred_mel = denormalize(decoded, mean_out, std_out)
            gt_mel = denormalize(img_gt.unsqueeze(0).to(device), mean_out, std_out)

            if pred_mel.ndim == 4: pred_mel = pred_mel.squeeze(1)
            if gt_mel.ndim == 4: gt_mel = gt_mel.squeeze(1)

            wav_gen = vocoder(pred_mel).squeeze().cpu().numpy()
            wav_gt = vocoder(gt_mel).squeeze().cpu().numpy()

        # --- 5. VISUALIZATION ---
        pred_np = pred_mel.squeeze().cpu().numpy()
        gt_np = gt_mel.squeeze().cpu().numpy()
        residual = np.abs(gt_np - pred_np)

        fig, ax = plt.subplots(1, 4, figsize=(20, 5))
        ax[0].imshow(img_in.squeeze().numpy(), origin='lower', aspect='auto', cmap='magma'); ax[0].set_title("Input")
        ax[1].imshow(gt_np, origin='lower', aspect='auto', cmap='magma'); ax[1].set_title("Target")
        ax[2].imshow(pred_np, origin='lower', aspect='auto', cmap='magma'); ax[2].set_title("Output")
        ax[3].imshow(residual, origin='lower', aspect='auto', cmap='viridis'); ax[3].set_title("Residual")
        
        for a in ax: a.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f"sample_{idx}.jpg"), dpi=150)
        plt.close()

        sf.write(os.path.join(results_dir, f"sample_{idx}_pred.wav"), wav_gen, 44100)
        sf.write(os.path.join(results_dir, f"sample_{idx}_gt.wav"), wav_gt, 44100)
        print(f"[{i+1}/{args.num_samples}] Processed sample {idx}")

    zip_path = os.path.join(args.project_dir, "inference_viz")
    shutil.make_archive(zip_path, 'zip', results_dir)
    print(f"\nDone! View results in: {zip_path}.zip")

if __name__ == "__main__":
    main()