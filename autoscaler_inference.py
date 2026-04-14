import os
import torch
import json
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from huggingface_hub import hf_hub_download
import bigvgan # pip install --upgrade bigvgan huggingface_hub
from utils import ConvolutionalResidualVQVAE
from autoscaler_dataset import prepare_datasets

# This class allows the config to act as BOTH a dictionary and an object
class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def denormalize(tensor, mean, std):
    return tensor * std + mean

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_dir = "/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE/"
    checkpoint_path = os.path.join(project_dir, "best_rvqvae") 
    results_dir = os.path.join(project_dir, "inference_results")
    
    if os.path.exists(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)

    # --- 1. LOAD BIGVGAN v2 44.1kHz ---
    print("Loading BigVGAN v2 44.1kHz weights...")
    repo_id = "nvidia/bigvgan_v2_44khz_128band_512x"
    config_file = hf_hub_download(repo_id=repo_id, filename="config.json")
    model_file = hf_hub_download(repo_id=repo_id, filename="bigvgan_generator.pt")

    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    
    config_object = AttrDict(config_dict)
    vocoder = bigvgan.BigVGAN(config_object)
    state_dict = torch.load(model_file, map_location='cpu')
    vocoder.load_state_dict(state_dict["generator"])
    vocoder.remove_weight_norm()
    vocoder = vocoder.eval().to(device)
    print(f"Vocoder loaded. Expected input channels: {config_object.num_mels}")

    # --- 2. RVQVAE SETUP ---
    model_params = {"start_dim": 64, "dim_mults": (1, 2, 4), "latent_channels": 32, "codebook_size": 512, "num_quantizers": 3}
    train_ds, val_ds, _ = prepare_datasets("/content/mels_input", "/content/mels_output")
    
    mean_in = train_ds.dataset.transform_x.transforms[1].mean[0]
    std_in = train_ds.dataset.transform_x.transforms[1].std[0]
    mean_out = train_ds.dataset.transform_y.transforms[1].mean[0]
    std_out = train_ds.dataset.transform_y.transforms[1].std[0]

    model = ConvolutionalResidualVQVAE(**model_params).to(device)
    model.load_state_dict(torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"), map_location=device))
    model.eval()

    # --- 3. INFERENCE ---
    indices = random.sample(range(len(val_ds)), 10)
    for i, idx in enumerate(indices):
        img_in, img_gt = val_ds[idx]
        with torch.no_grad():
            # Get model output
            _, _, decoded, _, _ = model(img_in.unsqueeze(0).to(device))
            
            # Denormalize
            pred_mel = denormalize(decoded, mean_out, std_out)
            gt_mel = denormalize(img_gt.unsqueeze(0), mean_out, std_out).to(device)

            # --- DIMENSION FIX FOR BIGVGAN ---
            # BigVGAN expects [Batch, 128, Frames], but RVQVAE outputs [Batch, 1, 128, Frames]
            if pred_mel.ndim == 4:
                pred_mel = pred_mel.squeeze(1)
            if gt_mel.ndim == 4:
                gt_mel = gt_mel.squeeze(1)
            
            if i == 0: # Print shape for the first sample to verify fix
                print(f"Tensor shape sent to BigVGAN: {pred_mel.shape}")

            # Synthesize Audio
            wav_gen = vocoder(pred_mel).squeeze().cpu().numpy()
            wav_gt = vocoder(gt_mel).squeeze().cpu().numpy()

        # Save Visuals
        in_v = denormalize(img_in, mean_in, std_in).squeeze().numpy()
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(in_v, origin='lower', aspect='auto', cmap='magma'); ax[0].set_title("Stereo Input")
        ax[1].imshow(gt_mel.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='magma'); ax[1].set_title("Atmos Target")
        ax[2].imshow(pred_mel.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='magma'); ax[2].set_title("RVQVAE + BigVGAN")
        for a in ax: a.axis('off')
        plt.savefig(os.path.join(results_dir, f"sample_{idx}.jpg"), dpi=150)
        plt.close()

        # Save Audio (44100Hz)
        sf.write(os.path.join(results_dir, f"sample_{idx}_predicted.wav"), wav_gen, 44100)
        sf.write(os.path.join(results_dir, f"sample_{idx}_ground_truth.wav"), wav_gt, 44100)
        print(f"[{i+1}/10] Processed sample {idx}")

    # --- 4. ZIP RESULTS ---
    zip_output_name = os.path.join(project_dir, "latest_inference_results")
    shutil.make_archive(zip_output_name, 'zip', results_dir)
    print(f"\n✅ All set! Results zipped at: {zip_output_name}.zip")

if __name__ == "__main__":
    main()