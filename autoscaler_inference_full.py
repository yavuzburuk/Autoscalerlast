import os
import torch
import json
import shutil
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
import bigvgan

# Import your custom modules
from utils import ConvolutionalResidualVQVAE
from autoscaler_dataset import prepare_datasets

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def main():
    # --- 1. CONFIGURATION ---
    parser = argparse.ArgumentParser(description="Flexible Dataset Inference")
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE_wGANnonorm/", help="Root project directory")
    parser.add_argument("--checkpoint_name", type=str, default="best_rvqvae")
    parser.add_argument("--save_wav", type=lambda x: (str(x).lower() == 'true'), default=True, help="Save reconstructed .wav files (True/False)")
    
    # NEW: Toggle between full run and partial run
    parser.add_argument("--num_samples", type=int, default=0, help="Number of samples to run. Set to 0 for the FULL dataset.")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = os.path.join(args.project_dir, args.checkpoint_name)
    
    # --- 2. FOLDER STRUCTURE SETUP ---
    base_out = os.path.join("/content/", "outputs_all")
    subdirs = {
        "wav": os.path.join(base_out, "wav"),
        "in_jpg": os.path.join(base_out, "input/jpg"),
        "in_npy": os.path.join(base_out, "input/npy"),
        "tg_jpg": os.path.join(base_out, "target/jpg"),
        "tg_npy": os.path.join(base_out, "target/npy"),
        "out_jpg": os.path.join(base_out, "output/jpg"),
        "out_npy": os.path.join(base_out, "output/npy"),
    }

    if os.path.exists(base_out):
        shutil.rmtree(base_out)
    
    for key, path in subdirs.items():
        if key == "wav" and not args.save_wav: continue
        os.makedirs(path, exist_ok=True)

    # --- 3. LOAD MODELS ---
    vocoder = None
    if args.save_wav:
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

    state_path = os.path.join(checkpoint_path, "training_state.json")
    with open(state_path, "r") as f:
        saved_state = json.load(f)

    model = ConvolutionalResidualVQVAE(
        start_dim=64, dim_mults=(1, 2, 4),
        latent_channels=saved_state["latent_channels"], 
        codebook_size=saved_state["codebook_size"], 
        num_quantizers=saved_state["num_quantizers"]
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"), map_location=device))
    model.eval()

    # --- 4. DATASET SELECTION ---
    train_subset, _, _ = prepare_datasets("/content/mels_input", "/content/mels_output")
    full_dataset = train_subset.dataset # Original 38,000 samples

    # Decide which indices to process
    if args.num_samples > 0:
        indices = random.sample(range(len(full_dataset)), min(args.num_samples, len(full_dataset)))
        print(f"🎲 Randomly sampling {len(indices)} samples from the dataset.")
    else:
        indices = range(len(full_dataset))
        print(f"🚀 Processing the FULL dataset ({len(indices)} samples).")

    # --- 5. INFERENCE LOOP ---
    for idx in tqdm(indices, desc="Processing"):
        img_in, img_gt = full_dataset[idx] 
        original_in_path, _ = full_dataset.pairs[idx]
        base_name = os.path.basename(original_in_path).replace(".npy", "")

        with torch.no_grad():
            x_in = img_in.unsqueeze(0).to(device)
            _, _, decoded, _, _ = model(x_in)
            out_tensor = decoded
            if out_tensor.ndim == 4: out_tensor = out_tensor.squeeze(1)
            
            if args.save_wav:
                wav_gen = vocoder(out_tensor).squeeze().cpu().numpy()

        # Data conversion
        in_np = img_in.squeeze().numpy()
        gt_np = img_gt.squeeze().numpy()
        out_np = out_tensor.squeeze().cpu().numpy()

        # Save Inputs
        np.save(os.path.join(subdirs["in_npy"], f"{base_name}.npy"), in_np)
        plt.imsave(os.path.join(subdirs["in_jpg"], f"{base_name}.jpg"), in_np, origin='lower', cmap='magma')

        # Save Targets
        np.save(os.path.join(subdirs["tg_npy"], f"{base_name}.npy"), gt_np)
        plt.imsave(os.path.join(subdirs["tg_jpg"], f"{base_name}.jpg"), gt_np, origin='lower', cmap='magma')

        # Save Outputs
        np.save(os.path.join(subdirs["out_npy"], f"{base_name}.npy"), out_np)
        plt.imsave(os.path.join(subdirs["out_jpg"], f"{base_name}.jpg"), out_np, origin='lower', cmap='magma')
        
        if args.save_wav:
            sf.write(os.path.join(subdirs["wav"], f"{base_name}.wav"), wav_gen, 44100)

    print(f"\n✅ Finished! Results organized in: {base_out}")

if __name__ == "__main__":
    main()