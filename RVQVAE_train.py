import os
import json
import argparse
import torch
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

# Import your custom modules
from utils import ConvolutionalResidualVQVAE
from autoscaler_dataset import prepare_datasets

def save_loss_history(project_dir, history_dict):
    """Saves the training and evaluation loss history to a JSON file."""
    history_path = os.path.join(project_dir, "loss_history.json")
    try:
        with open(history_path, "w") as f:
            json.dump(history_dict, f, indent=4)
    except Exception as e:
        print(f"Warning: Could not save loss history: {e}")

def manual_save_state(ckpt_dir, completed_steps, best_eval_loss):
    """Manually saves the training state to avoid NameErrors in utils.py"""
    os.makedirs(ckpt_dir, exist_ok=True)
    state_path = os.path.join(ckpt_dir, "training_state.json")
    state = {
        "completed_steps": completed_steps,
        "grad_iters": 0,
        "best_eval_loss": best_eval_loss
    }
    with open(state_path, "w") as f:
        json.dump(state, f, indent=4)

def main():
    # --- 1. ARGUMENT PARSING ---
    parser = argparse.ArgumentParser(description="RVQVAE Training Script")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint")
    parser.add_argument("--resume_dir", type=str, default="/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE/best_rvqvae", help="Directory to load checkpoint from")
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/data/AutoScaling128withResidual/RVQVAE/", help="Directory to save models")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--iterations", type=int, default=100000)
    
    args = parser.parse_args()

    # --- 2. CONFIGURATION ---
    eval_iterations = 1000
    warmup_steps = 500
    model_params = {
        "start_dim": 64, 
        "dim_mults": (1, 2, 4), 
        "latent_channels": 32, 
        "codebook_size": 512, 
        "num_quantizers": 3
    }
    
    input_path = "/content/mels_input"
    output_path = "/content/mels_output"
    os.makedirs(args.project_dir, exist_ok=True)

    # --- 3. ACCELERATOR & DATA ---
    accelerator = Accelerator(project_dir=args.project_dir, gradient_accumulation_steps=4)
    train_ds, val_ds, optimal_workers = prepare_datasets(input_path, output_path)
    
    trainloader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=optimal_workers, pin_memory=True)
    testloader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=optimal_workers, pin_memory=True)

    # --- 4. MODEL SETUP ---
    model = ConvolutionalResidualVQVAE(**model_params)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.iterations)

    model, optimizer, trainloader, testloader, scheduler = accelerator.prepare(model, optimizer, trainloader, testloader, scheduler)

    # --- 5. RESUME LOGIC ---
    completed_steps, best_eval_loss = 0, float("inf")
    history = {"steps": [], "train_loss": [], "eval_loss": []}

    if args.resume and os.path.isdir(args.resume_dir):
        accelerator.print(f"Resuming from checkpoint: {args.resume_dir}")
        accelerator.load_state(args.resume_dir)
        state_path = os.path.join(args.resume_dir, "training_state.json")
        if os.path.exists(state_path):
            with open(state_path, "r") as f:
                st = json.load(f)
                completed_steps = st.get("completed_steps", 0)
                best_eval_loss = st.get("best_eval_loss", float("inf"))
        
        history_path = os.path.join(args.project_dir, "loss_history.json")
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)

    # --- 6. TRAINING LOOP ---
    progress_bar = tqdm(range(args.iterations), initial=completed_steps, disable=not accelerator.is_local_main_process)
    model.train()
    current_training_losses = []
    
    while completed_steps < args.iterations:
        for images_in, images_out in trainloader:
            with accelerator.accumulate(model):
                _, _, decoded, cb_loss, commit_loss = model(images_in)
                recon_loss = torch.mean((images_out - decoded) ** 2)
                total_loss = recon_loss + cb_loss + 0.25 * commit_loss
                current_training_losses.append(total_loss.item())
                
                accelerator.backward(total_loss)
                if accelerator.sync_gradients: 
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                completed_steps += 1
                progress_bar.update(1)
                
                if completed_steps % eval_iterations == 0:
                    model.eval()
                    eval_losses = []
                    with torch.no_grad():
                        for v_in, v_out in testloader:
                            _, _, v_dec, v_cb, v_cm = model(v_in)
                            eval_losses.append((torch.mean((v_out - v_dec)**2) + v_cb + 0.25*v_cm).item())
                    
                    avg_train, avg_eval = np.mean(current_training_losses), np.mean(eval_losses)
                    if accelerator.is_main_process:
                        history["steps"].append(completed_steps)
                        history["train_loss"].append(float(avg_train))
                        history["eval_loss"].append(float(avg_eval))
                        save_loss_history(args.project_dir, history)
                        accelerator.print(f"Step {completed_steps}: Train {avg_train:.4f} | Eval {avg_eval:.4f}")
                    
                    if avg_eval < best_eval_loss:
                        best_eval_loss = avg_eval
                        ckpt_dir = os.path.join(args.project_dir, "best_rvqvae")
                        accelerator.save_state(ckpt_dir)
                        if accelerator.is_main_process:
                            # EXPLICITLY save the weights as pytorch_model.bin
                            unwrapped_model = accelerator.unwrap_model(model)
                            torch.save(unwrapped_model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
                            manual_save_state(ckpt_dir, completed_steps, best_eval_loss)

                    current_training_losses = []
                    model.train()  # This correctly sets the model back to training mode






    # Final Save
    final_dir = os.path.join(args.project_dir, "final_rvqvae")
    accelerator.save_state(final_dir)
    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(final_dir, "pytorch_model.bin"))
        manual_save_state(final_dir, completed_steps, best_eval_loss)

if __name__ == "__main__":
    main()