import glob
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class PairedNPYDataset(Dataset):
    def __init__(self, input_root, target_root, transform_x=None, transform_y=None, pairing="path", missing="skip"):
        self.pairs = []
        input_files = sorted(glob.glob(os.path.join(input_root, "**", "*.npy"), recursive=True))

        for p in input_files:
            if pairing == "path":
                rel = os.path.relpath(p, input_root)
                t = os.path.join(target_root, rel)
            else:  # pairing == "basename"
                t = os.path.join(target_root, os.path.basename(p))

            if os.path.exists(t):
                self.pairs.append((p, t))
            elif missing == "error":
                raise FileNotFoundError(t)

        self.transform_x = transform_x
        self.transform_y = transform_y

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        x = np.load(self.pairs[idx][0]).astype(np.float32)
        y = np.load(self.pairs[idx][1]).astype(np.float32)

        if self.transform_x:
            x = self.transform_x(x)
        if self.transform_y:
            y = self.transform_y(y)

        return x, y


def npy_loader(path):
    sample = np.load(path)
    return sample.astype(np.float32)


def get_stats(dataset):
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)

    cnt = 0
    fst_moment = 0.0
    snd_moment = 0.0

    for images, _ in loader:
        b, c, h, w = images.shape
        nb_pixels = b * h * w
        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images**2, dim=[0, 2, 3])

        fst_moment += sum_
        snd_moment += sum_of_square
        cnt += nb_pixels

    raw_mean = fst_moment / cnt
    raw_std = torch.sqrt((snd_moment / cnt) - (raw_mean**2))

    return raw_mean.item(), raw_std.item()


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
            nn.GroupNorm(8, out_channels),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
        )

        if in_channels != out_channels:
            self.conv_identity = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1)
        else:
            self.conv_identity = nn.Identity()

    def forward(self, x):
        return self.conv_identity(x) + self.conv_block(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.down = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.down(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.upsample(x)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size=1024, latent_dim=2):
        super().__init__()

        self.embedding = nn.Embedding(codebook_size, latent_dim)
        self.embedding.weight.data.uniform_(-1 / codebook_size, 1 / codebook_size)

        self.latent_dim = latent_dim
        self.codebook_size = codebook_size

    def forward(self, x, efficient=True):
        batch_size = x.shape[0]

        if not efficient:
            emb = self.embedding.weight.unsqueeze(0).repeat(batch_size, 1, 1)
            x = x.unsqueeze(1)
            distances = torch.sum(((x - emb) ** 2), dim=-1)
        else:
            L2 = torch.sum(x**2, dim=1, keepdim=True)
            C2 = torch.sum(self.embedding.weight**2, dim=1).unsqueeze(0)
            CL = x @ self.embedding.weight.t()
            distances = L2 - 2 * CL + C2

        closest = torch.argmin(distances, dim=-1)

        quantized_latents_idx = torch.zeros(batch_size, self.codebook_size, device=x.device)

        batch_idx = torch.arange(batch_size, device=x.device)
        quantized_latents_idx[batch_idx, closest] = 1

        quantized_latents = quantized_latents_idx @ self.embedding.weight

        return quantized_latents


def residual_vector_quantize(z, quantizers):
    if len(quantizers) == 0:
        raise ValueError("quantizers must contain at least one VectorQuantizer.")

    residual = z
    quantized_sum = 0
    codebook_loss = 0
    commitment_loss = 0

    for quantizer in quantizers:
        # 1. Get the discrete codes from the current quantizer
        codes = quantizer(residual)
        
        # 2. Apply Straight-Through Estimator (STE) at the layer level
        # This ensures gradients flow into this specific quantizer
        quantized_ste = residual + (codes - residual).detach()

        # 3. Accumulate losses
        codebook_loss += torch.mean((codes - residual.detach()) ** 2)
        commitment_loss += torch.mean((codes.detach() - residual) ** 2)

        # 4. Update for next iteration
        # IMPORTANT: Use quantized_ste for the residual to keep the gradient chain alive
        residual = residual - quantized_ste
        quantized_sum = quantized_sum + quantized_ste

    # Average the losses across layers
    codebook_loss /= len(quantizers)
    commitment_loss /= len(quantizers)

    return quantized_sum, codebook_loss, commitment_loss


class ConvolutionalVAE(nn.Module):
    def __init__(self, in_channels=1, start_dim=128, dim_mults=(1, 2, 4), latent_channels=8):
        super().__init__()

        self.latent_channels = latent_channels

        self.enc_start = nn.Conv2d(in_channels=in_channels, out_channels=start_dim, kernel_size=3, padding="same")

        self.encoder = nn.ModuleList()
        for idx, i in enumerate(dim_mults):
            block_input_dim = i * start_dim
            block_output_dim = dim_mults[idx + 1] * start_dim if idx != (len(dim_mults) - 1) else i * start_dim

            self.encoder.append(DownsampleBlock(in_channels=block_input_dim))
            self.encoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_input_dim))
            self.encoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_output_dim))

        self.encoder = nn.Sequential(*self.encoder)

        self.conv_mu = nn.Conv2d(
            in_channels=start_dim * dim_mults[-1],
            out_channels=self.latent_channels,
            kernel_size=3,
            padding="same",
        )

        self.conv_logvar = nn.Conv2d(
            in_channels=start_dim * dim_mults[-1],
            out_channels=self.latent_channels,
            kernel_size=3,
            padding="same",
        )

        self.dec_start = nn.Conv2d(
            in_channels=self.latent_channels,
            out_channels=start_dim * dim_mults[-1],
            kernel_size=3,
            padding="same",
        )

        self.decoder = nn.ModuleList()
        dim_mults = dim_mults[::-1]
        for idx, i in enumerate(dim_mults):
            block_input_dim = i * start_dim
            block_output_dim = dim_mults[idx + 1] * start_dim if idx != (len(dim_mults) - 1) else i * start_dim

            self.decoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_input_dim))
            self.decoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_output_dim))
            self.decoder.append(UpsampleBlock(in_channels=block_output_dim))

        self.decoder = nn.Sequential(*self.decoder)

        self.final_mapping = nn.Sequential(
            nn.Conv2d(
                in_channels=start_dim * dim_mults[-1],
                out_channels=in_channels,
                kernel_size=3,
                padding="same",
            ),
            nn.Sigmoid(),
        )

    def encode(self, x):
        x = self.enc_start(x)
        conv_enc = self.encoder(x)

        mu = self.conv_mu(conv_enc)
        logvar = self.conv_logvar(conv_enc)

        sigma = torch.exp(0.5 * logvar)
        noise = torch.randn_like(sigma, device=sigma.device)
        z = mu + sigma * noise

        return z, mu, logvar

    def decode(self, x):
        x = self.dec_start(x)
        x = self.decoder(x)
        x = self.final_mapping(x)

        return x

    def forward(self, x):
        z, mu, logvar = self.encode(x)
        decoded = self.decode(z)
        return z, decoded, mu, logvar


def VAELoss(x, x_hat, mean, log_var, kl_weight=1, reconstruction_weight=1):
    pixel_mse = ((x - x_hat) ** 2)
    pixel_mse = pixel_mse.flatten(1)

    reconstruction_loss = pixel_mse.sum(axis=-1).mean()

    kl = (1 + log_var - mean**2 - torch.exp(log_var)).flatten(1)
    kl_per_image = -0.5 * torch.sum(kl, dim=-1)
    kl_loss = torch.mean(kl_per_image)

    return reconstruction_weight * reconstruction_loss + kl_weight * kl_loss


class ConvolutionalVQVAE(nn.Module):
    def __init__(self, in_channels=1, start_dim=128, dim_mults=(1, 2, 4), latent_channels=8, codebook_size=512):
        super().__init__()

        self.latent_channels = latent_channels

        self.enc_start = nn.Conv2d(in_channels=in_channels, out_channels=start_dim, kernel_size=3, padding="same")

        self.encoder = nn.ModuleList()
        for idx, i in enumerate(dim_mults):
            block_input_dim = i * start_dim
            block_output_dim = dim_mults[idx + 1] * start_dim if idx != (len(dim_mults) - 1) else i * start_dim

            self.encoder.append(DownsampleBlock(in_channels=block_input_dim))
            self.encoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_input_dim))
            self.encoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_output_dim))

        self.encoder = nn.Sequential(*self.encoder)

        self.pre_vq_conv = nn.Conv2d(
            in_channels=start_dim * dim_mults[-1],
            out_channels=latent_channels,
            kernel_size=3,
            padding="same",
        )

        self.vq = VectorQuantizer(codebook_size=codebook_size, latent_dim=latent_channels)

        self.dec_start = nn.Conv2d(
            in_channels=self.latent_channels,
            out_channels=start_dim * dim_mults[-1],
            kernel_size=3,
            padding="same",
        )

        self.decoder = nn.ModuleList()
        dim_mults = dim_mults[::-1]
        for idx, i in enumerate(dim_mults):
            block_input_dim = i * start_dim
            block_output_dim = dim_mults[idx + 1] * start_dim if idx != (len(dim_mults) - 1) else i * start_dim

            self.decoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_input_dim))
            self.decoder.append(ResidualBlock(in_channels=block_input_dim, out_channels=block_output_dim))
            self.decoder.append(UpsampleBlock(in_channels=block_output_dim))

        self.decoder = nn.Sequential(*self.decoder)

        self.final_mapping = nn.Conv2d(
            in_channels=start_dim * dim_mults[-1],
            out_channels=in_channels,
            kernel_size=3,
            padding="same",
        )

    def encode(self, x):
        x = self.enc_start(x)
        conv_enc = self.encoder(x)
        conv_enc = self.pre_vq_conv(conv_enc)

        return conv_enc

    def quantize(self, z):
        codes = self.vq(z)

        codebook_loss = torch.mean((codes - z.detach()) ** 2)
        commitment_loss = torch.mean((codes.detach() - z) ** 2)

        codes = z + (codes - z).detach()

        return codes, codebook_loss, commitment_loss

    def decode(self, x):
        batch_size, channels, height, width = x.shape

        x = x.permute(0, 2, 3, 1)
        x = torch.flatten(x, start_dim=0, end_dim=-2)

        codes, codebook_loss, commitment_loss = self.quantize(x)

        codes = codes.reshape(batch_size, height, width, channels)
        codes = codes.permute(0, 3, 1, 2)

        conv_dec = self.dec_start(codes)
        conv_dec = self.decoder(conv_dec)
        conv_dec = self.final_mapping(conv_dec)

        return codes, conv_dec, codebook_loss, commitment_loss

    def forward(self, x):
        latents = self.encode(x)
        quantized_latents, decoded, codebook_loss, commitment_loss = self.decode(latents)
        return latents, quantized_latents, decoded, codebook_loss, commitment_loss


class ConvolutionalResidualVQVAE(ConvolutionalVQVAE):
    def __init__(
        self,
        in_channels=1,
        start_dim=128,
        dim_mults=(1, 2, 4),
        latent_channels=8,
        codebook_size=512,
        num_quantizers=2,
    ):
        super().__init__(
            in_channels=in_channels,
            start_dim=start_dim,
            dim_mults=dim_mults,
            latent_channels=latent_channels,
            codebook_size=codebook_size,
        )

        if num_quantizers < 1:
            raise ValueError("num_quantizers must be >= 1.")

        del self.vq
        self.vq_layers = nn.ModuleList(
            [VectorQuantizer(codebook_size=codebook_size, latent_dim=latent_channels) for _ in range(num_quantizers)]
        )

    def quantize(self, z):
        return residual_vector_quantize(z, self.vq_layers)


def save_training_state(checkpoint_dir, completed_steps, grad_iters, best_eval_loss):
    if accelerator.is_main_process:
        state = {
            "completed_steps": int(completed_steps),
            "grad_iters": int(grad_iters),
            "best_eval_loss": float(best_eval_loss),
        }
        with open(os.path.join(checkpoint_dir, "training_state.json"), "w") as f:
            json.dump(state, f, indent=2)

def save_training_state_res(ckpt_dir, completed_steps, grad_iters, best_eval_loss):
    # Remove the 'if rvq_accelerator.is_main_process:' line
    # Just keep the saving logic:
    os.makedirs(ckpt_dir, exist_ok=True)
    state_path = os.path.join(ckpt_dir, "training_state.json")
    with open(state_path, "w") as f:
        json.dump({
            "completed_steps": completed_steps,
            "grad_iters": grad_iters,
            "best_eval_loss": best_eval_loss
        }, f, indent=4)


__all__ = [
    "ResidualBlock",
    "VectorQuantizer",
    "residual_vector_quantize",
    "ConvolutionalVAE",
    "VAELoss",
    "ConvolutionalVQVAE",
    "ConvolutionalResidualVQVAE",
    "npy_loader",
    "get_stats",
    "PairedNPYDataset",
    "save_training_state",
    "ave_training_state_res"
]
