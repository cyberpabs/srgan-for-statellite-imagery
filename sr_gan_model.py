import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import random
import time
import os
import rasterio
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class WorldStratDataset(Dataset):
	def __init__(self, hr_dir, lr_dir, lr_size=160, scale=4, timestep=1):
		self.hr_dir = Path(hr_dir)
		self.lr_dir = Path(lr_dir)
		self.lr_size = lr_size
		self.hr_size = lr_size * scale
		self.timestep = timestep

		lr_locations = {p.parent.parent.name: p.parent
						for p in self.lr_dir.rglob(f"*-{timestep}-L2A_data.tiff")}
		hr_locations = {p.parent.parent.parent.parent.name: p
						for p in self.hr_dir.rglob("IMG_SPOT6_MS_*.JP2")}

		common = set(lr_locations.keys()) & set(hr_locations.keys())
		print(f"Using {len(common)} matched LR↔HR pairs")

		self.pairs = [(lr_locations[loc] / f"{loc}-{timestep}-L2A_data.tiff",
					   hr_locations[loc])
					  for loc in sorted(common)]

	def read_lr(self, path):
		with rasterio.open(path) as src:
			rgb = src.read([4, 3, 2])  # Sentinel-2: Band4=Red, Band3=Green, Band2=Blue
			rgb = np.clip(rgb, 0, 1)
			p2, p98 = np.percentile(rgb, (2, 98))
			rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
		return rgb

	def read_hr(self, path):
		with rasterio.open(path) as src:
			# SPOT6 actual order: Band1=Red, Band2=Green, Band3=Blue, Band4=NIR
			rgb = src.read([1, 2, 3])  # R, G, B
			rgb = rgb.astype(np.float32) / 65535.0
			p2, p98 = np.percentile(rgb, (2, 98))
			rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
		return rgb

	def to_tensor(self, img_chw, size):
		pil = Image.fromarray((np.transpose(img_chw, (1, 2, 0)) * 255).astype(np.uint8))
		pil = pil.resize((size, size), Image.BICUBIC)
		t = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255.0
		return t * 2 - 1

	def __len__(self):
		return len(self.pairs)

	def __getitem__(self, idx):
		lr_path, hr_path = self.pairs[idx]
		lr = self.to_tensor(self.read_lr(lr_path), self.lr_size)
		hr = self.to_tensor(self.read_hr(hr_path), self.hr_size)
		return lr, hr

def denorm(t):
	return ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy()

# ── Patch-based Dataset wrapper ────────────────────────────
class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, hr_patch=128, scale=4):
        self.ds = base_dataset
        self.hr_patch = hr_patch
        self.lr_patch = hr_patch // scale

    def __len__(self):
        return len(self.ds) * 8  # 8 random patches per image

    def __getitem__(self, idx):
        lr, hr = self.ds[idx % len(self.ds)]
        # Random crop aligned between LR and HR
        lh, lw = lr.shape[1], lr.shape[2]
        lx = random.randint(0, lh - self.lr_patch)
        ly = random.randint(0, lw - self.lr_patch)
        hx, hy = lx * 4, ly * 4

        lr_patch = lr[:, lx:lx+self.lr_patch, ly:ly+self.lr_patch]
        hr_patch = hr[:, hx:hx+self.hr_patch, hy:hy+self.hr_patch]
        return lr_patch, hr_patch

# ── Models (same as before) ────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.PReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch),
        )
    def forward(self, x): return x + self.block(x)

class Generator(nn.Module):
    def __init__(self, scale=4, n_res=16):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(3, 64, 9, padding=4), nn.PReLU())
        self.body = nn.Sequential(*[ResidualBlock(64) for _ in range(n_res)])
        self.mid  = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64))
        self.up   = nn.Sequential(
            nn.Conv2d(64, 256, 3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
            nn.Conv2d(64, 256, 3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
        )
        self.tail = nn.Conv2d(64, 3, 9, padding=4)
    def forward(self, x):
        h = self.head(x)
        return torch.tanh(self.tail(self.up(self.mid(self.body(h)) + h)))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o, s): return [nn.Conv2d(i,o,3,s,1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2,True)]
        self.model = nn.Sequential(
            nn.Conv2d(3,64,3,1,1), nn.LeakyReLU(0.2,True),
            *blk(64,64,2), *blk(64,128,1), *blk(128,128,2),
            *blk(128,256,1), *blk(256,256,2), *blk(256,512,1), *blk(512,512,2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(512,1024), nn.LeakyReLU(0.2,True),
            nn.Linear(1024,1), nn.Sigmoid()
        )
    def forward(self, x): return self.model(x)

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features)[:36]).eval()
        for p in self.parameters(): p.requires_grad = False
    def forward(self, sr, hr):
        return nn.functional.mse_loss(self.features(sr), self.features(hr))

# ── Setup ──────────────────────────────────────────────────
device = torch.device("cuda" if torch.backends.cuda.is_built() else "cpu")
print(f"Device: {device}")

G = Generator().to(device)
D = Discriminator().to(device)
P = PerceptualLoss().to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.9, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.9, 0.999))
bce   = nn.BCELoss()
mse   = nn.MSELoss()

# ── Resume from checkpoint if available ───────────────────
START_EPOCH = 0
CHECKPOINT  = "checkpoint_latest.pt"

if os.path.exists(CHECKPOINT):
    ck = torch.load(CHECKPOINT, map_location=device)
    G.load_state_dict(ck["G"])
    D.load_state_dict(ck["D"])
    opt_G.load_state_dict(ck["opt_G"])
    opt_D.load_state_dict(ck["opt_D"])
    START_EPOCH = ck["epoch"] + 1
    print(f"Resumed from epoch {START_EPOCH}")
else:
    print("Starting fresh")

# ── Patch DataLoader ───────────────────────────────────────
dataset = WorldStratDataset("./worldstrat/hr", "./worldstrat/lr")
patch_ds = PatchDataset(dataset, hr_patch=128, scale=4)
loader   = DataLoader(patch_ds, batch_size=16, shuffle=True, num_workers=0)
print(f"Patches per epoch: {len(patch_ds)} | Batches: {len(loader)}")

# ── Training loop ──────────────────────────────────────────
WARMUP_EPOCHS = 10
TOTAL_EPOCHS  = 50

for epoch in range(START_EPOCH, TOTAL_EPOCHS):
    G.train(); D.train()
    d_losses, g_losses = [], []
    t0 = time.time()

    for lr_p, hr_p in loader:
        lr_p, hr_p = lr_p.to(device), hr_p.to(device)
        real = torch.ones(lr_p.size(0), 1, device=device)
        fake = torch.zeros(lr_p.size(0), 1, device=device)

        if epoch < WARMUP_EPOCHS:
            # Phase 1: pixel loss only
            sr = G(lr_p)
            loss_G = mse(sr, hr_p)
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()
            g_losses.append(loss_G.item())
        else:
            # Phase 2: full SRGAN
            sr = G(lr_p).detach()
            loss_D = bce(D(hr_p), real) + bce(D(sr), fake)
            opt_D.zero_grad(); loss_D.backward(); opt_D.step()

            sr = G(lr_p)
            loss_G = (1e-3 * bce(D(sr), real) +
                      0.006 * P(sr, hr_p) +
                      mse(sr, hr_p))
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()

            d_losses.append(loss_D.item())
            g_losses.append(loss_G.item())

    elapsed = (time.time() - t0) / 60
    phase = "warmup" if epoch < WARMUP_EPOCHS else "SRGAN"
    d_str = f"D: {sum(d_losses)/max(len(d_losses),1):.4f} | " if d_losses else ""
    print(f"[{phase}] Epoch {epoch+1:02d}/{TOTAL_EPOCHS} | {d_str}G: {sum(g_losses)/len(g_losses):.4f} | {elapsed:.1f} min")

    # Save checkpoint every epoch (safe against reboots)
    torch.save({
        "epoch":  epoch,
        "G":      G.state_dict(),
        "D":      D.state_dict(),
        "opt_G":  opt_G.state_dict(),
        "opt_D":  opt_D.state_dict(),
    }, CHECKPOINT)

    # Extra named checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save(G.state_dict(), f"generator_epoch{epoch+1}.pt")
        print(f"  └─ saved generator_epoch{epoch+1}.pt")

print("Done!")