import torch
import torchvision
from torch.utils.data import DataLoader
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead
import pandas as pd

from dataset import TBDataset
from utils import get_transforms

DEVICE = "cuda"

# paths
CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\shenzhen_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\images\images"

# -----------------------------
# Load dataframe properly ✅
# -----------------------------
df = pd.read_csv(CSV)

# create label column (needed even if unused here)
df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

# -----------------------------
# SimCLR augmentations (2 views)
# -----------------------------
import torchvision.transforms as T

simclr_transform = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.GaussianBlur(3),
    T.ToTensor()
])

# dataset
dataset = TBDataset(df, IMG_DIR, transform=simclr_transform)

# IMPORTANT: num_workers=0 for Windows stability
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

# -----------------------------
# Model
# -----------------------------
backbone = torchvision.models.resnet18(weights="IMAGENET1K_V1")
backbone.fc = torch.nn.Identity()

projection_head = SimCLRProjectionHead(512, 512, 128)

model = torch.nn.Sequential(backbone, projection_head).to(DEVICE)

criterion = NTXentLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -----------------------------
# Training loop
# -----------------------------
def train():
    model.train()

    for epoch in range(10):
        total_loss = 0

        for x, _, _ in loader:  # ignore label + metadata
            x = x.to(DEVICE)

            # create 2 augmented views
            x1 = x
            x2 = torch.flip(x, dims=[-1])  # simple view

            z1 = model(x1)
            z2 = model(x2)

            loss = criterion(z1, z2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch}: {total_loss / len(loader):.4f}")

    torch.save(backbone.state_dict(), "simclr_backbone.pth")
    print("SimCLR backbone saved.")

# -----------------------------
if __name__ == "__main__":
    train()