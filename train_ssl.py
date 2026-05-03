import torch
import torchvision
from torch.utils.data import DataLoader
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead
from dataset import TBDataset
from utils import get_transforms
import pandas as pd

DEVICE = "cuda"

# paths
CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\shenzhen_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\images\images"

train_tf, _ = get_transforms()

dataset = TBDataset(CSV, IMG_DIR, transform=train_tf)
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

# model
backbone = torchvision.models.resnet18(weights="IMAGENET1K_V1")
backbone.fc = torch.nn.Identity()

projection_head = SimCLRProjectionHead(512, 512, 128)

model = torch.nn.Sequential(backbone, projection_head).to(DEVICE)

criterion = NTXentLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train():
    model.train()

    for epoch in range(10):
        total_loss = 0

        for x, _ in loader:
            x = x.to(DEVICE)

            x1 = x
            x2 = x.flip(-1)  # simple second view

            z1 = model(x1)
            z2 = model(x2)

            loss = criterion(z1, z2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch}: {total_loss/len(loader)}")

    torch.save(backbone.state_dict(), "simclr_backbone.pth")

if __name__ == "__main__":
    train()