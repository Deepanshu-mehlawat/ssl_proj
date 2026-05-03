import os
import torch
import pandas as pd
import joblib
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from utils import get_transforms, split_df, extract_features

from dataset import TBDataset

DEVICE = "cuda"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\shenzhen_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\images\images"

df = pd.read_csv(CSV)
df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

train_df, val_df, test_df = split_df(df)

train_tf, test_tf = get_transforms()

train_loader = DataLoader(TBDataset(train_df, IMG_DIR, test_tf), batch_size=32, num_workers=0)
test_loader  = DataLoader(TBDataset(test_df, IMG_DIR, test_tf), batch_size=32, num_workers=0)

models = {}

# 🔹 SimCLR
import torchvision
simclr = torchvision.models.resnet18()
simclr.fc = torch.nn.Identity()
simclr.load_state_dict(torch.load("simclr_backbone.pth"))
models['simclr'] = simclr.to(DEVICE)

# 🔹 MoCo (placeholder = same backbone)
moco = torchvision.models.resnet18(weights="IMAGENET1K_V1")
moco.fc = torch.nn.Identity()
models['moco'] = moco.to(DEVICE)

# 🔹 DINOv2
dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
models['dino'] = dino.to(DEVICE)

for name, model in models.items():
    print(f"Training classifier for {name}")

    X_train, y_train = extract_features(model, train_loader, DEVICE)
    X_test, y_test   = extract_features(model, test_loader, DEVICE)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    os.makedirs(f"{OUT_DIR}/{name}", exist_ok=True)

    joblib.dump(clf, f"{OUT_DIR}/{name}/clf.pkl")
    joblib.dump(scaler, f"{OUT_DIR}/{name}/scaler.pkl")

print("All models trained.")