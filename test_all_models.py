import os
import torch
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from utils import get_transforms, split_df, extract_features

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from dataset import TBDataset

DEVICE = "cuda"
OUT_DIR = "outputs"

CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-montgomery\montgomery_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-montgomery\images\images"

df = pd.read_csv(CSV)
df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

_, test_tf = get_transforms()
loader = DataLoader(TBDataset(df, IMG_DIR, test_tf), batch_size=32, num_workers=0)

def extract(model):
    feats, labels = [], []

    with torch.no_grad():
        for x, y, meta in loader:
            x = x.to(DEVICE)
            f = model(x).cpu()

            meta = torch.tensor(meta).float()
            combined = torch.cat([f, meta], dim=1)

            feats.append(combined)
            labels.append(y)

    return torch.cat(feats).numpy(), torch.cat(labels).numpy()
import torchvision

models = {}

# ✅ SimCLR
simclr = torchvision.models.resnet18()
simclr.fc = torch.nn.Identity()
simclr.load_state_dict(torch.load("simclr_backbone.pth"))
models["simclr"] = simclr

# ✅ MoCo (using ImageNet ResNet as baseline)
moco = torchvision.models.resnet18(weights="IMAGENET1K_V1")
moco.fc = torch.nn.Identity()
models["moco"] = moco

# ✅ DINOv2
dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
models["dino"] = dino

for name, model in models.items():
    model = model.to(DEVICE).eval()

    clf = joblib.load(f"{OUT_DIR}/{name}/clf.pkl")
    scaler = joblib.load(f"{OUT_DIR}/{name}/scaler.pkl")

    X, y = extract(model)

    X = scaler.transform(X)
    preds = clf.predict(X)

    report = classification_report(y, preds, output_dict=True)
    auc = roc_auc_score(y, clf.predict_proba(X)[:,1])

    os.makedirs(f"{OUT_DIR}/{name}", exist_ok=True)

    # save metrics
    import json
    with open(f"{OUT_DIR}/{name}/metrics.json", "w") as f:
        json.dump({"report": report, "auc": auc}, f, indent=4)

    # confusion matrix
    cm = confusion_matrix(y, preds)
    sns.heatmap(cm, annot=True)
    plt.savefig(f"{OUT_DIR}/{name}/confusion_matrix.png")
    plt.close()

print("Testing complete.")