import torch
from torch.utils.data import DataLoader
import joblib
from sklearn.metrics import accuracy_score

from dataset import TBDataset
from utils import get_transforms

DEVICE = "cuda"

CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-montgomery\montgomery_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-montgomery\images\images"

_, test_tf = get_transforms()

import pandas as pd

df = pd.read_csv(CSV)

# convert label like before
df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

dataset = TBDataset(df, IMG_DIR, transform=test_tf)
loader = DataLoader(dataset, batch_size=32)

# load backbone
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(DEVICE)
model.eval()

clf = joblib.load("classifier.pkl")

def extract(loader):
    feats, labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            f = model(x)

            feats.append(f.cpu())
            labels.append(y)

    return torch.cat(feats).numpy(), torch.cat(labels).numpy()

X_test, y_test = extract(loader)

preds = clf.predict(X_test)

print("Montgomery Accuracy:", accuracy_score(y_test, preds))