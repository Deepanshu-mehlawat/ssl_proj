import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pandas as pd

from dataset import TBDataset
from utils import get_transforms, split_df

DEVICE = "cuda"

CSV = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\shenzhen_metadata.csv"
IMG_DIR = r"C:\Users\deepa\Desktop\data\tuberculosis-chest-xrays-shenzhen\images\images"

df = pd.read_csv(CSV)
train_df, val_df, test_df = split_df(df)

train_tf, test_tf = get_transforms()

train_ds = TBDataset(train_df, IMG_DIR, transform=test_tf)
val_ds   = TBDataset(val_df, IMG_DIR, transform=test_tf)
test_ds  = TBDataset(test_df, IMG_DIR, transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)

# load backbone
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(DEVICE)
model.eval()

def extract_features(model, loader, device):
    features, labels = [], []

    model.eval()
    with torch.no_grad():
        for x, y, meta in loader:
            x = x.to(device)

            f = model(x).cpu()

            meta = torch.tensor(meta).float()
            combined = torch.cat([f, meta], dim=1)

            features.append(combined)
            labels.append(y)

    return torch.cat(features).numpy(), torch.cat(labels).numpy()

X_train, y_train = extract(train_loader)
X_test, y_test = extract(test_loader)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)

print("Shenzhen Test Accuracy:", accuracy_score(y_test, preds))

# save classifier
import joblib
joblib.dump(clf, "classifier.pkl")