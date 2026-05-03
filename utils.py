import torchvision.transforms as T
from sklearn.model_selection import train_test_split
import torch

def get_transforms():
    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.4,0.4,0.4,0.1),
        T.ToTensor()
    ])

    test_tf = T.Compose([
        T.Resize((224,224)),
        T.ToTensor()
    ])

    return train_tf, test_tf


def split_df(df):
    df = df.copy()
    df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

    return train_df, val_df, test_df


# ✅ ADD THIS HERE
def extract_features(model, loader, device):
    features, labels = [], []

    model.eval()
    with torch.no_grad():
        for x, y, meta in loader:
            x = x.to(device)

            f = model(x).cpu()

            # ✅ FIX: handle metadata safely
            if isinstance(meta, list):
                meta = torch.tensor(meta, dtype=torch.float32)
            elif isinstance(meta, torch.Tensor):
                meta = meta.float()
            else:
                meta = torch.tensor(meta, dtype=torch.float32)

            meta = meta.view(meta.size(0), -1)  # ensure [batch, features]

            combined = torch.cat([f, meta], dim=1)

            features.append(combined)
            labels.append(y)

    return torch.cat(features).numpy(), torch.cat(labels).numpy()