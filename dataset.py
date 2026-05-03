import pandas as pd
import os
import torch
from PIL import Image
from torch.utils.data import Dataset

class TBDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row['study_id'])
        image = Image.open(img_path).convert('RGB')

        # label
        label = row['label']
        
        if 'sex' in row:
            gender_val = row['sex']
        elif 'gender' in row:
            gender_val = row['gender']
        else:
            gender_val = None

        if gender_val is not None:
            if str(gender_val).lower().startswith('m'):
                sex = 1
            else:
                sex = 0
        else:
            sex = 0  # fallback

        # --- Handle age ---
        if 'age' in row:
            age = float(row['age']) / 100.0
        else:
            age = 0.0

        meta = torch.tensor([sex, age], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)

        return image, label, meta