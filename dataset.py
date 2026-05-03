import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset

class TBDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

        # adjust based on your CSV
        self.image_col = 'study_id'
        self.label_col = 'findings'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row[self.image_col])
        image = Image.open(img_path).convert('RGB')

        label_str = row[self.label_col]

        # convert label
        label = 0 if label_str == 'normal' else 1

        if self.transform:
            image = self.transform(image)

        return image, label