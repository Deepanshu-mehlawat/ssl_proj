import torchvision.transforms as T
from sklearn.model_selection import train_test_split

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
    # convert findings → numeric label
    df = df.copy()
    df['label'] = df['findings'].apply(lambda x: 0 if x == 'normal' else 1)

    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df['label'], random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42
    )

    return train_df, val_df, test_df