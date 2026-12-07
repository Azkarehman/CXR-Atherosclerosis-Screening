import pandas as pd, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as tfms
from PIL import Image
import pydicom

class MaxNorm:  # normalize to max 1
    def __call__(self, x): return x / x.max()

class ChestXraySurvivalDataset(Dataset):
    def __init__(self, df, image_size, time_bin_cols, event_cols, transform=None):
        self.df, self.size, self.tbin, self.ev, self.tf = df, image_size, time_bin_cols, event_cols, transform

    def read_dicom(self, path):
        dcm = pydicom.dcmread(path)
        px = dcm.pixel_array * getattr(dcm, 'RescaleSlope', 1) + getattr(dcm, 'RescaleIntercept', 0)
        if dcm.PhotometricInterpretation == 'MONOCHROME1': px = px.max() - px
        px = np.clip(px, 0.05 * px.min(), 0.95 * px.max())
        px = (px - px.min()) / (px.max() - px.min())
        img = Image.fromarray((px * 255).astype(np.uint8)).resize((self.size, self.size)).convert('L')
        return Image.fromarray(np.stack([np.array(img)] * 3, axis=-1))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.read_dicom(row['xray_dcm_path'])
        if self.tf: img = self.tf(img)
        time_bins = torch.tensor(row[self.tbin].astype(float).values, dtype=torch.float)
        events = torch.tensor(row[self.ev].astype(float).values, dtype=torch.float)
        return img, torch.cat([time_bins, events], dim=0)

    def __len__(self): return len(self.df)

def get_train_tf(size): return tfms.Compose([
    tfms.RandomResizedCrop(size), tfms.RandomRotation(10),
    tfms.RandomHorizontalFlip(), tfms.ToTensor(), MaxNorm(),
    tfms.Normalize([0.5]*3, [0.3]*3), tfms.RandomErasing(p=0.25)
])
def get_valid_tf(size): return tfms.Compose([
    tfms.Resize((size, size)), tfms.ToTensor(), MaxNorm(),
    tfms.Normalize([0.5]*3, [0.3]*3)
])

def create_event_balanced_loaders(train_df, valid_df, time_bin_cols, event_cols,
                                  image_size=448, batch_size=32, num_event1=2, num_event2=2, beta=0.4):
    from dataset import MultiEventBatchDataLoader  # Your existing custom loader

    def make(ds, tf, val): return ChestXraySurvivalDataset(ds, image_size, time_bin_cols, event_cols, tf, val)

    # Split train
    d1 = make(train_df[train_df['event'] == 1], get_train_tf(image_size), False)
    d2 = make(train_df[train_df['event2'] == 1], get_train_tf(image_size), False)
    d0 = make(train_df[(train_df['event'] == 0) & (train_df['event2'] == 0)], get_train_tf(image_size), False)

    # Split val
    v1 = make(valid_df[valid_df['event'] == 1], get_valid_tf(image_size), True)
    v2 = make(valid_df[(valid_df['event'] == 0) & (valid_df['event2'] == 1)], get_valid_tf(image_size), True)
    v0 = make(valid_df[(valid_df['event'] == 0) & (valid_df['event2'] == 0)], get_valid_tf(image_size), True)

    train_loader = DataLoader(
        MultiEventBatchDataLoader(d1, d2, d0, batch_size, num_event1, num_event2, 8, beta),
        batch_size=None, num_workers=4)

    valid_loader = DataLoader(
        MultiEventBatchDataLoader(v1, v2, v0, batch_size, num_event1, num_event2, 8, None),
        batch_size=None, num_workers=)

    return train_loader, valid_loader


# train_loader, valid_loader = create_event_balanced_loaders(
#     train_df=train_df,
#     valid_df=valid_df,
#     time_bin_cols=["time_bin1", "time_bin2"],
#     event_cols=["event", "event2"],
#     image_size=448,
#     batch_size=32
# )


# START
# │
# ├── Load `train_df` and `valid_df`  (each row = 1 patient)
# │
# ├── For both train & valid:
# │   ├── Split into:
# │   │   ├── event1 samples (event == 1)
# │   │   ├── event2 samples (event == 0 & event2 == 1)
# │   │   └── non-event samples (event == 0 & event2 == 0)
# │   │
# │   └── For each split:
# │       ├── Wrap in ChestXraySurvivalDataset
# │       │   ├── .__getitem__() does:
# │       │   │   ├── Reads DICOM at xray_dcm_path
# │       │   │   ├── Applies rescaling & normalization
# │       │   │   ├── Converts to 3-channel image
# │       │   │   ├── Applies transform (e.g., flip, crop)
# │       │   │   └── Returns: (image_tensor, [time_bins + event_flags])
# │       │   └── Dataset ready
# │
# ├── Create MultiEventBatchDataLoader
# │   ├── Each batch pulls:
# │   │   ├── `num_event1` samples from event1_dataset
# │   │   ├── `num_event2` samples from event2_dataset
# │   │   └── Remaining from non_event_dataset
# │   ├── Applies mixup if `beta` is set
# │   └── Returns batch: (X, y_tensor)
# │
# ├── Wrap each MultiEventBatchDataLoader in a PyTorch DataLoader
# │
# └── Return: train_loader, valid_loader


# Group the data by event type

# Load + normalize DICOMs on-the-fly

# Apply data augmentations

# Ensure each batch is balanced across events

# Support mixup

# Return DataLoaders ready for DeepHit