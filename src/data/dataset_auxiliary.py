import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tfms
from PIL import Image
import pydicom
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

class MaxNorm(object):
    def __call__(self, x):
        return x / x.max()

class ChestXrayDataset(Dataset):
    def __init__(self, dataframe, image_size, scaler=None, transform=None):
        self.dataframe = dataframe
        self.transform = transform
        self.image_size = image_size
        self.scaler = scaler

        if 'sex' in self.dataframe.columns:
            self.dataframe['sex'] = self.dataframe['sex'].apply(lambda x: 0 if x == 'F' else (1 if x == 'M' else x))

        if self.scaler is not None and 'stdy_age' in self.dataframe.columns:
            if not hasattr(self.scaler, 'mean_'):  # If scaler is not fitted
                self.dataframe['stdy_age'] = self.scaler.fit_transform(self.dataframe[['stdy_age']])
            else:
                self.dataframe['stdy_age'] = self.scaler.transform(self.dataframe[['stdy_age']])

    def read_dicom(self, file_path):
        dicom = pydicom.dcmread(file_path)
        data = dicom.pixel_array

        rescale_intercept = dicom.RescaleIntercept if 'RescaleIntercept' in dicom else 0
        rescale_slope = dicom.RescaleSlope if 'RescaleSlope' in dicom else 1

        adjusted_data = data * rescale_slope + rescale_intercept
        
        photometric_interpretation = dicom.PhotometricInterpretation

        if photometric_interpretation == 'MONOCHROME1':
            adjusted_data = np.max(adjusted_data) - adjusted_data

        data = adjusted_data
        maxx = data.max()
        minn = data.min()
        data = np.where(data > 0.95 * maxx, 0.95 * maxx, data)
        data = np.where(data < 0.05 * minn, 0.05 * minn, data)
        data = (data - np.min(data)) / (np.max(data) - np.min(data))

        image = Image.fromarray((data * 255).astype(np.uint8))

        image = image.resize((self.image_size, self.image_size))

        if image.mode != 'L':
            image = image.convert("L")

        image = np.array(image)
        image = np.stack([image] * 3, axis=-1)
        return Image.fromarray(image)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image = self.read_dicom(row['xray_dcm_path'])
        label = torch.tensor(row['carotid_atherosclerosis'], dtype=torch.float)

        # Age normalized, but sex and carotid_atherosclerosis remain as is
        age = torch.tensor(row['stdy_age'], dtype=torch.float)
        sex = torch.tensor(row['sex'], dtype=torch.float)

        if self.transform:
            image = self.transform(image)
            if image.size(0) != 3 or image.size(1) != self.image_size or image.size(2) != self.image_size:
                raise ValueError(f"Inconsistent image shape: {image.size()}, {row['xray_dcm_path']}")

        return image, {'carotid_atherosclerosis': label, 'age': age, 'sex': sex}



def get_loaders(batch_size, image_size=448, train_subsampling=1.0):
    # Define transforms for train and validation
    train_transform = tfms.Compose([
        tfms.RandomResizedCrop(image_size, interpolation=tfms.InterpolationMode.NEAREST),
        tfms.RandomRotation(45),
        tfms.ToTensor(),
        MaxNorm(),
        tfms.RandomErasing(0.4, scale=(0.02, 0.2)),
        tfms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.3, 0.3, 0.3]),
        tfms.RandomErasing(p=0.25),
    ])
    
    valid_transform = tfms.Compose([
        tfms.Resize(image_size, interpolation=tfms.InterpolationMode.NEAREST),
        tfms.ToTensor(),
        MaxNorm(),
        tfms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.3, 0.3, 0.3]),
    ])

    df = pd.read_csv("../train_split_0.csv", low_memory=False)
    df = df.dropna(subset=['xray_dcm_path'])

    train_df = df.sample(frac=0.8, random_state=20)
    val_df = df.drop(train_df.index)

    scaler = StandardScaler()

    train_dataset = ChestXrayDataset(train_df, image_size=image_size, scaler=scaler, transform=train_transform)
    val_dataset = ChestXrayDataset(val_df, image_size=image_size, scaler=scaler, transform=valid_transform)

    joblib.dump(scaler, 'scaler.pkl')

    test_df = pd.read_csv("../test_split_0.csv", low_memory=False)
    test_dataset = ChestXrayDataset(test_df, image_size=image_size, scaler=scaler, transform=valid_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=8, pin_memory=True)

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=8, pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=8, pin_memory=True, 
    )

    return train_loader, val_loader, test_loader

def load_scaler(filepath='scaler.pkl'):
    return joblib.load(filepath)

# Example usage:
# if __name__ == "__main__":
#     train_loader, val_loader, test_loader = get_loaders(batch_size=32, image_size=448)
#     for images, labels, ages, sexes in train_loader:
#         print(images.shape, labels.shape, ages.shape, sexes.shape)
#         break
