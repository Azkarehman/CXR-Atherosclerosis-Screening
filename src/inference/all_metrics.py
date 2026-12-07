
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "9"
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import pydicom
import numpy as np
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision
from transformers import AutoModelForCausalLM, AutoModel
import timm
from tqdm import tqdm
import loralib as lora
from sklearn.metrics import roc_auc_score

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
            self.dataframe['sex'] = self.dataframe['sex'].apply(lambda x: 0 if x == 'F' else (1))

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
                
        # print(label)

        # return image, {'carotid_atherosclerosis': label, 'age': age, 'sex': sex}
        return image, label




import loralib as lora
import torch
import torch.nn as nn
import torchvision
from transformers import AutoModelForCausalLM, AutoModel
import timm

# Freeze and Unfreeze functions
def unfreeze(module):
    for p in module.parameters():
        p.requires_grad = True
        
def freeze(module):
    for p in module.parameters():
        p.requires_grad = False

# Updated load_model_and_classifier
def load_model_and_classifier(model_path, encoder_arch, fmencoder_unfreeze_num, lora_rank=None):
    linear_dim = {
        'rad_dino': 768,
        'chexagent': 1408,
        'dinov2_vits14': 384,
        'dinov2_vitb14': 768,
        'dinov2_vitl14': 1024,
        'dinov2_vitg14': 1536,
        'vit_base_patch16_clip_224.laion2b': 768,
        'vit_large_patch14_clip_224.laion2b': 1024,
        'vit_giant_patch14_clip_224.laion2b': 1408,
        'eva_giant_patch14_clip_224.merged2b': 1408,
        'convnext_large': 1536,
        'convnext_base': 1536,
        'efficientnet-b3': 1536,
    }

    if encoder_arch == 'rad_dino':
        vision_encoder = AutoModel.from_pretrained("microsoft/rad-dino").cuda()
        if lora_rank:
            for _, blk in enumerate(vision_encoder.encoder.layer):
                in_features = blk.attention.attention.query.in_features
                out_features = blk.attention.attention.query.out_features
                blk.attention.attention.query = lora.Linear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, merge_weights=False)
                blk.attention.attention.value = lora.Linear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, merge_weights=False)
        else:
            if fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.layernorm)
                    for i, m in enumerate(reversed(list(vision_encoder.encoder.layer))):
                        if i < fmencoder_unfreeze_num:
                            unfreeze(m)

    elif encoder_arch == 'chexagent':
        model = AutoModelForCausalLM.from_pretrained("StanfordAIMI/CheXagent-8b", torch_dtype=torch.float32, trust_remote_code=True)
        vision_encoder = model.vision_model.cuda()
        if lora_rank:
            for _, blk in enumerate(vision_encoder.encoder.layers):
                in_features = blk.self_attn.qkv.in_features
                out_features = blk.self_attn.qkv.out_features
                blk.self_attn.qkv = lora.MergedLinear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.post_layernorm)
                    for i, m in enumerate(reversed(list(vision_encoder.encoder.layers))):
                        if i < fmencoder_unfreeze_num:
                            unfreeze(m)

    elif 'dinov2' in encoder_arch:  # DINOv2
        assert encoder_arch in ['dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14']
        vision_encoder = torch.hub.load('facebookresearch/dinov2', encoder_arch).cuda()
        if lora_rank:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < fmencoder_unfreeze_num:
                            unfreeze(m)

    elif 'clip' in encoder_arch:
        assert encoder_arch in ['vit_base_patch16_clip_224.laion2b', 'vit_large_patch14_clip_224.laion2b', 'vit_giant_patch14_clip_224.laion2b', 'eva_giant_patch14_clip_224.merged2b']
        vision_encoder = timm.create_model(encoder_arch, pretrained=True, num_classes=0, img_size=224).cuda()
        if lora_rank:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < fmencoder_unfreeze_num:
                            unfreeze(m)

    elif encoder_arch == 'convnext_large':
        vision_encoder = torchvision.models.convnext_large(weights='DEFAULT').cuda()
        vision_encoder.classifier[2] = nn.Identity()
        if fmencoder_unfreeze_num == 0:
            freeze(vision_encoder)

    elif 'vit' in encoder_arch:
        vision_encoder = timm.create_model(encoder_arch, pretrained=True, num_classes=0, img_size=224).cuda()
        if lora_rank:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < fmencoder_unfreeze_num:
                            unfreeze(m)
    
    else:
        raise NotImplementedError(f"Encoder architecture '{encoder_arch}' is not supported.")

    classifier = nn.Linear(linear_dim[encoder_arch], 3).cuda()

    if lora_rank:
        vision_encoder.load_state_dict(
            torch.load(model_path, map_location='cpu'), strict=False
        )
        lora.mark_only_lora_as_trainable(vision_encoder)

    ckpt = torch.load(model_path, map_location='cuda')
    vision_encoder.load_state_dict(ckpt['encoder_state_dict'], strict=False)
    classifier.load_state_dict(ckpt['classifier_state_dict'], strict=False)
    if torch.cuda.is_available():
        vision_encoder = vision_encoder.cuda()
        classifier = classifier.cuda()
        if torch.cuda.device_count() > 1:
            vision_encoder = nn.DataParallel(vision_encoder)
            model = nn.DataParallel(classifier)
    else:
        print('dont try')
        exit()
    return vision_encoder, classifier


def get_test_loader(test_df_path, image_size, batch_size=32):
    test_df = pd.read_csv(test_df_path, low_memory=False)
    test_df = test_df.dropna(subset=['xray_dcm_path'])
    
    test_transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
        MaxNorm(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.3, 0.3, 0.3]),
    ])
    
    test_dataset = ChestXrayDataset(test_df, image_size=image_size, transform=test_transform)
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=8, pin_memory=True)
    
    return test_loader, test_df
@torch.no_grad()
@torch.no_grad()
def inference(test_loader, vision_encoder, classifier):
    vision_encoder.eval()
    classifier.eval()
    
    all_outputs = []
    all_indices = []
    
    for images, indices in tqdm(test_loader):
        images = images.cuda(non_blocking=True)
        with torch.cuda.amp.autocast(True):
            features = vision_encoder(images)
            if isinstance(features, (tuple, list)):
                features = features[0]
            elif hasattr(features, "last_hidden_state"):  
                features = features.last_hidden_state[:, 0, :] 
            outputs = classifier(features).squeeze()
            
        # Ensure outputs are at least 1D
        if outputs.dim() == 0:
            outputs = outputs.unsqueeze(0)
        
        # Apply sigmoid to convert logits to probabilities
        outputs = torch.sigmoid(outputs)

        # Convert to numpy and append
        all_outputs.append(outputs.cpu().numpy())
    
    # Collect the first entry of each output
    first_entries = [output[0] for output in all_outputs]
    return first_entries, 20


from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.utils import resample
import numpy as np

@torch.no_grad()
def calculate_metrics(test_df, predictions):
    # Find optimal threshold using AUC
    threshold = find_optimal_threshold(test_df['carotid_atherosclerosis'], predictions)
    # threshold=0.35
    predictions = np.array(predictions)
    binary_predictions = (predictions > threshold).astype(int)

    # Calculate metrics
    auc = roc_auc_score(test_df['carotid_atherosclerosis'], predictions)
    accuracy = accuracy_score(test_df['carotid_atherosclerosis'], binary_predictions)
    tn, fp, fn, tp = confusion_matrix(test_df['carotid_atherosclerosis'], binary_predictions).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    print(tn, fp, fn, tp)
    print(sensitivity ,specificity, accuracy)

    # Calculate 95% CI using bootstrapping
    def bootstrap_ci(metric_func, labels, preds, n_bootstraps=1000):
        metrics = []
        labels = np.array(labels)  # Ensure labels is a NumPy array
        preds = np.array(preds)  # Ensure preds is a NumPy array
        for _ in range(n_bootstraps):
            resampled_indices = np.random.choice(len(labels), size=len(labels), replace=True)  # Generate resampled indices
            resampled_labels = labels[resampled_indices]  # Resample labels
            resampled_preds = preds[resampled_indices]  # Resample predictions
            metrics.append(metric_func(resampled_labels, resampled_preds))  # Compute the metric
        lower = np.percentile(metrics, 2.5)  # 2.5th percentile for lower CI
        upper = np.percentile(metrics, 97.5)  # 97.5th percentile for upper CI
        return lower, upper

    auc_ci = bootstrap_ci(lambda y, p: roc_auc_score(y, p), test_df['carotid_atherosclerosis'].values, predictions)
    acc_ci = bootstrap_ci(lambda y, p: accuracy_score(y, (p > threshold).astype(int)), test_df['carotid_atherosclerosis'].values, predictions)
    sens_ci = bootstrap_ci(lambda y, p: sensitivity_func(y, p, threshold), test_df['carotid_atherosclerosis'].values, predictions)
    spec_ci = bootstrap_ci(lambda y, p: specificity_func(y, p, threshold), test_df['carotid_atherosclerosis'].values, predictions)

    # Round results to 3 decimals
    return {
        'AUC': (round(auc, 3), (round(auc_ci[0], 3), round(auc_ci[1], 3))),
        'Accuracy': (round(accuracy, 3), (round(acc_ci[0], 3), round(acc_ci[1], 3))),
        'Sensitivity': (round(sensitivity, 3), (round(sens_ci[0], 3), round(sens_ci[1], 3))),
        'Specificity': (round(specificity, 3), (round(spec_ci[0], 3), round(spec_ci[1], 3)))
    }

# Sensitivity function for bootstrapping
def sensitivity_func(y_true, y_pred, threshold):
    binary_predictions = (y_pred > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, binary_predictions).ravel()
    return tp / (tp + fn)

# Specificity function for bootstrapping
def specificity_func(y_true, y_pred, threshold):
    binary_predictions = (y_pred > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, binary_predictions).ravel()
    return tn / (tn + fp)
def find_optimal_threshold(labels, predictions):
    thresholds = np.linspace(0, 1, 101)  # Generate thresholds from 0 to 1
    best_threshold = 0.5  # Default starting threshold
    best_youden_index = -1  # Initialize Youden's Index to a very low value

    for threshold in thresholds:
        # Generate binary predictions based on the threshold
        binary_preds = (predictions > threshold).astype(int)

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(labels, binary_preds).ravel()

        # Calculate sensitivity and specificity
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        # Calculate Youden's Index
        youden_index = sensitivity + specificity - 1

        # Update the best threshold if Youden's Index improves
        if youden_index > best_youden_index:
            best_youden_index = youden_index
            best_threshold = threshold

    return best_threshold



@torch.no_grad()
def main_with_metrics(model_path, encoder_arch, fmencoder_unfreeze_num):
    test_df_path = "<PROJECT_DIR>/test_split_0.csv"

    eeee = model_path.split('/')[-2]  # Extract the second last part of the model path
    output_path = f'incident/results_{eeee}.csv'

    if eeee.endswith('lora'):
        lora_rank = 4
    else:
        lora_rank = None

    image_size = 224
    batch_size = 1
    print("Loading Model ...")
    vision_encoder, classifier = load_model_and_classifier(model_path, encoder_arch, fmencoder_unfreeze_num, lora_rank=lora_rank)

    print("Getting Test Loader ...")
    test_loader, test_df = get_test_loader(test_df_path, image_size, batch_size)

    print("Getting Inference ...")
    predictions, all_indices = inference(test_loader, vision_encoder, classifier)

    print("Inference Done ...")

    test_df['predictions'] = predictions

    print("Calculating Metrics ...")
    metrics = calculate_metrics(test_df, predictions)

    metrics_output_path = f'incident7525/2metrics_{eeee}.txt'
    with open(metrics_output_path, 'w') as file:
        for metric, (value, ci) in metrics.items():
            file.write(f"{metric}: {value} (95% CI: {ci[0]} - {ci[1]})\n")

    print("Metrics Calculated and Saved.")

if __name__ == "__main__":
    import sys
    model_path = sys.argv[1]
    encoder_arch = sys.argv[2]
    fmencoder_unfreeze_num = int(sys.argv[3])
    main_with_metrics(model_path, encoder_arch, fmencoder_unfreeze_num)
