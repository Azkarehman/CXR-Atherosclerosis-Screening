import os
os.environ["CUDA_VISIBLE_DEVICES"] = "9"
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import math
import pandas as pd
import cv2
import pydicom
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from timm.models import create_model
import torchvision.transforms as transforms
from transformers import AutoModel, AutoModelForCausalLM
import argparse
import timm
import loralib as lora
from sklearn.metrics import roc_curve, roc_auc_score

def compute_auc_and_threshold(models, test_loader):
    all_labels = []
    model_preds = {model_name: [] for model_name in models}
    thresholds = {}

    for images, labels in test_loader:
        all_labels.extend(labels.cpu().numpy())

        for model_name, (vision_encoder, classifier, encoder_arch, _) in models.items():
            with torch.no_grad():
                vision_encoder.eval()
                classifier.eval()

                images = images.cuda()
                features = vision_encoder(images)

                if isinstance(features, torch.Tensor):
                    preds = classifier(features).cpu().numpy()
                else:
                    preds = classifier(features.last_hidden_state[:, 0, :]).cpu().numpy()
           
                preds = preds[:, 0]
                
                model_preds[model_name].extend(preds)

    all_labels = np.array(all_labels)

    for model_name, preds in model_preds.items():
        preds = np.array(preds)

        auc_score = roc_auc_score(all_labels, preds)

        fpr, tpr, thresholds_values = roc_curve(all_labels, preds, pos_label=1)

        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds_values[optimal_idx]
        thresholds[model_name] = optimal_threshold

    return thresholds
# =====================FUNCTION FOR TRUE POSITIVE==========================================
# def get_true_positives(models, test_loader, thresholds):
#     true_positive_indices = {model_name: [] for model_name in models}

#     for idx, (images, labels) in enumerate(test_loader):
#         for model_name, (vision_encoder, classifier, encoder_arch, _) in models.items():
#             with torch.no_grad():
#                 vision_encoder.eval()
#                 classifier.eval()

#                 images = images.cuda()
#                 images = images.cuda()
#                 features = vision_encoder(images)

#                 if isinstance(features, torch.Tensor):
#                     preds = classifier(features).cpu().numpy()
#                 else:
#                     preds = classifier(features.last_hidden_state[:, 0, :]).cpu().numpy()
#                 preds = preds[:, 0]
#                 if labels.item() == 1 and preds >= thresholds[model_name]:
#                     true_positive_indices[model_name].append(idx)

#     return true_positive_indices

# =====================FUNCTION FOR TRUE NEGATIVE==========================================
# def get_true_positives(models, test_loader, thresholds):
#     true_positive_indices = {model_name: [] for model_name in models}

#     for idx, (images, labels) in enumerate(test_loader):
#         for model_name, (vision_encoder, classifier, encoder_arch, _) in models.items():
#             with torch.no_grad():
#                 vision_encoder.eval()
#                 classifier.eval()
#                 images = images.cuda()
#                 images = images.cuda()
#                 features = vision_encoder(images)
#                 if isinstance(features, torch.Tensor):
#                     preds = classifier(features).cpu().numpy()
#                 else:
#                     preds = classifier(features.last_hidden_state[:, 0, :]).cpu().numpy()
#                 preds = preds[:, 0]
#                 if labels.item() == 0 and preds <= thresholds[model_name]:
#                     true_positive_indices[model_name].append(idx)
    # return true_positive_indices

def get_true_positives(models, test_loader, thresholds):
    true_positive_indices = {model_name: [] for model_name in models}

    for idx, (images, labels) in enumerate(test_loader):
        for model_name, (_, _, _, _) in models.items():
            if labels.item() == 1 or labels.item() == 0:
                true_positive_indices[model_name].append(idx)
    return true_positive_indices

def freeze(module):
    for p in module.parameters():
        p.requires_grad = False
        
        
def unfreeze(module):
    for p in module.parameters():
        p.requires_grad = True
class MaxNorm(object):
    def __call__(self, x):
        return x / x.max()

class One2Three(object):
    def __call__(self, x):
        return x.repeat(3, 1, 1)

class ChestXrayDataset(Dataset):
    def __init__(self, dataframe, image_size, transform=None):
        self.dataframe = dataframe
        self.transform = transform
        self.image_size = image_size

    def read_dicom(self, file_path):
        dicom = pydicom.dcmread(file_path)
        data = dicom.pixel_array
        rescale_intercept = dicom.RescaleIntercept if 'RescaleIntercept' in dicom else 0
        rescale_slope = dicom.RescaleSlope if 'RescaleSlope' in dicom else 1

        adjusted_data = data * rescale_slope + rescale_intercept
        
        
        
        photometric_interpretation = dicom.PhotometricInterpretation
    
        if photometric_interpretation == 'MONOCHROME1':
            adjusted_data = np.max(adjusted_data) - adjusted_data
        data=adjusted_data 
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
        
        if self.transform:
            image = self.transform(image)
            if image.size(0) != 3 or image.size(1) != self.image_size or image.size(2) != self.image_size:
                raise ValueError(f"Inconsistent image shape: {image.size()}, {row['xray_dcm_path']}")
        return image, label
def get_loaders(batch_size, image_size):

    test_df_path = "<PROJECT_DIR>/test_split_0.csv" 

    test_df = pd.read_csv(test_df_path,low_memory=False)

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
        num_workers=8, pin_memory=True
    )

    return test_loader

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
        last_layer=vision_encoder.encoder.layer[-1].norm1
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
        # last_layer=vision_encoder.encoder.layers[-2].layer_norm1
        last_layer=vision_encoder.encoder.layers[-2].self_attn
        if lora_rank:
            for _, blk in enumerate(vision_encoder.encoder.layers):
                in_features = blk.self_attn.qkv.in_features
                out_features = blk.self_attn.qkv.out_features
                blk.self_attn.qkv = lora.MergedLinear(in_features, out_features, r=lora_rank, lora_alpha=lora_rank, enable_lora=[True, False, True], merge_weights=False)
            unfreeze(vision_encoder.post_layernorm)
            for i, m in enumerate(reversed(list(vision_encoder.encoder.layers))):
                if i < fmencoder_unfreeze_num:
                    unfreeze(m)        
                
        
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
        # print(vision_encoder)
        last_layer=vision_encoder.blocks[-1].norm1
        print(last_layer)
        
        if lora_rank:
            print("lora yess")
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
        # print(vision_encoder.blocks[-1].norm2)                    
        # exit()

    elif 'clip' in encoder_arch:
        assert encoder_arch in ['vit_base_patch16_clip_224.laion2b', 'vit_large_patch14_clip_224.laion2b', 'vit_giant_patch14_clip_224.laion2b', 'eva_giant_patch14_clip_224.merged2b']
        vision_encoder = timm.create_model(encoder_arch, pretrained=True, num_classes=0, img_size=224).cuda()
        last_layer = vision_encoder.blocks[-2].norm1
        
        print(last_layer)
        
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
        last_layer= vision_encoder.blocks[-1][-1]
        if fmencoder_unfreeze_num == 0:
            freeze(vision_encoder)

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
        # vision_encoder.load_state_dict(
        #     torch.load(model_path, map_location='cpu'), strict=False
        # )
        lora.mark_only_lora_as_trainable(vision_encoder)

    ckpt = torch.load(model_path, map_location='cuda')
    vision_encoder.load_state_dict(ckpt['encoder_state_dict'], strict=True)
    classifier.load_state_dict(ckpt['classifier_state_dict'], strict=True)
    if torch.cuda.is_available():
        vision_encoder = vision_encoder.cuda()
        classifier = classifier.cuda()
        if torch.cuda.device_count() > 1:
            vision_encoder = nn.DataParallel(vision_encoder)
            model = nn.DataParallel(classifier) # something wrong here
    else:
        print('dont try')
        exit()
    return vision_encoder, classifier,last_layer
def load_models_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    models = {}
    for idx, row in df.iterrows():
        
        encoder_arch = row['encoder_arch']
        
        path = row['desc']
        print(" loading model ",path)
        model_path = "<PROJECT_DIR>/jw/save_auxiliary7525/" + path + "/ckpt_best.pth.tar"
        print("reading_model ",path)

            
        lora_rank=0
        fmencoder_unfreeze_num=0
        if "lora" in path:
            lora_rank=4
        if 'unfreeze' in path:
            fmencoder_unfreeze_num=1

        vision_encoder, classifier,last_layer = load_model_and_classifier(model_path, encoder_arch, fmencoder_unfreeze_num, lora_rank=lora_rank)

        models[row['desc']] = (vision_encoder, classifier, encoder_arch,last_layer)
    return models


class GradCAM:
    def __init__(self, vision_encoder, classifier, target_layer, reshape_transform=None):
        self.vision_encoder = vision_encoder.eval()
        self.classifier = classifier.eval()
        self.target_layer = target_layer
        self.reshape_transform = reshape_transform if reshape_transform is not None else lambda x: x
        self.register_hook()
        self.activations = None
        self.gradients = None
        
    def register_hook(self):
        def _save_activation(module, input, output):
           
            if isinstance(output, tuple):
                self.activations = self.reshape_transform(output[0].detach().clone())
            else:
                self.activations = self.reshape_transform(output.detach().clone())
        def _save_gradient(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            else:
                output = output
            output.requires_grad_(True) 
            output.retain_grad()
            if isinstance(output, torch.Tensor):
                output.requires_grad_(True) 
                output.retain_grad()
            def _store_grad(output):
                if torch.isnan(output).any() or torch.isinf(output).any():
                    print("Warning: NaNs or Infs detected in original output")
                transformed_output = self.reshape_transform(output.detach().clone())
                if torch.isnan(transformed_output).any() or torch.isinf(transformed_output).any():
                    print("Warning: NaNs or Infs detected in transformed output")
                self.gradients = transformed_output
            output.register_hook(_store_grad)

            
        self.hook_handles = []
        self.hook_handles.append(
            self.target_layer.register_forward_hook(_save_activation)
        )
        self.hook_handles.append(
            self.target_layer.register_forward_hook(_save_gradient)
        )
    
    def release_hook(self):
        for h in self.hook_handles:
            h.remove()
    
    def __del__(self):
        self.release_hook()
    
    @torch.enable_grad()
    def forward(self, images, targets):
        _, _, H, W = images.size()
        self.vision_encoder.eval()
        self.classifier.eval()

        self.vision_encoder.zero_grad()
        self.classifier.zero_grad()

        feat = self.vision_encoder(images)
        if isinstance(feat, torch.Tensor):
            outs = self.classifier(feat)
        else:
            outs = self.classifier(feat.last_hidden_state[:, 0, :])
        outs = outs[:, 0]
        cls_outs = outs
        # cls_outs = torch.sigmoid(cls_outs)

        if targets is None:
            cls_targets = cls_outs.argmax(dim=1)
        else:
            cls_targets = targets

        if cls_targets.dim() == 1:
            cls_targets = cls_targets.unsqueeze(1)

        if torch.isnan(cls_outs).any():
            print("NaNs detected in classifier outputs!")
    
    

        self.vision_encoder.eval()
        self.classifier.eval()
        cls_outs.backward()

        b, k,_,_ = self.gradients.size()
        
        if torch.isnan(self.gradients).any():
            print("NaNs detected in gradients!")
        
        w_k_c = self.gradients.view(b, k, -1).mean(2)
        L = (w_k_c[:, :, None, None] * self.activations).sum(1, keepdims=True)
        print("before relu ",(L.min(), L.max()))
        saliency_maps = F.interpolate(F.relu(L), size=(H, W), mode='bicubic').squeeze(dim=1)
        zero_tensor = torch.zeros_like(saliency_maps)
        print("after relu ",saliency_maps.max())
        # saliency_maps = torch.maximum(saliency_maps, zero_tensor)
        return cls_outs, normalize_map(saliency_maps)
    
    def __call__(self, images, targets=None):
        return self.forward(images, targets)

def normalize_map(saliency_map):
    # # Ensure non-negative values
    saliency_map = saliency_map - saliency_map.min()
    # Scale to the range [0, 1]
    saliency_map = saliency_map / (saliency_map.max() + 1e-6)
    return saliency_map

def vit_transform(tensor):
    N, PP, D = tensor.size()
    H = W = int(math.sqrt(PP - 1))

    
    if H * W != PP - 1:
        print("Dimension mismatch for reshape.")
        return tensor[:, 1:, :]

    ret = tensor[:, 1:, :].reshape(N, H, W, D)
    
    
    return ret.permute((0, 3, 1, 2))


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random

def save_mean_gradcam(models, test_loader, output_dir, true_positive_indices, avg_heatmap_linear, avg_heatmap_uf1, avg_heatmap_lora,archh):
    """
    Save the mean Grad-CAM heatmap overlaid on an example image from true positives.
    """
    example_idx = 1
    for idx, (images, labels) in enumerate(test_loader):
        if idx == example_idx:
            image = images.cuda()
            label = labels.cuda()
            break

    mean = np.array([0.5, 0.5, 0.5])
    std = np.array([0.3, 0.3, 0.3])
    original_image_np = ((image.cpu().numpy().squeeze().transpose(1, 2, 0) * std) + mean) * 255
    original_image_np = original_image_np.astype(np.uint8)

    print(avg_heatmap_lora.shape,'shapess')
    print(avg_heatmap_lora.min(),avg_heatmap_lora.max())
    colored_heatmap_linear = normalize_and_colorize_heatmap(avg_heatmap_linear)
    colored_heatmap_uf1 = normalize_and_colorize_heatmap(avg_heatmap_uf1)
    colored_heatmap_lora = normalize_and_colorize_heatmap(avg_heatmap_lora)

    output_image_linear = overlay_heatmap_on_image(original_image_np, colored_heatmap_linear)
    output_image_uf1 = overlay_heatmap_on_image(original_image_np, colored_heatmap_uf1)
    output_image_lora = overlay_heatmap_on_image(original_image_np, colored_heatmap_lora)

    arch = "_".join(archh.split("_")[:-1])

    plot_and_save_images(output_image_linear, output_image_uf1, output_image_lora, output_dir, arch, original_image_np)
def normalize_and_colorize_heatmap(heatmap):
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.cpu().numpy()
        
        
    heatmap = np.squeeze(heatmap)  
    if len(heatmap.shape) != 2:
        raise ValueError(f"Expected a 2D heatmap, but got shape {heatmap.shape}")

    heatmap = cv2.normalize(heatmap, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    print('before uint8 ', (heatmap.min(),heatmap.max()))
    heatmap = np.uint8(heatmap)

    colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    return colored_heatmap


def overlay_heatmap_on_image(original_image, heatmap, alpha=0.4):
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
    return overlay


def plot_and_save_images(output_image_linear, output_image_uf1, output_image_lora, output_dir, arch, image):
    """
    Save the mean Grad-CAMs for Linear, UF1, and LoRA models overlaid on the original image.
    """
    COUNT='gradcam7525_combinedgt'
    save_path = Path(output_dir) / arch / f'{COUNT}'
    original_path = Path(output_dir) / arch / f'{COUNT}_original'
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.imshow(image, 'gray')
    plt.title('Original Image')
    plt.axis('off')
    plt.savefig(original_path.with_suffix('.png'))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(output_image_linear,cmap='viridis')
    axes[0].set_title('Linear')
    axes[0].axis('off')

    axes[1].imshow(output_image_uf1, cmap='viridis')
    axes[1].set_title('Partial FT')
    axes[1].axis('off')

    axes[2].imshow(output_image_lora,cmap='viridis')
    axes[2].set_title('LoRA')
    axes[2].axis('off')

    plt.savefig(save_path.with_suffix('.png'))
    plt.close(fig)

def save_and_average_gradcam_images(models, test_loader, output_dir, true_positive_indices):
    all_heatmaps_linear = []
    all_heatmaps_uf1 = []
    all_heatmaps_lora = []
    for idx, (images, labels) in enumerate(test_loader):
        image = images.cuda()
        label = labels.cuda()
        for model_name, indices in true_positive_indices.items():
            archh=model_name
            if idx in indices:
                if 'linear' in model_name:
                    vision_encoder, classifier, _, last_layer = models[model_name]
                    grad_cam = GradCAM(vision_encoder, classifier, last_layer, reshape_transform=vit_transform)
                    _, heatmap = grad_cam(image, label)
                    heatmap_np = heatmap.cpu().numpy()

                    if not np.isnan(heatmap_np).any():
                        all_heatmaps_linear.append(heatmap_np)

                elif 'unfreeze1' in model_name:
                    vision_encoder, classifier, _, last_layer = models[model_name]
                    grad_cam = GradCAM(vision_encoder, classifier, last_layer, reshape_transform=vit_transform)
                    _, heatmap = grad_cam(image, label)
                    heatmap_np = heatmap.cpu().numpy()

                    # Check for NaN values
                    if not np.isnan(heatmap_np).any():
                        all_heatmaps_uf1.append(heatmap_np)

                elif 'lora' in model_name:
                    vision_encoder, classifier, _, last_layer = models[model_name]
                    grad_cam = GradCAM(vision_encoder, classifier, last_layer, reshape_transform=vit_transform)
                    
                    _, heatmap = grad_cam(image, label)
                    heatmap_np = heatmap.cpu().numpy()
                    print("i am here printing the lora heatmap values ", np.unique(heatmap_np))

                    # Check for NaN values
                    if not np.isnan(heatmap_np).any():
                        all_heatmaps_lora.append(heatmap_np)
            

    if all_heatmaps_linear:
        avg_heatmap_linear = np.mean(all_heatmaps_linear, axis=0)
    else:
        print("Warning: No valid linear heatmaps were found.")
        avg_heatmap_linear = np.zeros((image.size(2), image.size(3)))

    if all_heatmaps_uf1:
        avg_heatmap_uf1 = np.mean(all_heatmaps_uf1, axis=0)
    else:
        print("Warning: No valid unfreeze1 heatmaps were found.")
        avg_heatmap_uf1 = np.zeros((image.size(2), image.size(3)))

    if all_heatmaps_lora:
        avg_heatmap_lora = np.mean(all_heatmaps_lora, axis=0)
    else:
        print("Warning: No valid lora heatmaps were found.")
        avg_heatmap_lora = np.zeros((image.size(2), image.size(3)))

    save_mean_gradcam(models, test_loader, output_dir, true_positive_indices, avg_heatmap_linear, avg_heatmap_uf1, avg_heatmap_lora,archh)


    
# def save_gradcam_images(models, test_loader, output_dir):
#     images_saved_count = {arch: 0 for arch in set([v[2] for v in models.values()])}
#     for images, labels in test_loader:
#         for image, label in zip(images, labels): 
#             image = image.unsqueeze(0).cuda()
#             label = label.unsqueeze(0).cuda()
#             print(models)
#             for arch in set([v[2] for v in models.values()]):
#                 arch_models = {k: v for k, v in models.items() if v[2] == arch}
#                 linear_model = [k for k in arch_models if 'linear' in k][0]
#                 uf1_model = [k for k in arch_models if 'unfreeze1' in k][0]
#                 lora_model = [k for k in arch_models if 'lora' in k][0]
                
#                 vision_encoder_linear, classifier_linear, _ ,last_layer_linear= models[linear_model]
#                 vision_encoder_uf1, classifier_uf1, _,last_layer_uf1 = models[uf1_model]
#                 vision_encoder_lora, classifier_lora, _ ,last_layer_lora= models[lora_model]
#                 # print(vision_encoder_linear.encoder.layers[-1])
#                 grad_cam_linear = GradCAM(
#                     vision_encoder_linear,
#                     classifier_linear,
#                     last_layer_linear,reshape_transform=vit_transform
               
#                 )
#                 grad_cam_uf1 = GradCAM(
#                     vision_encoder_uf1,
#                     classifier_uf1,
#                     last_layer_uf1,reshape_transform=vit_transform
#                     # vision_encoder_uf1.blocks[-1].norm1,reshape_transform=vit_transform
#                 )
#                 grad_cam_lora = GradCAM(
#                     vision_encoder_lora,
#                     classifier_lora,
#                     last_layer_lora,reshape_transform=vit_transform
                   
#                 )
                
#                 _,heatmap_linear = grad_cam_linear.forward(image, label)
#                 _,heatmap_uf1 = grad_cam_uf1.forward(image, label)
#                 _,heatmap_lora = grad_cam_lora.forward(image,label)
                
#                 mean = np.array([0.5, 0.5, 0.5])
#                 std = np.array([0.3, 0.3, 0.3])
#                 original_image_np = ((image.cpu().numpy().squeeze().transpose(1, 2, 0) * std) + mean)*255
#                 # original_image_np =image.cpu().numpy().squeeze().transpose(1, 2, 0)
                

#                 # print("Original image shape:", original_image_np.max())

#                 original_image_np = original_image_np.astype(np.uint8)
#                 # plt.imshow(256-original_image_np,'gray')
#                 # plt.title('Original Image')
#                 # plt.axis('off')
#                 # plt.savefig("tochk.png")
#                 # print("a....  ", heatmap_linear.shape)
                

#                 colored_heatmap_linear = normalize_and_colorize_heatmap(heatmap_linear)
#                 colored_heatmap_uf1 = normalize_and_colorize_heatmap(heatmap_uf1)
#                 colored_heatmap_lora = normalize_and_colorize_heatmap(heatmap_lora)
#                 # print("b....." ,colored_heatmap_linear.shape)

#                 output_image_linear = overlay_heatmap_on_image(original_image_np, colored_heatmap_linear)
#                 output_image_uf1 = overlay_heatmap_on_image(original_image_np, colored_heatmap_uf1)
#                 output_image_lora = overlay_heatmap_on_image(original_image_np, colored_heatmap_lora)
#                 # print("c....." ,output_image_linear.shape)
                
#                 plot_and_save_images(output_image_linear, output_image_uf1, output_image_lora, output_dir, arch, original_image_np)


import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, required=True, help='Path to the CSV file')
    args = parser.parse_args()

    csv_path = args.csv_path
    print(f"Using CSV file: {csv_path}")

    output_dir = 'gradcam_outputs_aux_7525'
    batch_size = 1
    image_size = 224

    test_loader = get_loaders(batch_size, image_size)
    models = load_models_from_csv(csv_path)
    threshold = compute_auc_and_threshold(models, test_loader)
    true_positive_indices = get_true_positives(models, test_loader, threshold)
    save_and_average_gradcam_images(models, test_loader, output_dir, true_positive_indices)

if __name__ == "__main__":
    main()

