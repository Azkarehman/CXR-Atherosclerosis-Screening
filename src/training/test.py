import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
import numpy as np
import torch
import torch.nn.functional as F
from data import get_loaders
import argparse

parser = argparse.ArgumentParser('Argument for model evaluation')
parser.add_argument('--desc', type=str, default=None)
parser.add_argument('--encoder-arch', type=str, required=True,
                    choices=['rad_dino', 'chexagent', 'convnext_large','convnext_base',
                             'dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14',
                             'vit_base_patch16_clip_224.laion2b', 'vit_large_patch14_clip_224.laion2b', 'vit_giant_patch14_clip_224.laion2b',
                             'eva_giant_patch14_clip_224.merged2b','efficientnet-b3'])
parser.add_argument('--image-size', type=int, default=224)
parser.add_argument('--batch-size', type=int, default=32)
parser.add_argument('--resume', type=str, required=True, help='Path to checkpoint to load from')
parser.add_argument('--save-root', type=str, default='./results')
parser.add_argument('--lora', action='store_true', help='Enable LoRA adaptations')
parser.add_argument('--lora-rank', type=int, default=4, help='Rank for LoRA layers')

def load_model(args):
    from models import set_model  # Import here to avoid errors if not needed earlier
    vision_encoder, classifier, _ = set_model(args)
    
    # If LoRA is enabled, configure the model with the specified rank
    if args.lora:
        # Here, apply LoRA configuration logic
        print(f"Configuring LoRA with rank: {args.lora_rank}")
        # Placeholder for your LoRA configuration logic
        # For example, you might have:
        # vision_encoder = apply_lora(vision_encoder, rank=args.lora_rank)
    
    # Load the model checkpoint
    ckpt = torch.load(args.resume, map_location='cuda')
    vision_encoder.load_state_dict(ckpt['encoder_state_dict'])
    classifier.load_state_dict(ckpt['classifier_state_dict'])
    print(f"Loaded model from {args.resume}")
    return vision_encoder, classifier

@torch.no_grad()
def validate(loader, vision_encoder, classifier):
    vision_encoder.eval()
    classifier.eval()
    
    all_preds = []
    all_targets = []
    
    for images, targets in loader:
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True).float()
        
        outputs = classifier(vision_encoder(images))
        all_preds.extend(outputs.detach().cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        
    auc = roc_auc_score(all_targets, all_preds)
    print(f"Validation AUC: {auc}")
    
    # Calculate accuracy based on optimal threshold
    accuracy, threshold = calculate_accuracy_at_optimal_threshold(all_targets, all_preds)
    print(f"Validation Accuracy at optimal threshold: {accuracy} with threshold: {threshold}")
    
    return auc, accuracy, threshold
import math
def sigmoid(x):
    return 1 / (1 + math.exp(-x))
def calculate_accuracy_at_optimal_threshold(targets, predictions):
    predictions=sigmoid(predictions)
    fpr, tpr, thresholds = roc_curve(targets, predictions)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    binary_preds = (predictions >= optimal_threshold).astype(int)
    accuracy = np.mean(binary_preds == targets)
    
    return accuracy, optimal_threshold

def main():
    args = parser.parse_args()

    _, _, val_loader= get_loaders(args.batch_size, args.image_size)
    vision_encoder, classifier = load_model(args)
    val_auc, val_accuracy, optimal_threshold = validate(val_loader, vision_encoder, classifier)
    
    # Save results to JSON
    results = {
        'Validation AUC': val_auc,
        'Validation Accuracy': val_accuracy,
        'Optimal Threshold': optimal_threshold
    }
    print(results)
    
    results_path =args.encoder_arch+ "evaluation_results.json"
    with results_path.open('w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {results_path}")

if __name__ == '__main__':
    main()
