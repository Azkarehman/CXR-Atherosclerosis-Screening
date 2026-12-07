
import argparse

import os

parser = argparse.ArgumentParser('argument for training')
parser.add_argument('--gpu-id', type=str, default="0") 
args, unknown = parser.parse_known_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id



import sys
import time
import math
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, auc
import statsmodels.stats.proportion as smp
import statsmodels.api as sm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, AutoModel
import timm
import open_clip
import loralib as lora
from sklearn.metrics import roc_auc_score, roc_curve
import wandb
import matplotlib.pyplot as plt

from tqdm import tqdm
from models_auxiliaryOutput import set_model
import os
from data_auxiliaryOutput import get_loaders
from mixup_auxi import mixup_data, mixup_criterion
import joblib
# parser = argparse.ArgumentParser('argument for training')
parser.add_argument('--desc', type=str, default=None)
parser.add_argument('--encoder-arch', type=str, 
                    choices=['rad_dino', 'chexagent', 'convnext_large','convnext_base',
                             'dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14', 
                             'vit_base_patch16_clip_224.laion2b', 'vit_large_patch14_clip_224.laion2b', 'vit_giant_patch14_clip_224.laion2b',
                             'eva_giant_patch14_clip_224.merged2b','efficientnet-b3']
                   )
parser.add_argument('--fmencoder-unfreeze-num', type=int, default=0)
parser.add_argument('--save-root', type=str, default='./saves_split')
parser.add_argument('--extra-targets', action='store_true', default=False)
parser.add_argument('--epochs', type=int, default=150)
parser.add_argument('--optim-kind', type=str, default='Adam',
                    choices=['SGD', 'RMSProp', 'Adam', 'AdamW'])
parser.add_argument('--label-smoothing', type=float, default=0.)
parser.add_argument('--learning-rate', type=float, default=1e-3)
parser.add_argument('--lr-decay-rate', type=float, default=0.1)
parser.add_argument('--lr-decay-epochs', nargs='+', type=int, default=[60, 90])
parser.add_argument('--weight-decay', type=float, default=1e-6)
parser.add_argument('--print-freq', type=int, default=10)
parser.add_argument('--image-size', type=int, default=224)
parser.add_argument('--batch-size', type=int, default=32)
parser.add_argument('--cosine', action='store_true', default=False)
parser.add_argument('--warm', action='store_true', default=True)
parser.add_argument('--warm-epochs', type=int, default=5)
parser.add_argument('--train-subsampling', type=float, default=1.0)
parser.add_argument('--mixup', action='store_false', default=True)
parser.add_argument('--mixup-alpha', type=float, default=0.5)
parser.add_argument('--wandb', action='store_true', default=True)
parser.add_argument('--resume', type=str, default=None, help='path to checkpoint to resume from')
parser.add_argument('--wandb-project', type=str, default='Atherosclerosis_auxiliary')
parser.add_argument('--debug', action='store_true', default=False)
parser.add_argument('--lora', action='store_true', default=False)
parser.add_argument('--lora-rank', type=int, default=4)


import random

def fix_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False    

@torch.no_grad()
def calc_accuracy_with_threshold(output, target, threshold):
    """
    Calculate accuracy based on a given threshold.
    Predictions are clipped to 0 or 1 based on the threshold.
    """
    bsz = target.shape[0]
    preds = (output >= threshold).astype(float) 
    acc = 100 * (preds == target).sum() / bsz
    return acc.item()


def get_optimal_threshold(preds, targets):
    preds = np.nan_to_num(preds, nan=0.5)
    fpr, tpr, thresholds = roc_curve(targets, preds, pos_label=1)
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_idx]
    return optimal_threshold


def unfreeze(module):
    for p in module.parameters():
        p.requires_grad = True


def freeze(module):
    for p in module.parameters():
        p.requires_grad = False



def set_optimizer(vision_encoder, classifier, args):
    encoder_params = [p for p in vision_encoder.parameters() if p.requires_grad]
    classifier_params = list(classifier.parameters())
    params = encoder_params + classifier_params
    if args.optim_kind == 'SGD':
        optimizer = optim.SGD(params, lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optim_kind == 'RMSProp':
        optimizer = optim.RMSProp(params, lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optim_kind == 'Adam':
        optimizer = optim.Adam(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optim_kind == 'AdamW':
        optimizer = optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    return optimizer
@torch.no_grad()
def calc_AUROC(preds, targets):
    preds = torch.sigmoid(torch.tensor(preds)).numpy()
    try:
        score = roc_auc_score(targets, preds)
    except:
        score = np.nan
    return score

def train(loader, vision_encoder, classifier, bce_criterion, mse_criterion, optimizer, scaler, epoch, args):
    vision_encoder.train()
    classifier.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    carotid_losses = AverageMeter()
    sex_age_losses = AverageMeter()
    total_losses = AverageMeter()
    cls_accs = AverageMeter()
    
    running_preds = []
    running_targets = []

    ed = time.time()
    for idx, (images, targets) in enumerate(loader):
        data_time.update(time.time() - ed)

        warmup_learning_rate(args, epoch, idx, len(loader), optimizer)

        bsz = images.shape[0]

        # Move inputs and targets to the correct device and ensure they have the correct shapes
        images = images.cuda(non_blocking=True)

        # Check if the required keys are present in targets
        required_keys = ['carotid_atherosclerosis', 'age', 'sex']
        for key in required_keys:
            assert key in targets, f"Target missing required key: {key}"

        # Move targets to GPU and ensure the correct shape
        carotid_targets = targets['carotid_atherosclerosis'].cuda(non_blocking=True).float().unsqueeze(1)  # Ensure shape [batch_size, 1]
        age_targets = targets['age'].cuda(non_blocking=True).float().unsqueeze(1)  # Ensure shape [batch_size, 1]
        sex_targets = targets['sex'].cuda(non_blocking=True).float().unsqueeze(1)  # Ensure shape [batch_size, 1]

        # Mixup logic
        if args.mixup:
            images, mixed_targets, lam = mixup_data(images, targets, args.mixup_alpha)

            # Unpack the mixed targets and ensure the correct shape
            carotid_targets_a = mixed_targets['carotid_atherosclerosis']
            sex_targets_a = mixed_targets['sex']
            age_targets_a = mixed_targets['age']

            carotid_targets_b, sex_targets_b, age_targets_b = carotid_targets, sex_targets, age_targets

            # Add checks for shapes after mixup
            assert carotid_targets_a.shape == carotid_targets_b.shape, "Shape mismatch for carotid targets after mixup"
            assert sex_targets_a.shape == sex_targets_b.shape, "Shape mismatch for sex targets after mixup"
            assert age_targets_a.shape == age_targets_b.shape, "Shape mismatch for age targets after mixup"

        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(True):
            if args.encoder_arch == 'chexagent' or args.encoder_arch == 'rad_dino':
                feat = vision_encoder(images).last_hidden_state[:, 0, :]  # For specific models
            else:
                feat = vision_encoder(images)  # For other models

            outputs = classifier(feat)
            carotid_outs, sex_outs, age_outs = torch.split(outputs, [1, 1, 1], dim=1)

            # Loss calculation
            if args.mixup:
                # Mixup losses
                carotid_loss = lam * bce_criterion(carotid_outs, carotid_targets_a) + (1 - lam) * bce_criterion(carotid_outs, carotid_targets_b)
                sex_loss = lam * bce_criterion(sex_outs, sex_targets_a) + (1 - lam) * bce_criterion(sex_outs, sex_targets_b)
                age_loss = lam * mse_criterion(age_outs, age_targets_a) + (1 - lam) * mse_criterion(age_outs, age_targets_b)
            else:
                # Standard losses
                carotid_loss = bce_criterion(carotid_outs, carotid_targets)
                sex_loss = bce_criterion(sex_outs, sex_targets)
                age_loss = mse_criterion(age_outs, age_targets)

            total_loss = 0.75 * carotid_loss + 0.25 * (0.5 * sex_loss + 0.5 * age_loss)

        # backward
        optimizer.zero_grad()
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # log losses
        carotid_losses.update(carotid_loss.item(), bsz)
        sex_age_losses.update((sex_loss.item() + age_loss.item()) / 2, bsz)
        total_losses.update(total_loss.item(), bsz)

        # Accuracy calculation
        if args.mixup:
            acc = lam * calc_accuracy(carotid_outs, carotid_targets_a) + (1 - lam) * calc_accuracy(carotid_outs, carotid_targets_b)
        else:
            acc = calc_accuracy(carotid_outs, carotid_targets)
        cls_accs.update(acc)

        running_preds.append(carotid_outs.detach().clone())
        running_targets.append(carotid_targets.detach().clone())

        batch_time.update(time.time() - ed)
        ed = time.time()

        if (idx + 1) % args.print_freq == 0:
            print(f'train: [{epoch}]/[{idx + 1}/{len(loader)}]\t'
                  f'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'DT {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'carotid loss {carotid_losses.val:.3f} ({carotid_losses.avg:.3f})\t'
                  f'sex/age loss {sex_age_losses.val:.3f} ({sex_age_losses.avg:.3f})\t'
                  f'total loss {total_losses.val:.3f} ({total_losses.avg:.3f})')
            sys.stdout.flush()

    running_preds = torch.cat(running_preds).cpu().numpy()
    running_targets = torch.cat(running_targets).cpu().numpy()

    auc = calc_AUROC(running_preds, running_targets)

    return {
        'train_carotid_loss': carotid_losses.avg,
        'train_sex_age_loss': sex_age_losses.avg,
        'train_total_loss': total_losses.avg,
        'train_acc': cls_accs.avg,
        'train_auc': auc,
    }


def load_scaler(filepath='scaler.pkl'):
    return joblib.load(filepath)

@torch.no_grad()
def validate(loader, vision_encoder, classifier, bce_criterion, mse_criterion, epoch, args, test=False):
    val_test = 'test' if test else 'valid'
    vision_encoder.eval()
    classifier.eval()

    scaler = load_scaler('scaler.pkl')

    batch_time = AverageMeter()
    carotid_losses = AverageMeter()
    sex_age_losses = AverageMeter()
    age_losses = AverageMeter()
    total_losses = AverageMeter()

    running_carotid_preds = []
    running_carotid_targets = []
    running_sex_preds = []
    running_sex_targets = []
    running_age_preds = []
    running_age_targets = []

    ed = time.time()
    for idx, (images, targets) in enumerate(loader):
        bsz = images.shape[0]

        images = images.cuda(non_blocking=True)
        carotid_targets = targets['carotid_atherosclerosis'].cuda(non_blocking=True).float().unsqueeze(1)
        sex_targets = targets['sex'].cuda(non_blocking=True).float().unsqueeze(1)
        age_targets = targets['age'].cuda(non_blocking=True).float().unsqueeze(1)
        # print(carotid_targets.shape,sex_targets.shape,age_targets.shape)

        with torch.cuda.amp.autocast(True):
            if args.encoder_arch == 'chexagent' or args.encoder_arch == 'rad_dino':
                feat = vision_encoder(images).last_hidden_state[:, 0, :]
            else:
                feat = vision_encoder(images)

            outputs = classifier(feat)
            carotid_outs, sex_outs, age_outs = torch.split(outputs, [1, 1, 1], dim=1)
            print(f"Carotid output shape: {carotid_outs.shape}, Carotid target shape: {carotid_targets.shape}")
            print(f"Sex output shape: {sex_outs.shape}, Sex target shape: {sex_targets.shape}")
            print(f"Age output shape: {age_outs.shape}, Age target shape: {age_targets.shape}")

            assert carotid_outs.shape == carotid_targets.shape, "Shape mismatch in carotid output and target"
            assert sex_outs.shape == sex_targets.shape, "Shape mismatch in sex output and target"
            assert age_outs.shape == age_targets.shape, "Shape mismatch in age output and target"


            # Calculate losses
            carotid_loss = bce_criterion(carotid_outs, carotid_targets)
            sex_loss = bce_criterion(sex_outs, sex_targets)
            age_loss = mse_criterion(age_outs, age_targets)

            total_loss = 0.7 * carotid_loss + 0.3 * (0.5 * sex_loss + 0.5 * age_loss)

        # Update losses
        carotid_losses.update(carotid_loss.item(), bsz)
        sex_age_losses.update((sex_loss.item() + age_loss.item()) / 2, bsz)
        age_losses.update(age_loss.item(), bsz)
        total_losses.update(total_loss.item(), bsz)

        # Store predictions and targets
        running_carotid_preds.append(carotid_outs.detach().clone())
        running_carotid_targets.append(carotid_targets.detach().clone())
        running_sex_preds.append(sex_outs.detach().clone())
        running_sex_targets.append(sex_targets.detach().clone())
        running_age_preds.append(age_outs.detach().clone())
        running_age_targets.append(age_targets.detach().clone())

        batch_time.update(time.time() - ed)
        ed = time.time()

        if idx % args.print_freq == 0:
            print(f'{val_test}: [{epoch}]/[{idx + 1}/{len(loader)}]\t'
                  f'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'carotid loss {carotid_losses.val:.3f} ({carotid_losses.avg:.3f})\t'
                  f'sex/age loss {sex_age_losses.val:.3f} ({sex_age_losses.avg:.3f})\t'
                  f'total loss {total_losses.val:.3f} ({total_losses.avg:.3f})')

    # Concatenate all predictions and targets for metrics computation
    running_carotid_preds = torch.cat(running_carotid_preds).cpu().numpy()
    running_carotid_targets = torch.cat(running_carotid_targets).cpu().numpy()

    running_sex_preds = torch.cat(running_sex_preds).cpu().numpy()
    running_sex_targets = torch.cat(running_sex_targets).cpu().numpy()

    running_age_preds = torch.cat(running_age_preds).cpu().numpy()
    running_age_targets = torch.cat(running_age_targets).cpu().numpy()

    # Calculate AUC for 'carotid_atherosclerosis'
    carotid_auc = calc_AUROC(running_carotid_preds, running_carotid_targets)

    # Calculate AUC for 'sex'
    sex_auc = calc_AUROC(running_sex_preds, running_sex_targets)

    # Apply inverse transform using the saved scaler for the age predictions and targets
    running_age_preds_inverse = scaler.inverse_transform(running_age_preds)
    running_age_targets_inverse = scaler.inverse_transform(running_age_targets)

    # Calculate non-normalized MAE for 'age'
    mae_age = F.l1_loss(torch.tensor(running_age_preds_inverse), torch.tensor(running_age_targets_inverse)).item()

    # Log the results to WandB
    if args.wandb:
        wandb.log({
            f'{val_test}_carotid_auc': carotid_auc,
            f'{val_test}_sex_auc': sex_auc,
            f'{val_test}_age_mae': mae_age,
            f'{val_test}_total_loss': total_losses.avg
        }, step=epoch)

    return {
        f'{val_test}_carotid_loss': carotid_losses.avg,
        f'{val_test}_sex_age_loss': sex_age_losses.avg,
        f'{val_test}_age_loss': age_losses.avg,
        f'{val_test}_total_loss': total_losses.avg,
        f'{val_test}_carotid_auc': carotid_auc,
        f'{val_test}_sex_auc': sex_auc,
        f'{val_test}_age_mae': mae_age
    }


def main():
    args = parser.parse_args()
    best_val_loss = float('inf')

    # Fix seed for reproducibility
    SEED = 42  # You can set this to any integer you prefer
    fix_seed(SEED)

    if args.debug:
        args.epochs = 1
    elif args.wandb:
        init_wandb(args)

    print('get dataloader...')
    train_loader, val_loader, test_loader = get_loaders(args.batch_size, args.image_size, args.train_subsampling)

    print('set model...')
    vision_encoder, classifier, bce_criterion, mse_criterion = set_model(args)  # Make sure to return both criteria

    optimizer = set_optimizer(vision_encoder, classifier, args)
    scaler = torch.cuda.amp.GradScaler()

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location='cuda')
        vision_encoder.load_state_dict(ckpt['encoder_state_dict'])
        classifier.load_state_dict(ckpt['classifier_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt['best_val_loss']
        del ckpt
    else:
        start_epoch = 1

    print('start training...')
    for epoch in range(start_epoch, args.epochs + 1):
        adjust_learning_rate(args, optimizer, epoch)

        # Training step
        trn_res = train(train_loader, vision_encoder, classifier,
                        bce_criterion, mse_criterion, optimizer, scaler, epoch, args)

        # Validation step
        val_res = validate(val_loader, vision_encoder, classifier,
                           bce_criterion, mse_criterion, epoch, args)
        val_loss = val_res['valid_total_loss']

        trn_res.update(val_res)

        # Log to WandB
        if not(args.debug) and args.wandb:
            wandb.log(trn_res, step=epoch)

        # Save the best model checkpoint based on validation loss
        if (val_loss < best_val_loss) and not(args.debug):
            best_val_loss = val_loss
            save_ckpt(vision_encoder, classifier, optimizer, scaler, args, 'ckpt_best', epoch)

    print('Train/val finished, loading best model for test...!')
    if not args.debug:
        save_path = Path(args.save_root) / args.desc
        ckpt = torch.load(save_path / 'ckpt_best.pth.tar', map_location='cuda')
        vision_encoder.load_state_dict(ckpt['encoder_state_dict'])
        classifier.load_state_dict(ckpt['classifier_state_dict'])
        del ckpt

    # Test step
    test_res = validate(test_loader, vision_encoder, classifier,
                        bce_criterion, mse_criterion, args.epochs, args, True)

    # Log test results to WandB
    if not(args.debug) and args.wandb:
        wandb.log(test_res)
        wandb.finish()

    # Save test metrics to a file
    test_metrics_path = Path(args.save_root) / args.desc / 'test_metrics.json'
    save_metrics(test_res, test_metrics_path)


def save_metrics(metrics, file_path):
    """
    Save the metrics to a JSON file.

    Parameters:
    - metrics (dict): The dictionary containing the metrics to save.
    - file_path (Path or str): The file path where to save the metrics.
    """
    import json
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True) 
    with file_path.open('w') as f:
        json.dump(metrics, f, indent=4)
        
        
def init_wandb(args):
    wandb.init(
        # entity=args.wandb_entity, 
        project=args.wandb_project,
        name=args.desc+"_"+args.save_root,
        config=args,
    )
    wandb.run.save()
    return wandb.config




def save_ckpt(vision_encoder, classifier, optimizer, scaler, args, name, epoch):
    state = {
        'args': args,
        'encoder_state_dict': vision_encoder.state_dict(),
        'classifier_state_dict': classifier.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
    }
    
    save_path = Path(args.save_root)/args.desc
    if not save_path.exists():
        save_path.mkdir(parents=True)
    torch.save(state, save_path/f'{name}.pth.tar')
    del state


def adjust_learning_rate(args, optimizer, epoch):
    lr = args.learning_rate
    if args.cosine:
        eta_min = lr * (args.lr_decay_rate ** 3)
        lr = eta_min + (lr - eta_min) * (
                1 + math.cos(math.pi * epoch / args.epochs)) / 2
    else:
        steps = np.sum(epoch > np.asarray(args.lr_decay_epochs))
        lr = lr * (args.lr_decay_rate ** steps)

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def warmup_learning_rate(args, epoch, batch_id, total_batches, optimizer):
    if args.warm and epoch <= args.warm_epochs:
        eta_min = args.learning_rate * (args.lr_decay_rate ** 3)
        if args.cosine:
            warmup_to = eta_min + (args.learning_rate - eta_min) * (
                1 + math.cos(math.pi * args.warm_epochs / args.epochs)) / 2
        else:
            warmup_to = args.learning_rate

        p = (batch_id + (epoch - 1) * total_batches) / \
            (args.warm_epochs * total_batches)
        lr = eta_min + p * (warmup_to - eta_min)

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


@torch.no_grad()
def calc_accuracy(output, target):
    bsz = target.shape[0]
    preds = torch.sigmoid(output) > 0.5
    acc = 100 * (preds == target).sum() / bsz
    return acc.item()

@torch.no_grad()
def calc_AUROC(preds, targets):
    preds = torch.sigmoid(torch.tensor(preds)).numpy()
    try:
        score = roc_auc_score(targets, preds)
    except:
        score = np.nan
    return score

@torch.no_grad()
def calc_MAE(preds, targets):
    return F.l1_loss(preds, targets)



class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__=='__main__':
    # train_loader, val_loader, test_loader = get_loaders(batch_size=32, image_size=460)
    # for images, labels in train_loader:
    #     print(images.shape, labels.shape)
    #     break
    main()
