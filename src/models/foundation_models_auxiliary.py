from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, AutoModel
import timm
import open_clip
import loralib as lora

_classifier_out_features = {
    'osteoporosis': 5,
    'chexpert': 14,
}

def unfreeze(module):
    for p in module.parameters():
        p.requires_grad = True
        
def freeze(module):
    for p in module.parameters():
        p.requires_grad = False

def set_model(args):
    
    linear_dim = {
        'rad_dino': 768,
        'chexagent': 1408,
        'dinov2_vits14': 384,
        'dinov2_vitb14': 768,
        'dinov2_vitl14': 1024,
        'dinov2_vitg14': 1536,
        'eva_giant_patch14_clip_224.merged2b': 1408,
        'vit_giant_patch14_clip_224.laion2b': 1408,
        'vit_large_patch14_clip_224.laion2b': 1024,
        'vit_base_patch16_clip_224.laion2b': 768,
        'convnext_large': 1536,
        'vit_base_patch16_224.orig_in21k': 768,
        'vit_large_patch16_224.orig_in21k': 1024,
        'vit_huge_patch14_224.orig_in21k': 1280,
    }
    
    if args.encoder_arch == 'rad_dino':
        vision_encoder = AutoModel.from_pretrained("microsoft/rad-dino")
        if args.lora:
            for _, blk in enumerate(vision_encoder.encoder.layer):
                in_features = blk.attention.attention.query.in_features
                out_features = blk.attention.attention.query.out_features
                blk.attention.attention.query = lora.Linear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, merge_weights=False)
                blk.attention.attention.value = lora.Linear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, merge_weights=False)
        else:
            if args.fmencoder_unfreeze_num == -1: 
                unfreeze(vision_encoder)
            else: 
                freeze(vision_encoder)
                if args.fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.layernorm)
                    for i, m in enumerate(reversed(list(vision_encoder.encoder.layer))):
                        if i < args.fmencoder_unfreeze_num:
                            unfreeze(m)
        
    elif args.encoder_arch == 'chexagent':
        model = AutoModelForCausalLM.from_pretrained("StanfordAIMI/CheXagent-8b", torch_dtype=torch.float32, trust_remote_code=True)
        vision_encoder = model.vision_model
        if args.lora:
            for _, blk in enumerate(vision_encoder.encoder.layers):
                in_features = blk.self_attn.qkv.in_features
                out_features = blk.self_attn.qkv.out_features
                blk.self_attn.qkv = lora.MergedLinear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if args.fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if args.fmencoder_unfreeze_num > 0: # freeze entire encoder
                    unfreeze(vision_encoder.post_layernorm)
                    for i, m in enumerate(reversed(list(vision_encoder.encoder.layers))):
                        if i < args.fmencoder_unfreeze_num:
                            unfreeze(m)
                    
    elif 'dinov2' in args.encoder_arch: # DINOv2
        assert args.encoder_arch in ['dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14']
        vision_encoder = torch.hub.load('facebookresearch/dinov2', args.encoder_arch)
        if args.lora:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if args.fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if args.fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < args.fmencoder_unfreeze_num:
                            unfreeze(m)
        
    elif 'clip' in args.encoder_arch:
        assert args.encoder_arch in ['vit_base_patch16_clip_224.laion2b', 'vit_large_patch14_clip_224.laion2b', 'vit_giant_patch14_clip_224.laion2b', 'eva_giant_patch14_clip_224.merged2b']
        vision_encoder = timm.create_model(args.encoder_arch, pretrained=True, num_classes=0, img_size=args.image_size)
        if args.lora:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if args.fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if args.fmencoder_unfreeze_num > 0: 
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < args.fmencoder_unfreeze_num:
                            unfreeze(m)
        
    elif args.encoder_arch == 'convnext_large':
        vision_encoder = torchvision.models.convnext_large(weights='DEFAULT')
        vision_encoder.classifier[2] = nn.Identity()
        
        if args.fmencoder_unfreeze_num == 0:
            freeze(vision_encoder)
        
    elif 'vit' in args.encoder_arch:
        vision_encoder = timm.create_model(args.encoder_arch, pretrained=True, num_classes=0, img_size=args.image_size)
        if args.lora:
            for _, blk in enumerate(vision_encoder.blocks):
                in_features = blk.attn.qkv.in_features
                out_features = blk.attn.qkv.out_features
                blk.attn.qkv = lora.MergedLinear(in_features, out_features, r=args.lora_rank, lora_alpha=args.lora_rank, enable_lora=[True, False, True], merge_weights=False)
        else:
            if args.fmencoder_unfreeze_num == -1:
                unfreeze(vision_encoder)
            else:
                freeze(vision_encoder)
                if args.fmencoder_unfreeze_num > 0:
                    unfreeze(vision_encoder.norm)
                    for i, m in enumerate(reversed(list(vision_encoder.blocks))):
                        if i < args.fmencoder_unfreeze_num:
                            unfreeze(m)
        
    else:
        raise NotImplementedError()
    
    classifier = nn.Linear(linear_dim[args.encoder_arch], 3)
    
    if args.lora:
        vision_encoder.load_state_dict(
             torch.load(f'./fm_weights/{args.encoder_arch}.pth.tar', map_location='cpu')  # encoder
            , strict=False)
        print("done loading weights...")
        lora.mark_only_lora_as_trainable(vision_encoder) # set requires_grad=False if 'lora_' is not in the paramter name
            
    
    if torch.cuda.is_available():
        vision_encoder = vision_encoder.cuda()
        classifier = classifier.cuda()
        if torch.cuda.device_count() > 1:
            vision_encoder = nn.DataParallel(vision_encoder)
            model = nn.DataParallel(classifier) # something wrong here
    else:
        print('dont try')
        exit()
        
    # class_weights = torch.tensor([0.38, 0.62]).cuda()

    # bce_criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights[1] / class_weights[0]).cuda()
    bce_criterion = nn.BCEWithLogitsLoss().cuda()
    mse_criterion=nn.MSELoss().cuda()
    cudnn.benchmark = True
    return vision_encoder, classifier,bce_criterion,mse_criterion