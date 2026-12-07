#!/bin/bash

model_paths=(

 '<PROJECT_DIR>/jw/save_auxiliary7525/vit_giant_patch14_clip_224.laion2b_linear/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/vit_giant_patch14_clip_224.laion2b_unfreeze1/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/dinov2_vitg14_unfreeze1/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/vit_giant_patch14_clip_224.laion2b_lora/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/dinov2_vitg14_linear/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/dinov2_vitg14_lora/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/chexagent_unfreeze1/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/chexagent_linear/ckpt_best.pth.tar'
 '<PROJECT_DIR>/jw/save_auxiliary7525/chexagent_lora/ckpt_best.pth.tar'

"<PROJECT_DIR>/jw/save_auxiliary7525/rad_dino_lora/ckpt_best.pth.tar" 
"<PROJECT_DIR>/jw/save_auxiliary7525/rad_dino_linear/ckpt_best.pth.tar" 
"<PROJECT_DIR>/jw/save_auxiliary7525/rad_dino_unfreeze1/ckpt_best.pth.tar" 

"<PROJECT_DIR>/jw/save_auxiliary7525/convnext_large_large/ckpt_best.pth.tar"
)

for model_path in "${model_paths[@]}"; do

    encoder_arch=$(basename $(dirname "$model_path") | rev | cut -d'_' -f2- | rev)

    fmencoder_unfreeze_num=0  # Set as required

    python all_metrics.py "$model_path" "$encoder_arch" "$fmencoder_unfreeze_num"
done