# #!/bin/bash

# # Define the different argument sets and GPUs
# GPUS=("3" "4" "5" "6" "7" "8" "9")
# ENCODER_ARCHS=("vit_giant_patch14_clip_224.laion2b" "rad_dino" "rad_dino" "rad_dino" "dinov2_vitg14" "dinov2_vitg14" "dinov2_vitg14")
# DESCS=("vit_giant_patch14_clip_224.laion2b_linear" 
#        "rad_dino_linear" "rad_dino_unfreeze1" "rad_dino_lora"
#        "dinov2_vitg14_linear" "dinov2_vitg14_unfreeze1" "dinov2_vitg14_lora")

# # Loop over the different configurations and GPUs
# for i in "${!GPUS[@]}"; do
#   GPU="${GPUS[$i]}"
#   ENCODER_ARCH="${ENCODER_ARCHS[$i]}"
#   DESC="${DESCS[$i]}"

#   # Set flags based on description
#   UNFREEZE_FLAG=""
#   LORA_FLAG=""

#   if [[ $DESC == *"unfreeze1"* ]]; then
#     UNFREEZE_FLAG="--fmencoder-unfreeze-num 1"
#   fi

#   if [[ $DESC == *"lora"* ]]; then
#     LORA_FLAG="--lora"
#   fi

#   # Launch each run in the background with the appropriate flags
#   python train_lora.py --gpu-id $GPU --encoder-arch $ENCODER_ARCH --desc $DESC $UNFREEZE_FLAG $LORA_FLAG &
# done

# wait

#!/bin/bash

# Define the different argument sets and GPUs
# GPUS=("7" "8" "0")

GPUS=("2")

# ENCODER_ARCHS=("vit_giant_patch14_clip_224.laion2b" "vit_giant_patch14_clip_224.laion2b" "vit_giant_patch14_clip_224.laion2b" "dinov2_vitg14" "dinov2_vitg14" "dinov2_vitg14")
# DESCS=("vit_giant_patch14_clip_224.laion2b_linear" "vit_giant_patch14_clip_224.laion2b_unfreeze1" "vit_giant_patch14_clip_224.laion2b_lora"
#        "dinov2_vitg14_linear" "dinov2_vitg14_unfreeze1" "dinov2_vitg14_lora")

ENCODER_ARCHS=("convnext_large"

)
DESCS=("convnext_large_m")

for i in "${!GPUS[@]}"; do
  GPU="${GPUS[$i]}"
  ENCODER_ARCH="${ENCODER_ARCHS[$i]}"
  DESC="${DESCS[$i]}"


  UNFREEZE_FLAG=""
  LORA_FLAG=""
  # OPTIMIZER="--optim-kind Adam"
  OPTIMIZER="--optim-kind SGD"
  MIXUP=""


  if [[ $DESC == *"unfreeze1"* ]]; then
    UNFREEZE_FLAG="--fmencoder-unfreeze-num 1 --cosine"
  fi


  if [[ $DESC == *"lora"* ]]; then
    LORA_FLAG="--lora --cosine"
  fi

  if [[ $DESC == *"linear"* ]]; then
    OPTIMIZER="--optim-kind SGD"
    MIXUP="--mixup"
  fi

  python train_lora_auxiliary_output.py --gpu-id $GPU --encoder-arch $ENCODER_ARCH --desc $DESC $UNFREEZE_FLAG $LORA_FLAG $OPTIMIZER $MIXUP --save-root save_auxiliary7525 &
done

wait

