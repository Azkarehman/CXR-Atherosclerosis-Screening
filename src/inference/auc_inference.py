import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import pydicom
import numpy as np
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import timm
import loralib as lora
from accuracy import *
def compute_auc(test_df):
    if 'ground_truth' not in test_df.columns:
        raise ValueError("The test DataFrame must contain a 'ground_truth' column.")
    y_true = test_df['ground_truth'].values
    y_pred = test_df['predictions'].values
    return roc_auc_score(y_true, y_pred)

def main2(model_path, encoder_arch, fmencoder_unfreeze_num):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    import os
    pp=model_path.split("/")[-2]
    test_df_path = "<PROJECT_DIR>/test_split_0.csv"
    auc_path = f'auc_values_{pp}_2.csv'
    vision_encoder, classifier = load_model_and_classifier(model_path, encoder_arch, fmencoder_unfreeze_num)
    test_loader, _ = get_test_loader(test_df_path, image_size=224, batch_size=32)
    predictions = []
    ground_truths = []
    for images, labels in test_loader:
        images = images.cuda(non_blocking=True)
        with torch.cuda.amp.autocast(True):
            features = vision_encoder(images)
            if isinstance(features, (tuple, list)):
                features = features[0]
            elif hasattr(features, "last_hidden_state"):  
                features = features.last_hidden_state[:, 0, :] 
            outputs = classifier(features).squeeze()
            
            predictions.extend(outputs[:, 0].detach().cpu().numpy())  
        
            ground_truths.extend(labels.cpu().numpy().squeeze()) 
    

    data = pd.DataFrame({'ground_truth': ground_truths, 'predictions': predictions})
    auc_values = []
    model_name = os.path.basename(model_path)
    for i in range(0, len(data), 40):
        group = data.iloc[i:i + 40]
        if len(group) < 40: 
            break
        auc = roc_auc_score(group['ground_truth'], group['predictions'])
        auc_values.append(auc)

    
    auc_df = pd.DataFrame(columns=['Model', 'AUC'])

    for auc in auc_values:
        auc_df = pd.concat([auc_df, pd.DataFrame({'Model': [model_name], 'AUC': [auc]})], ignore_index=True)

    auc_df.to_csv(auc_path, index=False)
    print(f"AUCs saved to {auc_path}")



if __name__ == "__main__":
    import sys
    model_path = sys.argv[1]
    encoder_arch = sys.argv[2]
    fmencoder_unfreeze_num = int(sys.argv[3])
    main2(model_path, encoder_arch, fmencoder_unfreeze_num)
