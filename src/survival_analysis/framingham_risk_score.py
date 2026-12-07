import os
import pandas as pd
from lifelines import CoxPHFitter
import numpy as np
import math
import numpy as np
import pandas as pd

def frs(gender, age, total_cholesterol, hdl_cholesterol, systolic_blood_pressure, smoker, blood_pressure_med_treatment):
    points = 0
    if gender.lower() == "m":
        if 20 <= age <= 34:
            points -= 9
        elif 35 <= age <= 39:
            points -= 4
        elif 40 <= age <= 44:
            points += 0
        elif 45 <= age <= 49:
            points += 3
        elif 50 <= age <= 54:
            points += 6
        elif 55 <= age <= 59:
            points += 8
        elif 60 <= age <= 64:
            points += 10
        elif 65 <= age <= 69:
            points += 12
        elif 70 <= age <= 74:
            points += 14
        elif 75 <= age <= 79:
            points += 16

        # Total cholesterol, mg/dL - Male
        if 20 <= age <= 39:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 4
            elif 200 <= total_cholesterol <= 239:
                points += 7
            elif 240 <= total_cholesterol <= 279:
                points += 9
            elif total_cholesterol >= 280:
                points += 11
        elif 40 <= age <= 49:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 3
            elif 200 <= total_cholesterol <= 239:
                points += 5
            elif 240 <= total_cholesterol <= 279:
                points += 6
            elif total_cholesterol >= 280:
                points += 8
        elif 50 <= age <= 59:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 2
            elif 200 <= total_cholesterol <= 239:
                points += 3
            elif 240 <= total_cholesterol <= 279:
                points += 4
            elif total_cholesterol >= 280:
                points += 5
        elif 60 <= age <= 69:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 1
            elif 200 <= total_cholesterol <= 239:
                points += 1
            elif 240 <= total_cholesterol <= 279:
                points += 2
            elif total_cholesterol >= 280:
                points += 3
        elif 70 <= age <= 79:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 0
            elif 200 <= total_cholesterol <= 239:
                points += 0
            elif 240 <= total_cholesterol <= 279:
                points += 1
            elif total_cholesterol >= 280:
                points += 1

        if smoker:
            if 20 <= age <= 39:
                points += 8
            elif 40 <= age <= 49:
                points += 5
            elif 50 <= age <= 59:
                points += 3
            elif 60 <= age <= 69:
                points += 1
            elif 70 <= age <= 79:
                points += 1

        if hdl_cholesterol > 60:
            points -= 1
        elif 50 <= hdl_cholesterol <= 59:
            points += 0
        elif 40 <= hdl_cholesterol <= 49:
            points += 1
        elif hdl_cholesterol < 40:
            points += 2

        if not blood_pressure_med_treatment:  
            if systolic_blood_pressure < 120:
                points += 0
            elif 120 <= systolic_blood_pressure <= 129:
                points += 0
            elif 130 <= systolic_blood_pressure <= 139:
                points += 1
            elif 140 <= systolic_blood_pressure <= 159:
                points += 1
            elif systolic_blood_pressure >= 160:
                points += 2
        else: 
            if systolic_blood_pressure < 120:
                points += 0
            elif 120 <= systolic_blood_pressure <= 129:
                points += 1
            elif 130 <= systolic_blood_pressure <= 139:
                points += 1
            elif 140 <= systolic_blood_pressure <= 159:
                points += 2
            elif systolic_blood_pressure >= 160:
                points += 3

        if points<=10:
            return "Low"
        elif points > 10 and points<=19:
            return "Medium"
        
        elif points >= 20:
            return "High"
            

    elif gender.lower() == "f":
        # Age - female
        if 20 <= age <= 34:
            points -= 7
        elif 35 <= age <= 39:
            points -= 3
        elif 40 <= age <= 44:
            points += 0
        elif 45 <= age <= 49:
            points += 3
        elif 50 <= age <= 54:
            points += 6
        elif 55 <= age <= 59:
            points += 8
        elif 60 <= age <= 64:
            points += 10
        elif 65 <= age <= 69:
            points += 12
        elif 70 <= age <= 74:
            points += 14
        elif 75 <= age <= 79:
            points += 16

        # Total cholesterol, mg/dL - Female
        if 20 <= age <= 39:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 4
            elif 200 <= total_cholesterol <= 239:
                points += 8
            elif 240 <= total_cholesterol <= 279:
                points += 11
            elif total_cholesterol >= 280:
                points += 13
        elif 40 <= age <= 49:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 3
            elif 200 <= total_cholesterol <= 239:
                points += 6
            elif 240 <= total_cholesterol <= 279:
                points += 8
            elif total_cholesterol >= 280:
                points += 10
        elif 50 <= age <= 59:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 2
            elif 200 <= total_cholesterol <= 239:
                points += 4
            elif 240 <= total_cholesterol <= 279:
                points += 5
            elif total_cholesterol >= 280:
                points += 7
        elif 60 <= age <= 69:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 1
            elif 200 <= total_cholesterol <= 239:
                points += 2
            elif 240 <= total_cholesterol <= 279:
                points += 3
            elif total_cholesterol >= 280:
                points += 4
        elif 70 <= age <= 79:
            if total_cholesterol < 160:
                points += 0
            elif 160 <= total_cholesterol <= 199:
                points += 1
            elif 200 <= total_cholesterol <= 239:
                points += 1
            elif 240 <= total_cholesterol <= 279:
                points += 2
            elif total_cholesterol >= 280:
                points += 2
        if smoker:
            if 20 <= age <= 39:
                points += 9
            elif 40 <= age <= 49:
                points += 7
            elif 50 <= age <= 59:
                points += 4
            elif 60 <= age <= 69:
                points += 2
            elif 70 <= age <= 79:
                points += 1


        if hdl_cholesterol > 60:
            points -= 1
        elif 50 <= hdl_cholesterol <= 59:
            points += 0
        elif 40 <= hdl_cholesterol <= 49:
            points += 1
        elif hdl_cholesterol < 40:
            points += 2


        if not blood_pressure_med_treatment:  
            if systolic_blood_pressure < 120:
                points += 0
            elif 120 <= systolic_blood_pressure <= 129:
                points += 1
            elif 130 <= systolic_blood_pressure <= 139:
                points += 2
            elif 140 <= systolic_blood_pressure <= 159:
                points += 3
            elif systolic_blood_pressure >= 160:
                points += 4
        else:  # Treated
            if systolic_blood_pressure < 120:
                points += 0
            elif 120 <= systolic_blood_pressure <= 129:
                points += 3
            elif 130 <= systolic_blood_pressure <= 139:
                points += 4
            elif 140 <= systolic_blood_pressure <= 159:
                points += 5
            elif systolic_blood_pressure >= 160:
                points += 6
        if points<=10:
            return "Low"
        elif points > 10 and points<=19:
            return "Medium"
        
        elif points >= 20:
            return "High"
    # return points

def calculate_frs_from_file(df):
    """
    Calculate the Framingham Risk Score for each row in a dataframe.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the necessary columns to calculate FRS.
    
    Returns
    -------
    pandas.DataFrame
        DataFrame with an additional 'FRS' column containing the calculated scores.
    """
    df['smk_status'] = df['smk_status'].fillna(0).apply(lambda x: 1 if x in [2, 3] else 0)
    df['sbp'] = df['sbp'].fillna(df['sbp'].mean())
    df['hdl_updated'] = df['hdl_updated'].fillna(df['hdl_updated'].mean())
    df['cholesterol_updated'] = df['cholesterol_updated'].fillna(df['cholesterol_updated'].mean())
    df['survey_ht_med_yes'] = df['survey_ht_med_yes'].fillna(False)
    # df['sex'] = df['sex'].apply(lambda x: 'M' if x == 1 else 'F')
    
    df['FRS'] = df.apply(
        lambda row: frs(
            row['sex'],
            row['stdy_age'],
            row['cholesterol_updated'],
            row['hdl_updated'],
            row['sbp'],
            row['smk_status'],
            row['survey_ht_med_yes'],
        ), axis=1
    )
    
    return df

# Example usage
# df = pd.read_csv("path_to_your_file.csv")


def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def extract_model_and_method(file_path):
    file_name = os.path.basename(file_path).replace('.csv', '')
    
    model = file_name.split('_')[1:-1]
    model = '_'.join(model)
    
    last_term = file_name.split('_')[-1]
    
    if last_term.lower() == "linear":
        method = "Linear"
    elif last_term.lower() == "lora":
        method = "Lora"
    else:
        method = "Partial Finetuned"
    
    return model, method

from lifelines.utils import concordance_index
import random

def bootstrap_ci(df, duration_col, event_col, formula, model, n_bootstrap=25, alpha=0.05):
    concordances = []
    n = df.shape[0]
    
    for _ in range(n_bootstrap):
        # Sample with replacement
        sample = df.sample(n, replace=True, random_state=np.random.randint(1e6))
        sample= sample.reset_index(drop=True)
        # Fit the model to the bootstrap sample
        model.fit(sample, duration_col=duration_col, event_col=event_col, formula=formula)
        
        # Calculate concordance index
        ci = concordance_index(sample[duration_col], -model.predict_partial_hazard(sample), sample[event_col])
        concordances.append(ci)
    
    lower_bound = np.percentile(concordances, alpha / 2 * 100)
    upper_bound = np.percentile(concordances, (1 - alpha / 2) * 100)
    
    return lower_bound, upper_bound
    # return 2,3

def process_file_with_ci(file_path):
    model, method = extract_model_and_method(file_path)

    df = pd.read_csv(file_path, low_memory=False)
    df = df.reset_index(drop=True)

    
    df = df.sort_values(by='stdy_dt')
    df = df.drop_duplicates(subset=['PAT_ID'], keep='first')
    df['DTH_YMD'] = pd.to_datetime(df['DTH_YMD'], errors='coerce')
    df['stdy_dt'] = pd.to_datetime(df['stdy_dt'], errors='coerce')
    df['event'] = df['DTH_YMD'].notna().astype(int)
    df['DTH_YMD'] = df['DTH_YMD'].fillna(pd.Timestamp('2018-12-30'))
    df['time'] = (df['DTH_YMD'] - df['stdy_dt']).dt.days / 365.25

    mean_bmi = df['bmi'].mean()
    df['bmi'] = df['bmi'].fillna(mean_bmi)
    df2 = calculate_frs_from_file(df.copy())
    df = df2.copy()
    df = df.reset_index(drop=True)

    df['predictions2'] = df['predictions'].apply(sigmoid)
    df['tertiles'] = pd.qcut(df['predictions2'], 3, labels=["Low", "Medium", "High"])

    reference_categories = {'tertiles': "Low"}
    for var, ref in reference_categories.items():
        df[var] = pd.Categorical(df[var], categories=[ref] + [cat for cat in df[var].unique() if cat != ref])
    
    df['event'] = pd.to_numeric(df['event'])
    
    cox_model_unadjusted = CoxPHFitter()
    cox_model_unadjusted.fit(df, duration_col='time', event_col='event', formula="tertiles")
    
    cox_model_adjusted = CoxPHFitter()
    cox_model_adjusted.fit(df, duration_col='time', event_col='event', formula="tertiles+FRS")
    
    concordance_unadjusted = cox_model_unadjusted.concordance_index_
    concordance_adjusted = cox_model_adjusted.concordance_index_
    
    ci_unadjusted = bootstrap_ci(df, 'time', 'event', "tertiles", cox_model_unadjusted)
    ci_adjusted = bootstrap_ci(df, 'time', 'event', "tertiles+FRS", cox_model_adjusted)
    
    results = {
        'model': model,
        'method': method,
        'concordance_unadjusted': concordance_unadjusted,
        'ci_unadjusted': f"({ci_unadjusted[0]:.3f}, {ci_unadjusted[1]:.3f})",
        'concordance_adjusted': concordance_adjusted,
        'ci_adjusted': f"({ci_adjusted[0]:.3f}, {ci_adjusted[1]:.3f})",
    }

    return results

# Process files


# results_df = pd.DataFrame(all_results)
# print(results_df)




paths=[
    # '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_convnext_large_m.csv',
    '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_rad_dino_linear.csv',
 #    '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_rad_dino_unfreeze1.csv',
 # '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_rad_dino_lora.csv',
 
 # '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_vit_giant_patch14_clip_224.laion2b_linear.csv',
 # '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_vit_giant_patch14_clip_224.laion2b_unfreeze1.csv',
 #     '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_vit_giant_patch14_clip_224.laion2b_lora.csv',


#  '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_dinov2_vitg14_linear.csv',
#      '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_dinov2_vitg14_unfreeze1.csv',
#  '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_dinov2_vitg14_lora.csv',

#      '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_chexagent_linear.csv',
#      '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_chexagent_unfreeze1.csv',
#  '<PROJECT_DIR>/jw/inference/incident7525/results_save_auxiliary7525_chexagent_lora.csv',

    
]
from tqdm import tqdm

all_results = []

# Wrap `paths` with `tqdm` to show the progress bar
for file_path in tqdm(paths, desc="Processing files"):
    try:
        
        result = process_file_with_ci(file_path)
        all_results.append(result)
    except:
        pass
    
results_df = pd.DataFrame(all_results)
output_file = "results_95ci_radlinear.csv"

# Save the DataFrame to a CSV file
results_df.to_csv(output_file, index=False) 


