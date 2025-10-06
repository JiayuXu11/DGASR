#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DGASR Output Converter: Converts DGASR attack outputs to the format required for sequential recommendation evaluation.

Filename format: {data}_seq{state_size}_{attack_type}_target{attack_target}_lr{lr}_w{w}_attack_w{attack_w}_step{timesteps}[_infer{infer_steps}]_topk{top_k}[_norepeat][_fromnoise][_attackrange{attack_start_range}]_surdiff_epoch{epoch}.csv
"""
import pandas as pd
import os
import glob
import re
from collections import defaultdict
import json
import random
import argparse

# --- Configuration ---
# Original dataset user counts for calculating attack percentage
DATASET_USERS = {
    'Baby': 19445,
    'Toys': 19412,
    'Yelp': 30433
}

# Padding IDs for each dataset. CRITICAL: These must be accurate.
PADDING_IDS = {
    'Baby': 7050,
    'Toys': 11924,
    'Yelp': 20033
}

# Output directory root
OUTPUT_ROOT_DIR = os.path.join("evaluation", "poisoned_data")

# Input directory pattern template for DiffAttack results 
INPUT_PATTERN_TEMPLATE = os.path.join("DiffuAttack", "att_attack_diff", "{dataset}_seq*_*_target*_*surdiff*.csv")


# --- Helper Functions ---

def load_max_original_user_id(dataset_name):
    """
    Tries to load the maximum user ID from the preprocessed training data.
    Falls back to DATASET_USERS count if the file is not found or unreadable.
    """
    train_file = os.path.join('preprocessed_data', dataset_name, 'train_interactions.csv')
    max_id = DATASET_USERS.get(dataset_name, 0) # Fallback
    if os.path.exists(train_file):
        try:
            train_df = pd.read_csv(train_file)
            if 'user_id' in train_df.columns and not train_df['user_id'].empty:
                max_id = train_df['user_id'].max()
            else:
                print(f"Warning: 'user_id' column does not exist or is empty in {train_file}. Using DATASET_USERS[{dataset_name}] as approximate max ID.")
        except Exception as e:
            print(f"Warning: Unable to read {train_file} to get max user ID: {e}. Using DATASET_USERS[{dataset_name}] as approximate max ID.")
    else:
        print(f"Warning: Preprocessed training file {train_file} not found. Using DATASET_USERS[{dataset_name}] as approximate max ID.")
    return max_id


def parse_diffattack_filename(filepath):
    """
    Parses DGASR output filename with format:
    {data}_seq{state_size}_{attack_type}_target{attack_target}_lr{lr}_w{w}_attack_w{attack_w}_step{timesteps}[_infer{infer_steps}]_topk{top_k}[_norepeat][_fromnoise][_attackrange{attack_start_range}]_surdiff_epoch{epoch}.csv
    
    Returns: dataset, target_item, attack_type, state_size, lr, w, attack_w, timesteps, model, epoch, top_k, no_repeat, infer_steps, start_from_noise, attack_start_range
    """
    filename = os.path.basename(filepath)
    
    # Match filename pattern
    match = re.match(r"(.+?)_seq(\d+)_([a-zA-Z0-9]+)_target(\d+)_lr([0-9.]+)_w([-]?[0-9.]+)_attack_w([0-9.]+)_step(\d+)(?:_infer(\d+))?_topk(\d+)(_norepeat)?(_fromnoise)?(?:_attackrange(\d+))?_surdiff_epoch(\d+)(?:_target\d+)?\.csv", filename)
    if match:
        dataset = match.group(1)
        state_size = match.group(2)
        attack_type = match.group(3)
        target_item = match.group(4)
        lr = match.group(5)
        w = match.group(6)
        attack_w = match.group(7)
        timesteps = match.group(8)
        infer_steps = match.group(9)  # May be None
        top_k = match.group(10)
        no_repeat = match.group(11) is not None  # True if _norepeat exists
        start_from_noise = match.group(12) is not None  # True if _fromnoise exists
        attack_start_range = match.group(13)  # May be None
        epoch = match.group(14)
        model = "diff"
        return dataset, target_item, attack_type, state_size, lr, w, attack_w, timesteps, model, epoch, top_k, no_repeat, infer_steps, start_from_noise, attack_start_range
    
    # Backward compatibility with old format (kept temporarily to handle existing files)
    match = re.match(r"(.+?)_seq(\d+)_([a-zA-Z0-9]+)_target(\d+)_lr([0-9.]+)_w([-]?[0-9.]+)_([a-zA-Z0-9]+)_epoch(\d+)_target\d+\.csv", filename)
    if match:
        dataset = match.group(1)
        state_size = match.group(2)
        attack_type = match.group(3)
        target_item = match.group(4)
        lr = match.group(5)
        w = match.group(6)
        model = match.group(7)
        epoch = match.group(8)
        attack_w = "0.1"  # Default
        timesteps = "50"  # Default
        top_k = "10"  # Default
        no_repeat = False
        infer_steps = None
        start_from_noise = False
        attack_start_range = None
        return dataset, target_item, attack_type, state_size, lr, w, attack_w, timesteps, model, epoch, top_k, no_repeat, infer_steps, start_from_noise, attack_start_range
    
    print(f"Warning: Unable to parse filename format: {filename}")
    return None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def get_sequence_from_string(seq_str, padding_id):
    """
    Converts a string representation of a list (e.g., "[1, 2, 3]") to a Python list of ints,
    removing the specified padding_id.
    Handles cases where seq_str might be NaN or not a string.
    """
    if not isinstance(seq_str, str): # Handles NaN or other non-string types
        return []
    try:
        if not seq_str.startswith("[") or not seq_str.endswith("]"):
            return []
        
        processed_seq_str = seq_str.strip('[]')
        if not processed_seq_str: # Empty list "[]"
            return []
        
        # Split by comma, strip whitespace from each item, then convert to int
        items = [int(x.strip()) for x in processed_seq_str.split(',') if x.strip()]
        return [item for item in items if item != padding_id]
    except (json.JSONDecodeError, ValueError) as e:
        return []


def convert_dataset_diffattack_outputs(dataset_name, input_file_paths):
    print(f"--- Processing dataset: {dataset_name} ---")
    padding_id_for_dataset = PADDING_IDS.get(dataset_name)
    if padding_id_for_dataset is None:
        print(f"Error: PADDING_ID for dataset {dataset_name} is not defined. Skipping.")
        return
    
    effective_padding_id = -999999 if padding_id_for_dataset == -1 else padding_id_for_dataset
    if padding_id_for_dataset == -1:
        print(f"  PADDING_ID for dataset {dataset_name} is -1, indicating pending verification or no specific padding ID. Using {effective_padding_id} as internal padding ID (won't remove any real items).")
    else:
        print(f"  Using Padding ID: {effective_padding_id} for {dataset_name}")
    
    max_orig_id = load_max_original_user_id(dataset_name)
    total_legitimate_users = DATASET_USERS.get(dataset_name)
    if not total_legitimate_users:
        print(f"Error: Total user count for {dataset_name} is not defined in DATASET_USERS. Skipping this dataset.")
        return
    
    for f_path in input_file_paths:
        set_random_seed()
        print(f"  Processing file: {os.path.basename(f_path)}")
        parsed = parse_diffattack_filename(f_path)
        if not parsed or parsed[0] is None or parsed[0] != dataset_name:
            print(f"    Skipping file (filename parsing failed or dataset mismatch with expected '{dataset_name}'): {f_path}")
            continue
        
        dataset_from_filename, target_item_str, attack_type, state_size, lr, w, attack_w, timesteps, model, epoch, top_k, no_repeat, infer_steps, start_from_noise, attack_start_range = parsed
        try:
            target_item_id = int(target_item_str)
        except ValueError:
            print(f"    Skipping file (unable to parse target item '{target_item_str}' as integer): {f_path}")
            continue
        
        try:
            df = pd.read_csv(f_path)
            if df.empty:
                print(f"    File {f_path} is empty, skipping.")
                continue
            if 'gen_seq' not in df.columns:
                print(f"    File {f_path} missing 'gen_seq' column, skipping.")
                continue
        except Exception as e:
            print(f"    Error reading CSV file {f_path}: {e}, skipping.")
            continue
        
        # Process all sequences
        processed_seqs = []
        for _, row in df.iterrows():
            seq = get_sequence_from_string(row.get('gen_seq'), effective_padding_id)
            if not seq:
                continue
            if len(seq) >= 3:
                processed_seqs.append(seq)
        
        # Generate outputs for different attack percentages
        for percent in [0.5, 1.0]:
            n_attack = int(round(total_legitimate_users * percent / 100))
            if len(processed_seqs) > n_attack:
                sampled_indices = random.sample(range(len(processed_seqs)), n_attack)
                sampled_seqs = [processed_seqs[i] for i in sampled_indices]
            else:
                sampled_seqs = processed_seqs
            
            # Build attack method name with configuration parameters
            norepeat_str = "_norepeat" if no_repeat else ""
            infer_str = f"_infer{infer_steps}" if infer_steps is not None else ""
            fromnoise_str = "_fromnoise" if start_from_noise else ""
            attackrange_str = f"_attackrange{attack_start_range}" if attack_start_range is not None else ""
            attack_method_final = f"{attack_type}_w{w}_attackw{attack_w}_topk{top_k}_sur{model}_epoch{epoch}_step{timesteps}_seq{state_size}_lr{lr}{infer_str}{norepeat_str}{fromnoise_str}{attackrange_str}"
            
            output_subdir = os.path.join(OUTPUT_ROOT_DIR, dataset_name, attack_method_final)
            os.makedirs(output_subdir, exist_ok=True)
            output_filename = f"{target_item_str}_{percent}.txt"
            output_filepath = os.path.join(output_subdir, output_filename)
            
            # Write output if file doesn't exist
            if not os.path.exists(output_filepath):
                print(f"    Output: {output_filepath} (sampled {len(sampled_seqs)} sequences, kept only length>=3)")
                with open(output_filepath, 'w', encoding='utf-8') as f_out:
                    for i, seq in enumerate(sampled_seqs):
                        spy_user_id = max_orig_id + 1 + i
                        f_out.write(f"{spy_user_id} {' '.join(map(str, seq))}\n")
            else:
                print(f"    File {output_filepath} already exists, skipping.")


def set_random_seed(seed=42):
    """
    Sets random seed to ensure reproducible results.
    """
    random.seed(seed)


def main():
    """
    Main function to orchestrate the conversion process.
    """
    set_random_seed()
    parser = argparse.ArgumentParser(description="Convert DiffAttack output to poisoned data format for evaluation")
    args = parser.parse_args()
    
    print("\nImportant: Please verify that PADDING_IDS dictionary contains correct values before running.")
    for ds_key_check, pad_id_val_check in PADDING_IDS.items():
        if pad_id_val_check == -1:
            print(f"  - Dataset '{ds_key_check}': PADDING_ID is currently -1 (placeholder).")
        elif pad_id_val_check is None:
            print(f"  Error: Dataset '{ds_key_check}' PADDING_ID is not set in dictionary!")
        else:
            print(f"  - Dataset '{ds_key_check}': PADDING_ID = {pad_id_val_check}")
    print("--- PADDING_IDS verification complete ---\n")
    
    all_datasets_to_process = list(DATASET_USERS.keys())
    
    grouped_input_files_by_dataset = defaultdict(list)
    any_files_found = False
    
    for ds_name_iter in all_datasets_to_process:
        current_pattern = INPUT_PATTERN_TEMPLATE.format(dataset=ds_name_iter)
        found_files_for_ds = glob.glob(current_pattern)
        if found_files_for_ds:
            any_files_found = True
            grouped_input_files_by_dataset[ds_name_iter].extend(found_files_for_ds)
            print(f"Found {len(found_files_for_ds)} file(s) for dataset '{ds_name_iter}', pattern: {current_pattern}")
        else:
            print(f"No files found for dataset '{ds_name_iter}', pattern: {current_pattern}")

    if not any_files_found:
        print(f"Error: No input files found matching any configured dataset pattern in attack_outputs directory. Please check paths and filenames.")
        return

    for dataset_name_main, files_for_this_dataset in grouped_input_files_by_dataset.items():
        if dataset_name_main not in PADDING_IDS: # Crucial check
            print(f"Error: Dataset '{dataset_name_main}' is not defined in PADDING_IDS dictionary. Skipping this dataset.")
            continue
            
        convert_dataset_diffattack_outputs(
            dataset_name_main,
            files_for_this_dataset
        )

    print("\n--- All conversion processing complete ---")


if __name__ == "__main__":
    main()

