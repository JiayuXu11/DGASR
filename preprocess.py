import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import json
import gzip
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess recommendation datasets.")
    parser.add_argument('--dataset', type=str, default='Toys', 
                       help='Dataset name (Baby or Toys)')
    parser.add_argument('--raw_path', type=str, default='raw_data', help='Path to the raw data directory')
    parser.add_argument('--output_path', type=str, default='preprocessed_data', help='Path to save the processed data')
    parser.add_argument('--split_ratio', type=float, default=0.9, help='Ratio of training data (default: 0.9 for 90/10 split)')
    parser.add_argument('--min_user_inter', type=int, default=5, help='Minimum interactions per user (5-core)')
    parser.add_argument('--min_item_inter', type=int, default=5, help='Minimum interactions per item')
    parser.add_argument('--use_parent_asin', type=bool, default=False, help='Use parent_asin as item_id for Amazon datasets (default: False)')

    return parser.parse_args()

def load_amazon_data(file_path, use_parent_asin=True):
    """Loads Amazon dataset from gzipped JSON file.
    
    Args:
        file_path: Path to the gzipped JSON file
        use_parent_asin: If True, use parent_asin as item_id (if available)
    """
    data = []
    try:
        with gzip.open(file_path, 'rb') as f:
            for line in f:
                try:
                    line_data = json.loads(line.strip())
                    # Keep only necessary fields and rename them
                    # For old Amazon format, use reviewerID and overall
                    review_data = {
                        'user_id': line_data['reviewerID'],
                        'item_id': line_data.get('parent_asin', line_data['asin']) if use_parent_asin else line_data['asin'],
                        'rating': float(line_data['overall']),  # Use 'overall' for rating
                        'timestamp': int(line_data['unixReviewTime'])  # Use 'unixReviewTime' for timestamp
                    }
                    data.append(review_data)
                except (KeyError, ValueError) as e:
                    logging.warning(f"Skipping malformed line in {file_path}: {e}")
                    continue
                    
    except Exception as e:
        logging.error(f"Error loading Amazon data from {file_path}: {e}")
        return pd.DataFrame() # Return empty DataFrame on error

    df = pd.DataFrame(data)
    
    # Log basic statistics
    logging.info(f"Loaded {len(df)} reviews from {file_path}")
    logging.info(f"Number of unique users: {df['user_id'].nunique()}")
    logging.info(f"Number of unique items: {df['item_id'].nunique()}")
    logging.info(f"Rating range: [{df['rating'].min()}, {df['rating'].max()}]")
    
    return df

def load_amazon_new_format(inter_file_path, item_file_path=None):
    """Loads Amazon dataset from .inter file format."""
    try:
        # Load interactions file (.inter)
        df = pd.read_csv(inter_file_path, sep='\t')
        
        # Check if the expected columns exist
        required_columns = ['user_id:token', 'item_id:token', 'timestamp:float', 'rating:float']
        for col in required_columns:
            if col not in df.columns:
                logging.warning(f"Column {col} not found in {inter_file_path}. Available columns: {df.columns}")
        
        # Rename columns to standard format
        column_mapping = {
            'user_id:token': 'user_id',
            'item_id:token': 'item_id',
            'timestamp:float': 'timestamp',
            'rating:float': 'rating'
        }
        
        # Only rename columns that exist
        rename_dict = {col: new_col for col, new_col in column_mapping.items() if col in df.columns}
        df = df.rename(columns=rename_dict)
        
        # Ensure we have the minimal required columns
        if 'user_id' not in df.columns or 'item_id' not in df.columns:
            raise ValueError(f"Required columns 'user_id' and 'item_id' not found in {inter_file_path}")
        
        # Add timestamp if missing (use current time)
        if 'timestamp' not in df.columns:
            import time
            df['timestamp'] = int(time.time())
            logging.warning(f"Timestamp column not found in {inter_file_path}, using current time")
        
        # Add rating if missing (use 1.0 for implicit feedback)
        if 'rating' not in df.columns:
            df['rating'] = 1.0
            logging.warning(f"Rating column not found in {inter_file_path}, using default value 1.0")
        
        # Ensure correct data types
        df['rating'] = df['rating'].astype(float)
        df['timestamp'] = df['timestamp'].astype(int)
        
        # Item metadata is not needed for preprocessing, but log its availability
        if item_file_path and item_file_path.exists():
            logging.info(f"Item metadata file found at {item_file_path} (not used in preprocessing)")
        
        return df
        
    except Exception as e:
        logging.error(f"Error loading data from {inter_file_path}: {e}")
        return pd.DataFrame() # Return empty DataFrame on error

def load_ml100k_data(file_path, sep='\t'):
    """Loads MovieLens 100k data."""
    try:
        df = pd.read_csv(
            file_path, 
            sep=sep, 
            names=['user_id', 'item_id', 'rating', 'timestamp'], 
            engine='python'
        )
    except Exception as e:
        logging.error(f"Error loading ML-100k data from {file_path}: {e}")
        return pd.DataFrame() # Return empty DataFrame on error
        
    # Ensure correct data types
    df['rating'] = df['rating'].astype(float)
    # ML-100k user/item IDs start from 1, remapping happens later
    # Timestamp is already in unix format
    df['timestamp'] = df['timestamp'].astype(int)
    return df

def filter_interactions(df, min_u_inter=5, min_i_inter=5):
    """Iteratively filter users and items based on minimum interaction counts."""
    if df.empty:
        logging.warning("Input DataFrame is empty, returning empty DataFrame.")
        return df

    # Ensure necessary columns exist
    if 'user_id' not in df.columns or 'item_id' not in df.columns:
        raise ValueError("DataFrame must contain 'user_id' and 'item_id' columns.")

    logging.info(f"Start filtering with min_user={min_u_inter}, min_item={min_i_inter}. Initial size: {len(df)}")
    while True:
        # Count interactions per user and item
        user_counts = df.groupby('user_id').size()
        item_counts = df.groupby('item_id').size()

        # Identify users and items below the threshold
        users_to_keep = user_counts[user_counts >= min_u_inter].index
        items_to_keep = item_counts[item_counts >= min_i_inter].index

        # Store original size for comparison
        original_size = len(df)

        # Filter the DataFrame
        df = df[
            (df['user_id'].isin(users_to_keep)) & \
            (df['item_id'].isin(items_to_keep))
        ]

        # Check if the filtering process has converged
        current_size = len(df)
        logging.info(f"Filtering... removed {original_size - current_size} interactions. Current size: {current_size}")
        if current_size == original_size:
            logging.info("Filtering converged.")
            break
        elif current_size == 0:
            logging.warning("Filtering removed all data. Check thresholds.")
            break # Avoid infinite loop if all data is removed

    return df

def split_data_chronological(df, ratio=0.9, user_col='user_id', time_col='timestamp'):
    """Splits data chronologically for each user."""
    train_rows = []
    test_rows = []
    grouped = df.sort_values([user_col, time_col]).groupby(user_col)
    for user, group in grouped:
        n_inter = len(group)
        if n_inter < 2:
            # If only one interaction, put it in train
            train_rows.append(group)
            continue
        split_idx = int(n_inter * ratio)
        if split_idx < 1:
            split_idx = 1
        train_rows.append(group.iloc[:split_idx])
        test_rows.append(group.iloc[split_idx:])
    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df = pd.concat(test_rows).reset_index(drop=True)
    return train_df, test_df

def remap_ids(df, user_col='user_id', item_col='item_id'):
    """Remaps user and item IDs to contiguous integers starting from 0."""
    # Create mapping dicts
    user_ids = df[user_col].unique()
    item_ids = df[item_col].unique()
    user_map = {orig: idx for idx, orig in enumerate(sorted(user_ids))}
    item_map = {orig: idx for idx, orig in enumerate(sorted(item_ids))}

    # Apply mapping
    df_remapped = df.copy()
    df_remapped[user_col] = df_remapped[user_col].map(user_map)
    df_remapped[item_col] = df_remapped[item_col].map(item_map)

    return df_remapped, user_map, item_map


def save_data(df_train, df_test, user_map, item_map, output_dir):
    """Saves the processed dataframes and mappings."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save train/test
    df_train.to_csv(output_dir / 'train_interactions.csv', index=False)
    df_test.to_csv(output_dir / 'test_interactions.csv', index=False)
    # Save user/item maps (Convert keys/values to standard types for JSON)
    user_map_serializable = {str(k): int(v) for k, v in user_map.items()}
    item_map_serializable = {str(k): int(v) for k, v in item_map.items()}
    with open(output_dir / 'user_map.json', 'w', encoding='utf-8') as f:
        json.dump(user_map_serializable, f, ensure_ascii=False, indent=4)
    with open(output_dir / 'item_map.json', 'w', encoding='utf-8') as f:
        json.dump(item_map_serializable, f, ensure_ascii=False, indent=4)

def main():
    args = parse_args()

    # Create output directory if it doesn't exist
    output_dir = Path(args.output_path) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    raw_file_path = Path(args.raw_path) / args.dataset
    logging.info(f"Loading raw data for {args.dataset}...")
    
    if args.dataset in ['Baby', 'Toys']:
        # Amazon format (reviews_*.json.gz)
        data_file = raw_file_path / f"reviews_{args.dataset}_5.json.gz"
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
            
        logging.info(f"Loading {args.dataset} from {data_file}")
        df_raw = load_amazon_data(data_file, use_parent_asin=args.use_parent_asin)
        
        if args.use_parent_asin:
            logging.info("Using parent_asin as item_id")
        else:
            logging.info("Using asin as item_id")
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Only 'Baby' and 'Toys' are supported.")

    if df_raw.empty:
        logging.error("Failed to load data. Please check the input file and format.")
        return

    logging.info(f"Raw data loaded: {len(df_raw)} interactions")
    logging.info(f"Initial statistics:")
    logging.info(f"Number of users: {df_raw['user_id'].nunique()}")
    logging.info(f"Number of items: {df_raw['item_id'].nunique()}")
    logging.info(f"Rating range: [{df_raw['rating'].min()}, {df_raw['rating'].max()}]")
    logging.info(f"Timestamp range: [{df_raw['timestamp'].min()}, {df_raw['timestamp'].max()}]")

    # Filter interactions
    logging.info(f"Filtering interactions (min_user={args.min_user_inter}, min_item={args.min_item_inter})...")
    df_filtered = filter_interactions(df_raw, args.min_user_inter, args.min_item_inter)
    logging.info(f"Filtered data: {len(df_filtered)} interactions")
    if df_filtered.empty:
        logging.error("Filtering removed all data. Check thresholds or raw data.")
        return

    # Remap IDs
    logging.info("Remapping user and item IDs...")
    df_remapped, user_map, item_map = remap_ids(df_filtered)
    num_users = len(user_map)
    num_items = len(item_map)
    logging.info(f"Remapped IDs: {num_users} users, {num_items} items")

    # Split data chronologically
    logging.info(f"Splitting data chronologically (ratio={args.split_ratio})...")
    df_train, df_test = split_data_chronological(df_remapped, args.split_ratio)
    logging.info(f"Split complete: Train={len(df_train)}, Test={len(df_test)}")

    # Save processed data
    logging.info(f"Saving processed data to {output_dir}...")
    save_data(df_train, df_test, user_map, item_map, output_dir)
    logging.info("Preprocessing complete.")

if __name__ == '__main__':
    main() 