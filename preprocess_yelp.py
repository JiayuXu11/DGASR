import argparse
import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from collections import Counter
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess Yelp dataset.")
    parser.add_argument('--raw_path', type=str, default='raw_data/Yelp', help='Path to the raw Yelp data directory')
    parser.add_argument('--output_path', type=str, default='preprocessed_data/Yelp', help='Path to save the processed data')
    parser.add_argument('--split_ratio', type=float, default=0.9, help='Ratio of training data (default: 0.9 for 90/10 split)')
    parser.add_argument('--min_user_inter', type=int, default=5, help='Minimum interactions per user (5-core)')
    parser.add_argument('--min_item_inter', type=int, default=5, help='Minimum interactions per item')
    parser.add_argument('--min_rating', type=float, default=-10, help='Minimum rating to consider as positive interaction (default: 3.0)')
    parser.add_argument('--sample_size', type=int, default=None, help='Sample size for processing (for testing purposes, None for full dataset)')
    parser.add_argument('--target_year', type=int, default=2019, help='Target year to filter data (default: 2019)')

    return parser.parse_args()

def load_yelp_data(raw_path, min_rating=3.0, sample_size=None, target_year=2019):
    """Loads Yelp dataset from JSON files.
    
    Args:
        raw_path: Path to the raw Yelp data directory
        min_rating: Minimum rating to consider as positive interaction
        sample_size: Sample size for testing (None for full dataset)
        target_year: Target year to filter data (default: 2019)
    """
    try:
        raw_path = Path(raw_path)
        review_file = raw_path / 'yelp_academic_dataset_review.json'
        business_file = raw_path / 'yelp_academic_dataset_business.json'
        user_file = raw_path / 'yelp_academic_dataset_user.json'
        
        # Load reviews (main interaction data)
        logging.info(f"Loading reviews from {review_file}")
        reviews = []
        with open(review_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if sample_size and i >= sample_size:
                    break
                review = json.loads(line)
                reviews.append({
                    'user_id': review['user_id'],
                    'business_id': review['business_id'],
                    'rating': float(review['stars']),
                    'timestamp': review['date']
                })
        
        df_reviews = pd.DataFrame(reviews)
        logging.info(f"Loaded {len(df_reviews)} reviews")
        
        # Filter by minimum rating (implicit feedback: only positive interactions)
        df_reviews = df_reviews[df_reviews['rating'] >= min_rating].copy()
        logging.info(f"After filtering ratings >= {min_rating}: {len(df_reviews)} reviews")
        
        # Convert timestamp to datetime for filtering
        df_reviews['timestamp'] = pd.to_datetime(df_reviews['timestamp'])
        
        # Filter by target year
        df_reviews = df_reviews[df_reviews['timestamp'].dt.year == target_year].copy()
        logging.info(f"After filtering for year {target_year}: {len(df_reviews)} reviews")
        
        # Convert to unix timestamp
        df_reviews['timestamp'] = df_reviews['timestamp'].view('int64') // 10**9  # Convert to unix timestamp
        
        # Rename columns to standard format
        df_reviews = df_reviews.rename(columns={
            'user_id': 'user_id',
            'business_id': 'item_id',
            'rating': 'rating'
        })
        
        # Load business data for additional context (optional)
        logging.info(f"Loading business data from {business_file}")
        businesses = []
        with open(business_file, 'r', encoding='utf-8') as f:
            for line in f:
                business = json.loads(line)
                businesses.append({
                    'business_id': business['business_id'],
                    'name': business['name'],
                    'categories': business.get('categories', ''),
                    'stars': business.get('stars', 0.0),
                    'review_count': business.get('review_count', 0)
                })
        
        df_businesses = pd.DataFrame(businesses)
        logging.info(f"Loaded {len(df_businesses)} businesses")
        
        # Filter reviews to only include businesses that exist in business data
        valid_businesses = set(df_businesses['business_id'])
        df_reviews = df_reviews[df_reviews['item_id'].isin(valid_businesses)]
        logging.info(f"After filtering valid businesses: {len(df_reviews)} reviews")
        
        logging.info(f"Final processed data: {len(df_reviews)} interactions")
        logging.info(f"Users: {df_reviews['user_id'].nunique()}, Items: {df_reviews['item_id'].nunique()}")
        logging.info(f"Rating range: [{df_reviews['rating'].min()}, {df_reviews['rating'].max()}]")
        
        return df_reviews
        
    except Exception as e:
        logging.error(f"Error loading Yelp data from {raw_path}: {e}")
        return pd.DataFrame()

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
    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logging.info(f"Loading raw data from {args.raw_path}...")
    
    if not Path(args.raw_path).exists():
        raise FileNotFoundError(f"Data directory not found: {args.raw_path}")
        
    df_raw = load_yelp_data(args.raw_path, min_rating=args.min_rating, sample_size=args.sample_size, target_year=args.target_year)

    if df_raw.empty:
        logging.error("Failed to load data. Please check the input files and format.")
        return

    logging.info(f"Raw data loaded: {len(df_raw)} interactions")
    logging.info(f"Initial statistics:")
    logging.info(f"Number of users: {df_raw['user_id'].nunique()}")
    logging.info(f"Number of items: {df_raw['item_id'].nunique()}")
    logging.info(f"Rating range: [{df_raw['rating'].min()}, {df_raw['rating'].max()}]")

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
