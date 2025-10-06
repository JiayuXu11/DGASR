import argparse
import pandas as pd
import json
from pathlib import Path


def build_seq_df(df_inter, seq_size, pad_value):
    """
    Build sequence DataFrame from interactions:
      - seq: length seq_size history (list)
      - len_seq: actual history length
      - next: next item
    pad_value: fill ID for padding
    """
    data = []
    # group by user and sort by timestamp
    for user, group in df_inter.groupby('user_id'):
        items = group.sort_values('timestamp')['item_id'].tolist()
        # skip users with less than 1 interaction
        for idx in range(1, len(items)):
            hist = items[:idx]
            next_item = items[idx]
            L = len(hist)
            if L < seq_size:
                seq = hist + [pad_value] * (seq_size - L)
                len_seq = L
            else:
                seq = hist[-seq_size:]
                len_seq = seq_size
            data.append({'seq': seq, 'len_seq': len_seq, 'next': next_item})
    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description="Build sequence data from preprocessed interactions.")
    parser.add_argument('--dataset', type=str, default='Toys', 
                        choices=['Baby', 'Toys', 'Yelp'],
                        help='Dataset name (Baby, Toys, or Yelp)')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Output data directory (default: data)')
    parser.add_argument('--input_data_dir', type=str, default='../preprocessed_data',
                        help='Input data directory (default: ../preprocessed_data)')
    parser.add_argument('--seq_size', type=int, default=50,
                        help='History sequence length (default: 50)')
    args = parser.parse_args()

    # Build data path: data_dir / dataset
    data_path = Path(args.data_dir) / args.dataset
    dataset_name = Path(args.input_data_dir) / args.dataset
    
    # Create directory if it doesn't exist
    if not data_path.exists():
        print(f"Directory does not exist, creating: {data_path}")
        data_path.mkdir(parents=True, exist_ok=True)
        
    # Set sequence size
    seq_size = args.seq_size

    print(f"Processing data: {data_path}, sequence length: {seq_size}")
    
    # load interactions
    train_df = pd.read_csv(dataset_name / 'train_interactions.csv')
    test_df  = pd.read_csv(dataset_name / 'test_interactions.csv')
    # load item map to get item_num
    with open(dataset_name / 'item_map.json', 'r', encoding='utf-8') as f:
        item_map = json.load(f)
    # item_map keys are str(original_id)-> new_id
    # find max mapped id
    item_ids = list(item_map.values())
    item_num = max(item_ids) + 1  # since mapping starts at 0
    pad_value = item_num  # use item_num as padding ID

    # build sequence DataFrames
    train_seq_df = build_seq_df(train_df, seq_size, pad_value)
    test_seq_df  = build_seq_df(test_df,  seq_size, pad_value)

    # save
    train_seq_df.to_pickle(data_path / 'train_data.df')
    test_seq_df.to_pickle(data_path / 'test_data.df')
    print(f"Saved train_data.df and test_data.df to {data_path} (seq_size: {seq_size}, pad_value: {pad_value})")
    # Output total sample counts
    print(f"Train samples: {len(train_seq_df)}, Test samples: {len(test_seq_df)}")
    
    # Create and save data statistics
    stats_data = {
        'seq_size': [seq_size],
        'item_num': [item_num],
        'pad_value': [pad_value],
        'train_samples': [len(train_seq_df)],
        'test_samples': [len(test_seq_df)]
    }
    stats_df = pd.DataFrame(stats_data)
    stats_df.to_pickle(data_path / 'data_statis.df')
    print(f"Saved data statistics to {data_path}/data_statis.df")
    print(stats_df)


if __name__ == '__main__':
    main() 