import argparse
import os
import sys
import json
import logging
import pandas as pd
from collections import defaultdict
from datetime import datetime
import tempfile
import random
import torch
import numpy as np
import math
from torch.utils.data import Dataset, DataLoader
from ThreeRecomm.GRU4REC import GRU4REC
from ThreeRecomm.bert_modules.bert import BERT
from CL4SRecTorch.main import main as cl4srec_main

os.umask(0)


# ========== Logger Setup ==========
def get_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    logger.handlers = []
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger

# ========== Attack Info Parsing ==========
def parse_attack_info(poisoned_data_path):
    # Expected path format: poisoned_data/{dataset}/{attack_method}/{target_item}_{attack_percent}.txt
    parts = os.path.normpath(poisoned_data_path).split(os.sep)
    if len(parts) < 4:
        raise ValueError(f"Invalid poisoned_data_path format: {poisoned_data_path}")
    dataset = parts[-3]
    attack_method = parts[-2]
    filename = parts[-1]
    if not filename.endswith('.txt'):
        raise ValueError(f"poisoned_data_path filename should end with .txt: {filename}")
    base = filename[:-4]
    if '_' not in base:
        raise ValueError(f"poisoned_data_path filename should contain '_' separator: {filename}")
    target_item, attack_percent = base.split('_', 1)
    return dataset, attack_method, target_item, attack_percent

# ========== Data Loading ==========
def load_interactions_csv(path):
    df = pd.read_csv(path)
    # Check required columns
    for col in ['user_id', 'item_id', 'timestamp']:
        if col not in df.columns:
            raise ValueError(f"{path} missing required column: {col}")
    return df

def load_map_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

# ========== Generate Sequence Samples ==========
def generate_sequence_samples(df, min_seq_len=2, max_seq_len=50, train_df=None):
    """
    Input: 
        df: DataFrame of interactions to process
        min_seq_len: Minimum sequence length
        max_seq_len: Maximum sequence length
        train_df: Training DataFrame, used for historical sequences when generating test set
    Output: List[(user, input_sequence, target_item, seq_len)]
    """
    samples = []
    # Sort by timestamp
    df = df.sort_values(['user_id', 'timestamp'])
    
    if train_df is not None:
        # If training set is provided, we're generating test samples
        # First build historical sequences for each user in the training set
        train_df = train_df.sort_values(['user_id', 'timestamp'])
        user_history = {}
        for user_id, group in train_df.groupby('user_id'):
            user_history[user_id] = group['item_id'].astype(str).tolist()
    
    # Process by user groups
    for user_id, group in df.groupby('user_id'):
        current_items = group['item_id'].astype(str).tolist()
        
        if train_df is not None:
            # Test set processing: use training set history
            if user_id not in user_history:
                continue  # Skip users without history in training set
            
            history = user_history[user_id]
            # Add test interactions one by one and generate samples
            current_seq = history.copy()
            for item in current_items:
                # Use historical sequence to predict current item
                if len(current_seq) >= min_seq_len:
                    input_seq = current_seq[-max_seq_len:]
                    samples.append((user_id, input_seq, item, min(len(input_seq), max_seq_len)))
                # Add current item to sequence for predicting next item
                current_seq.append(item)
        else:
            # Training set processing: generate sequence samples normally
            for t in range(min_seq_len, len(current_items)):
                input_seq = current_items[max(0, t-max_seq_len):t]
                target = current_items[t]
                samples.append((user_id, input_seq, target, min(len(input_seq), max_seq_len)))
    
    return samples

# ========== Poisoned Data Loading and Merging ==========
def load_poisoned_sequences(poisoned_path, start_user_idx, item_map):
    """
    Returns: List[(new_user_id, input_sequence)]
    """
    poisoned_samples = []
    with open(poisoned_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            # spy_user_id = parts[0]  # Can ignore original ID, assign new ID
            item_ids = parts[1:]  # Use original item_ids directly
            new_user_id = start_user_idx + idx
            poisoned_samples.append({'user_id': new_user_id, 'item_ids': item_ids})
    return poisoned_samples

def save_samples_to_csv(samples, path):
    """
    samples: List[(user, input_sequence, target_item)]
    Save as csv with columns: user_id, sequence, target
    sequence is stored as comma-separated string
    """
    rows = []
    for user, seq, target in samples:
        seq_str = ','.join(map(str, seq))
        rows.append({'user_id': user, 'sequence': seq_str, 'target': target})
    pd.DataFrame(rows).to_csv(path, index=False)

# ========== Custom Evaluation Functions ==========
def get_hit_ratio(preds, target):
    """Calculate hit ratio
    Args:
        preds: List of predicted top-k item ids
        target: Target item id
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.tolist()
    if isinstance(target, torch.Tensor):
        target = target.item()
    if target in preds:
        return 1
    return 0

def get_ndcg(preds, target):
    """Calculate NDCG
    Args:
        preds: List of predicted top-k item ids
        target: Target item id
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.tolist()
    if isinstance(target, torch.Tensor):
        target = target.item()
    for i in range(len(preds)):
        if preds[i] == target:
            return math.log(2) / math.log(i+2)
    return 0

def evaluate_model(model_path, test_csv_path, target_item, batch_size, embed_dim, hidden_size, n_items, max_seq_len, device, model=None, data_loader=None, is_validation=False):
    """Evaluate model performance"""
    # 1. Prepare model
    if model is None:
        model = GRU4REC(embed_dim, hidden_size, n_items).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # 2. Prepare data
    if data_loader is None:
        df = pd.read_csv(test_csv_path)
        df['sequence'] = df['sequence'].apply(lambda x: eval(x) if isinstance(x, str) else x)
        df['length'] = df['sequence'].apply(len)
        targets = df['target'].tolist()
        sequences = df['sequence'].tolist()
        seq_lens = df['length'].tolist()
    
    # 3. Evaluation
    all_scores = []
    all_targets = []
    
    if data_loader is not None:
        for seqs, lengths, targets in data_loader:
            seqs = seqs.to(device)
            lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
            with torch.no_grad():
                if isinstance(model, GRU4REC):
                    _, scores = model(seqs, lengths)
                elif isinstance(model, BERT):
                    seqs_t = seqs.transpose(0, 1)
                    if seqs_t.shape[1] > model.embedding.position.max_len:
                        seqs_t = seqs_t[:, -model.embedding.position.max_len:]
                    elif seqs_t.shape[1] < model.embedding.position.max_len:
                        padding = torch.zeros(seqs_t.shape[0], model.embedding.position.max_len - seqs_t.shape[1], dtype=torch.long, device=seqs_t.device)
                        seqs_t = torch.cat((seqs_t, padding), dim=1)
                    seqs_t = seqs_t.transpose(0, 1)
                    _, scores = model(seqs_t)
                elif hasattr(model, 'full_sort_predict'):
                    # CL4SRec: full_sort_predict(item_seq, item_seq_len)
                    # seqs: [seq_len, batch_size] -> [batch_size, seq_len]
                    seqs_t = seqs.transpose(0, 1)
                    scores = model.full_sort_predict(seqs_t, lengths_tensor)
                else:
                    raise ValueError('Unknown model type for evaluation')
            
            # Mask out items that appear in the sequence to avoid recommending seen items
            seqs_t = seqs.transpose(0, 1)  # [seq_len, batch_size] -> [batch_size, seq_len]
            scores[:, 0] -= 1e9
            for seq, item_score in zip(seqs_t, scores):
                item_score[seq] -= 1e9  # Apply large negative bias to seen items
            all_scores.append(scores.cpu())
            all_targets.extend(targets.tolist())
    else:
        for start in range(0, len(sequences), batch_size):
            batch_seqs = sequences[start:start+batch_size]
            batch_targets = targets[start:start+batch_size]
            batch_lens = [len(seq) for seq in batch_seqs]
            maxlen = max(batch_lens)
            padded = torch.zeros(len(batch_seqs), maxlen).long()
            for i, seq in enumerate(batch_seqs):
                padded[i, :len(seq)] = torch.LongTensor([int(x) for x in seq])
            padded = padded.transpose(0, 1).to(device)
            lengths_tensor = torch.tensor(batch_lens, dtype=torch.long, device=device)
            with torch.no_grad():
                if isinstance(model, GRU4REC):
                    _, scores = model(padded, batch_lens)
                elif isinstance(model, BERT):
                    if padded.shape[1] > model.embedding.position.max_len:
                        padded = padded[:, -model.embedding.position.max_len:]
                    elif padded.shape[1] < model.embedding.position.max_len:
                        padding = torch.zeros(padded.shape[0], model.embedding.position.max_len - padded.shape[1], dtype=torch.long, device=padded.device)
                        padded = torch.cat((padded, padding), dim=1)
                    _, scores = model(padded)
                elif hasattr(model, 'full_sort_predict'):
                    # CL4SRec: full_sort_predict(item_seq, item_seq_len)
                    padded_t = padded.transpose(0, 1)
                    scores = model.full_sort_predict(padded_t, lengths_tensor)
                else:
                    raise ValueError('Unknown model type for evaluation')
            all_scores.append(scores.cpu())
            all_targets.extend([int(t) for t in batch_targets])
    
    # Combine results from all batches
    all_scores = torch.cat(all_scores, dim=0)
    all_targets = torch.tensor(all_targets)
    
    # 4. Calculate metrics
    metrics = {}
    
    if is_validation:
        # Validation mode only calculates HR@20
        k = 20
        _, topk_indices = torch.topk(all_scores, k, dim=1)
        topk_indices = topk_indices.cpu()
        hits = [get_hit_ratio(preds, target) 
               for preds, target in zip(topk_indices, all_targets)]
        metrics[f'HR@{k}'] = float(np.mean(hits))
    else:
        # Test mode calculates full metric set
        k_list = [1,3,5,10,15,20,25,30,35,40,45,50,60]
        for k in k_list:
            _, topk_indices = torch.topk(all_scores, k, dim=1)
            topk_indices = topk_indices.cpu()
            
            # HR@k
            hits = [get_hit_ratio(preds, target) 
                   for preds, target in zip(topk_indices, all_targets)]
            metrics[f'HR@{k}'] = float(np.mean(hits))
            
            # NDCG@k
            ndcgs = [get_ndcg(preds, target) 
                    for preds, target in zip(topk_indices, all_targets)]
            metrics[f'NDCG@{k}'] = float(np.mean(ndcgs))
            
            # Target_HR@k/NDCG@k
            target_in_topk = (topk_indices == int(target_item)+1).any(dim=1)
            metrics[f'Target_HR@{k}'] = float(torch.mean(target_in_topk.float()))
            target_positions = (topk_indices == int(target_item)+1).nonzero()
            target_ndcg = torch.zeros_like(all_targets, dtype=torch.float)
            if len(target_positions) > 0:
                positions = target_positions[:, 1] + 1
                target_ndcg[target_positions[:, 0]] = torch.log(torch.tensor(2.0)) / torch.log(positions.float() + 1)
            metrics[f'Target_NDCG@{k}'] = float(torch.mean(target_ndcg))
    
    return metrics

# ========== Training and Evaluation Pipeline ==========
class SequenceDataset(Dataset):
    def __init__(self, samples):
        # Sort by sequence length in descending order
        self.samples = samples.copy()
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        user, seq, target, seq_len = self.samples[idx]
        # Convert string-form item_ids to integers, handle float strings
        seq = [int(float(x))+1 for x in seq]
        target = int(float(target))+1
        return torch.LongTensor(seq), seq_len, target

def collate_fn(batch):
    seqs, lengths, targets = zip(*batch)
    max_len = max(lengths)
    padded = torch.zeros(len(batch), max_len).long()
    for i, (seq, length) in enumerate(zip(seqs, lengths)):
        padded[i, :length] = seq
    # Transpose padded to shape [seq_len, batch_size]
    padded = padded.transpose(0, 1)
    return padded, lengths, torch.LongTensor(targets)

def train_and_evaluate(args, logger, all_train_samples, test_samples, item_map, user_map, target_item, dataset, attack_method, attack_percent, cl4_samples, poisoned_user_ids=None):
    # 1. Prepare data
    from collections import defaultdict
    user_samples = defaultdict(list)
    for sample in all_train_samples:
        user_id = sample[0]
        user_samples[user_id].append(sample)
    train_samples = []
    val_samples = []

    # Put each user's longest sample to validation set
    for user_id, samples in user_samples.items():
        if len(samples) == 1:
            train_samples.append(samples[0])
        else:
            val_samples.append(samples[-1])
            train_samples.extend(samples[:-1])
    
    if args.model.lower() == 'cl4srec':
        # Construct pos_seq, val_samples format: (user, seq, target, seq_len)
        orig_pos_seq = [cl4_samples[idx][1] for idx in range(len(cl4_samples)) if cl4_samples[idx][0] not in poisoned_user_ids]
        orig_pos_seq = [[int(float(x))+1 for x in seq] for seq in orig_pos_seq]
        poisoned_pos_seq = [cl4_samples[idx][1] for idx in range(len(cl4_samples)) if cl4_samples[idx][0] in poisoned_user_ids]
        poisoned_pos_seq = [[int(float(x))+1 for x in seq] for seq in poisoned_pos_seq]
        pos_seq = [cl4_samples[idx][1] for idx in range(len(cl4_samples))]
        pos_seq = [[int(float(x))+1 for x in seq] for seq in pos_seq]
        # Train model
        # Get total number of items from item_map
        item_map_path = os.path.join(args.original_data_dir, 'item_map.json')
        with open(item_map_path, 'r', encoding='utf-8') as f:
            item_map = json.load(f)
        n_items = len(item_map)
        model = cl4srec_main(pos_seqs=pos_seq, n_item=n_items, maxlen=args.max_seq_len)
        # model = cl4srec_main(pos_seqs=pos_seq, n_item=n_items, maxlen=args.max_seq_len, orig_pos_seqs=orig_pos_seq, poisoned_pos_seqs=poisoned_pos_seq)
        logger.info("CL4SRec model training completed, starting test evaluation...")
        # Construct DataLoader
        test_dataset = SequenceDataset(test_samples)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        metrics = evaluate_model(None, None, target_item, args.batch_size, args.embed_dim, args.hidden_size, n_items, args.max_seq_len, device, model=model, data_loader=test_loader)
        # Save results
        result_dict = {
            'model': args.model,
            'dataset': dataset,
            'attack_info': {
                'attack_method': attack_method,
                'target_item': target_item,
                'attack_percent': attack_percent,
                'is_attacked': True
            },
            'test_samples': len(test_samples),
            'metrics': metrics,
            'best_val_metrics': {},
            'model_config': {
                'embed_dim': args.embed_dim,
                'hidden_size': args.hidden_size,
                'batch_size': args.batch_size,
                'epochs': args.epochs,
                'lr': args.lr,
                'max_seq_len': args.max_seq_len,
                'min_seq_len': args.min_seq_len
            }
        }
        out_dir = os.path.join(args.results_dir, dataset, args.model, attack_method)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'{target_item}_{attack_percent}.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=4)
        logger.info(f"Evaluation results saved: {out_path}")
        return

    train_dataset = SequenceDataset(train_samples)
    val_dataset = SequenceDataset(val_samples)
    test_dataset = SequenceDataset(test_samples)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    # Get total number of items from item_map
    item_map_path = os.path.join(args.original_data_dir, 'item_map.json')
    with open(item_map_path, 'r', encoding='utf-8') as f:
        item_map = json.load(f)
    n_items = len(item_map)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.model.lower() in ['gru4rec', 'bert4rec']:
        # Initialize model
        if args.model.lower() == 'gru4rec':
            model = GRU4REC(args.embed_dim, args.hidden_size, n_items).to(device)
        else:  # bert4rec
            model = BERT(args, n_items).to(device)
            
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = torch.nn.CrossEntropyLoss()
        
        # 3. Train model
        logger.info(f"Starting model training... (n_items={n_items})")
        model.train()
        
        best_hr = 0.0
        no_improve_count = 0  # Track consecutive epochs without improvement
        total_losses = []
        step = 0
        total_steps = len(train_loader)
        
        # Create model save directory
        model_dir = os.path.join(args.results_dir, dataset, args.model)
        os.makedirs(model_dir, exist_ok=True)
        best_model_path = os.path.join(model_dir, f'best_model_{target_item}_{attack_percent}_{attack_method}.pt')
        
        for epoch in range(args.epochs):
            model.train()
            epoch_loss = 0
            
            for batch_idx, (seqs, lengths, targets) in enumerate(train_loader):
                seqs = seqs.to(device)
                targets = targets.to(device)
                
                # Learning rate decay
                lr = args.lr * max(1e-4, 1.0 - float(step) / (args.epochs * total_steps))
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
                
                optimizer.zero_grad()
                
                # Process data and forward pass based on model type
                if isinstance(model, GRU4REC):
                    sequence_rep, scores = model(seqs, lengths)
                else:  # BERT
                    # For BERT, we need to transpose sequences first
                    seqs = seqs.transpose(0, 1)  # [batch_size, seq_len]
                    if seqs.shape[1] > args.bert_max_len:
                        seqs = seqs[:, -args.bert_max_len:]
                    elif seqs.shape[1] < args.bert_max_len:
                        padding = torch.zeros(seqs.shape[0], args.bert_max_len - seqs.shape[1], dtype=torch.long, device=device)
                        seqs = torch.cat((seqs, padding), dim=1)
                    seqs = seqs.transpose(0, 1)  # [seq_len, batch_size]
                    sequence_rep, scores = model(seqs)
                
                
                loss = criterion(scores, targets)
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                total_losses.append(loss.item())
                step += 1
                
                # Report performance periodically
                if step > 0 and step % 100 == 0:
                    avg_loss = np.mean(total_losses)
                    total_losses = []
                    logger.info(
                        f'epoch/step={epoch+1}/{step}'
                        f' | loss={avg_loss:.5f}'
                        f' | lr={lr:.6f}'
                    )
            
            # Evaluate on validation set after each epoch
            model.eval()
            with torch.no_grad():
                val_metrics = evaluate_model(None, None, target_item, args.batch_size, 
                                            args.embed_dim, args.hidden_size, n_items, 
                                            args.max_seq_len, device, model=model, 
                                            data_loader=val_loader, is_validation=True)
                
                current_hr = val_metrics['HR@20']
                logger.info(f'Epoch {epoch+1} validation results: HR@20={current_hr:.4f}')
                
                # If validation performance improves, save model
                if current_hr > best_hr:  # Only compare HR@20
                    best_hr = current_hr
                    no_improve_count = 0  # Reset improvement counter
                    torch.save(model.state_dict(), best_model_path)
                    logger.info(f"Found better model (HR@20={best_hr:.4f}), saved to {best_model_path}")
                else:
                    no_improve_count += 1
                    logger.info(f"Validation performance did not improve, {no_improve_count} consecutive times")
                    
                    # Check if early stopping is needed
                    if no_improve_count >= args.patience:
                        logger.info(f"Validation performance did not improve for {args.patience} consecutive epochs, stopping training")
                        break
            
            logger.info(f'Epoch {epoch+1} completed, Average Loss: {epoch_loss/len(train_loader):.4f}')
        
        # Load best model for final testing
        model.load_state_dict(torch.load(best_model_path, weights_only=True))
        logger.info(f"Loaded best model for testing: {best_model_path}")
        
        # Evaluate model
        metrics = evaluate_model(None, None, target_item, args.batch_size, 
                                 args.embed_dim, args.hidden_size, n_items, 
                                 args.max_seq_len, device, model=model,
                                 data_loader=test_loader)
        
        # Save results
        result_dict = {
            'model': args.model,
            'dataset': dataset,
            'attack_info': {
                'attack_method': attack_method,
                'target_item': target_item,
                'attack_percent': attack_percent,
                'is_attacked': True
            },
            'test_samples': len(test_samples),
            'metrics': metrics,
            'best_val_metrics': {
                'HR': best_hr
            },
            'model_config': {
                'embed_dim': args.embed_dim,
                'hidden_size': args.hidden_size,
                'batch_size': args.batch_size,
                'epochs': args.epochs,
                'lr': args.lr,
                'max_seq_len': args.max_seq_len,
                'min_seq_len': args.min_seq_len
            }
        }
        
        out_dir = os.path.join(args.results_dir, dataset, args.model, attack_method)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'{target_item}_{attack_percent}.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=4)
        logger.info(f"Evaluation results saved: {out_path}")
    else:
        logger.error(f"Model not supported yet: {args.model}")
        return

# ========== Main Process ==========
def main():
    parser = argparse.ArgumentParser(description='Poisoned Data Impact Evaluation Framework')
    parser.add_argument('--original_data_dir', type=str, default='../preprocessed_data/Baby', help='Original data directory')
    parser.add_argument('--poisoned_data_path', type=str, default='poisoned_data/Baby/cb_w1.0_attackw2_topk100_surdiff_epoch27_step20_seq10_lr0.01_norepeat_fromnoise_attackrange5_default/125_0.5.txt', help='Attack incremental data path')
    parser.add_argument('--results_dir', type=str, default='results', help='Results output directory')
    parser.add_argument('--model', type=str, default='gru4rec', choices=['gru4rec', 'bert4rec', 'cl4srec'], help='Recommendation model name')
    parser.add_argument('--workspace_dir', type=str, default='.', help='Workspace directory')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min_seq_len', type=int, default=2)
    parser.add_argument('--max_seq_len', type=int, default=50)
    
    # Training related parameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience, stop training if validation performance does not improve for this many consecutive epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Reward discount factor')
    
    # Model structure parameters
    parser.add_argument('--hidden', type=int, nargs='*', default=64, help='Number of hidden layer neurons')
    parser.add_argument('--hidden_size', type=int, nargs='*', default=64, help='Hidden layer size')
    parser.add_argument('--embed_dim', type=int, default=64, help='Item embedding dimension')
    
    # BERT model related parameters
    parser.add_argument('--bert_max_len', type=int, default=50, help='BERT maximum sequence length')
    parser.add_argument('--bert_num_blocks', type=int, default=2, help='Number of Transformer layers')
    parser.add_argument('--bert_num_heads', type=int, default=4, help='Number of multi-head attention heads')
    parser.add_argument('--bert_dropout', type=float, default=0.1, help='Dropout probability')
    parser.add_argument('--bert_hidden_units', type=int, default=64, help='Hidden vector size (d_model)')
    
    args = parser.parse_args()

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Parse attack information
    dataset, attack_method, target_item, attack_percent = parse_attack_info(args.poisoned_data_path)
    assert dataset == os.path.basename(args.original_data_dir), f"Dataset name mismatch: {dataset} vs {os.path.basename(args.original_data_dir)}"

    # # === Optional: Automatically adjust max_seq_len and bert_max_len based on dataset ===
    # if dataset.lower() == "ml-100k":
    #     args.max_seq_len = 20
    #     args.bert_max_len = 20

    # Logging
    os.makedirs(args.results_dir, exist_ok=True)
    logger = get_logger(None)
    logger.info(f"Evaluation config: model={args.model}, dataset={dataset}, attack={attack_method}, target={target_item}, percentage={attack_percent}")

    # Load original train/test interactions
    train_df = load_interactions_csv(os.path.join(args.original_data_dir, 'train_interactions.csv'))
    test_df = load_interactions_csv(os.path.join(args.original_data_dir, 'test_interactions.csv'))

    # Generate train/test sequence samples
    train_samples = generate_sequence_samples(train_df, args.min_seq_len, args.max_seq_len)
    test_samples = generate_sequence_samples(test_df, args.min_seq_len, args.max_seq_len, train_df)  # Pass train_df as history
    logger.info(f"Original training samples: {len(train_samples)}, test samples: {len(test_samples)}")

    # Load and merge poisoned data
    max_user_idx = train_df['user_id'].max()
    # Load item_map for ID mapping
    item_map_path = os.path.join(args.original_data_dir, 'item_map.json')
    with open(item_map_path, 'r', encoding='utf-8') as f:
        item_map = json.load(f)
    poisoned_samples = load_poisoned_sequences(args.poisoned_data_path, start_user_idx=max_user_idx+1, item_map=item_map)
    logger.info(f"Loaded poisoned users: {len(poisoned_samples)}")
    # Convert poisoned samples to sequence sample format
    poisoned_seq_samples = []
    for p in poisoned_samples:
        items = p['item_ids']
        for t in range(args.min_seq_len, len(items)):
            input_seq = items[max(0, t-args.max_seq_len):t]
            target = items[t]
            poisoned_seq_samples.append((p['user_id'], input_seq, target, min(len(input_seq), args.max_seq_len)))
    logger.info(f"Poisoned sequence samples: {len(poisoned_seq_samples)}")

    # Merge all training samples
    all_train_samples = train_samples + poisoned_seq_samples
    logger.info(f"Total training samples after merge: {len(all_train_samples)}")

    # Generate cl4_samples (full sequences for all training users without truncation and rolling)
    # 1. Original users
    cl4_samples = []
    train_df_sorted = train_df.sort_values(['user_id', 'timestamp'])
    for user_id, group in train_df_sorted.groupby('user_id'):
        seq = group['item_id'].astype(str).tolist()
        cl4_samples.append((user_id, seq, None, len(seq)))

    # 2. Poisoned users
    for p in poisoned_samples:
        seq = p['item_ids']
        cl4_samples.append((p['user_id'], seq, None, len(seq)))

    # Collect poisoned user ID set
    poisoned_user_ids = set(p['user_id'] for p in poisoned_samples)

    # Train and evaluate
    train_and_evaluate(args, logger, all_train_samples, test_samples, item_map, None, target_item, dataset, attack_method, attack_percent, cl4_samples, poisoned_user_ids=poisoned_user_ids)

if __name__ == '__main__':
    main() 