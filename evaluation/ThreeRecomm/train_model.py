from __future__ import absolute_import, division, print_function

import sys
import os
import argparse
from collections import namedtuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.distributions import Categorical

import numpy as np
from itertools import chain
import pandas as pd
import pickle
from functools import reduce
import warnings
warnings.filterwarnings('ignore')


from SRGNN import SRGNN
from GRU4REC import GRU4REC
from bert_modules.bert import BERT
from utils import *
import math
from sklearn.model_selection import train_test_split

logger = None

base_model='srgnn'

class SequenceDataLoader(object):
    '''a custom data loader for sequence recommendation data'''
    def __init__(self, data, batch_size):
        ## data:dataframe user:user_id sequence:list target:next_item_id
        self.users = np.array(data['user'].unique())
        self.data = data
        self.num_sequences = len(data)
        self.batch_size = batch_size
        self.reset()

    def reset(self):
        # reset the data loader to start generating batches from the beginning
        self._start_idx = 0
        self._has_next = True

    def has_next(self):
        # check if there are more batches to generate
        return self._has_next

    def get_batch(self, kz):
        # generate a batch of data
        if not self._has_next:
            return None
          
        end_idx = min(self._start_idx + self.batch_size, self.num_sequences)
        
        # extract sequences, user IDs, and targets from the data
        batch_sequences = self.data['sequence'].iloc[self._start_idx:end_idx].tolist()
        batch_users = self.data['user'].iloc[self._start_idx:end_idx].tolist()
        batch_target = self.data['target'].iloc[self._start_idx:end_idx]  # next item to predict
        batch_len = self.data['length'].iloc[self._start_idx:end_idx].tolist()  # sequence actual length
        batch_seq_ids = self.data['sequence_id'].iloc[self._start_idx:end_idx].tolist()
        
        # pad all sequences to have the same length
        padded_sequences = torch.zeros(end_idx-self._start_idx, max(batch_len)).long()
        for i, seq in enumerate(batch_sequences):
            padded_sequences[i, :batch_len[i]] = torch.LongTensor(seq)
        
        # update internal state for next call
        self._has_next = self._has_next and end_idx < self.num_sequences
        self._start_idx = end_idx
        
        # return the batch data
        return padded_sequences.transpose(0, 1), batch_len, torch.tensor(batch_target.tolist()).long(), batch_users, batch_seq_ids


def train(args):
    # path = './data/'
    path = ''
    train_data = pd.read_csv(path + 'train_sequence.csv')
    
    train_data['sequence'] = train_data['sequence'].apply(lambda x: eval(x))
    train_data['length'] = train_data['sequence'].apply(lambda x: len(x))
    train_data.sort_values(by=['length'], inplace=True, ascending=False)
    train_data.index = np.arange(len(train_data))
    train_data['sequence_id'] = np.arange(len(train_data))
    
    test_data = pd.read_csv(path + 'test_sequence.csv')
    test_data['sequence'] = test_data['sequence'].apply(lambda x: eval(x))
    test_data['length'] = test_data['sequence'].apply(lambda x: len(x))
    test_data.sort_values(by=['length'], inplace=True, ascending=False)
    test_data.index = np.arange(len(test_data))
    test_data['sequence_id'] = np.arange(len(test_data))
    
    train_sequences = np.array(train_data['sequence'])
    
    print("train_data_len:", len(train_sequences))
    print("test_data_len:", len(test_data))

    n_items = len(np.load(path + 'item_dict.npy', allow_pickle=True).item())
    print('n_items', n_items)
    
    if base_model == 'srgnn':
        model = SRGNN(args.embed_dim, n_items).to(args.device)
    elif base_model == 'gru4rec':
        model = GRU4REC(args.embed_dim, args.embed_dim, n_items).to(args.device)
    elif base_model == 'bert4rec':
        model = BERT(args, n_items).to(args.device)
        
    # Split training data into train and validation sets
    train_data, val_data = train_test_split(train_data, test_size=0.1)
    train_dataloader = SequenceDataLoader(train_data, args.batch_size)
    val_dataloader = SequenceDataLoader(val_data, args.batch_size)
    test_dataloader = SequenceDataLoader(test_data, 100)

    optimizer = optim.Adam(params=chain(model.parameters()), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    total_losses = []
    step = 0

    sequence_embeddings = {}
    last_hr = [0.0, 0.0, 0.0]
    last_ndcg = [0.0, 0.0, 0.0]

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_dataloader.reset()
        
        while train_dataloader.has_next():
            optimizer.zero_grad()
            batch_sequences, seq_length, targets, batch_users, batch_seq_ids = train_dataloader.get_batch(0)
            
            if base_model == 'srgnn':
                sequences = batch_sequences.transpose(0, 1)
                x = []
                batch = []
                senders, receivers = [], []
                i, j = 0, 0
                for sequence in sequences:
                    sender = []
                    nodes = {}
                    for node in sequence:
                        if node not in nodes:
                            nodes[node] = i
                            x.append([node])
                            i += 1
                        batch.append(j)
                        sender.append(nodes[node])
                    j += 1
                    receiver = sender[:]
                    if len(sender) != 1:
                        del sender[-1]
                        del receiver[0]
                    senders.extend(sender)
                    receivers.extend(receiver)
                edge_index = torch.tensor([senders, receivers], dtype=torch.long)
                x = torch.tensor(x, dtype=torch.long)
                batch = torch.tensor(batch, dtype=torch.long)
                sequence_rep, scores = model(x, edge_index, batch)
                
            elif base_model == 'gru4rec':
                sequence_rep, scores = model(batch_sequences.to(args.device), seq_length)
            elif base_model == 'bert4rec':
                if batch_sequences.shape[0] < 5:
                    batch_sequences = torch.cat((batch_sequences, torch.zeros(5-batch_sequences.shape[0], batch_sequences.shape[1], dtype=torch.long)))
                sequence_rep, scores = model(batch_sequences.transpose(0, 1).to(args.device))
            
            batch_sequences = batch_sequences.transpose(0, 1)
            # Store sequence embeddings
            emb_dict = dict(zip(batch_seq_ids, sequence_rep.tolist()))
            sequence_embeddings.update(emb_dict)
            
            # Learning rate decay
            lr = args.lr * max(1e-4, 1.0 - float(step) / (args.epochs * len(train_data) / args.batch_size))
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            
            loss = criterion(scores.to(args.device), targets.to(args.device))
            loss.backward()
            optimizer.step()

            total_losses.append(loss.item())
            step += 1

            # Report performance periodically
            if step > 0 and step % 100 == 0:
                avg_loss = np.mean(total_losses)
                total_losses = []
                logger.info(
                    'epoch/step={:d}/{:d}'.format(epoch, step) +
                    ' | loss={:.5f}'.format(avg_loss))
        
        # Save model directory if it doesn't exist
        if not os.path.isdir(base_model):
            os.makedirs(base_model)
        
        # Validate after each epoch  
        best_hr, best_ndcg = test(args, model, val_dataloader)
        if best_hr[0] > last_hr[0]:
            last_hr = best_hr
            last_ndcg = best_ndcg
            print("best_model ", epoch, 
                  "\nbest_hr@5,10,20", [float("{:.4f}".format(i)) for i in last_hr], 
                  "\nbest_ndcg@5,10,20", [float("{:.4f}".format(i)) for i in last_ndcg])
            model_file = '{}/recommend_model.ckpt'.format(base_model)
            torch.save(model.state_dict(), model_file)
            logger.info("Model saved to " + model_file)
    
    # Load best model and test
    model_file = '{}/recommend_model.ckpt'.format(base_model)
    model.load_state_dict(torch.load(model_file))
    print("Model loaded from " + model_file)
    test(args, model, test_dataloader)


def test(args, model, test_dataloader):
    model.eval()

    with torch.no_grad():
        all_targets = []
        hits, ndcgs = [], []
        hits10, ndcgs10 = [], []
        hits20, ndcgs20 = [], []
        test_dataloader.reset()
        sequence_embeddings = {}
        
        while test_dataloader.has_next():
            batch_sequences, seq_length, targets, batch_users, batch_seq_ids = test_dataloader.get_batch(0)
            
            if base_model == 'srgnn' or base_model == 'GCSAN':
                sequences = batch_sequences.transpose(0, 1)
                x = []
                batch = []
                senders, receivers = [], []
                i, j = 0, 0
                for sequence in sequences:
                    sender = []
                    nodes = {}
                    for node in sequence:
                        if node not in nodes:
                            nodes[node] = i
                            x.append([node])
                            i += 1
                        batch.append(j)
                        sender.append(nodes[node])
                    j += 1
                    receiver = sender[:]
                    if len(sender) != 1:
                        del sender[-1]
                        del receiver[0]
                    senders.extend(sender)
                    receivers.extend(receiver)
                edge_index = torch.tensor([senders, receivers], dtype=torch.long)
                x = torch.tensor(x, dtype=torch.long)
                batch = torch.tensor(batch, dtype=torch.long)
                sequence_rep, score = model(x, edge_index, batch)
            elif base_model == 'narm':
                sequence_rep, score = model(batch_sequences.to(args.device), seq_length)
            elif base_model == 'gru4rec':
                sequence_rep, score = model(batch_sequences.to(args.device), seq_length)
            elif base_model == 'bert4rec':
                if batch_sequences.shape[0] < 5:
                    batch_sequences = torch.cat((batch_sequences, torch.zeros(5-batch_sequences.shape[0], batch_sequences.shape[1], dtype=torch.long)))           
                sequence_rep, score = model(batch_sequences.transpose(0, 1).to(args.device))
  
            # Store sequence embeddings
            emb_dict = dict(zip(batch_seq_ids, sequence_rep.tolist()))
            sequence_embeddings.update(emb_dict)
            batch_sequences = batch_sequences.transpose(0, 1)
            
            all_targets.extend(targets)
            preds = score
            
            # Top-5 metrics
            topk_preds = torch.topk(preds, 5, dim=1)[1]
            for i, target in enumerate(targets):
                hits.append(get_hit_ratio(topk_preds[i], target, args))
                ndcgs.append(get_ndcg(topk_preds[i], target, args))
            
            # Top-10 metrics
            topk_preds = torch.topk(preds, 10, dim=1)[1]
            for i, target in enumerate(targets):
                hits10.append(get_hit_ratio(topk_preds[i], target, args))
                ndcgs10.append(get_ndcg(topk_preds[i], target, args))
            
            # Top-20 metrics
            topk_preds = torch.topk(preds, 20, dim=1)[1]
            for i, target in enumerate(targets):
                hits20.append(get_hit_ratio(topk_preds[i], target, args))
                ndcgs20.append(get_ndcg(topk_preds[i], target, args))

        # Calculate average metrics
        print("------test result------")
        avg_hit5 = np.mean(hits)*100
        avg_ndcg5 = np.mean(ndcgs)*100
        print("top-5-avg-hit", avg_hit5)
        print("top-5-avg-ndcg", avg_ndcg5)
        
        avg_hit10 = np.mean(hits10)*100
        avg_ndcg10 = np.mean(ndcgs10)*100
        print("top-10-avg-hit", avg_hit10)
        print("top-10-avg-ndcg", avg_ndcg10)
        
        avg_hit20 = np.mean(hits20)*100
        avg_ndcg20 = np.mean(ndcgs20)*100
        print("top-20-avg-hit", avg_hit20)
        print("top-20-avg-ndcg", avg_ndcg20)
    
    return [avg_hit5, avg_hit10, avg_hit20], [avg_ndcg5, avg_ndcg10, avg_ndcg20]

def get_hit_ratio(preds, target, args):
    target = target.to(args.device)
    preds = preds.to(args.device)
    if target in preds:
        return 1
    return 0


def get_ndcg(preds, target, args):
    target = target.to(args.device)
    preds = preds.to(args.device)
    for i in range(len(preds)):
        if preds[i] == target:
            return math.log(2) / math.log(i+2)
    return 0

# Calculate loss
def get_loss(score, target, criterion):
    device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
    entropy_loss = criterion(score, target)
    return entropy_loss

def main():
    boolean = lambda x: (str(x).lower() == 'true')
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=BEAUTY, help='One of {cell, beauty, cd}')
    parser.add_argument('--name', type=str, default='train_agent', help='directory name.')
    parser.add_argument('--seed', type=int, default=123, help='random seed.')
    parser.add_argument('--gpu', type=str, default='0', help='gpu device.')
    parser.add_argument('--epochs', type=int, default=100, help='Max number of epochs.')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size.')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
    parser.add_argument('--gamma', type=float, default=0.99, help='reward discount factor.')
    parser.add_argument('--hidden', type=int, nargs='*', default=400, help='number of samples')
    parser.add_argument('--hidden_size', type=int, nargs='*', default=200, help='hidden size')
    parser.add_argument('--embed_dim', type=int, default=400, help='item embedding size of NARM') 
    parser.add_argument('--add_products', type=boolean, default=True, help='Add predicted products up to 10')
    parser.add_argument('--topk', type=int, nargs='*', default=[100,1], help='number of samples')  
    
    parser.add_argument('--bert_max_len', type=int, default=76, help='Length of sequence for bert') # 保留了最长的
    parser.add_argument('--bert_num_blocks', type=int, default=2, help='Number of transformer layers')
    parser.add_argument('--bert_num_heads', type=int, default=5, help='Number of heads for multi-attention')
    parser.add_argument('--bert_dropout', type=float, default=0.1, help='Dropout probability to use throughout the model')
    parser.add_argument('--bert_hidden_units', type=int, default=400, help='Size of hidden vectors (d_model)')
    
    args = parser.parse_args()
    #os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'

    args.log_dir = '{}/{}'.format(TMP_DIR[args.dataset], args.name)
    if not os.path.isdir(args.log_dir):
        os.makedirs(args.log_dir)

    global logger
    logger = get_logger(args.log_dir + '/train_log.txt')
    logger.info(args)

    set_random_seed(args.seed)
    train(args)


if __name__ == '__main__':
    main()