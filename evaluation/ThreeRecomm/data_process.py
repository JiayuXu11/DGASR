import pandas as pd
import numpy as np
import gzip
import string
import re
import json


def parse(path):
  g = gzip.open(path, 'rb')
  for l in g:
    yield json.loads(l.strip()) # eval(l)


def getDF(path):
  i = 0
  df = {}
  for d in parse(path):
    df[i] = d
    i += 1
  return pd.DataFrame.from_dict(df, orient='index')

df = getDF('raw_data/All_Beauty/All_Beauty.jsonl.gz') # reviews_Beauty_5.json


def create_user_sequences(data, user_key='reviewerID', item_key='asin', time_key='unixReviewTime'):
    """Creates user interaction sequences sorted by time"""
    # Sort data by user and time
    data.sort_values(by=[user_key, time_key], ascending=True, inplace=True)
    
    # Group by user to create sequences
    grouped = data.groupby(user_key)
    
    # Assign sequence ID (same as user ID for sequence recommendation)
    data['sequence_id'] = data[user_key]
    
    return data


def train_test_split_for_sequence(data, user_key='reviewerID', item_key='asin', time_key='unixReviewTime', test_ratio=0.2, min_sequence_length=5):
    """
    Split sequences into train and test sets
    For each user, place last test_ratio portion of interactions into test set
    """
    users = data[user_key].unique()
    train_data = []
    test_data = []
    
    for user in users:
        user_data = data[data[user_key] == user].sort_values(by=time_key)
        
        # Only include users with enough interactions
        if len(user_data) < min_sequence_length:
            continue
            
        # Calculate split point
        split_idx = int(len(user_data) * (1 - test_ratio))
        if split_idx <= 0:
            continue
            
        # Split the data
        user_train = user_data.iloc[:split_idx].copy()
        user_test = user_data.iloc[split_idx:].copy()
        
        if len(user_train) >= min_sequence_length and len(user_test) > 0:
            train_data.append(user_train)
            test_data.append(user_test)
    
    # Combine all users' data
    train = pd.concat(train_data)
    test = pd.concat(test_data)
    
    return train, test

# Process data
data = create_user_sequences(df)
train, test = train_test_split_for_sequence(data)


# Create dictionaries for users and items
users = train['reviewerID'].unique()
user_dic = dict(zip(users, np.arange(len(users))))
np.save('user_dict.npy', user_dic)

items = train['asin'].unique()
item_dic = dict(zip(items, np.arange(len(items))))
np.save('item_dict.npy', item_dic)

# Process review text
train['review'] = train['reviewText'].apply(lambda x: re.sub(r'[{}]+'.format(string.punctuation), '', x).lower())
train['review_word'] = train['review'].apply(lambda x: list(x.split(' ')))
all_review = train['review_word'].tolist()
all_word = []
for x in all_review:
  all_word += x

word_list = list(set(all_word))
word_list = [x for x in word_list if x not in ['']]
word_dic = dict(zip(word_list, np.arange(len(word_list))))
np.save('word_dict.npy', word_dic)

df_word_dic = pd.DataFrame({'word': list(word_dic.keys()), 'word_id': list(word_dic.values())})
df_word_dic.sort_values(by=['word_id'], ascending=True, inplace=True)
df_word_dic[['word']].to_csv('vocab.txt', index=False)

# Map IDs
train['user_id'] = train['reviewerID'].apply(lambda x: user_dic[x])
test['user_id'] = test['reviewerID'].apply(lambda x: user_dic[x] if x in user_dic else -1)
train['item_id'] = train['asin'].apply(lambda x: item_dic[x])
test['item_id'] = test['asin'].apply(lambda x: item_dic[x] if x in item_dic else -1)

# Remove test entries with unknown users or items
test = test[(test['user_id'] != -1) & (test['item_id'] != -1)]

def trans(review, dic):
  return [dic[x] for x in review if x not in ['']]

train['review_word'] = train['review_word'].apply(lambda x: trans(x, word_dic))

print("Number of unique items:", len(train['asin'].unique()))

# Save processed data
train.to_csv('train.csv')
test.to_csv('test.csv')

# Create training and testing files
review = train[['user_id', 'item_id', 'review_word']]
review['review_word_str'] = review['review_word'].apply(lambda x: (' ').join('%s'%id for id in x))
del review['review_word']
review.to_csv('train.txt', sep='\t', index=None)

review = test[['user_id', 'item_id']]
review.to_csv('test.txt', sep='\t', index=None)

# Create sequence data for training models
minlen = 2
maxlen = 200  # Maximum sequence length

# Generate training sequences
train_sequences = []
train_targets = []
train_users = []

for user in train['user_id'].unique():
    user_items = train[train['user_id'] == user].sort_values(by='unixReviewTime')['item_id'].tolist()
    
    # Generate sequences of different lengths for training
    for i in range(minlen, min(len(user_items), maxlen)):
        seq = user_items[:i]
        target = user_items[i]
        train_sequences.append(seq)
        train_targets.append(target)
        train_users.append(user)
        '''
     # 不做数据增强的版本
    if len(user_items) < minlen + 1:  # Need at least minlen items as sequence and 1 as target
        continue
        
    # Only create one sequence per user - all items except the last one
    seq = user_items[:-1]
    if len(seq) > maxlen:
        seq = seq[-maxlen:]  # Only keep the most recent maxlen items
    
    target = user_items[-1]  # Last item is the target
    train_sequences.append(seq)
    train_targets.append(target)
    train_users.append(user)
    '''

# Generate test sequences
test_sequences = []
test_targets = []
test_users = []

for user in test['user_id'].unique():
    # Get user's training history
    user_train_items = train[train['user_id'] == user].sort_values(by='unixReviewTime')['item_id'].tolist()
    
    if len(user_train_items) < minlen:
        continue
        
    # Get user's test items
    user_test_items = test[test['user_id'] == user].sort_values(by='unixReviewTime')['item_id'].tolist()
    
    if not user_test_items:
        continue
    
    # For each test item, create a sequence from training plus previous test items
    sequence = user_train_items.copy()
    
    for i, item in enumerate(user_test_items[:-1]):
        if len(sequence) >= maxlen:
            sequence = sequence[-maxlen:]
        
        test_sequences.append(sequence.copy())
        test_targets.append(user_test_items[i])
        test_users.append(user)
        
        sequence.append(item)
        


    
    # Add the last prediction task
    if len(sequence) >= maxlen:
        sequence = sequence[-maxlen:]
    
    test_sequences.append(sequence)
    test_targets.append(user_test_items[-1])
    test_users.append(user)
    '''
    if len(sequence) > maxlen:
            sequence = sequence[-maxlen:]
    test_sequences.append(sequence)
    test_targets.append(user_test_items[0])
    test_users.append(user)
    '''

# Check sequence length distributions
train_lengths = [len(seq) for seq in train_sequences]
test_lengths = [len(seq) for seq in test_sequences]

from collections import Counter
train_distribution = dict(Counter(train_lengths))
test_distribution = dict(Counter(test_lengths))
print("Training sequence length distribution:", train_distribution)
print("Testing sequence length distribution:", test_distribution)

# Create DataFrames for sequences
train_sequence_df = pd.DataFrame({
    'sequence': train_sequences,
    'target': train_targets,
    'user': train_users,
    'length': train_lengths
})

test_sequence_df = pd.DataFrame({
    'sequence': test_sequences,
    'target': test_targets,
    'user': test_users,
    'length': test_lengths
})

# Add sequence IDs
train_sequence_df['sequence_id'] = np.arange(len(train_sequence_df))
test_sequence_df['sequence_id'] = np.arange(len(test_sequence_df))

# Save sequence data
train_sequence_df.to_csv('train_sequence.csv', index=None)
test_sequence_df.to_csv('test_sequence.csv', index=None)

print("Number of training sequences:", len(train_sequence_df))
print("Number of testing sequences:", len(test_sequence_df))

