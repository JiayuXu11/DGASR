from torch import nn as nn

from .embedding import BERTEmbedding
from .transformer import TransformerBlock
# from utils import fix_random_seed_as


class BERT(nn.Module):
    def __init__(self, args, n_items):
        super().__init__()

        # fix_random_seed_as(args.model_init_seed)
        # self.init_weights()

        max_len = args.bert_max_len
        num_items = n_items + 1
        n_layers = args.bert_num_blocks
        heads = args.bert_num_heads
        vocab_size = num_items + 2
        hidden = args.bert_hidden_units
        self.hidden = hidden
        dropout = args.bert_dropout

        # embedding for BERT, sum of positional, segment, token embeddings
        self.embedding = BERTEmbedding(vocab_size=vocab_size, embed_size=self.hidden, max_len=max_len, dropout=dropout)

        # multi-layers transformer blocks, deep network
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden, heads, hidden * 4, dropout) for _ in range(n_layers)])
            
        # output layer
        self.out = nn.Linear(hidden, num_items)

    def forward(self, x):
        # x shape: [seq_len, batch_size] -> [batch_size, seq_len]
        x = x.transpose(0, 1)  
        batch_size = x.size(0)
        seq_len = x.size(1)
        
        # Create attention mask
        mask = (x > 0).unsqueeze(1).repeat(1, seq_len, 1).unsqueeze(1)

        # embedding the indexed sequence to sequence of vectors
        x = self.embedding(x)  # [batch_size, seq_len, hidden]

        # running over multiple transformer blocks
        for transformer in self.transformer_blocks:
            x = transformer.forward(x, mask)
            
        sequence_output = x[:,-1,:]  # take last hidden state [batch_size, hidden]
        scores = self.out(sequence_output)  # [batch_size, num_items]
        
        return sequence_output, scores

    def init_weights(self):
        pass
