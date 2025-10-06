from torch import nn as nn
import torch
from .embedding import BERTEmbedding
from .transformer import TransformerBlock
# from utils import fix_random_seed_as


class BERT(nn.Module):
    def __init__(self, args,n_items):
        super().__init__()

        # fix_random_seed_as(args.model_init_seed)
        # self.init_weights()

        max_len = args.bert_max_len
        num_items = n_items
        n_layers = args.bert_num_blocks
        heads = args.bert_num_heads
        vocab_size = num_items + 2
        hidden = args.bert_hidden_units
        self.hidden = hidden
        dropout = args.bert_dropout

        # embedding for BERT, sum of positional, segment, token embeddings
        self.embedding = BERTEmbedding(vocab_size=vocab_size, embed_size=self.hidden, max_len=max_len, dropout=dropout)

        # 位置嵌入单独拿出来用
        self.position = self.embedding.position  # [max_len, hidden]

        # multi-layers transformer blocks, deep network
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden, heads, hidden * 4, dropout) for _ in range(n_layers)])
        # output layer
        self.out = nn.Linear(hidden, num_items)
    def forward(self, x):
        mask = (x > 0).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)

        # embedding the indexed sequence to sequence of vectors
        
        x = self.embedding(x) # x是sequence

        # running over multiple transformer blocks
        for transformer in self.transformer_blocks:
            x = transformer.forward(x, mask)

        sequence_output = x[:,-1,:]  # take last hidden state [batch_size, hidden]
        scores = self.out(sequence_output)  # [batch_size, num_items]
        
        return sequence_output, scores

    
    def forward_from_embeddings(self, states, attn_mask=None):
        """
        states: [B, L, D] 连续输入 (比如 diffusion 生成的)
        attn_mask: [B, L]，1=有效, 0=pad
        """
        B, L, D = states.shape
        assert D == self.hidden, f"states dim {D} must match bert_hidden_units {self.hidden}"

        # 加位置嵌入
        pos_ids = torch.arange(L, device=states.device).unsqueeze(0).expand(B, L)  # [B,L]
        pos_emb = self.position(pos_ids)  # [B,L,H]
        x = states + pos_emb

        # dropout 保持一致
        x = self.embedding.dropout(x)

        # mask 构造
        if attn_mask is None:
            attn_mask = torch.ones(B, L, dtype=torch.long, device=states.device)

        mask = attn_mask.unsqueeze(1).repeat(1, L, 1).unsqueeze(1)  # [B,1,L,L]

        # Transformer 堆叠
        for transformer in self.transformer_blocks:
            x = transformer(x, mask)

        sequence_output = x[:, -1, :]  # [B,H]
        scores = self.out(sequence_output)  # [B,num_items]
        return sequence_output, scores


    def init_weights(self):
        pass
