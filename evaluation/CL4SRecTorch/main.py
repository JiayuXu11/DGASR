import torch
import os
import argparse
import sys
from datetime import datetime
from time import time
import logging

sys.path.append('..')
from .trainer import Trainer
from .model import CL4SRec
from .data_iterator import TrainData, TestData
from .tool import trans_to_cuda, setup_seed

def get_args():
    if not sys.argv[0].endswith('main.py'):
        class Args:
            def __init__(self):
                self.gpu_id = 0
                self.dataset = 'ml-100k'
                self.model = 'CL4SRec'
                # contrastive learning
                self.cl_embs = 'concat'
                self.w_clloss = 0.1
                self.temp = 1
                self.aug_type = 'mcr'
                self.is_hard = True
                self.mask_p = 0.5
                self.crop_p = 0.6
                self.reorder_p = 0.2

                self.repeat_rec = 0
                self.num_layers = 2
                self.dropout_prob = 0.1
                self.filename = 'debug'
                self.random_seed = 42
                self.embedding_size = 64
                self.hidden_size = 64
                self.inner_size = 64
                self.batch_size = 512
                self.hidden_dropout_prob = 0.3
                self.attention_probs_dropout_prob = 0.3
                self.num_hidden_layers = 2
                self.num_attention_heads = 2
                self.hidden_act = 'gelu'
                self.lr = 0.001
                self.weight_decay = 0.000
                self.max_iter = 100
                self.maxlen = 50
                self.best_ckpt_path = 'runs/'
                self.log_dir = 'log_debug'
                self.loss_type = 'BCE'

                self.test_epoch = 1
                self.patience = 40
                self.max_epoch = 500
        return Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('--gpu_id', type=int, default=0)
        parser.add_argument('--dataset', type=str, default='ml-100k')
        parser.add_argument('--model', type=str, default='CL4SRec')
        # contrastive learning 
        parser.add_argument('--cl_embs', type=str, default='concat', help='concat | predict | mean')
        parser.add_argument('--w_clloss', type=float, default=0.1, help='the weight of cl loss')
        parser.add_argument('--temp', type=float, default=1)
        parser.add_argument('--aug_type', type=str, default= 'mcr',
                            help='mask | crop | reorder')
        parser.add_argument('--is_hard', type=bool, default=True)
        parser.add_argument('--mask_p', type=float, default=0.5)
        parser.add_argument('--crop_p', type=float, default=0.6)
        parser.add_argument('--reorder_p', type=float, default=0.2)

        parser.add_argument('--repeat_rec', type=int, default=0)
        parser.add_argument('--num_layers', type=int, default=2)
        parser.add_argument('--dropout_prob', type=float, default=0.25)
        parser.add_argument('--filename', type=str, default='debug', help='post filename')
        parser.add_argument('--random_seed', type=int, default=11)
        parser.add_argument('--embedding_size', type=int, default=64)
        parser.add_argument('--hidden_size', type=int, default=64)
        parser.add_argument('--inner_size', type=int, default=64)
        parser.add_argument('--batch_size', type=int, default=1024)
        parser.add_argument('--hidden_dropout_prob', type=float, default=0.5)
        parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.5)
        parser.add_argument('--num_hidden_layers', type=int, default=2)
        parser.add_argument('--num_attention_heads', type=int, default=2)
        parser.add_argument('--hidden_act', type=str, default='gelu')
        parser.add_argument('--lr', type=float, default=0.001, help='')
        parser.add_argument('--weight_decay', type=float, default=0.000, help='')
        parser.add_argument('--max_iter', type=int, default=100, help='(k)')
        parser.add_argument('--maxlen', type=int, default=50)
        parser.add_argument('--best_ckpt_path', type=str, default='runs/',
                            help='the direction to save ckpt')
        parser.add_argument('--log_dir', type=str, default='log_debug', help='the direction of log')
        parser.add_argument('--loss_type', type=str, default='BCE', help='CE | BCE')

        parser.add_argument('--test_epoch', type=int, default=1)
        parser.add_argument('--patience', type=int, default=40)
        parser.add_argument('--max_epoch', type=int, default=500)

        return parser.parse_args()



def main(pos_seqs=None, n_item=None, n_user=None, maxlen=None, orig_pos_seqs=None, poisoned_pos_seqs=None):
    # initial config and seed
    config = get_args()

    if n_item is not None:
        config.n_item = n_item
    if n_user is not None:
        config.n_user = n_user
    if maxlen is not None:
        config.maxlen = maxlen

    os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu_id)
    os.environ['CUDA_LAUNCH_BLOCKING']='1'
    SEED = config.random_seed
    setup_seed(SEED)

    # 恢复logger，只输出到控制台
    logging.basicConfig(format="%(asctime)s %(name)s:%(levelname)s:%(message)s", level=logging.INFO)
    logger = logging.getLogger(__name__)
    config.logger = logger

    # initial dataset
    if orig_pos_seqs is not None and poisoned_pos_seqs is not None:
        train_data = TrainData(config, orig_pos_seqs=orig_pos_seqs, poisoned_pos_seqs=poisoned_pos_seqs)
        valid_data = TestData(config, is_valid=True, pos_seqs=orig_pos_seqs)
        test_data = TestData(config, is_valid=False, pos_seqs=orig_pos_seqs)
    else:
        train_data = TrainData(config, pos_seqs=pos_seqs)
        valid_data = TestData(config, is_valid=True, pos_seqs=pos_seqs)
        test_data = TestData(config, is_valid=False, pos_seqs=pos_seqs)
    config.n_item = train_data.num_items if n_item is None else n_item

    # print("--------------------Configure Info:------------")
    # for arg in vars(config):
    #     print(f"{arg} : {getattr(config, arg)}")

    # initial model
    model = trans_to_cuda(CL4SRec(config))
    
    # initial trainer
    trainer = Trainer()

# ------------------train------------------------------
    best_metrics = [0]
    trials = 0
    best_epoch = 0

    for i in range(config.max_epoch):
        epoch = i + 1
        train_loss = trainer.train(epoch, None, model, train_data, config)
        print(f"Epoch {epoch} Train Loss: {train_loss}")
        
        if epoch % config.test_epoch == 0:
            metrics = trainer.eval(epoch, model, config, valid_data, [5, 20], phase='valid')
            print(f"Epoch {epoch} Valid Metrics: {metrics}")
            if metrics[-1] > best_metrics[-1]:
                best_epoch = epoch
                best_metrics = metrics
                trials = 0
            else:
                trials += 1
                # early stopping
                if trials > config.patience:
                    break

# ------------------test------------------------------
    print('-------------best valid in epoch {:d}-------------'.format(best_epoch))
    trainer.eval(epoch, model, config, valid_data, ks = [5, 20], phase='valid')
    print('------------test-----------------')
    trainer.eval(epoch, model, config, test_data, ks=[5, 20], phase='test')

    return model

if __name__ == "__main__":
    main()
