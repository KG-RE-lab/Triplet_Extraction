import argparse
from main import *

parser = argparse.ArgumentParser(description='Model Controller')
parser.add_argument('--cuda_id', default="4", type=str)
parser.add_argument('--train', default="train", type=str)
parser.add_argument('--train_batch_size', default=6, type=int)
parser.add_argument('--val_batch_size', default=6, type=int)
parser.add_argument('--test_batch_size', default=6, type=int)
parser.add_argument('--learning_rate', default=2e-5, type=float)
parser.add_argument('--num_train_epochs', default=100, type=int)
parser.add_argument('--fix_bert_embeddings', default=False, type=bool)
parser.add_argument('--bert_vocab_path', default="../bert-large-cased/vocab.txt", type=str)
parser.add_argument('--bert_config_path', default="../bert-large-cased/config.json", type=str)
parser.add_argument('--bert_model_path', default="../bert-large-cased/pytorch_model.bin", type=str)
parser.add_argument('--max_len', default=100, type=int)
parser.add_argument('--warmup', default=0.0, type=float)
parser.add_argument('--weight_decay', default=0.0, type=float)
parser.add_argument('--max_grad_norm', default=1.0, type=float) 
parser.add_argument('--min_num', default=1e-7, type=float)
parser.add_argument('--base_path', default="../dataset/WebNLG", type=str)  
parser.add_argument('--dataset', default='WebNLG', type=str)
parser.add_argument('--file_id', default="WebNLG1", type=str)     


# 消融实验：不传 --ablate 即为不消融（完整模型）；传了则关闭对应模块，可多选  
# 可选值: cross_attention, sroca, table_enhance   
parser.add_argument('--ablate', nargs='*', default=[], metavar='MODULE',
                    choices=['cross_attention', 'sroca', 'table_enhance'],
                    help='消融实验。不传则不消融（完整模型）。传则关闭模块，可多选：cross_attention, sroca, table_enhance。例：--ablate cross_attention；--ablate cross_attention sroca')

# 串联实验：不传或 --serial none 走原有并行；传则两模块串联(顺序由值决定)
parser.add_argument('--serial', default='none', type=str,
                    choices=['none', 'sroca', 'table_enhance'],
                    help='串联实验。none=原有并行(默认)。sroca=sroca先执行(table->sroca->enhance)；table_enhance=enhance先执行(table->enhance->sroca)。串联模式下忽略 --ablate')


# pkill -f "run.py..*cuda_id=5"   python run.py --dataset=WebNLG --file_id=webnlg-table-sroca --cuda_id=1 --serial=sroca
   
args = parser.parse_args()


if args.train == "train":   
    train(args)
elif args.train == "test":
    test(args)
 
    