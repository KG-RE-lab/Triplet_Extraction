import json
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Dataset
from bert4keras.tokenizers import Tokenizer
from dataloader_utils import mul_process
from util import *


class FeatureDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


class CustomDataLoader(object):
    def __init__(self, args):
        self.args = args
        self.train_batch_size = args.train_batch_size
        self.val_batch_size = args.val_batch_size
        self.test_batch_size = args.test_batch_size
        self.data_dir = os.path.join(args.base_path, args.dataset)
        self.data_dir1 = os.path.join(args.base_path)
        self.data_dir2 = os.path.join(args.base_path,"test")
        self.max_seq_length = args.max_len
        self.tokenizer = Tokenizer(args.bert_vocab_path)

    @staticmethod
    def collate_fn_train(features):
        input_ids = [f.input_ids for f in features]
        input_mask = [f.input_mask for f in features]
        enr_table = [f.enr_table for f in features]
        enr_mask = [f.enr_mask for f in features]
        en_table = [f.en_table for f in features]
        en_mask = [f.en_mask for f in features]
        htr_table = [f.htr_table for f in features]
        htr_mask = [f.htr_mask for f in features]



        input_ids = sequence_padding(input_ids)
        input_mask = sequence_padding(input_mask)
        enr_table = matr_padding(enr_table)
        enr_mask = matr_padding(enr_mask)       
        en_table = mat_padding(en_table)
        en_mask = mat_padding(en_mask)
        htr_table = mat_padding(htr_table)
        htr_mask = mat_padding(htr_mask)

        tensors = [input_ids, input_mask, enr_table, enr_mask,en_table, en_mask, htr_table, htr_mask]
        
        return tensors

    @staticmethod
    def collate_fn_test(features):
        input_ids = [f.input_ids for f in features]
        input_mask = [f.input_mask for f in features]
        input_tokens = [f.input_tokens for f in features]
        ex = [f.ex for f in features]
        input_ids = sequence_padding(input_ids)
        input_mask = sequence_padding(input_mask)
        input_tokens = [np.array(i) for i in input_tokens]
        tensors = [input_ids, input_mask, input_tokens, ex]
        return tensors

    def get_features(self, data_sign):
        print("=*=" * 10)
        print("Loading {} data...".format(data_sign))
        rel2id_path = os.path.join(self.data_dir1, "rel2id.json")

        with open(rel2id_path, 'r', encoding='utf-8') as f_re:
            rel2idx = json.load(f_re)[-1]

        if data_sign in ("test", 'epo', 'seo', 'normal', '1', '2', '3', '4', '5'):
            # 优先使用 base_path/test 下的文件，不存在则回退到 base_path 根目录（WebNLG 布局）
            data_dir = self.data_dir2 if os.path.exists(
                os.path.join(self.data_dir2, data_sign + ".json")) else self.data_dir1
            features = mul_process(self.args, self.tokenizer, data_dir, data_sign, rel2idx)
        elif data_sign in ("train", "dev"):
            # 优先使用 base_path/<dataset> 下的文件，不存在则回退到 base_path 根目录（WebNLG 布局）
            data_dir = self.data_dir if os.path.exists(
                os.path.join(self.data_dir, data_sign + ".json")) else self.data_dir1
            features = mul_process(self.args, self.tokenizer, data_dir, data_sign, rel2idx)
        else:
            raise ValueError("please notice that the data can only be train/dev/val!!")

            
        return features

    def get_dataloader(self, data_sign):
        features = self.get_features(data_sign)
        dataset = FeatureDataset(features)
        print(f"{len(features)} {data_sign} data loaded!")
        print("=*=" * 10)
        if data_sign == "train":
            # datasampler = RandomSampler(dataset)
            dataloader = DataLoader(dataset, batch_size=self.train_batch_size,shuffle=True,
                                    collate_fn=self.collate_fn_train, num_workers=12)
        elif data_sign == "dev":
            datasampler = SequentialSampler(dataset)
            dataloader = DataLoader(dataset, sampler=datasampler, batch_size=self.val_batch_size,
                                    collate_fn=self.collate_fn_test, num_workers=6)
        elif data_sign in ("train", "dev", "test", 'epo', 'seo', 'normal', '1', '2', '3', '4', '5'):
            datasampler = SequentialSampler(dataset)
            dataloader = DataLoader(dataset, sampler=datasampler, batch_size=self.test_batch_size,
                                    collate_fn=self.collate_fn_test, num_workers=6)
        else:
            raise ValueError("please notice that the data can only be train/val/test !!")
        return dataloader
