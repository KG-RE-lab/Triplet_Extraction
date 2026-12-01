#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Roundtrip 检查脚本
==================
目的：验证“三元组 -> 表格 -> 三元组”这一来回转换是否一致（即编码/解码方案是否无损）。

流程：
  1) 用 dataloader_utils.read_examples（data_sign='train' 分支）把每个样本的
     triple_list 编码成三张表：enr_table / en_table / htr_table （“转换成表格形式”）。
  2) 把这三张表当成模型 argmax 之后的结果，构造 one-hot logits，
     调用 evaluation_utils.get_pred_spo 解码出 (token 级) 三元组，
     再用 bert4keras 的 rematch 把 token 下标映射回原文（“通过 evaluation_utils 恢复”）。
  3) 把恢复出来的三元组集合与原始 triple_list 对比，统计是否一致（“看看一样不”）。

用法：
  python roundtrip_check.py --dataset 10_fold_cv2/fold_1 --split train --num 200
  python roundtrip_check.py --dataset 10_fold_cv2/fold_1 --split train --num -1   # 全量
  python roundtrip_check.py --show 5            # 多打印几个不一致的样本
"""
import os
import json
import argparse
import numpy as np

from bert4keras.tokenizers import Tokenizer

from dataloader_utils import json2list, read_examples
from evaluation_utils import get_pred_spo
from util import strip_accents


def build_args():
    p = argparse.ArgumentParser(description="triple <-> table roundtrip check")
    p.add_argument("--base_path", default="../dataset", type=str)
    p.add_argument("--dataset", default="10_fold_cv2/fold_1", type=str)
    p.add_argument("--split", default="train", type=str,
                   help="要检查的数据文件名(不含.json)，需走 train 编码分支，建议用 train")
    p.add_argument("--bert_vocab_path", default="../bert-large-cased/vocab.txt", type=str)
    p.add_argument("--max_len", default=100, type=int)
    p.add_argument("--num", default=200, type=int,
                   help="检查多少条样本，-1 表示全部")
    p.add_argument("--show", default=3, type=int,
                   help="打印多少个不一致样本的详情")
    return p.parse_args()


def one_hot_logits(table, num_classes):
    """把 [n, m] 的整型表格变成 [1, n, m, num_classes] 的 one-hot，
    使得对最后一维 argmax 能恢复出原表格。"""
    table = np.asarray(table, dtype=np.int64)
    n, m = table.shape
    logits = np.zeros((1, n, m, num_classes), dtype=np.float32)
    rows, cols = np.indices((n, m))
    logits[0, rows, cols, table] = 1.0
    return logits


def decode_to_text_triples(feat, text, tokens, tokenizer, id2predicate):
    """复刻 evaluation_utils.extract_spoes 的解码 + 映射逻辑，但输入是金标表格。"""
    enr_logits = one_hot_logits(feat.enr_table, num_classes=4)        # enr 取值 0..3
    en_logits = one_hot_logits(feat.en_table, num_classes=2)          # en 取值 0/1（实体边界）
    htr_logits = one_hot_logits(feat.htr_table, num_classes=6)        # htr 取值 0..5

    # input_ids / input_tokens 在 get_pred_spo 内部并未使用，传占位即可
    res = get_pred_spo(enr_logits, en_logits, htr_logits, None, [tokens])
    res_id = res[0]

    mapping = tokenizer.rematch(text, tokens)
    triples = set()
    for sh, st, r, oh, ot in res_id:
        if not (sh < len(mapping) and st < len(mapping)
                and oh < len(mapping) and ot < len(mapping)):
            continue
        if not (mapping[sh] and mapping[st] and mapping[oh] and mapping[ot]):
            continue
        s_start, s_end = mapping[sh][0], mapping[st][-1]
        o_start, o_end = mapping[oh][0], mapping[ot][-1]
        if s_start <= s_end and o_start <= o_end:
            s_text = text[s_start:s_end + 1]
            o_text = text[o_start:o_end + 1]
            triples.add((s_text, id2predicate[str(r)], o_text))
    return triples


def main():
    args = build_args()
    data_dir = os.path.join(args.base_path, args.dataset)

    with open(os.path.join(data_dir, "rel2id.json"), "r", encoding="utf-8") as f:
        rel2idx = json.load(f)[-1]
    id2predicate = {str(v): k for k, v in rel2idx.items()}

    tokenizer = Tokenizer(args.bert_vocab_path)
    examples = json2list(data_dir, args.split)
    if args.num >= 0:
        examples = examples[:args.num]

    total = len(examples)
    perfect = 0          # 完全一致的样本数
    n_gold = 0           # 原始三元组总数
    n_pred = 0           # 恢复三元组总数
    n_inter = 0          # 交集总数
    mismatch_samples = []

    for ex in examples:
        sample = ex.ex
        # 编码：triple_list -> 三张表
        feat = read_examples(ex, args, tokenizer, "train", rel2idx)
        # read_examples 内部已 strip_accents 并可能截断，复算 tokens 用于 rematch
        text = strip_accents(args.dataset, sample["text"])
        tokens = tokenizer.tokenize(text)
        if len(tokens) > args.max_len:
            tokens = tokens[:args.max_len]

        # 解码：三张表 -> 三元组
        pred = decode_to_text_triples(feat, text, tokens, tokenizer, id2predicate)

        # 原始三元组: (subject, predicate, object)，不含实体类型
        gold = set(
            (t[0], t[2], t[3]) if len(t) == 5 else (t[0], t[1], t[2])
            for t in sample["triple_list"])
        gold = {tuple(strip_accents(args.dataset, x) for x in t) for t in gold}

        inter = pred & gold
        n_gold += len(gold)
        n_pred += len(pred)
        n_inter += len(inter)
        if pred == gold:
            perfect += 1
        else:
            mismatch_samples.append((sample["text"], gold, pred))

    # 汇总
    print("=" * 60)
    print(f"数据集: {args.dataset}   文件: {args.split}.json   检查样本数: {total}")
    print("对比粒度: (s, p, o)")
    print("-" * 60)
    print(f"完全一致的样本: {perfect}/{total} "
          f"({(perfect / total * 100 if total else 0):.2f}%)")
    print(f"原始三元组总数 (gold): {n_gold}")
    print(f"恢复三元组总数 (pred): {n_pred}")
    print(f"两者交集         : {n_inter}")
    recall = n_inter / n_gold if n_gold else 0.0
    precision = n_inter / n_pred if n_pred else 0.0
    print(f"恢复率(召回 = 交集/gold): {recall * 100:.2f}%   "
          f"精确率(交集/pred): {precision * 100:.2f}%")
    if recall == 1.0 and precision == 1.0:
        print(">>> 结论: 完全一样，编码/解码无损 ✅")
    else:
        print(">>> 结论: 存在不一致，编码/解码非无损 ⚠️ (见下方样例)")
    print("=" * 60)

    # 打印若干不一致样本
    shown = 0
    for text, gold, pred in mismatch_samples:
        if shown >= args.show:
            break
        shown += 1
        print(f"\n[不一致样本 {shown}]")
        print(f"  text : {text}")
        miss = gold - pred   # 丢失（编码或解码没还原出来）
        extra = pred - gold  # 多出（解码多还原出来的）
        if miss:
            print(f"  丢失(gold有,pred无) {len(miss)}:")
            for t in sorted(miss):
                print(f"      {t}")
        if extra:
            print(f"  多出(pred有,gold无) {len(extra)}:")
            for t in sorted(extra):
                print(f"      {t}")


if __name__ == "__main__":
    main()
