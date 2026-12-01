import torch
import json
import numpy as np
from collections import Counter
from tqdm import tqdm
from bert4keras.tokenizers import Tokenizer
from util import strip_accents, console_enabled
def extract_spoes(batch, args, tokenizer, model, id2predicate, bert4tokenizer):


    _, _, batch_input_tokens, batch_ex = batch
    batch_input_ids, batch_input_mask = [torch.tensor(d).to("cuda") for d in batch[:-2]]

    model.to("cuda")
    model.eval()
    with torch.no_grad():
        enr_logits, en_logits, htr_logits = model(batch_input_ids, batch_input_mask)
        enr_logits = enr_logits.cpu().detach().numpy()
        en_logits = en_logits.cpu().detach().numpy()
        htr_logits = htr_logits.cpu().detach().numpy()
    res_id = get_pred_spo(enr_logits, en_logits, htr_logits, batch_input_ids, batch_input_tokens)
    batch_spo = [[] for _ in range(len(batch_ex))]
    for b, ex in enumerate(batch_ex):
        text = ex["text"]
        text = strip_accents(args.dataset,text)
        tokens = batch_input_tokens[b]
        mapping = bert4tokenizer.rematch(text, tokens)
        for sh, st, r, oh, ot in res_id[b]:
            if sh < len(mapping) and st < len(mapping) and oh < len(mapping) and ot < len(mapping):
                if mapping[sh] and mapping[st] and mapping[oh] and mapping[ot]:  # Check if sublists are not empty
                    s_start = mapping[sh][0]
                    s_end = mapping[st][-1]
                    o_start = mapping[oh][0]
                    o_end = mapping[ot][-1]
                    
                    if s_start <= s_end and o_start <= o_end:  # Validate indices
                        batch_spo[b].append(
                            (text[s_start:s_end + 1], id2predicate[str(r)], text[o_start:o_end + 1])
                        )

    return batch_spo

def get_pred_spo(enr_logits, en_logits, htr_logits, input_ids, input_tokens):
    """向量化解码（替代原 O(L^4*R) 纯 Python 四重循环，结果与原实现一致）
    en 表只表示实体边界（0=非实体，1=实体），不再携带实体类型。"""
    enr_table = enr_logits.argmax(axis=-1)      # [B, L, R]
    en_table = en_logits.argmax(axis=-1)        # [B, L, L]，1 表示该 token 是实体边界
    htr_table = htr_logits.argmax(axis=-1)      # [B, L, L]

    B, L = htr_table.shape[:2]
    res = [[] for _ in range(B)]
    enr_head = (enr_table == 1) | (enr_table == 3)   # [B, L, R] 主体侧
    enr_tail = (enr_table == 2) | (enr_table == 3)   # [B, L, R] 客体侧
    diag_idx = np.arange(L)

    for b in range(B):
        eh, et = enr_head[b], enr_tail[b]            # [L, R]
        en = en_table[b]                             # [L, L]
        diag_nonzero = en[diag_idx, diag_idx] != 0   # [L]

        # 情形 1：htr in [3,4,5]，单 token 实体对 (i,i)-(j,j)
        h1_pos = np.argwhere(
            (htr_table[b] == 3) | (htr_table[b] == 4) | (htr_table[b] == 5)
        )
        # 原实现 i, j 从 1 开始（跳过 CLS）
        h1_pos = h1_pos[(h1_pos[:, 0] >= 1) & (h1_pos[:, 1] >= 1)]
        for i, j in h1_pos:
            if not (diag_nonzero[i] and diag_nonzero[j]):
                continue
            rels = np.where(eh[i] & et[j])[0]
            for r in rels:
                res[b].append((i, i, r, j, j))

        # 情形 2：htr[i,j] in [2,5]，存在 (m,n) with htr[m,n] in [1,4], m<=i, n<=j
        h2_pos = np.argwhere(
            (htr_table[b] == 2) | (htr_table[b] == 5)
        )
        h14 = (htr_table[b] == 1) | (htr_table[b] == 4)
        if len(h2_pos) and h14.any():
            # 原实现 m,n 从 1 开始（跳过 CLS）
            h14_pos = np.argwhere(h14)
            h14_pos = h14_pos[(h14_pos[:, 0] >= 1) & (h14_pos[:, 1] >= 1)]
            if len(h14_pos):
                h2_pos = h2_pos[(h2_pos[:, 0] >= 1) & (h2_pos[:, 1] >= 1)]
                m_arr, n_arr = h14_pos[:, 0], h14_pos[:, 1]
                for i, j in h2_pos:
                    rr = eh[i] & et[j]               # [R]
                    if not rr.any():
                        continue
                    sel = (m_arr <= i) & (n_arr <= j)
                    if not sel.any():
                        continue
                    ms, ns = m_arr[sel], n_arr[sel]
                    # 每个候选 (m,n) 是否存在关系 r 使四处 enr 条件同时成立
                    ok_rel = eh[ms] & rr[np.newaxis, :] & et[ns]   # [k, R]
                    ok_en = (en[ms, i] != 0) & (en[ns, j] != 0)
                    for idx in np.where(ok_rel.any(axis=1) & ok_en)[0]:
                        m, n = ms[idx], ns[idx]
                        for r in np.where(ok_rel[idx])[0]:
                            res[b].append((m, i, r, n, j))

    return res





def evaluate(args, tokenizer, model, dataloader, evl_path, id2predicate, bert4tokenizer):
    # 严格三元组 (s, p, o) 完全匹配
    X, Y, Z = 1e-10, 1e-10, 1e-10
    # 实体对 (s, o) 匹配：只要求主体和客体实体对正确
    X_ep, Y_ep, Z_ep = 1e-10, 1e-10, 1e-10
    # 关系识别：只比较谓词/关系类型（按关系类型微观匹配，考虑重复）
    X_rel, Y_rel, Z_rel = 1e-10, 1e-10, 1e-10
    f = open(evl_path, 'w', encoding='utf-8')
    pbar = tqdm(dataloader, desc='eval', disable=not console_enabled())
    for batch in pbar:
        batch_ex = batch[-1]
        batch_spo = extract_spoes(batch, args, tokenizer, model, id2predicate, bert4tokenizer)
        for i, ex in enumerate(batch_ex):
            ex['text'] = strip_accents(args.dataset, ex['text'])
            # 预测三元组格式: (subject, predicate, object)
            R = set(batch_spo[i])
            # 标注三元组格式兼容两种:
            # [subject, subject_type, predicate, object, object_type] 或 WebNLG [subject, predicate, object]
            # 统一转换为 (subject, predicate, object) 进行严格评估
            T = set(
                (item[0], item[2], item[3]) if len(item) == 5 else (item[0], item[1], item[2])
                for item in ex['triple_list']
            )
            R = {tuple(strip_accents(args.dataset, x) for x in t) for t in R}
            T = {tuple(strip_accents(args.dataset, x) for x in t) for t in T}
            # 严格三元组
            X += len(R & T)
            Y += len(R)
            Z += len(T)
            # 实体对：(subject, object) 集合
            R_pairs = {(t[0], t[2]) for t in R}
            T_pairs = {(t[0], t[2]) for t in T}
            X_ep += len(R_pairs & T_pairs)
            Y_ep += len(R_pairs)
            Z_ep += len(T_pairs)
            # 关系识别：按关系类型计数，每个类型最多匹配 min(预测数, 标注数)
            R_rels = Counter(t[1] for t in R)
            T_rels = Counter(t[1] for t in T)
            all_rels = set(R_rels) | set(T_rels)
            X_rel += sum(min(R_rels[r], T_rels[r]) for r in all_rels)
            Y_rel += len(R)
            Z_rel += len(T)
            f1, precision, recall = 2 * X / (Y + Z), X / Y, X / Z
            f1_ep = 2 * X_ep / (Y_ep + Z_ep)
            f1_rel = 2 * X_rel / (Y_rel + Z_rel)
            pbar.set_postfix(f1=f'{f1:.6f}', precision=f'{precision:.6f}', recall=f'{recall:.6f}')
            s = json.dumps({
                'text': ex['text'],
                'triple_list': list(T),
                'triple_list_pred': list(R),
                'new': list(R - T),
                'lack': list(T - R),
            }, ensure_ascii=False, indent=4)
            f.write(s + '\n')
    f.close()
    # 严格三元组 P/R/F1
    f1, precision, recall = 2 * X / (Y + Z), X / Y, X / Z
    # 实体对 P/R/F1
    f1_ep, precision_ep, recall_ep = 2 * X_ep / (Y_ep + Z_ep), X_ep / Y_ep, X_ep / Z_ep
    # 关系识别 P/R/F1
    f1_rel, precision_rel, recall_rel = 2 * X_rel / (Y_rel + Z_rel), X_rel / Y_rel, X_rel / Z_rel
    return f1, precision, recall, f1_ep, precision_ep, recall_ep, f1_rel, precision_rel, recall_rel

