# PLGF 数据说明

本仓库**不包含完整数据集**（NYT / NYT_star / WebNLG / WebNLG_star）。仅
在 [`WebNLG/train_demo.json`](./WebNLG/train_demo.json) 中放置**单条样本**作为数据模板，
用于公布数据结构；其余目录为空，完整数据请自行下载后放入对应目录。

## 数据格式

JSON 数组，每个元素一个样本：

```json
[
    {
        "text": "A.C. Cesena , in the Serie B League , has 23900 members and is located is Cesena .",
        "triple_list": [
            ["A.C. Cesena", "ground",  "Cesena"],
            ["A.C. Cesena", "league",  "Serie B"]
        ]
    }
]
```

兼容两种三元组格式：

1. **3 元组**: `[subject, predicate, object]`（WebNLG / WebNLG\*）
2. **5 元组**: `[subject, subject_type, predicate, object, object_type]`（NYT / NYT\* 等带实体类型的数据；实体类型在训练中不使用，会被忽略）

## 各数据集文件说明（每个数据集目录下）

| 文件 | 说明 |
| :--- | :--- |
| `train.json` / `dev.json` / `test.json` | 训练 / 验证 / 测试集 |
| `1.json` ~ `5.json` | 按关系复杂度划分的测试子集 |
| `epo.json` / `seo.json` / `normal.json` | 重叠三元组类型子集（EPO / SEO / Normal） |
| `rel2id.json` | 关系 → id 映射 |

## 完整数据来源

| 数据集 | 参考来源 |
| :----- | :------- |
| NYT / NYT\* | Takanobu et al. 2018 |
| WebNLG / WebNLG\* | Zeng et al. 2020 (CasRel) |
