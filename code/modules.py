import math
from transformers.modeling_bert import BertModel, BertPreTrainedModel
import torch.nn as nn
import torch
from transformers.modeling_bert import BertIntermediate, BertOutput, BertAttention
from torch.distributions import Normal
from torch.cuda.amp import autocast
import torch.nn.functional as F
from typing import Optional, Tuple

class CrossModalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        assert (
            self.head_dim * self.num_heads == self.hidden_size
        ), "hidden_size 必须能被 num_attention_heads 整除"
        self.query = nn.Linear(self.hidden_size, self.hidden_size)
        self.key = nn.Linear(self.hidden_size, self.hidden_size)
        self.value = nn.Linear(self.hidden_size, self.hidden_size)
        self.output = nn.Linear(self.hidden_size, self.hidden_size)
        self.attention_dropout = nn.Dropout(config.dropout_prob)
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.scale = self.head_dim ** -0.5
    def forward(
        self,
        query: torch.Tensor,          # [B, L_q, H]
        key_value: torch.Tensor,      # [B, L_kv, H]
    ) -> torch.Tensor:
        residual = query
        B, L_q, H = query.shape
        _, L_kv, _ = key_value.shape
        # 线性映射 + 多头拆分
        Q = self.query(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)   # [B, h, L_q, d]
        K = self.key(key_value).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2) # [B, h, L_kv, d]
        V = self.value(key_value).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, h, L_q, L_kv]
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        context = torch.matmul(attention_weights, V)  # [B, h, L_q, d]
        context = context.transpose(1, 2).contiguous().view(B, L_q, H)  # [B, L_q, H]
        output = self.output(context)
        output = self.layer_norm(residual + output)
        return output



class MultiScaleFeatureEnhancement(nn.Module):
    """修复版多尺度特征增强模块"""
    def __init__(self, config,hidden_size):
        super().__init__()
        self.hidden_size = hidden_size 
        output_channels = hidden_size // 3 * 3  # 三个卷积分支的输出通道总数
        
        # 多尺度卷积
        self.conv_1x1 = nn.Conv2d(hidden_size, hidden_size//3, 1)
        self.conv_3x3 = nn.Conv2d(hidden_size, hidden_size//3, 3, padding=1)
        self.conv_5x5 = nn.Conv2d(hidden_size, hidden_size//3, 5, padding=2)
        
        # 修复：通道注意力输入通道数改为实际的多尺度输出通道数
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(output_channels, output_channels, 1),  # 输入输出通道数一致
            nn.Sigmoid()
        )
        
        # 修复：融合层输入通道数改为多尺度输出通道数
        self.fusion = nn.Conv2d(output_channels, hidden_size, 1)  # 将多尺度特征映射回原hidden_size
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, x):
        B, L, W, H = x.shape
        x_input = x.permute(0, 3, 1, 2)  # (B, H, L, W)
        
        # 多尺度特征提取
        f1 = self.conv_1x1(x_input)
        f2 = self.conv_3x3(x_input)
        f3 = self.conv_5x5(x_input)
        
        # 特征拼接
        multi_scale = torch.cat([f1, f2, f3], dim=1)  # 通道数: hidden_size//4 * 3
        
        # # 通道注意力
        channel_weights = self.channel_attention(multi_scale)
        attended = multi_scale * channel_weights
        
        # 特征融合：将多尺度特征映射回原维度
        enhanced = self.fusion(attended)  # 输出通道数: hidden_size
        
        enhanced = enhanced.permute(0, 2, 3, 1)  # (B, L, W, H)
        enhanced = self.layer_norm(enhanced)
        
        # 残差连接
        return x + enhanced


        

class SROCA(nn.Module):
    def __init__(self, config, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_relations = int(config.num_relations)
        self.num_maps = int(config.a2_num_maps)
        dropout = config.hidden_dropout_prob

        self.scale = self.hidden_size ** -0.5

        # pair 表示
        self.subject_role = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.object_role = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.pair_norm = nn.LayerNorm(self.hidden_size)
        self.relation_score = nn.Linear(self.hidden_size, self.num_relations)

        # Gather
        self.gather_query = nn.Parameter(
            torch.empty(self.num_relations, self.num_maps, self.hidden_size)
        )
        self.gather_key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.subject_gather_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.object_gather_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.pair_gather_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.relation_embedding = nn.Parameter(
            torch.empty(self.num_relations, self.hidden_size)
        )

        # Distribute
        self.subject_query = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.object_query = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.subject_key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.object_key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.subject_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.object_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.pair_value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.context_fusion = nn.Sequential(
            nn.Linear(self.hidden_size * 5, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.gate = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(self.hidden_size)

        nn.init.normal_(self.gather_query, std=0.02)
        nn.init.normal_(self.relation_embedding, std=0.02)

    def forward(self, table_features):
        B, L, _, D = table_features.shape
        R, K = self.num_relations, self.num_maps
        N = L * L

        # 行聚合为主语表示，列聚合为宾语表示
        hs = self.subject_role(table_features.max(dim=2).values)
        ho = self.object_role(table_features.max(dim=1).values)

        pair = self.pair_norm(
            table_features + hs.unsqueeze(2) + ho.unsqueeze(1)
        )
        relation_prob = torch.sigmoid(self.relation_score(pair))

        # Gather
        pair_flat = pair.reshape(B, N, D)
        gather_logits = torch.einsum(
            "rkd,bnd->brkn", self.gather_query, self.gather_key(pair_flat)
        ) * self.scale

        relation_prior = (
            relation_prob.clamp_min(1e-6)
            .permute(0, 3, 1, 2)
            .reshape(B, R, 1, N)
        )
        gather_weight = F.softmax(
            gather_logits + relation_prior.log(), dim=-1
        )

        cells = [
            self.subject_gather_value(hs)
            .unsqueeze(2).expand(-1, -1, L, -1).reshape(B, N, D),
            self.object_gather_value(ho)
            .unsqueeze(1).expand(-1, L, -1, -1).reshape(B, N, D),
            self.pair_gather_value(pair_flat),
        ]

        relation_tag = self.relation_embedding[None, :, None, :]
        memories = [
            torch.einsum("brkn,bnd->brkd", gather_weight, cell) + relation_tag
            for cell in cells
        ]

        # 主语、宾语分别路由到 (relation, map)
        routes = []
        for x, query, key, memory in zip(
            (hs, ho),
            (self.subject_query, self.object_query),
            (self.subject_key, self.object_key),
            memories[:2],
        ):
            logits = torch.einsum(
                "bld,brkd->blrk", query(x), key(memory)
            ) * self.scale
            routes.append(
                F.softmax(logits.flatten(2), dim=-1).reshape(B, L, R, K)
            )

        joint = (
            routes[0].unsqueeze(2)
            * routes[1].unsqueeze(1)
            * relation_prob.unsqueeze(-1)
        )
        joint = joint / joint.sum(
            dim=(-2, -1), keepdim=True
        ).clamp_min(1e-6)
        joint = joint.flatten(-2)

        # 用同一联合路由读取三类上下文
        context_layers = (
            self.subject_value,
            self.object_value,
            self.pair_value,
        )
        contexts = [
            torch.einsum(
                "bijm,bmd->bijd",
                joint,
                layer(memory).reshape(B, -1, D),
            )
            for layer, memory in zip(context_layers, memories)
        ]
        subject_context, object_context, pair_context = contexts

        fused = self.context_fusion(torch.cat(
            [
                table_features,
                subject_context,
                object_context,
                pair_context,
                subject_context * object_context,
            ],
            dim=-1,
        ))

        gate = torch.sigmoid(self.gate(torch.cat(
            [table_features, subject_context, object_context], dim=-1
        )))

        return self.output_norm(
            table_features + self.dropout(gate * fused)
        )