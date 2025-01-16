"""
Code from the paper of Sign Pose-based Transformer for Word-level Sign Language Recognition (https://openaccess.thecvf.com/content/WACV2022W/HADCV/html/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.html)
paper. Repository:
"""

import copy
from typing import Optional

import torch
import torch.nn as nn


def _get_clones(mod, n):
    return nn.ModuleList([copy.deepcopy(mod) for _ in range(n)])


class SPOTERTransformerDecoderLayer_batchFirst(nn.TransformerDecoderLayer):
    """
    Edited TransformerDecoderLayer implementation omitting the redundant self-attention operation as opposed to the
    standard implementation.
    """

    def __init__(
        self, d_model, nhead, dim_feedforward, dropout, activation, batch_first=True
    ):
        super(SPOTERTransformerDecoderLayer_batchFirst, self).__init__(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            batch_first=batch_first,
        )

        # del self.self_attn

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> torch.Tensor:
        seq_len = 1
        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        # def _mha_block(self, x: Tensor, mem: Tensor, ...)
        tgt2 = self.multihead_attn(
            tgt,
            memory,
            memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[
            0
        ]  # query: Tensor, key: Tensor, value: Tensor
        tgt = tgt + self.dropout2(tgt2)

        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class SPOTER_NoPE_batchFirst(nn.Module):
    """
    Implementation of the SPOTER (Sign POse-based TransformER) architecture for sign language recognition from sequence
    of skeletal data.
    """

    def __init__(self, num_classes, hidden_dim=55, n_heads=9):
        super().__init__()
        self.in_features = hidden_dim
        self.num_heads = n_heads
        # self.output_pos_encoding = PositionalEncodingSinCos(hidden_dim, 0.0)

        # self.row_embed = nn.Parameter(torch.rand(50, hidden_dim))
        # self.pos = nn.Parameter(
        #     torch.cat([self.row_embed[0].unsqueeze(0).repeat(1, 1, 1)], dim=-1).flatten(0, 1).unsqueeze(0))
        self.row_embed = nn.Parameter(torch.rand(50, hidden_dim))
        # self.pos = nn.Parameter(
        #     torch.cat([self.row_embed[0].unsqueeze(0).repeat(1, 1, 1)], dim=-1).flatten(0, 1).unsqueeze(0))
        self.class_query = nn.Parameter(torch.rand(1, hidden_dim))

        self.transformer = nn.Transformer(hidden_dim, n_heads, 6, 6, batch_first=True)
        self.linear_class = nn.Linear(hidden_dim, num_classes)

        # Deactivate the initial attention decoder mechanism
        custom_decoder_layer = SPOTERTransformerDecoderLayer_batchFirst(
            self.transformer.d_model, self.transformer.nhead, 2048, 0.1, "relu"
        )
        self.transformer.decoder.layers = _get_clones(
            custom_decoder_layer, self.transformer.decoder.num_layers
        )

    def forward(self, inputs):
        # h = torch.unsqueeze(inputs.flatten(start_dim=1), 1).float()
        henc = inputs.float()
        # henc = self.output_pos_encoding(inp)

        class_query_repeated = self.class_query.repeat(
            inputs.shape[0], 1
        ).float()  # create a copy of the query in batch size
        class_query_repeated = class_query_repeated.unsqueeze(1)

        h = self.transformer(
            henc, class_query_repeated
        )  # .transpose(0, 1) #self.pos + inputs
        res = self.linear_class(h)

        return res.squeeze(1)
