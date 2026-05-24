import torch
import torch.nn as nn
import unittest

from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer


class FixedClassHead(nn.Module):
    def forward(self, x):
        logits = x.new_zeros((x.shape[0], x.shape[1], 2))
        logits[:, 0, 0] = 5.0
        logits[:, 1, 0] = 4.0
        return logits


class FixedQualityHead(nn.Module):
    def forward(self, x):
        logits = x.new_empty((x.shape[0], x.shape[1], 1))
        logits[:, 0, 0] = -4.0
        logits[:, 1, 0] = 4.0
        return logits


class ZeroBBoxHead(nn.Module):
    def forward(self, x):
        return x.new_zeros((x.shape[0], x.shape[1], 4))


class QualityQuerySelectionTest(unittest.TestCase):
    def test_default_query_selection_keeps_class_logit_topk_order(self):
        model = RTDETRTransformer(
            num_classes=2,
            hidden_dim=4,
            num_queries=1,
            feat_channels=[4],
            feat_strides=[8],
            num_levels=1,
            nhead=1,
            num_decoder_layers=1,
            dim_feedforward=8,
            num_denoising=0,
        )
        model.enc_output = nn.Identity()
        model.enc_score_head = FixedClassHead()
        model.enc_bbox_head = ZeroBBoxHead()

        memory = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]]])
        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 2]])

        self.assertEqual(target[0, 0, 0].item(), 10.0)
        self.assertIsNone(enc_topk_quality)

    def test_quality_query_selection_changes_encoder_topk_order(self):
        model = RTDETRTransformer(
            num_classes=2,
            hidden_dim=4,
            num_queries=1,
            feat_channels=[4],
            feat_strides=[8],
            num_levels=1,
            nhead=1,
            num_decoder_layers=1,
            dim_feedforward=8,
            num_denoising=0,
            use_quality_query_selection=True,
            quality_query_power=1.0,
        )
        model.enc_output = nn.Identity()
        model.enc_score_head = FixedClassHead()
        model.enc_quality_head = FixedQualityHead()
        model.enc_bbox_head = ZeroBBoxHead()

        memory = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]]])
        target, _, _, _, _ = model._get_decoder_input(memory, [[1, 2]])

        self.assertEqual(target[0, 0, 0].item(), 20.0)


if __name__ == "__main__":
    unittest.main()
