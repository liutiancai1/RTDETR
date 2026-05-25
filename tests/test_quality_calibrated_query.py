import unittest

import torch
import torch.nn as nn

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


def make_transformer(**kwargs):
    defaults = dict(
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
    defaults.update(kwargs)
    model = RTDETRTransformer(**defaults)
    model.enc_output = nn.Identity()
    model.enc_score_head = FixedClassHead()
    model.enc_bbox_head = ZeroBBoxHead()
    if getattr(model, "use_quality_prediction", False):
        model.enc_quality_head = FixedQualityHead()
    return model


class QualityCalibratedQueryTest(unittest.TestCase):
    def test_default_query_selection_uses_class_logit_order(self):
        model = make_transformer()
        memory = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]]])

        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 2]])

        self.assertEqual(target[0, 0, 0].item(), 10.0)
        self.assertIsNone(enc_topk_quality)

    def test_quality_aux_with_zero_power_keeps_class_logit_order(self):
        model = make_transformer(
            use_quality_prediction=True,
            quality_query_power=0.0,
        )
        memory = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]]])

        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 2]])

        self.assertEqual(target[0, 0, 0].item(), 10.0)
        self.assertEqual(enc_topk_quality.shape, (1, 1, 1))
        self.assertLess(enc_topk_quality[0, 0, 0].item(), 0.0)

    def test_quality_rank_with_positive_power_can_reorder_encoder_topk(self):
        model = make_transformer(
            use_quality_prediction=True,
            quality_query_power=1.0,
        )
        memory = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]]])

        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 2]])

        self.assertEqual(target[0, 0, 0].item(), 20.0)
        self.assertGreater(enc_topk_quality[0, 0, 0].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
