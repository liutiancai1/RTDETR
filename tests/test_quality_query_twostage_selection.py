import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer


class FixedClassHead(nn.Module):
    def forward(self, x):
        logits = x.new_zeros((x.shape[0], x.shape[1], 2))
        logits[:, 0, 0] = 5.0
        logits[:, 1, 0] = 4.0
        logits[:, 2, 0] = 3.0
        return logits


class FixedQualityHead(nn.Module):
    def forward(self, x):
        logits = x.new_empty((x.shape[0], x.shape[1], 1))
        logits[:, 0, 0] = -4.0
        logits[:, 1, 0] = 4.0
        logits[:, 2, 0] = 10.0
        return logits


class ZeroBBoxHead(nn.Module):
    def forward(self, x):
        return x.new_zeros((x.shape[0], x.shape[1], 4))


class QualityQueryTwoStageSelectionTest(unittest.TestCase):
    def _make_model(self, **kwargs):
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
            **kwargs,
        )
        model.enc_output = nn.Identity()
        model.enc_score_head = FixedClassHead()
        model.enc_bbox_head = ZeroBBoxHead()
        return model

    def test_default_query_selection_uses_class_logits_only(self):
        model = self._make_model()
        memory = torch.tensor([[
            [10.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0, 0.0],
        ]])

        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 3]])

        self.assertEqual(target[0, 0, 0].item(), 10.0)
        self.assertIsNone(enc_topk_quality)

    def test_two_stage_quality_selection_reranks_inside_class_preselection_pool(self):
        model = self._make_model(
            use_quality_query_selection=True,
            quality_query_power=1.0,
            quality_query_preselect_num=2,
        )
        model.enc_quality_head = FixedQualityHead()
        memory = torch.tensor([[
            [10.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0, 0.0],
        ]])

        target, _, _, _, enc_topk_quality = model._get_decoder_input(memory, [[1, 3]])

        self.assertEqual(target[0, 0, 0].item(), 20.0)
        self.assertAlmostEqual(enc_topk_quality[0, 0, 0].item(), 4.0)

    def test_two_stage_preselection_blocks_low_class_high_quality_candidate(self):
        model = self._make_model(
            use_quality_query_selection=True,
            quality_query_power=1.0,
            quality_query_preselect_num=2,
        )
        model.enc_quality_head = FixedQualityHead()
        memory = torch.tensor([[
            [10.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0, 0.0],
        ]])

        target, _, _, _, _ = model._get_decoder_input(memory, [[1, 3]])

        self.assertNotEqual(target[0, 0, 0].item(), 30.0)


if __name__ == "__main__":
    unittest.main()

