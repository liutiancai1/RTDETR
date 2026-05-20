import unittest

import torch

from src.core import YAMLConfig
from src.zoo.rtdetr.hybrid_encoder import DefectAwareFrequencyFusion, HybridEncoder


class TestDefectFrequencyFusionNeck(unittest.TestCase):
    def test_dff_block_is_identity_at_zero_alpha(self):
        torch.manual_seed(0)
        block = DefectAwareFrequencyFusion(channels=8, enabled=True, alpha_init=0.0)
        block.eval()
        feat_low = torch.randn(2, 8, 16, 16)
        feat_high = torch.randn(2, 8, 16, 16)

        with torch.no_grad():
            out = block(feat_low, feat_high)

        self.assertTrue(torch.allclose(out, feat_low))

    def test_hybrid_encoder_accepts_dff_and_preserves_output_shapes(self):
        torch.manual_seed(0)
        encoder = HybridEncoder(
            in_channels=[16, 32, 64],
            feat_strides=[8, 16, 32],
            hidden_dim=8,
            num_encoder_layers=0,
            expansion=0.5,
            defect_frequency_fusion=True,
            dff_levels=[0],
        )
        encoder.eval()

        feats = [
            torch.randn(2, 16, 32, 32),
            torch.randn(2, 32, 16, 16),
            torch.randn(2, 64, 8, 8),
        ]

        with torch.no_grad():
            outs = encoder(feats)

        self.assertEqual([tuple(x.shape) for x in outs], [(2, 8, 32, 32), (2, 8, 16, 16), (2, 8, 8, 8)])
        self.assertEqual(len(encoder.dff_blocks), 2)
        self.assertFalse(encoder.dff_blocks[0].enabled)
        self.assertTrue(encoder.dff_blocks[1].enabled)
        self.assertTrue(all(torch.equal(block.alpha.detach(), torch.zeros_like(block.alpha)) for block in encoder.dff_blocks))

    def test_hybrid_encoder_default_keeps_dff_disabled(self):
        encoder = HybridEncoder(
            in_channels=[16, 32, 64],
            feat_strides=[8, 16, 32],
            hidden_dim=8,
            num_encoder_layers=0,
            expansion=0.5,
        )

        self.assertEqual(len(encoder.dff_blocks), 2)
        self.assertTrue(all(not block.enabled for block in encoder.dff_blocks))

    def test_dff_p3_configs_extend_neudet_baseline_without_replacing_encoder(self):
        train_cfg = YAMLConfig("configs/rtdetr/rtdetr_r18vd_6x_neudet_dff_p3.yml").yaml_cfg
        test_cfg = YAMLConfig("configs/rtdetr/rtdetr_r18vd_6x_neudet_dff_p3_test.yml").yaml_cfg

        for cfg in [train_cfg, test_cfg]:
            encoder_cfg = cfg["HybridEncoder"]
            self.assertEqual(encoder_cfg["in_channels"], [128, 256, 512])
            self.assertEqual(encoder_cfg["hidden_dim"], 256)
            self.assertTrue(encoder_cfg["defect_frequency_fusion"])
            self.assertEqual(encoder_cfg["dff_levels"], [0])


if __name__ == "__main__":
    unittest.main()
