import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.rtdetr_criterion import SetCriterion


class SingleMatchMatcher(nn.Module):
    def forward(self, outputs, targets):
        return [(torch.tensor([0]), torch.tensor([0]))]


class QualityCriterionTest(unittest.TestCase):
    def test_quality_loss_uses_matched_box_iou_as_target(self):
        criterion = SetCriterion(
            matcher=SingleMatchMatcher(),
            weight_dict={"loss_quality": 1},
            losses=["quality"],
            num_classes=2,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 1, 2),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
            "pred_quality": torch.tensor([[[0.0]]]),
        }
        targets = [{
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        }]

        loss = criterion(outputs, targets)["loss_quality"]

        self.assertAlmostEqual(loss.item(), 0.693147, places=5)

    def test_quality_loss_configuration_requires_quality_prediction(self):
        criterion = SetCriterion(
            matcher=SingleMatchMatcher(),
            weight_dict={"loss_quality": 1},
            losses=["quality"],
            num_classes=2,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 1, 2),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
        }
        targets = [{
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        }]

        with self.assertRaisesRegex(ValueError, "pred_quality"):
            criterion(outputs, targets)

    def test_quality_loss_allows_encoder_aux_only_quality_prediction(self):
        criterion = SetCriterion(
            matcher=SingleMatchMatcher(),
            weight_dict={"loss_quality": 1},
            losses=["quality"],
            num_classes=2,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 1, 2),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
            "aux_outputs": [{
                "pred_logits": torch.zeros(1, 1, 2),
                "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
                "pred_quality": torch.tensor([[[0.0]]]),
            }],
        }
        targets = [{
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        }]

        losses = criterion(outputs, targets)

        self.assertNotIn("loss_quality", losses)
        self.assertIn("loss_quality_aux_0", losses)
        self.assertAlmostEqual(losses["loss_quality_aux_0"].item(), 0.693147, places=5)


if __name__ == "__main__":
    unittest.main()

