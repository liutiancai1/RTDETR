from pathlib import Path
import unittest

from src.core.yaml_utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class QualityQueryConfigTest(unittest.TestCase):
    def test_quality_query_train_and_test_configs_exist_and_enable_expected_modules(self):
        quality_train = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query.yml"
        quality_test = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query_test.yml"
        texture_quality_train = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query.yml"
        texture_quality_test = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query_test.yml"

        for path in [quality_train, quality_test, texture_quality_train, texture_quality_test]:
            self.assertTrue(path.exists(), path)

        quality_cfg = load_config(str(quality_train), {})
        self.assertIs(quality_cfg["RTDETRTransformer"]["use_quality_query_selection"], True)
        self.assertEqual(quality_cfg["RTDETRTransformer"]["quality_query_power"], 0.5)

        quality_test_cfg = load_config(str(quality_test), {})
        self.assertIn("test2017", quality_test_cfg["val_dataloader"]["dataset"]["img_folder"])
        self.assertIs(quality_test_cfg["RTDETRTransformer"]["use_quality_query_selection"], True)

        texture_quality_cfg = load_config(str(texture_quality_train), {})
        self.assertIs(texture_quality_cfg["HybridEncoder"]["use_texture_enhance"], True)
        self.assertEqual(texture_quality_cfg["HybridEncoder"]["texture_enhance_levels"], [0])
        self.assertIs(texture_quality_cfg["RTDETRTransformer"]["use_quality_query_selection"], True)

        texture_quality_test_cfg = load_config(str(texture_quality_test), {})
        self.assertIn("test2017", texture_quality_test_cfg["val_dataloader"]["dataset"]["img_folder"])
        self.assertIs(texture_quality_test_cfg["HybridEncoder"]["use_texture_enhance"], True)

    def test_quality_query_ablation_scripts_train_then_test_best_checkpoint(self):
        bash_script = ROOT / "scripts/run_neudet_quality_query_ablation.sh"
        ps_script = ROOT / "scripts/run_neudet_quality_query_ablation.ps1"

        self.assertTrue(bash_script.exists(), bash_script)
        self.assertTrue(ps_script.exists(), ps_script)

        bash_text = bash_script.read_text()
        self.assertIn("TEST_CHECKPOINT=\"${TEST_CHECKPOINT:-best.pth}\"", bash_text)
        self.assertIn("TEST_AFTER_TRAIN=1", bash_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_quality_query.yml", bash_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_quality_query_test.yml", bash_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_query.yml", bash_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_query_test.yml", bash_text)

        ps_text = ps_script.read_text()
        self.assertIn('[string]$TestCheckpoint = "best.pth"', ps_text)
        self.assertIn("--test-only", ps_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_quality_query.yml", ps_text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_query.yml", ps_text)


if __name__ == "__main__":
    unittest.main()
