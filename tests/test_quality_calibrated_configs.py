from pathlib import Path
import unittest

from src.core.yaml_utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class QualityCalibratedConfigTest(unittest.TestCase):
    def test_texture_p3_quality_aux_and_rank_configs_are_separate(self):
        aux_train = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_aux.yml"
        rank025_train = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025.yml"
        rank05_train = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05.yml"
        aux_test = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_aux_test.yml"
        rank025_test = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025_test.yml"
        rank05_test = ROOT / "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05_test.yml"

        for path in [aux_train, rank025_train, rank05_train, aux_test, rank025_test, rank05_test]:
            self.assertTrue(path.exists(), path)

        aux_cfg = load_config(str(aux_train), {})
        self.assertIs(aux_cfg["HybridEncoder"]["use_texture_enhance"], True)
        self.assertEqual(aux_cfg["HybridEncoder"]["texture_enhance_levels"], [0])
        self.assertIs(aux_cfg["RTDETRTransformer"]["use_quality_prediction"], True)
        self.assertEqual(aux_cfg["RTDETRTransformer"]["quality_query_power"], 0.0)
        self.assertIn("quality", aux_cfg["SetCriterion"]["losses"])
        self.assertEqual(aux_cfg["SetCriterion"]["weight_dict"]["loss_quality"], 0.5)

        rank025_cfg = load_config(str(rank025_train), {})
        self.assertIs(rank025_cfg["RTDETRTransformer"]["use_quality_prediction"], True)
        self.assertEqual(rank025_cfg["RTDETRTransformer"]["quality_query_power"], 0.25)

        rank05_cfg = load_config(str(rank05_train), {})
        self.assertIs(rank05_cfg["RTDETRTransformer"]["use_quality_prediction"], True)
        self.assertEqual(rank05_cfg["RTDETRTransformer"]["quality_query_power"], 0.5)

        for path in [aux_test, rank025_test, rank05_test]:
            cfg = load_config(str(path), {})
            self.assertIn("test2017", cfg["val_dataloader"]["dataset"]["img_folder"])

    def test_quality_calibrated_ablation_script_runs_three_variants(self):
        script = ROOT / "scripts/run_neudet_quality_calibrated_query_ablation.sh"

        self.assertTrue(script.exists(), script)

        text = script.read_text()
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_aux.yml", text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_aux_test.yml", text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025.yml", text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025_test.yml", text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05.yml", text)
        self.assertIn("rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05_test.yml", text)
        self.assertIn("scripts/analyze_neudet_results.py", text)
        self.assertIn("TEST_AFTER_TRAIN=1", text)
        self.assertIn("conda activate rtdetr", text)
        self.assertNotIn("CONDA_DEFAULT_ENV", text)
        self.assertNotIn("python_cmd", text)


if __name__ == "__main__":
    unittest.main()
