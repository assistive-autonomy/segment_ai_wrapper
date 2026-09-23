import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import repair_camera_geometry as repair


class CameraRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = {
            "uuid": "exact-uuid", "name": "bag_fastlio_associated", "dataset_full_name": "owner/raw_data",
            "attributes": {"sensors": [{"attributes": {"frames": [{"timestamp": "100",
                "pcd": {"url": "unchanged"}, "images": [{"url": "same-image", "extrinsics": {"old": 1}}]}]}}]},
            "metadata": {"upload_profile": repair.RAW_PROFILE, "data_status": "raw_data", "contains_labels": False,
                "camera_geometry": "old", "source_mcap": "/input/bag.mcap"},
        }
        self.candidate = copy.deepcopy(self.original)
        self.candidate["attributes"]["sensors"][0]["attributes"]["frames"][0]["images"][0]["extrinsics"] = {"new": 2}
        self.candidate["metadata"]["camera_geometry"] = "new"
        self.client = Mock()
        self.client.get_sample.side_effect = [self.original, self.candidate]
        self.write_candidates()

    def write_candidates(self):
        for name, data in [("original", self.original), ("candidate", self.candidate)]:
            (self.root / f"{name}.json").write_text(json.dumps(data))

    def apply(self, labels=(None, None)):
        with patch.object(repair, "verify_candidate"), patch.object(repair, "read_ground_truth", side_effect=labels):
            return repair.apply_candidate(self.client, "exact-uuid", "owner/raw_data", self.root)

    def test_unlabeled_raw_repair_keeps_assets_status_and_private_backup(self):
        result = self.apply()
        self.assertEqual(result, self.candidate)
        self.client.update_sample.assert_called_once_with("exact-uuid", attributes=self.candidate["attributes"], metadata=self.candidate["metadata"])
        self.client.add_label.assert_not_called()
        self.client.delete_sample.assert_not_called()
        self.assertIsNone(json.loads((self.root / "label_before.json").read_text()))
        self.assertEqual((self.root / "after.json").stat().st_mode & 0o777, 0o600)

    def test_existing_label_prevents_automatic_raw_repair(self):
        with self.assertRaisesRegex(RuntimeError, "now has a label"):
            self.apply(labels=({"label": "human annotation"},))
        self.client.update_sample.assert_not_called()

    def test_stale_remote_state_prevents_write(self):
        current = copy.deepcopy(self.original)
        current["name"] = "changed"
        self.client.get_sample.side_effect = [current]
        with self.assertRaisesRegex(RuntimeError, "changed since preparation"):
            self.apply()
        self.client.update_sample.assert_not_called()

    def test_wrong_dataset_prevents_write(self):
        self.original["dataset_full_name"] = "someone/else"
        self.write_candidates()
        with self.assertRaisesRegex(RuntimeError, "scope mismatch"):
            self.apply()
        self.client.update_sample.assert_not_called()

    def test_asset_change_prevents_write(self):
        self.candidate["attributes"]["sensors"][0]["attributes"]["frames"][0]["pcd"]["url"] = "different"
        self.write_candidates()
        with self.assertRaisesRegex(RuntimeError, "would change assets"):
            self.apply()
        self.client.update_sample.assert_not_called()

    def test_non_geometry_metadata_change_prevents_write(self):
        self.candidate["metadata"]["source_mcap"] = "/different/bag.mcap"
        self.write_candidates()
        with self.assertRaisesRegex(RuntimeError, "non-geometry metadata"):
            self.apply()
        self.client.update_sample.assert_not_called()

    def test_prelabel_repair_still_preserves_label(self):
        for sample in (self.original, self.candidate):
            sample["metadata"]["upload_profile"] = repair.u.UPLOAD_PROFILE
        self.write_candidates()
        label = {"attributes": {"boxes": [1, 2]}, "status": "prelabeled"}
        self.apply(labels=(label, label))
        self.client.add_label.assert_not_called()
        self.assertEqual(json.loads((self.root / "label_after.json").read_text()), label)


if __name__ == "__main__":
    unittest.main()
