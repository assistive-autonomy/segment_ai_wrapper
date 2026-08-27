import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from upload_segments_multisensor import discover_bags


PATTERN = "*_fastlio_associated_bev_tracked"


def settings(root: Path, pattern: str = PATTERN) -> SimpleNamespace:
    return SimpleNamespace(bag_root=root, bag_glob=pattern)


def make_bag(parent: Path, name: str, mcap_count: int = 1) -> Path:
    bag = parent / name
    bag.mkdir(parents=True)
    for index in range(mcap_count):
        (bag / f"{name}_{index}.mcap").write_bytes(b"mcap")
    return bag


class TestBagDiscovery(unittest.TestCase):
    def test_finds_direct_and_nested_bags_in_relative_path_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = make_bag(root / "run_b", f"b{PATTERN[1:]}")
            direct = make_bag(root, f"a{PATTERN[1:]}")

            discovered = discover_bags(settings(root))

            self.assertEqual([item[1] for item in discovered], [direct, nested])

    def test_prunes_hidden_and_symbolic_link_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            visible = make_bag(root / "run", f"visible{PATTERN[1:]}")
            make_bag(root / ".staging", f"hidden{PATTERN[1:]}")
            (root / f"linked{PATTERN[1:]}").symlink_to(visible, target_is_directory=True)

            discovered = discover_bags(settings(root))

            self.assertEqual([item[1] for item in discovered], [visible])

    def test_rejects_duplicate_sample_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            name = f"duplicate{PATTERN[1:]}"
            make_bag(root / "first", name)
            make_bag(root / "second", name)

            with self.assertRaisesRegex(RuntimeError, "names are not unique"):
                discover_bags(settings(root))

    def test_requires_exactly_one_regular_direct_mcap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bag(root, f"empty{PATTERN[1:]}", mcap_count=0)

            with self.assertRaisesRegex(RuntimeError, "exactly one MCAP"):
                discover_bags(settings(root))

    def test_rejects_path_valued_glob(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "directory-name pattern"):
                discover_bags(settings(Path(temporary), f"**/{PATTERN}"))


if __name__ == "__main__":
    unittest.main()
