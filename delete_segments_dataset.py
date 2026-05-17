#!/usr/bin/env python3
"""
Delete a Segments.ai dataset from a ROS 2 package command.

Usage:
  ros2 run segment_ai_wrapper delete_segments_dataset.py UniversityofEdinburgh/my_dataset

List visible datasets:
  ros2 run segment_ai_wrapper delete_segments_dataset.py --list --owner UniversityofEdinburgh

Non-interactive deletion:
  ros2 run segment_ai_wrapper delete_segments_dataset.py UniversityofEdinburgh/my_dataset --yes

Config/API key lookup order:
  1. --api-key-file CLI argument
  2. segments_ai.api_key_file from YAML config

The YAML config must not contain the key itself.

Default config path:
  <package_share>/config/segments_upload.yaml

You can override it:
  ros2 run segment_ai_wrapper delete_segments_dataset.py UniversityofEdinburgh/my_dataset \
    --config ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.local.yaml
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path
from typing import Any

import yaml

try:
    from ament_index_python.packages import get_package_share_directory
except Exception:
    get_package_share_directory = None

try:
    from segments import SegmentsClient
    from segments.exceptions import NotFoundError
except Exception as exc:
    raise SystemExit(
        "Could not import the Segments.ai SDK. Install it with:\n"
        "  python3 -m pip install --user --upgrade segments-ai PyYAML\n"
        f"Original error: {exc}"
    )


def default_config_path() -> Path | None:
    if get_package_share_directory is None:
        return None

    try:
        return Path(get_package_share_directory("segment_ai_wrapper")) / "config" / "segments_upload.yaml"
    except Exception:
        return None


def load_config_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        path = default_config_path()

    if path is None:
        return {}

    path = Path(path).expanduser()
    if not path.exists():
        return {}

    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def api_key_file_from_config(config: dict[str, Any]) -> str | None:
    segments_ai = config.get("segments_ai", {}) or {}
    return segments_ai.get("api_key_file") or None


def organization_from_config(config: dict[str, Any]) -> str | None:
    segments_ai = config.get("segments_ai", {}) or {}
    return segments_ai.get("organization") or None


def read_api_key_file(path: str | Path | None) -> str | None:
    if not path:
        return None

    key_path = Path(path).expanduser()
    if not key_path.exists():
        raise FileNotFoundError(f"Segments.ai API key file does not exist: {key_path}")
    if not key_path.is_file():
        raise ValueError(f"Segments.ai API key path is not a file: {key_path}")

    content = key_path.read_text(encoding="utf-8").strip()
    non_empty_lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(non_empty_lines) != 1:
        raise ValueError(
            "Segments.ai API key file must contain exactly one non-empty line: "
            f"{key_path}"
        )
    return non_empty_lines[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Delete a Segments.ai dataset using API credentials from YAML."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        help="Dataset identifier to delete, e.g. UniversityofEdinburgh/dean_village_mcap_wrapper_test_2026_02_25",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config. Defaults to package config/segments_upload.yaml",
    )
    parser.add_argument(
        "--api-key-file",
        default=None,
        help="Path to a text file containing only the Segments.ai API key.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Delete without interactive confirmation.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List datasets visible to this API key, then exit without deleting.",
    )
    parser.add_argument(
        "--owner",
        default=None,
        help="Owner/organization username to list or use for 404 suggestions. Defaults to segments_ai.organization from YAML when available.",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Optional case-insensitive substring filter for --list output.",
    )
    return parser


def load_config(config_path: str | None) -> dict[str, Any]:
    path = Path(config_path).expanduser() if config_path else None
    return load_config_file(path)


def resolve_api_key(
    cli_api_key_file: str | None,
    config: dict[str, Any],
) -> str | None:
    key_file = cli_api_key_file or api_key_file_from_config(config)
    return read_api_key_file(key_file)


def dataset_identifier(dataset: Any) -> str:
    full_name = getattr(dataset, "full_name", None)
    if full_name:
        return str(full_name)

    name = getattr(dataset, "name", None)
    owner = getattr(dataset, "owner", None)
    owner_name = None
    if owner is not None:
        owner_name = getattr(owner, "username", None)
        if owner_name is None and isinstance(owner, dict):
            owner_name = owner.get("username")

    if owner_name and name:
        return f"{owner_name}/{name}"
    if name:
        return str(name)
    return str(dataset)


def fetch_dataset_identifiers(client: SegmentsClient, owner: str | None = None) -> list[str]:
    identifiers: list[str] = []
    page = 1
    per_page = 1000

    while True:
        datasets = client.get_datasets(user=owner, per_page=per_page, page=page)
        if not datasets:
            break

        identifiers.extend(dataset_identifier(dataset) for dataset in datasets)

        if len(datasets) < per_page:
            break
        page += 1

    return sorted(set(identifiers))


def print_dataset_list(identifiers: list[str], filter_text: str | None = None) -> None:
    if filter_text:
        needle = filter_text.lower()
        identifiers = [identifier for identifier in identifiers if needle in identifier.lower()]

    if not identifiers:
        print("No matching datasets found for this API key/owner.")
        return

    print("Datasets visible to this API key:")
    for identifier in identifiers:
        print(f"  {identifier}")


def print_not_found_help(client: SegmentsClient, requested_dataset: str, owner: str | None) -> None:
    print()
    print(f"Dataset not found: {requested_dataset}")
    print("Nothing was deleted.")
    print()
    print("This usually means one of these is true:")
    print("  - the dataset name is different from the one passed to the command")
    print("  - the owner/organization is different")
    print("  - the API key belongs to an account that cannot see this dataset")

    owners_to_try: list[str | None] = []
    if owner:
        owners_to_try.append(owner)
    if "/" in requested_dataset:
        requested_owner = requested_dataset.split("/", 1)[0]
        if requested_owner not in owners_to_try:
            owners_to_try.append(requested_owner)
    owners_to_try.append(None)

    candidates: list[str] = []
    for candidate_owner in owners_to_try:
        try:
            candidates.extend(fetch_dataset_identifiers(client, candidate_owner))
        except Exception as exc:
            owner_label = candidate_owner or "current user"
            print(f"Could not list datasets for {owner_label}: {exc}")

    candidates = sorted(set(candidates))
    if not candidates:
        print()
        print("I could not list any candidate datasets with this API key.")
        return

    requested_name = requested_dataset.split("/", 1)[-1].lower()
    substring_matches = [
        candidate for candidate in candidates
        if requested_name in candidate.lower() or candidate.lower().endswith(requested_name)
    ]
    close_matches = difflib.get_close_matches(requested_dataset, candidates, n=10, cutoff=0.35)
    suggestions = []
    for candidate in substring_matches + close_matches:
        if candidate not in suggestions:
            suggestions.append(candidate)

    print()
    if suggestions:
        print("Closest visible dataset names:")
        for candidate in suggestions[:10]:
            print(f"  {candidate}")
    else:
        print("Visible datasets:")
        for candidate in candidates[:20]:
            print(f"  {candidate}")
        if len(candidates) > 20:
            print(f"  ... and {len(candidates) - 20} more")

    print()
    print("Run with --list to print all visible datasets, for example:")
    owner_arg = f" --owner {owner}" if owner else ""
    print(f"  ros2 run segment_ai_wrapper delete_segments_dataset.py --list{owner_arg} --config <path-to-segments_upload.yaml>")


def confirm_delete(dataset: str) -> bool:
    print()
    print("WARNING: this will permanently delete the Segments.ai dataset:")
    print(f"  {dataset}")
    print()
    answer = input("Type the full dataset name to confirm deletion: ").strip()
    return answer == dataset


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    owner = args.owner or organization_from_config(config)

    api_key = resolve_api_key(args.api_key_file, config)
    if not api_key:
        raise ValueError(
            "No Segments.ai API key found. Create a one-line key file and set "
            "segments_ai.api_key_file in YAML, or pass --api-key-file."
        )

    client = SegmentsClient(api_key)

    if args.list:
        print_dataset_list(fetch_dataset_identifiers(client, owner), args.filter)
        return 0

    if not args.dataset:
        parser.error("dataset is required unless --list is used")

    dataset = args.dataset.strip()
    if not dataset:
        raise ValueError("Dataset identifier cannot be empty")

    if "/" not in dataset:
        raise ValueError(
            "Dataset identifier should include owner/name, e.g. "
            "UniversityofEdinburgh/dean_village_mcap_wrapper_test_2026_02_25"
        )

    if not args.yes and not confirm_delete(dataset):
        print("Deletion cancelled.")
        return 2

    print(f"Deleting dataset: {dataset}")
    try:
        client.delete_dataset(dataset)
    except NotFoundError:
        print_not_found_help(client, dataset, owner)
        return 1

    print("Deleted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

