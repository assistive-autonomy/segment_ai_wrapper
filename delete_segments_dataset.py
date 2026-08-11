#!/usr/bin/env python3
"""Safely list or delete Segments.ai datasets and samples.

Usage:
  delete_segments_dataset.py --list-datasets
  delete_segments_dataset.py UniversityofEdinburgh/my_dataset --list-samples
  delete_segments_dataset.py UniversityofEdinburgh/my_dataset --sample exact_sample_name
  delete_segments_dataset.py UniversityofEdinburgh/my_dataset --sample-uuid UUID
  delete_segments_dataset.py UniversityofEdinburgh/my_dataset --delete-dataset

Every destructive action requires an explicit action flag and typed confirmation.
Pass --yes only for intentional non-interactive deletion.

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
import re
import sys
from pathlib import Path
from typing import Any

import yaml


DATASET_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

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
    source_config = Path(__file__).resolve().parent / "config" / "segments_upload.yaml"
    if source_config.is_file():
        return source_config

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


def dataset_from_config(config: dict[str, Any]) -> str | None:
    segments_ai = config.get("segments_ai", {}) or {}
    dataset = segments_ai.get("dataset") or None
    if not dataset:
        return None
    dataset = str(dataset).strip()
    if "/" in dataset:
        return dataset
    organization = organization_from_config(config)
    return f"{organization}/{dataset}" if organization else None


def validate_dataset_identifier(value: str) -> str:
    dataset = value.strip()
    parts = dataset.split("/")
    if (
        DATASET_IDENTIFIER.fullmatch(dataset) is None
        or len(parts) != 2
        or any(part in {".", ".."} for part in parts)
    ):
        raise ValueError(
            "Dataset identifier must be exactly owner/name using only letters, numbers, "
            "underscore, hyphen, or dot"
        )
    return dataset


def read_api_key_file(path: str | Path | None) -> str | None:
    if not path:
        return None

    key_path = Path(path).expanduser()
    if not key_path.exists():
        raise FileNotFoundError(f"Segments.ai API key file does not exist: {key_path}")
    if not key_path.is_file():
        raise ValueError(f"Segments.ai API key path is not a file: {key_path}")
    if key_path.stat().st_mode & 0o077:
        raise PermissionError(
            f"Segments.ai API key file must not be group/world accessible: {key_path}"
        )

    lines = key_path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0].strip() or lines[0] != lines[0].strip():
        raise ValueError(
            "Segments.ai API key file must contain exactly one non-empty, unquoted line: "
            f"{key_path}"
        )
    return lines[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely list or delete Segments.ai datasets and individual samples.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        help="Dataset owner/name. Defaults to organization + dataset from the YAML config.",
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
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--list",
        "--list-datasets",
        dest="list_datasets",
        action="store_true",
        help="List visible datasets without deleting anything.",
    )
    action.add_argument(
        "--list-samples",
        action="store_true",
        help="List samples in the selected dataset without deleting anything.",
    )
    action.add_argument(
        "--sample",
        metavar="EXACT_NAME",
        help="Delete the one sample whose name exactly matches this value.",
    )
    action.add_argument(
        "--sample-uuid",
        metavar="UUID",
        help="Delete one sample by UUID after verifying that it belongs to the selected dataset.",
    )
    action.add_argument(
        "--delete-dataset",
        action="store_true",
        help="Delete the selected dataset and every remote sample and label it contains.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip typed confirmation for the explicitly selected destructive action.",
    )
    parser.add_argument(
        "--owner",
        default=None,
        help="Owner/organization username to list or use for 404 suggestions. Defaults to segments_ai.organization from YAML when available.",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Optional case-insensitive substring filter for dataset or sample list output.",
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


def fetch_samples(
    client: SegmentsClient,
    dataset: str,
    name: str | None = None,
) -> list[Any]:
    samples: list[Any] = []
    page = 1
    per_page = 1000
    while True:
        batch = client.get_samples(
            dataset,
            name=name,
            per_page=per_page,
            page=page,
        )
        if not batch:
            break
        samples.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    return samples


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


def print_sample_list(samples: list[Any], filter_text: str | None = None) -> None:
    if filter_text:
        needle = filter_text.lower()
        samples = [
            sample for sample in samples
            if needle in str(sample.name).lower() or needle in str(sample.uuid).lower()
        ]
    if not samples:
        print("No matching samples found in this dataset.")
        return
    print("Samples in this dataset:")
    for sample in sorted(samples, key=lambda item: (str(item.name), str(item.uuid))):
        print(f"  {sample.name}  [{sample.uuid}]")


def resolve_sample_by_name(client: SegmentsClient, dataset: str, name: str) -> Any:
    requested = name.strip()
    if not requested:
        raise ValueError("Sample name cannot be empty")
    matches = [
        sample for sample in fetch_samples(client, dataset, name=requested)
        if str(sample.name) == requested
    ]
    if not matches:
        visible_names = [str(sample.name) for sample in fetch_samples(client, dataset)]
        suggestions = difflib.get_close_matches(requested, visible_names, n=5, cutoff=0.35)
        detail = f" Closest names: {suggestions}" if suggestions else ""
        raise ValueError(
            f"No sample has the exact name {requested!r} in {dataset}.{detail} Nothing was deleted."
        )
    if len(matches) != 1:
        raise ValueError(
            f"Found {len(matches)} samples with exact name {requested!r} in {dataset}; "
            "use --sample-uuid so the target is unambiguous"
        )
    return matches[0]


def resolve_sample_by_uuid(client: SegmentsClient, dataset: str, sample_uuid: str) -> Any:
    requested = sample_uuid.strip()
    if not requested:
        raise ValueError("Sample UUID cannot be empty")
    try:
        sample = client.get_sample(requested)
    except NotFoundError as exc:
        raise ValueError(f"Sample UUID {requested!r} does not exist. Nothing was deleted.") from exc

    reported_dataset = str(getattr(sample, "dataset_full_name", "") or "")
    if reported_dataset and reported_dataset != dataset:
        raise ValueError(
            f"Sample UUID {requested} belongs to {reported_dataset}, not {dataset}. Nothing was deleted."
        )
    if not reported_dataset:
        matches = [item for item in fetch_samples(client, dataset) if str(item.uuid) == requested]
        if len(matches) != 1:
            raise ValueError(
                f"Could not prove that sample UUID {requested} belongs to {dataset}. Nothing was deleted."
            )
        sample = matches[0]
    return sample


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


def confirm_delete_dataset(dataset: str) -> bool:
    print()
    print("WARNING: this will permanently delete the Segments.ai dataset:")
    print(f"  {dataset}")
    print()
    answer = input("Type the full dataset name to confirm deletion: ").strip()
    return answer == dataset


def confirm_delete_sample(dataset: str, sample: Any) -> bool:
    print()
    print("WARNING: this will permanently delete exactly one Segments.ai sample:")
    print(f"  Dataset: {dataset}")
    print(f"  Sample:  {sample.name}")
    print(f"  UUID:    {sample.uuid}")
    print()
    answer = input("Type the full sample UUID to confirm deletion: ").strip()
    return answer == str(sample.uuid)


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

    if args.list_datasets:
        if args.yes:
            parser.error("--yes is only valid with a delete action")
        print_dataset_list(fetch_dataset_identifiers(client, owner), args.filter)
        return 0

    dataset = args.dataset.strip() if args.dataset else dataset_from_config(config)
    if not dataset:
        raise ValueError(
            "Dataset is required: pass owner/name or configure both "
            "segments_ai.organization and segments_ai.dataset"
        )

    dataset = validate_dataset_identifier(dataset)

    try:
        client.get_dataset(dataset)
    except NotFoundError:
        print_not_found_help(client, dataset, owner)
        return 1

    if args.list_samples:
        if args.yes:
            parser.error("--yes is only valid with a delete action")
        print_sample_list(fetch_samples(client, dataset), args.filter)
        return 0

    if args.filter:
        parser.error("--filter is only valid with --list-datasets or --list-samples")

    if args.delete_dataset:
        if not args.yes and not confirm_delete_dataset(dataset):
            print("Deletion cancelled. Nothing was deleted.")
            return 2
        print(f"Deleting dataset: {dataset}")
        client.delete_dataset(dataset)
        try:
            client.get_dataset(dataset)
        except NotFoundError:
            print("Deleted exactly one dataset. Local bags and upload state were not changed.")
            print("Running ./upload.sh later will recreate the configured dataset from local bags.")
            return 0
        raise RuntimeError(f"dataset still exists after delete request: {dataset}")

    if args.sample is not None:
        sample = resolve_sample_by_name(client, dataset, args.sample)
    elif args.sample_uuid is not None:
        sample = resolve_sample_by_uuid(client, dataset, args.sample_uuid)
    else:
        parser.error("select --sample, --sample-uuid, --delete-dataset, or a list action")

    if not args.yes and not confirm_delete_sample(dataset, sample):
        print("Deletion cancelled. Nothing was deleted.")
        return 2

    print("Deleting exactly one sample:")
    print(f"  Dataset: {dataset}")
    print(f"  Sample:  {sample.name}")
    print(f"  UUID:    {sample.uuid}")
    response = client.delete_samples(dataset, [str(sample.uuid)])
    deleted_count = int(getattr(response, "deleted_count", 0))
    if deleted_count != 1:
        raise RuntimeError(
            f"Segments.ai reported deleted_count={deleted_count}, expected exactly 1"
        )
    try:
        client.get_sample(str(sample.uuid))
    except NotFoundError:
        print("Deleted exactly one sample. No dataset or other sample was deleted.")
        print("Local bags and upload state were not changed; ./upload.sh would recreate this sample.")
        return 0
    raise RuntimeError(f"sample still exists after delete request: {sample.uuid}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted. Verify the remote state before retrying.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
