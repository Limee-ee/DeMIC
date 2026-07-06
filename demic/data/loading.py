import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


def _load_task_config(task_config: str | Path) -> dict[str, Any]:
    with Path(task_config).open("r", encoding="utf-8") as f:
        return json.load(f)


def _dataset_path(
    data_root: str | Path,
    dataset: str,
    k: int,
    seed: int,
    split: str,
) -> Path:
    return Path(data_root) / dataset / f"{dataset}_{k}_{seed}_{split}.jsonl"


def load_data(
    task_config: str | Path,
    data_root: str | Path,
    split: str,
    k: int,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Load task data described by a DeMIC/CrossFit task config JSON file."""
    config = _load_task_config(task_config)
    dataset_names = config[split]
    dataframes = {}

    for dataset in dataset_names:
        path = _dataset_path(data_root, dataset, k, seed, split)
        if not path.exists() or path.stat().st_size == 0:
            print(f"[skip] missing or empty dataset file: {path}")
            continue
        df = pd.read_json(path, lines=True)
        if "options" not in df.columns:
            print(f"[skip] missing 'options' column: {path}")
            continue
        dataframes[dataset] = df

    return dataframes


def load_data_for_evaluation(
    task_config: str | Path,
    data_root: str | Path,
    split: str,
    k: int,
    seed: int = 0,
    max_test_samples: int | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load few-shot train data and target evaluation data for each test task."""
    config = _load_task_config(task_config)
    dataset_names = config[split]
    all_data = {}

    for data_split in ["train", "test"]:
        split_data = {}
        for dataset in dataset_names:
            path = _dataset_path(data_root, dataset, k, seed, data_split)
            if not path.exists() or path.stat().st_size == 0:
                print(f"[skip] {data_split} missing or empty: {path}")
                continue
            df = pd.read_json(path, lines=True)
            if data_split == "test" and max_test_samples is not None:
                df = df.iloc[:max_test_samples].reset_index(drop=True)
            split_data[dataset] = df
        all_data[data_split] = split_data

    return all_data.get("train", {}), all_data.get("test", {})


def load_distributed_data(
    task_config: str | Path,
    data_root: str | Path,
    split: str,
    k: int,
    seed: int = 0,
    num_clients: int = 5,
    min_datasets_per_client_ratio: float = 0.1,
    max_datasets_per_client_ratio: float = 1.0,
    data_overlap_ratio: float = 0.0,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Load data and assign task subsets to clients.

    When data_overlap_ratio is 0, each client samples independently from the
    global task pool. When it is positive, each client after client 0 reuses
    approximately that fraction of its task set from the previous client before
    sampling the remaining private tasks. This option was used for the overlap
    ablation experiments.
    """
    if min_datasets_per_client_ratio < 0:
        raise ValueError("min_datasets_per_client_ratio must be non-negative")
    if not (0 <= max_datasets_per_client_ratio <= 1):
        raise ValueError("max_datasets_per_client_ratio must be in [0, 1]")
    if max_datasets_per_client_ratio < min_datasets_per_client_ratio:
        raise ValueError("max ratio must be greater than or equal to min ratio")
    if not (0 <= data_overlap_ratio <= 1):
        raise ValueError("data_overlap_ratio must be in [0, 1]")

    random.seed(seed)
    config = _load_task_config(task_config)
    dataset_names = []
    for dataset in config[split]:
        path = _dataset_path(data_root, dataset, k, seed, split)
        if path.exists() and path.stat().st_size > 0:
            dataset_names.append(dataset)
        else:
            print(f"[skip] missing or empty dataset file: {path}")

    total = len(dataset_names)
    if total == 0:
        raise ValueError(f"No datasets found for split={split} in {task_config}")

    min_count = int(total * min_datasets_per_client_ratio)
    max_count = int(total * max_datasets_per_client_ratio)
    if max_count == 0:
        max_count = 1

    client_data: dict[int, dict[str, pd.DataFrame]] = {}
    usage_count = {dataset: 0 for dataset in dataset_names}

    for client_id in range(num_clients):
        count = random.randint(min_count, max_count)
        count = max(1, min(count, total))
        selected = []

        if client_id > 0 and data_overlap_ratio > 0:
            previous = list(client_data[client_id - 1].keys())
            shared_count = min(int(count * data_overlap_ratio), len(previous))
            if shared_count > 0:
                selected.extend(random.sample(previous, shared_count))

        private_count = count - len(selected)
        available = [dataset for dataset in dataset_names if dataset not in selected]
        if private_count > 0 and available:
            selected.extend(random.sample(available, min(private_count, len(available))))

        dataframes = {}
        for dataset in selected:
            path = _dataset_path(data_root, dataset, k, seed, split)
            dataframes[dataset] = pd.read_json(path, lines=True)
            usage_count[dataset] += 1
        client_data[client_id] = dataframes

    unused = [dataset for dataset, count in usage_count.items() if count == 0]
    for dataset in unused:
        path = _dataset_path(data_root, dataset, k, seed, split)
        client_data[0][dataset] = pd.read_json(path, lines=True)

    return client_data
