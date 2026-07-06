import pickle
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset


class MetaICLData:
    """Tensorize CrossFit-style text-to-text tasks for MetaICL training/evaluation."""

    def __init__(
        self,
        tokenizer,
        method: str = "direct",
        use_demonstrations: bool = True,
        k: int = 16,
        max_length: int = 1024,
        max_length_per_example: int = 256,
    ):
        if method not in {"direct", "channel"}:
            raise ValueError("method must be either 'direct' or 'channel'")
        self.tokenizer = tokenizer
        self.use_demonstrations = use_demonstrations
        self.k = k
        self.max_length = max_length
        self.max_length_per_example = max_length_per_example
        self.method = method

    def tensorize_for_training(
        self,
        dataframes: dict[str, Any],
        cache_path: str | Path | None = None,
        separate_tasks: bool = False,
    ):
        if cache_path is not None:
            cache_path = Path(cache_path)
            if cache_path.exists():
                with cache_path.open("rb") as f:
                    return pickle.load(f)
            cache_path.parent.mkdir(parents=True, exist_ok=True)

        unique_task_names = list(dataframes.keys())
        sharded_inputs = [
            Dataset.from_pandas(dataframes[name]) for name in unique_task_names
        ]

        inputs = []
        for shard in sharded_inputs:
            tensorized = self._tensorize_for_training(shard)
            if separate_tasks:
                inputs.append(tensorized)
            else:
                inputs.extend(tensorized)

        if cache_path is not None:
            with cache_path.open("wb") as f:
                pickle.dump(inputs, f)
        return inputs

    def _tensorize_for_training(self, train_data):
        input_ids, attention_mask, labels = [], [], []

        if self.use_demonstrations:
            first_tokenized = []
            nonfirst_tokenized = []
            for datapoint in train_data:
                first_tokenized.append(
                    self._preprocess_datapoint(datapoint, is_first=True, is_training=True)
                )
                nonfirst_tokenized.append(
                    self._preprocess_datapoint(datapoint, is_first=False, is_training=True)
                )

            def draw_random(total: int, count: int, excluded: set[int]) -> list[int]:
                candidates = [idx for idx in range(total) if idx not in excluded]
                if count > len(candidates):
                    count = len(candidates)
                return list(np.random.choice(candidates, size=count, replace=False))

            for datapoint_idx, _ in enumerate(train_data):
                demo_indices = draw_random(len(train_data), self.k, {datapoint_idx})
                x = []
                for demo_idx, index in enumerate(demo_indices):
                    tokenized = first_tokenized[index] if demo_idx == 0 else nonfirst_tokenized[index]
                    x += tokenized[0] + tokenized[1]
                x += nonfirst_tokenized[datapoint_idx][0]
                y = nonfirst_tokenized[datapoint_idx][1]
                encoded = self.preprocess_sentence_pair(x, y)
                input_ids.append(encoded[0])
                attention_mask.append(encoded[1])
                labels.append(encoded[2])
        else:
            for datapoint in train_data:
                x, y = self._preprocess_datapoint(datapoint, is_first=True, is_training=True)
                encoded = self.preprocess_sentence_pair(x, y)
                input_ids.append(encoded[0])
                attention_mask.append(encoded[1])
                labels.append(encoded[2])

        return [
            {"input_ids": inp, "attention_mask": mask, "labels": lab}
            for inp, mask, lab in zip(input_ids, attention_mask, labels)
        ]

    def tensorize_for_testing(self, train_data, test_data):
        input_ids, attention_mask, labels = [], [], []
        metadata = []

        demonstrations = []
        if self.use_demonstrations:
            for idx, datapoint in enumerate(train_data):
                if idx >= self.k:
                    break
                x, y = self._preprocess_datapoint(
                    datapoint,
                    is_first=idx == 0,
                    for_demonstrations=True,
                )
                demonstrations += x + y

        for datapoint in test_data:
            inputs, outputs, answer = self._preprocess_datapoint(
                datapoint,
                is_first=not self.use_demonstrations,
            )
            indices = [[idx] for idx in range(len(input_ids), len(input_ids) + len(inputs))]
            metadata.append({"indices": indices, "answer": answer, "options": datapoint["options"]})

            for inputs_, outputs_ in zip(inputs, outputs):
                if self.use_demonstrations:
                    inputs_ = demonstrations + inputs_
                encoded = self.preprocess_sentence_pair(inputs_, outputs_)
                input_ids.append(encoded[0])
                attention_mask.append(encoded[1])
                labels.append(encoded[2])

        tensorized = [
            {"input_ids": inp, "attention_mask": mask, "labels": lab}
            for inp, mask, lab in zip(input_ids, attention_mask, labels)
        ]
        return metadata, tensorized

    def _preprocess_datapoint(
        self,
        datapoint,
        is_first: bool = True,
        is_training: bool = False,
        for_demonstrations: bool = False,
    ):
        datapoint = dict(datapoint)
        no_label = all(option == "" for option in datapoint["options"])
        if "input" not in datapoint or "output" not in datapoint:
            raise ValueError(f"Datapoint must contain input and output: {datapoint}")
        if datapoint["input"] == "":
            raise ValueError(f"Input must not be empty: {datapoint}")

        if self.method == "direct":
            if not is_first:
                datapoint["input"] = "\n\n\n" + str(datapoint["input"])
            datapoint["output"] = "\n" + str(datapoint["output"])
            if not no_label and "options" in datapoint:
                datapoint["options"] = ["\n" + str(opt) for opt in datapoint["options"]]
        else:
            if not is_first:
                datapoint["output"] = "\n\n\n" + str(datapoint["output"])
                if not no_label and "options" in datapoint:
                    datapoint["options"] = ["\n\n\n" + str(opt) for opt in datapoint["options"]]
            datapoint["input"] = "\n" + str(datapoint["input"])

        input_tokens = self.tokenizer(datapoint["input"], add_special_tokens=False)["input_ids"]

        if is_training or for_demonstrations:
            output_tokens = self.tokenizer(datapoint["output"], add_special_tokens=False)["input_ids"]
            if len(input_tokens) + len(output_tokens) > self.max_length_per_example:
                if str(datapoint.get("task", "")).startswith("inst:") and len(input_tokens) < len(output_tokens):
                    output_tokens = output_tokens[: self.max_length_per_example - len(input_tokens)]
                else:
                    input_tokens = input_tokens[: self.max_length_per_example - len(output_tokens)]
            return (input_tokens, output_tokens) if self.method == "direct" else (output_tokens, input_tokens)

        if len(datapoint["options"]) < 2:
            raise ValueError(f"Evaluation datapoint needs at least two options: {datapoint}")
        if datapoint["output"] not in datapoint["options"]:
            raise ValueError(f"Ground-truth output is not in options: {datapoint}")

        option_tokens = [
            self.tokenizer(option, add_special_tokens=False)["input_ids"]
            for option in datapoint["options"]
        ]
        max_option_length = max(len(option) for option in option_tokens)
        if len(input_tokens) + max_option_length > self.max_length_per_example:
            input_tokens = input_tokens[: self.max_length_per_example - max_option_length]
        repeated_inputs = [input_tokens for _ in option_tokens]
        answer_idx = [datapoint["options"].index(datapoint["output"])]
        return (
            (repeated_inputs, option_tokens, answer_idx)
            if self.method == "direct"
            else (option_tokens, repeated_inputs, answer_idx)
        )

    def preprocess_sentence_pair(self, ids1, ids2):
        if len(ids1) + len(ids2) + 1 > self.max_length:
            ids1 = ids1[len(ids1) + len(ids2) + 1 - self.max_length :]
        input_ids = ids1 + ids2 + [self.tokenizer.eos_token_id]
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(ids1) + ids2 + [self.tokenizer.eos_token_id]
        return input_ids, attention_mask, labels

    def print_tensorized_example(self, tensorized_task, logger=None):
        example = tensorized_task[0]
        prompt_ids = [
            example["input_ids"][idx]
            for idx, label in enumerate(example["labels"])
            if label == -100
        ]
        label_ids = [label for label in example["labels"] if label != -100]
        message = (
            "Checking the first example...\n"
            f"Input:\n{self.tokenizer.decode(prompt_ids, skip_special_tokens=True)}\n"
            f"Output:\n{self.tokenizer.decode(label_ids, skip_special_tokens=True)}"
        )
        if logger:
            logger.info(message)
        else:
            print(message)
