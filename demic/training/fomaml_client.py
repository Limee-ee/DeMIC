import os
import random
from pathlib import Path
from typing import Any

import torch
from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq

from .functional import compute_query_loss, gradient_update_parameters


class FoMAMLClient:
    """First-order MAML client with LoRA adapters."""

    def __init__(
        self,
        client_id: int,
        model_path: str,
        lora_config: Any,
        adapter_state: dict[str, torch.Tensor],
        local_train_dataset_list: list[list[dict[str, Any]]],
        output_dir: str | Path,
        meta_lr: float = 1e-5,
        inner_lr: float = 1e-3,
        max_steps: int = 5000,
        task_num: int = 3,
        k_shot: int = 1,
        k_query: int = 1,
        logger=None,
    ):
        self.client_id = client_id
        self.model_path = model_path
        self.lora_config = lora_config
        self.adapter_state = adapter_state
        self.local_train_dataset_list = local_train_dataset_list
        self.output_dir = Path(output_dir)
        self.meta_lr = meta_lr
        self.inner_lr = inner_lr
        self.max_steps = max_steps
        self.task_num = task_num
        self.k_shot = k_shot
        self.k_query = k_query
        self.logger = logger
        self.model = None
        self.optimizer = None

        self._validate_data()

    def _validate_data(self) -> None:
        if self.task_num > len(self.local_train_dataset_list):
            raise ValueError(f"task_num={self.task_num} exceeds available tasks={len(self.local_train_dataset_list)}")
        for idx, dataset in enumerate(self.local_train_dataset_list):
            if self.k_shot + self.k_query > len(dataset):
                raise ValueError(f"dataset {idx} has fewer than k_shot + k_query examples")

    def build_model(self, device: str = "cuda") -> None:
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model = get_peft_model(base_model, self.lora_config)
        set_peft_model_state_dict(self.model, self.adapter_state)
        self.optimizer = torch.optim.AdamW(
            [param for param in self.model.parameters() if param.requires_grad],
            lr=self.meta_lr,
        )

    def train(self, tokenizer, logging_steps: int = 100) -> dict[str, torch.Tensor]:
        if self.model is None or self.optimizer is None:
            raise RuntimeError("build_model() must be called before train()")

        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, return_tensors="pt")
        device = next(self.model.parameters()).device
        self.model.train()

        for step in range(self.max_steps):
            self.model.zero_grad()
            selected_tasks = random.sample(self.local_train_dataset_list, self.task_num)
            total_query_loss = 0.0

            for task_dataset in selected_tasks:
                selected_samples = random.sample(task_dataset, self.k_shot + self.k_query)
                support_samples = selected_samples[: self.k_shot]
                query_samples = selected_samples[self.k_shot :]

                support_batch = collator(support_samples)
                support_batch = {key: value.to(device) for key, value in support_batch.items()}
                support_loss = self.model(**support_batch).loss
                self.model.zero_grad()

                params = gradient_update_parameters(
                    self.model,
                    support_loss,
                    step_size=self.inner_lr,
                    first_order=True,
                )

                query_batch = collator(query_samples)
                total_query_loss += compute_query_loss(self.model, params, query_batch, device)

            meta_loss = total_query_loss / self.task_num
            meta_loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            if (step + 1) % logging_steps == 0:
                message = f"[Client {self.client_id}] step {step + 1}/{self.max_steps} loss={meta_loss.item():.4f}"
                self.logger.info(message) if self.logger else print(message)

        save_dir = self.output_dir / f"client_{self.client_id}"
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)
        return {key: value.cpu() for key, value in get_peft_model_state_dict(self.model).items()}
