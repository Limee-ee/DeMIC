from typing import Any

import torch

from .fomaml_client import FoMAMLClient
from .functional import compute_demic_refiner_loss, gradient_update_parameters


class DeMICClient(FoMAMLClient):
    """DeMIC client: FoMAML inner update plus refiner-guided meta loss."""

    def __init__(self, *args, refiner_beta: float = 0.1, lambda_refine: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.refiner_beta = refiner_beta
        self.lambda_refine = lambda_refine

    def train(self, tokenizer, logging_steps: int = 100) -> dict[str, torch.Tensor]:
        if self.model is None or self.optimizer is None:
            raise RuntimeError("build_model() must be called before train()")

        from random import sample

        from transformers import DataCollatorForSeq2Seq

        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, return_tensors="pt")
        device = next(self.model.parameters()).device
        self.model.train()

        for step in range(self.max_steps):
            self.model.zero_grad()
            selected_tasks = sample(self.local_train_dataset_list, self.task_num)
            total_query_loss = 0.0

            for task_dataset in selected_tasks:
                selected_samples = sample(task_dataset, self.k_shot + self.k_query)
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
                total_query_loss += compute_demic_refiner_loss(
                    self.model,
                    params,
                    query_batch,
                    device,
                    beta=self.refiner_beta,
                    lambda_refine=self.lambda_refine,
                )

            meta_loss = total_query_loss / self.task_num
            meta_loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            if (step + 1) % logging_steps == 0:
                message = f"[Client {self.client_id}] step {step + 1}/{self.max_steps} loss={meta_loss.item():.4f}"
                self.logger.info(message) if self.logger else print(message)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_dir = self.output_dir / f"client_{self.client_id}"
        self.model.save_pretrained(save_dir)

        from peft import get_peft_model_state_dict

        return {key: value.cpu() for key, value in get_peft_model_state_dict(self.model).items()}
