from copy import deepcopy
from typing import Any

import numpy as np
import torch
from peft import get_peft_model, set_peft_model_state_dict


class AdapterLossPredictor:
    """Option selection by choosing the candidate with the lowest LM loss."""

    def __init__(self, base_model: Any, lora_config: Any, adapter_state: dict[str, torch.Tensor] | None):
        self.base_model = base_model
        self.lora_config = lora_config
        self.adapter_state = adapter_state
        self.model = None

    def _build_model(self):
        if self.model is not None:
            return self.model
        if self.adapter_state is None:
            self.model = self.base_model
        else:
            self.model = get_peft_model(self.base_model, self.lora_config)
            set_peft_model_state_dict(self.model, deepcopy(self.adapter_state))
        return self.model

    def infer_losses(self, dataloader) -> list[float]:
        model = self._build_model()
        device = next(model.parameters()).device
        model.to(device)
        model.eval()

        losses = []
        with torch.no_grad():
            for batch in dataloader:
                batch = {key: value.to(device) for key, value in batch.items()}
                losses.append(float(model(**batch).loss.item()))
        return losses

    def predict(self, metadata, dataloader) -> list[str]:
        losses = np.array(self.infer_losses(dataloader))
        predictions = []
        for datapoint in metadata:
            label_losses = [np.sum(losses[indices]) for indices in datapoint["indices"]]
            prediction_idx = sorted(enumerate(label_losses), key=lambda item: item[1])[0][0]
            predictions.append(datapoint["options"][prediction_idx].strip())
        return predictions
