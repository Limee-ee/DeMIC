from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn import CrossEntropyLoss


def gradient_update_parameters(
    model,
    loss: torch.Tensor,
    step_size: float,
    first_order: bool = True,
) -> OrderedDict[str, torch.Tensor]:
    """Return one inner-loop gradient step for all trainable parameters."""
    params = OrderedDict((name, param) for name, param in model.named_parameters() if param.requires_grad)
    grads = torch.autograd.grad(loss, params.values(), create_graph=not first_order)

    updated = OrderedDict()
    for (name, param), grad in zip(params.items(), grads):
        if grad is None:
            continue
        if torch.isnan(grad).any() or torch.isinf(grad).any():
            grad = torch.zeros_like(grad)
        updated[name] = param - step_size * grad
    return updated


def compute_query_loss(model, params, batch, device) -> torch.Tensor:
    """Compute the standard causal LM query loss with functional parameters."""
    batch = {key: value.to(device) for key, value in batch.items()}
    outputs = functional_call(model, params, (), batch, tie_weights=False)
    return outputs.loss


def compute_demic_refiner_loss(
    model,
    params,
    batch,
    device,
    beta: float = 0.1,
    lambda_refine: float = 1.0,
) -> torch.Tensor:
    """Token-level refiner objective used by DeMIC.

    The ground-truth token is treated as the chosen response. The rejected
    response is the adapted model's top-1 token when it is wrong, otherwise
    the second-best token. This is the implementation-level approximation used
    by the original experiments.
    """
    labels = batch["labels"].to(device)
    batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}

    with torch.no_grad():
        ref_outputs = model(**batch)
    adapted_outputs = functional_call(model, params, (), batch, tie_weights=False)

    adapted_logits = adapted_outputs.logits.float()
    ref_logits = ref_outputs.logits.float()

    shift_adapted_logits = adapted_logits[..., :-1, :].contiguous()
    shift_ref_logits = ref_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    vocab_size = model.config.vocab_size
    shift_adapted_logits = shift_adapted_logits.view(-1, vocab_size)
    shift_ref_logits = shift_ref_logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)

    mask = shift_labels != -100
    safe_labels = shift_labels.clone()
    safe_labels[~mask] = 0

    top2 = torch.topk(shift_adapted_logits, k=2, dim=-1)
    top1_indices = top2.indices[:, 0]
    top2_indices = top2.indices[:, 1]
    rejected_tokens = torch.where(top1_indices == shift_labels, top2_indices, top1_indices)

    adapted_log_probs = F.log_softmax(shift_adapted_logits, dim=-1)
    ref_log_probs = F.log_softmax(shift_ref_logits, dim=-1)

    chosen_logps = torch.gather(adapted_log_probs, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
    rejected_logps = torch.gather(adapted_log_probs, -1, rejected_tokens.unsqueeze(-1)).squeeze(-1)
    chosen_ref_logps = torch.gather(ref_log_probs, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
    rejected_ref_logps = torch.gather(ref_log_probs, -1, rejected_tokens.unsqueeze(-1)).squeeze(-1)

    logits_diff = (chosen_logps - rejected_logps) - (chosen_ref_logps - rejected_ref_logps)
    refine_losses = -F.logsigmoid(beta * logits_diff)
    refine_loss = (refine_losses * mask).sum() / mask.sum().clamp(min=1)

    ce_loss = CrossEntropyLoss(ignore_index=-100)(shift_adapted_logits, shift_labels)
    return ce_loss + lambda_refine * refine_loss
