import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from transformers import AutoModelForCausalLM


def create_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    target_modules: list[str] | None = None,
    inference_mode: bool = False,
) -> LoraConfig:
    """Create the LoRA configuration used by DeMIC experiments."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules or ["q_proj", "v_proj"],
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        inference_mode=inference_mode,
    )


def init_lora_state_dict(
    model_path: str,
    lora_config: LoraConfig,
    torch_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Initialize a LoRA adapter state dict from a base causal LM on CPU."""
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    lora_model = get_peft_model(model, lora_config)
    state = {key: value.cpu() for key, value in get_peft_model_state_dict(lora_model).items()}
    del lora_model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state
