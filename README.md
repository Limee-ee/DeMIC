<<<<<<< HEAD
# DeMIC

DeMIC is a cleaned open-source implementation of **Decentralized Meta In-Context Learning with Refiner-Guided Adaptation**. It trains LoRA adapters for decoder-only language models in a decentralized multi-client setting. Each client trains on ICL-formatted tasks, then exchanges adapter parameters with neighbors through a dynamic topology.

The main training algorithm extends FoMAML with a refiner-guided objective. During the meta update, the ground-truth response is treated as the positive target and a model-generated or second-best response is treated as the negative target.

## Project Layout

```text
demic-open/
  demic/
    data/              # CrossFit/Few-shot Gym loading and MetaICL tensorization
    evaluation/        # option scoring and metrics
    topology/          # dynamic topology and adapter aggregation
    training/          # LoRA, FoMAML, and DeMIC clients
    utils/             # reproducibility helpers
  scripts/
    train_demic.py     # DeMIC training
    train_fomaml.py    # decentralized FoMAML baseline
    evaluate_lora.py   # ICL option-scoring evaluation
    generate_topology.py
  configs/
    non_class_to_class.json
    topologies_5clients.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Use a PyTorch build that matches your CUDA environment.

## Data Format

The loaders expect CrossFit/NLP Few-shot Gym style files. See [DATASETS.md](DATASETS.md) for the full task split description and dataset lists.

```text
DATA_ROOT/
  glue-sst2/
    glue-sst2_16_100_train.jsonl
    glue-sst2_16_100_test.jsonl
```

Each JSONL row should include:

```json
{"input": "...", "output": "...", "options": ["...", "..."], "task": "inst:..."}
```

Task split files under `configs/` map split names to dataset folders:

```json
{"train": ["..."], "test": ["..."], "unseen_domain_test": ["..."]}
```

The repository includes the non-classification-to-classification task split used in the paper experiments:

```text
configs/non_class_to_class.json
```

## Generate Topologies

```bash
python scripts/generate_topology.py \
  --num_rounds 10 \
  --num_clients 5 \
  --density 0.5 \
  --output configs/topologies_5clients.txt
```

## Train DeMIC

```bash
python scripts/train_demic.py \
  --task_config configs/non_class_to_class.json \
  --data_root /path/to/crossfit/data \
  --model_path /path/to/Qwen2.5-1.5B \
  --topology_path configs/topologies_5clients.txt \
  --output_dir outputs/demic/non_class_to_class \
  --num_clients 5 \
  --global_rounds 10 \
  --local_steps 5000 \
  --icl_k 16 \
  --task_num 3 \
  --k_shot 1 \
  --k_query 1
```

Aggregated adapters are saved as:

```text
outputs/demic/non_class_to_class/aggregated/client_0/round_0_adapter.pt
```

## Evaluate a LoRA Adapter

```bash
python scripts/evaluate_lora.py \
  --task_config configs/non_class_to_class.json \
  --data_root /path/to/crossfit/data \
  --model_path /path/to/Qwen2.5-1.5B \
  --adapter_path outputs/demic/non_class_to_class/aggregated/client_0/round_9_adapter.pt \
  --split unseen_domain_test \
  --k_data 16 \
  --icl_k 16 \
  --is_classification \
  --output_csv results/non_class_to_class.csv
```

## Notes

- The code trains only LoRA adapter parameters by default.
- The default LoRA setup uses `q_proj` and `v_proj`, rank 16, alpha 32, and dropout 0.1.
- Large-model training is GPU intensive; the scripts are designed for local model checkpoints and local dataset files.
- `--device auto` uses CUDA when available and CPU otherwise. Large models should be run on GPU.
=======
# DeMIC
>>>>>>> a4203932a09f77ed837d09556d407e82fa6b1b4a
