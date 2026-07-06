# Dataset

DeMIC uses CrossFit / NLP Few-shot Gym style JSONL data. The repository includes the non-classification-to-classification task split used by the example experiments. Dataset files are not downloaded automatically and must be prepared locally.

## Task Split

The complete split is defined in `configs/non_class_to_class.json`.

| Split | Purpose | Number of tasks |
|---|---|---:|
| `train` | Non-classification tasks used for decentralized training | 37 |
| `test` | Classification tasks used for evaluation | 20 |
| `unseen_domain_test` | Held-out classification tasks for unseen-domain evaluation | 4 |

Training tasks cover question answering, text generation, reasoning, and structured prediction. Evaluation tasks cover sentiment, topic, stance, fact verification, and other classification problems.

## Directory Structure

Store each dataset in a directory with the same name:

```text
DATA_ROOT/
  ag_news/
    ag_news_16384_100_train.jsonl
    ag_news_16_100_train.jsonl
    ag_news_16_100_test.jsonl
  poem_sentiment/
    poem_sentiment_16384_100_train.jsonl
    poem_sentiment_16_100_train.jsonl
    poem_sentiment_16_100_test.jsonl
```

Files must follow this naming convention:

```text
{dataset_name}_{k}_{seed}_{split}.jsonl
```

`k` and `seed` must match the corresponding command-line arguments. Training uses `--k` (default: `16384`), while evaluation uses `--k_data` (default: `16`).

## JSONL Format

Each line must be a JSON object containing `input`, `output`, and `options`. The optional `task` field is also supported:

```json
{"input": "...", "output": "...", "options": ["...", "..."], "task": "inst:..."}
```

- `input`: model input text; it must not be empty.
- `output`: target response.
- `options`: candidate responses. Evaluation examples require at least two options, and `output` must be one of them.
- `task`: optional task metadata for compatibility with instruction-style datasets.

## Usage

Train with the included split:

```bash
python scripts/train_demic.py \
  --task_config configs/non_class_to_class.json \
  --data_root /path/to/crossfit/data \
  --model_path /path/to/Qwen2.5-1.5B \
  --topology_path configs/topologies_5clients.txt
```

Training reads the `train` split by default. Evaluation reads `unseen_domain_test` by default and loads both the few-shot `train` file and the corresponding `test` file for each selected dataset.
