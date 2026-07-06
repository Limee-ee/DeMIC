import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a LoRA adapter with ICL option scoring.")
    parser.add_argument("--task_config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--adapter_path", required=True, help="Path to a saved adapter state .pt file")
    parser.add_argument("--output_csv", default="results/evaluation.csv")
    parser.add_argument("--split", default="unseen_domain_test")
    parser.add_argument("--k_data", type=int, default=16)
    parser.add_argument("--icl_k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max_test_samples", type=int, default=1000)
    parser.add_argument("--method", choices=["direct", "channel"], default="direct")
    parser.add_argument("--is_classification", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    return parser


def main(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

    from demic.data import MetaICLData, load_data_for_evaluation
    from demic.evaluation import evaluate_predictions
    from demic.evaluation.predictor import AdapterLossPredictor
    from demic.training import create_lora_config
    from demic.utils import resolve_device

    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)

    try:
        adapter_state = torch.load(args.adapter_path, map_location="cpu", weights_only=True)
    except TypeError:
        adapter_state = torch.load(args.adapter_path, map_location="cpu")
    lora_config = create_lora_config(inference_mode=True)
    predictor = AdapterLossPredictor(base_model, lora_config, adapter_state)

    few_shot_dfs, test_dfs = load_data_for_evaluation(
        task_config=args.task_config,
        data_root=args.data_root,
        split=args.split,
        k=args.k_data,
        seed=args.seed,
        max_test_samples=args.max_test_samples,
    )

    metaicl = MetaICLData(
        tokenizer=tokenizer,
        method=args.method,
        use_demonstrations=args.icl_k > 0,
        k=args.icl_k,
        max_length=256 if args.icl_k == 0 else min(256 * args.icl_k + 1, 1024),
        max_length_per_example=256,
    )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["dataset", "k", "seed", "num_test_samples", "acc", "f1", "adapter_path"])

        for dataset_name, test_df in test_dfs.items():
            if dataset_name not in few_shot_dfs:
                print(f"[skip] missing few-shot data for {dataset_name}")
                continue
            few_shot_ds = Dataset.from_pandas(few_shot_dfs[dataset_name])
            test_ds = Dataset.from_pandas(test_df)
            metadata, test_data = metaicl.tensorize_for_testing(few_shot_ds, test_ds)
            groundtruths = [item["options"][item["answer"][0]] for item in metadata]
            loader = DataLoader(
                test_data,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=DataCollatorForSeq2Seq(tokenizer, padding=True),
            )
            predictions = predictor.predict(metadata, loader)
            acc, f1 = evaluate_predictions(predictions, groundtruths, args.is_classification)
            writer.writerow([dataset_name, args.icl_k, args.seed, len(metadata), acc, f1, args.adapter_path])
            print(f"[result] {dataset_name}: acc={acc:.4f} f1={f1}")


if __name__ == "__main__":
    main(build_parser().parse_args())
