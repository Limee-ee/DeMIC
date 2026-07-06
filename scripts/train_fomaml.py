import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train decentralized FoMAML baseline with LoRA adapters.")
    parser.add_argument("--task_config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", default="outputs/fomaml")
    parser.add_argument("--topology_path", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--icl_k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--train_seed", type=int, default=1)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--global_rounds", type=int, default=10)
    parser.add_argument("--local_steps", type=int, default=5000)
    parser.add_argument("--task_num", type=int, default=3)
    parser.add_argument("--k_shot", type=int, default=1)
    parser.add_argument("--k_query", type=int, default=1)
    parser.add_argument("--meta_lr", type=float, default=1e-5)
    parser.add_argument("--inner_lr", type=float, default=1e-3)
    parser.add_argument("--min_datasets_per_client_ratio", type=float, default=0.5)
    parser.add_argument("--max_datasets_per_client_ratio", type=float, default=0.7)
    parser.add_argument(
        "--data_overlap_ratio",
        type=float,
        default=0.0,
        help="Fraction of each client's tasks reused from the previous client for overlap ablations",
    )
    parser.add_argument("--method", choices=["direct", "channel"], default="direct")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--logging_steps", type=int, default=100)
    return parser


def main(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    from demic.data import MetaICLData, load_distributed_data
    from demic.topology import compute_mixing_matrix, load_topologies, weighted_average_adapters
    from demic.training import FoMAMLClient, create_lora_config, init_lora_state_dict
    from demic.utils import resolve_device, set_seed

    set_seed(args.train_seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    train_data = load_distributed_data(
        args.task_config,
        args.data_root,
        args.split,
        args.k,
        args.seed,
        args.num_clients,
        args.min_datasets_per_client_ratio,
        args.max_datasets_per_client_ratio,
        args.data_overlap_ratio,
    )

    use_demonstrations = args.icl_k > 0
    metaicl = MetaICLData(
        tokenizer=tokenizer,
        method=args.method,
        use_demonstrations=use_demonstrations,
        k=max(args.icl_k, 1),
        max_length=256 if not use_demonstrations else min(256 * args.icl_k + 1, 1024),
        max_length_per_example=256,
    )
    tokenized_by_client = [
        metaicl.tensorize_for_training(
            train_data[client_id],
            cache_path=output_dir
            / "cache"
            / (
                f"split={args.split}_k={args.k}_icl={args.icl_k}_seed={args.seed}_"
                f"method={args.method}_clients={args.num_clients}_"
                f"ratio={args.min_datasets_per_client_ratio}-{args.max_datasets_per_client_ratio}_"
                f"overlap={args.data_overlap_ratio}"
            )
            / f"client_{client_id}_tensorized.pkl",
            separate_tasks=True,
        )
        for client_id in range(args.num_clients)
    ]

    lora_config = create_lora_config(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    init_lora = init_lora_state_dict(args.model_path, lora_config)
    client_states = [deepcopy(init_lora) for _ in range(args.num_clients)]
    topologies = load_topologies(args.topology_path)
    if len(topologies) < args.global_rounds:
        raise ValueError(f"Need at least {args.global_rounds} topology rounds, got {len(topologies)}")

    for round_idx in range(args.global_rounds):
        mixing = compute_mixing_matrix(topologies[round_idx])
        local_states = []
        for client_id in range(args.num_clients):
            client = FoMAMLClient(
                client_id=client_id,
                model_path=args.model_path,
                lora_config=lora_config,
                adapter_state=client_states[client_id],
                local_train_dataset_list=tokenized_by_client[client_id],
                output_dir=output_dir / "local" / f"round_{round_idx}",
                meta_lr=args.meta_lr,
                inner_lr=args.inner_lr,
                max_steps=args.local_steps,
                task_num=args.task_num,
                k_shot=args.k_shot,
                k_query=args.k_query,
            )
            client.build_model(device)
            local_states.append(client.train(tokenizer, args.logging_steps))
            del client
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for client_id in range(args.num_clients):
            client_states[client_id] = weighted_average_adapters(local_states, mixing[client_id])
            save_dir = output_dir / "aggregated" / f"client_{client_id}"
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(client_states[client_id], save_dir / f"round_{round_idx}_adapter.pt")


if __name__ == "__main__":
    main(build_parser().parse_args())
