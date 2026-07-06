import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demic.topology import save_round_topologies


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dynamic client topologies.")
    parser.add_argument("--num_rounds", type=int, default=10)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--density", type=float, default=0.5)
    parser.add_argument("--output", default="configs/topologies_5clients.txt")
    args = parser.parse_args()

    save_round_topologies(args.num_rounds, args.density, args.num_clients, args.output)
    print(f"Saved topologies to {args.output}")


if __name__ == "__main__":
    main()
