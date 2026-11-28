import argparse
import os
from flowgen.data.synthetic import generate_synthetic_kolmogorov


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="data/synthetic_kolmogorov.h5")
    parser.add_argument("--num_samples", type=int, default=400)
    parser.add_argument("--grid_size", type=int, default=128)
    parser.add_argument("--spectrum_decay", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    generate_synthetic_kolmogorov(
        output_path=args.output,
        num_samples=args.num_samples,
        grid_size=args.grid_size,
        spectrum_decay=args.spectrum_decay,
        seed=args.seed,
    )
    print(f"Generated {args.num_samples} samples of size {args.grid_size}x{args.grid_size} at {args.output}")


if __name__ == "__main__":
    main()
