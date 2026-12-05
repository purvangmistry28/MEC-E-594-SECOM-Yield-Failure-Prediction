"""Command-line entry points for reproducible experiments."""
import argparse
from .experiment import train, evaluate, random_benchmark, audit
from .explain import explain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["train", "evaluate", "benchmark", "audit", "explain"]:
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="Workbook containing SECOM sheet")
        p.add_argument("--out", default="artifacts" if name == "train" else ("reports/shap" if name == "explain" else "reports"))
        if name in {"evaluate", "explain"}:
            p.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.out)
    elif args.command == "evaluate":
        evaluate(args.data, args.artifacts, args.out)
    elif args.command == "benchmark":
        random_benchmark(args.data, args.out)
    elif args.command == "explain":
        explain(args.data, args.artifacts, args.out)
    else:
        audit(args.data, args.out)


if __name__ == "__main__":
    main()
