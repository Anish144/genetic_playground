"""Known-relationship recall on RxRx3-core with one proxy block per control kind.

Reproduces the report docs/reports/2026-11-30-rxrx3-core-alignment.md; spec in
docs/superpowers/specs/2026-12-01-rxrx3-block-proxy-recall-design.md.

    uv run python scripts/rxrx3_core/block_proxy_recall.py \\
        --alignment {tvn,whiten} --proxies {positive,all_kinds} --models {linear,neural} \\
        [--networks {per_kind,shared}] [--seed N] [--device cuda] [--smoke] [--overwrite]

Writes results.csv, tuning.csv and config.json to
outputs/rxrx3_core_blocks/<alignment>_<proxies>_<models>[_<networks>]_s<seed>[_smoke]/.
--smoke uses the first 60 plates, one bridge setting and checkpoints (1, 2), and skips
databases with no known pair among those plates' genes.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from genetic_perturbation_playground.data.rxrx3_core import guide_genes, load_rxrx3_core
from genetic_perturbation_playground.experiments import rxrx3_blocks as rb
from genetic_perturbation_playground.experiments.rxrx1_recall import gene_mapping, known_pairs

REPO = Path(__file__).resolve().parents[2]
DATABASES = ["CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; ``--networks`` applies to neural runs only."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--alignment", required=True, choices=["tvn", "whiten"])
    parser.add_argument("--proxies", required=True, choices=["positive", "all_kinds"])
    parser.add_argument("--models", required=True, choices=["linear", "neural"])
    parser.add_argument(
        "--networks", choices=["per_kind", "shared"], help="neural only; default per_kind"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(REPO / "outputs" / "rxrx3_core_blocks"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.models == "linear" and args.networks is not None:
        parser.error("--networks applies only to --models neural")
    if args.models == "neural" and args.networks is None:
        args.networks = "per_kind"
    return args


def run_settings(args: argparse.Namespace) -> dict:
    """Return the output folder name and the run's size."""
    parts = [args.alignment, args.proxies, args.models]
    if args.models == "neural":
        parts.append(args.networks)
    name = "_".join(parts) + f"_s{args.seed}" + ("_smoke" if args.smoke else "")
    return {
        "name": name,
        "n_plates": 60 if args.smoke else None,
        "n_candidates": 1 if args.smoke else None,
        "checkpoints": (1, 2) if args.smoke else (5, 20, 40, 100),
    }


def git_state(repo: Path = REPO) -> dict:
    """Return the commit and whether the tree has uncommitted changes.

    Outside a git repository, the commit is "unknown" and ``git_dirty`` is None.
    """
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    if head.returncode != 0:
        return {"git_commit": "unknown", "git_dirty": None}
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True
    )
    return {"git_commit": head.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


def main(argv: list[str] | None = None, load=load_rxrx3_core) -> Path:
    """Run one configuration and return its output folder."""
    args = parse_args(argv)
    settings = run_settings(args)
    folder = Path(args.out) / settings["name"]
    if folder.exists() and not args.overwrite:
        raise SystemExit(f"{folder} exists; pass --overwrite to replace it")

    adata = load()
    genes, _ = gene_mapping(guide_genes(adata))
    databases = {db: pd.read_csv(REPO / "data" / "annotations" / f"{db}.txt") for db in DATABASES}
    data = rb.prepare(adata, args.alignment, args.proxies, settings["n_plates"])
    print(f"{len(data.plates)} plates, {len(data.labels)} guides, kinds {data.kinds}", flush=True)
    if args.smoke:  # a few plates may hold no known pair of some database
        study = pd.Index(genes.reindex(data.labels).dropna().unique())
        databases = {db: t for db, t in databases.items() if known_pairs(t, study)}

    results = [
        rb.score(rb.observed_profile(data), data.labels, genes, databases).assign(model="observed")
    ]
    if args.models == "linear":
        tuning, profiles = rb.tune_linear(data, args.seed)
        chosen = tuning[tuning.chosen].set_index("model")
        for model, profile in profiles.items():
            table = rb.score(profile, data.labels, genes, databases)
            results.append(
                table.assign(
                    model=model,
                    heldout_error=chosen.heldout_error[model],
                    **{"lambda": chosen["lambda"][model]},
                )
            )
    else:
        candidates = rb.neural_candidates(args.proxies)[: settings["n_candidates"]]
        tuning, best, profile = rb.tune_neural(
            data,
            args.networks == "shared",
            args.device,
            args.seed,
            candidates,
            settings["checkpoints"],
        )
        results.append(
            rb.score(profile, data.labels, genes, databases).assign(model="neural", **best)
        )

    folder.mkdir(parents=True, exist_ok=True)
    results = pd.concat(results, ignore_index=True)
    results = results[
        [
            "model",
            "db",
            "recall",
            "auc",
            *[c for c in results if c not in ("model", "db", "recall", "auc")],
        ]
    ]
    results.to_csv(folder / "results.csv", index=False)
    tuning.to_csv(folder / "tuning.csv", index=False)
    (folder / "config.json").write_text(json.dumps({**vars(args), **git_state()}, indent=2))
    print(
        results.groupby("model", sort=False)[["recall", "auc"]].mean().round(3).to_string(),
        flush=True,
    )
    return folder


if __name__ == "__main__":
    main(sys.argv[1:])
