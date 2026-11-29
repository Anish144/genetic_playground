"""Build the RxRx3-core AnnData from Recursion's metadata and OpenPhenom embeddings.

Download the two public files first (about 0.55 GB):

    curl -LO https://huggingface.co/datasets/recursionpharma/rxrx3-core/resolve/main/metadata_rxrx3_core.csv
    curl -LO https://huggingface.co/datasets/recursionpharma/rxrx3-core/resolve/main/OpenPhenom_rxrx3_core_embeddings.parquet

Then:

    uv run --with pyarrow python scripts/rxrx3_core/build.py metadata_rxrx3_core.csv \\
        OpenPhenom_rxrx3_core_embeddings.parquet [OUT.h5ad]

OUT defaults to data/rxrx3_core_openphenom.h5ad. pyarrow is needed only here, to read
the parquet file; it is not a project dependency because installing it switches
pandas to Arrow-backed strings everywhere.
"""

import sys
from pathlib import Path

import pandas as pd

from genetic_perturbation_playground.data.rxrx3_core import (
    RXRX3_CORE_PATH,
    build_rxrx3_core,
    load_rxrx3_core,
)


def main(metadata_csv: str, embeddings_parquet: str, out: str = str(RXRX3_CORE_PATH)) -> None:
    metadata = pd.read_csv(metadata_csv, low_memory=False)
    data = build_rxrx3_core(metadata, pd.read_parquet(embeddings_parquet))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(out)
    load_rxrx3_core(Path(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
