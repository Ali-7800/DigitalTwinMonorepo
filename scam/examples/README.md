# Examples

The original scripts in this directory are exploratory demonstrations. In
particular, `benchmark.py` fits and evaluates on the same trajectory and is not
a source of manuscript results. The untracked/local `batch_training/` workflow
also samples flattened rod elements rather than coherent frames.

Paper-valid, episode-grouped workflows live in [`paper/`](paper/README.md).
They write all generated datasets, predictions, metrics, tables, and figures to
`outputs/paper/`; nothing generated is stored beside the scripts.
