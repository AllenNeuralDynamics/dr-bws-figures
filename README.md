# dr-bws-figures

Figures and statistics for the dynamic routing brain-wide survey paper.

## Approach: self-contained marimo notebooks

Each figure panel lives in its own folder (e.g. `figures/fig1/block-switch/`) as a single
[marimo](https://marimo.io) notebook, `marimo_nb.py`. Each notebook is:

- **Self-contained** – dependencies are declared inline with
  [PEP 723](https://peps.python.org/pep-0723/) script metadata (`# /// script ... # ///`), so
  no project environment is needed (and shared utility files are currently unsupported). Data is fetched directly with
  [`dr_datacube.get_lf()`](https://github.com/AllenNeuralDynamics/dr-datacube).
- **Runnable end-to-end** – marimo notebooks are plain Python scripts. Cells 
  generate figures (`.svg` + `.png`) and stats tables (`.csv`), written next to the
  notebook (or to `/root/capsule/results` on Code Ocean).
- **Interactive** – the same file can be opened in a browser to explore and modify the analysis.

### Generating figures and tables (end-to-end)

```sh
uv run --script figures/fig1/block-switch/marimo_nb.py
```

or without cloning the repo:

```sh
uv run --script https://raw.githubusercontent.com/AllenNeuralDynamics/dr-bws-figures/refs/heads/main/figures/fig1/block-performance/marimo_nb.py
```

### Automatic regeneration on GitHub

The [`Run figure scripts`](.github/workflows/run-figures.yml) workflow runs every PEP 723
script under `figures/` end-to-end whenever a `.py` file in `figures/` changes on `main` (or
when triggered manually from the Actions tab). Regenerated figures and stats tables are
committed back to `main` by `github-actions[bot]`, so you can push script changes and then
`git pull` the outputs instead of running the scripts locally. S3 access uses the
`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` repo secrets if set, otherwise anonymous access.

### Interactive exploration

```sh
uvx marimo edit --sandbox figures/fig1/block-performance/marimo_nb.py
```

`--sandbox` creates a temporary environment from the dependencies declared in the notebook
(a GitHub raw URL also works here).

## Conventions

### Notebooks
- One folder per group of related figure panels (ie made by the same or similar code), containing `marimo_nb.py` and its outputs (figures and stats CSVs).
- Declare all dependencies in the PEP 723 header; only pin if necessary.
- Access data via `dr_datacube.get_lf()`; use `dr_datacube.config.anon` if AWS credentials are
  not available.
- Re-run the notebook end-to-end after making changes and commit the regenerated outputs
  (or push the script change and let the GitHub workflow regenerate and commit them).

### Naming and colors
- Blocks are referred to as **context**. Indicate context by colored text, not colored blocks or
  box outlines:
  - VIS: `#4258A7` (light gray background `#E6E7E8` where applicable)
  - AUD: `#F36B10` (white background)
- Stimuli:
  - A+: `#BF00BF` (`'m'` in matplotlib, not `'magenta'`)
  - V+: `#2ca02c` (`'tab:green'`, not `'g'`)
  - V- / A-: `#000000`
- Instruction trial patch: `#D0B9DB`

### Figure text
- Font: Arial
- Axis labels and titles in sentence case (first letter and proper nouns capitalized)
- Tick labels typically lower case
