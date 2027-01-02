# applied-ml-and-stats

Modular machine learning, deep learning, statistical analysis, and Bayesian modeling notebooks.

## Environment Setup

Requires [`uv`](https://docs.astral.sh/uv/).

### Quick Start (Cloned Repo)

Install the exact dependency versions from `uv.lock`:

```bash
uv sync --locked
```

### Recreating From Scratch (Optional)

#### 1. Prepare the environment

Install Python 3.12 and initialize the project:

```bash
uv python install 3.12
uv init --python 3.12
```

#### 2. Install dependencies

Add the required libraries and verify the installed packages:

```bash
uv add jupyter
uv add numpy "pandas<3.0" scipy statsmodels scikit-learn
uv add matplotlib seaborn
uv add torch torchvision lightning
uv add "shap>=0.45.0" "numba>=0.58.0" captum
uv add pymc pyro-ppl
uv add transformers datasets huggingface_hub accelerate
uv add --dev jupytext jupyterlab-git
uv pip list
```

### Run JupyterLab

Once the environment is set up via either method above:

```bash
uv run jupyter lab
```

### Sync Notebook Script Mirrors

Notebooks in `notebooks/` are paired with clean `.py` mirrors in `scripts/` via Jupytext for lightweight diffs and code review. To update the mirrors after editing a notebook:

```bash
uv run jupytext --sync notebooks/*.ipynb
```

