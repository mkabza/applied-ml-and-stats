import matplotlib.pyplot as plt
import numpy as np
from collections.abc import Callable

def plot_train_val_metric(ax, epoch_df, train_col, val_col, title, ylabel, ylim=None,
                          ref_line=None, ref_label=None, min_epoch=0):
    for col, label, linestyle in [
        (train_col, f'Train {title}', '-'),
        (val_col, f'Val {title}', '--'),
    ]:
        plot_df = epoch_df[epoch_df['epoch'] >= min_epoch]
        if col in plot_df.columns:
            series = plot_df[['epoch', col]].dropna()
            if not series.empty:
                ax.plot(
                    series['epoch'],
                    series[col],
                    label=label,
                    linestyle=linestyle,
                )
    if ref_line is not None:
        ax.axhline(ref_line, color='#333333', linestyle='-.', linewidth=1.3, alpha=0.8, label=ref_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(f'{title} over Epochs')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

# --- 2. Reusable plotting helper (matches your plot_pair style) ---
def _group_features(
    attrs_np: np.ndarray,
    x_np: np.ndarray,
    feature_names: list[str],
    aggregate: bool,
    group_key_fn: Callable[[str], str] | None = None,
):
    if not aggregate:
        return attrs_np, x_np, feature_names

    key_fn = group_key_fn or (lambda name: name)
    base_cols = [key_fn(n) for n in feature_names]

    unique_cols = list(dict.fromkeys(base_cols))
    col_indices = {c: [i for i, bc in enumerate(base_cols) if bc == c] for c in unique_cols}

    attr_grouped = np.column_stack([
        attrs_np[:, idxs].sum(axis=1) for idxs in col_indices.values()
    ])
    val_grouped = np.column_stack([
        x_np[:, idxs].mean(axis=1) if len(idxs) == 1 else x_np[:, idxs].max(axis=1)
        for idxs in col_indices.values()
    ])
    return attr_grouped, val_grouped, unique_cols


def plot_attribution_summary(
    attrs_np: np.ndarray,
    x_np: np.ndarray,
    feature_names: list[str],
    method_name: str,
    aggregate: bool = True,
    group_key_fn: Callable[[str], str] | None = None,
    top_k: int = 15,
    seed: int = 42,
):
    attr_mat, val_mat, labels = _group_features(
        attrs_np,
        x_np,
        feature_names,
        aggregate=aggregate,
        group_key_fn=group_key_fn,
    )

    mean_abs = np.abs(attr_mat).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-top_k:]

    scope = 'Grouped by Base Column' if aggregate else 'Raw Encoded Columns'
    fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # 1. Global importance (mean |attribution|)
    y_pos = np.arange(len(top_idx))
    ax_bar.barh(y_pos, mean_abs[top_idx], color='#4c72b0')
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([labels[i] for i in top_idx])
    ax_bar.set_xlabel(f'Mean |{method_name}| (log1p SalePrice)')
    ax_bar.set_title(f'{method_name} Global Importance ({scope})', fontsize=11)
    ax_bar.grid(True, axis='x', alpha=0.3)

    # 2. Local distribution (SHAP-style jittered beeswarm)
    rng = np.random.default_rng(seed)
    sc = None
    for row, feat_i in enumerate(top_idx):
        vals = attr_mat[:, feat_i]
        colors = np.clip(val_mat[:, feat_i], -2.5, 2.5)
        jitter = rng.uniform(-0.28, 0.28, size=len(vals))
        sc = ax_bee.scatter(vals, row + jitter, c=colors, cmap='coolwarm', s=10, alpha=0.65)

    ax_bee.axvline(0, color='#333333', linewidth=1)
    ax_bee.set_xlabel(f'{method_name} Attribution (+ pushes price up, - pushes down)')
    ax_bee.set_title(f'{method_name} Per-House Spread ({scope})', fontsize=11)
    ax_bee.grid(True, axis='x', alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax_bee, pad=0.02)
    cbar.set_label('Feature level (clipped)')

    plt.tight_layout(w_pad=2.0)
    plt.show()
