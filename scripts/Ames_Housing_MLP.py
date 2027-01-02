# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import lightning as L
import torchmetrics
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.callbacks import TQDMProgressBar, RichProgressBar, ModelSummary, RichModelSummary
from lightning.pytorch.loggers import CSVLogger

from captum.attr import IntegratedGradients, GradientShap

from applied_ml.lightning_utils import TextTQDMProgressBar
from applied_ml.plotting import plot_train_val_metric, plot_attribution_summary

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import logging
import warnings
from pathlib import Path
from datetime import datetime

# %%
# ~2x faster than the 'highest' setting, with decimal precision ~3.3 digits rather than ~7 digits
# Use only for precision='32-true'
torch.set_float32_matmul_precision('high')

# %%
logging.getLogger('lightning.pytorch.utilities.rank_zero').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', message='.*tensorboardX.*')
warnings.filterwarnings('ignore', message='.*LeafSpec.*')
warnings.filterwarnings('ignore', message='.*does not have many workers.*')


# %%
class AmesHousingDataModule(L.LightningDataModule):

    def __init__(
        self,
        csv_path: str | None = None,
        cache_dir: str = 'cache',
        openml_name: str = 'ames_housing',
        openml_version: int | str = 1,
        target_col: str = 'SalePrice',
        log_target: bool = True,
        val_size: float = 0.15,
        test_size: float = 0.15,
        batch_size: int = 32,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.preprocessor: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.num_features: int = 0
        self.feature_group_map: dict[str, str] = {}
        self._splits: tuple | None = None

    @staticmethod
    def _categorical_columns(df: pd.DataFrame) -> list[str]:
        return df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    def _cache_csv_path(self) -> Path:
        return (
            Path(self.hparams.cache_dir)
            / f'{self.hparams.openml_name}_v{self.hparams.openml_version}.csv'
        )

    def prepare_data(self):
        # Download once to a cache directory unless a custom CSV is given
        if self.hparams.csv_path is not None:
            return

        cache_path = self._cache_csv_path()
        if cache_path.exists():
            return

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        bunch = fetch_openml(
            name=self.hparams.openml_name,
            version=self.hparams.openml_version,
            as_frame=True,
            parser='auto',
        )
        bunch.frame.to_csv(cache_path, index=False)

    def _load_dataframe(self) -> tuple[pd.DataFrame, pd.Series]:
        target_col = self.hparams.target_col

        if self.hparams.csv_path is not None:
            df = pd.read_csv(self.hparams.csv_path)
        else:
            cache_path = self._cache_csv_path()
            if not cache_path.exists():
                self.prepare_data()
            df = pd.read_csv(cache_path)

        # Drop obvious identifier columns if present
        id_cols = [c for c in ('Id', 'PID', 'Order') if c in df.columns]
        if id_cols:
            df = df.drop(columns=id_cols)

        # Normalize target column name variants across OpenML / CSV exports
        if target_col not in df.columns:
            lookup = {c.lower().replace('_', ''): c for c in df.columns}
            normalized = target_col.lower().replace('_', '')
            if normalized in lookup:
                target_col = lookup[normalized]
            else:
                raise KeyError(
                    f'Target column {target_col!r} not found. '
                    f'Last columns: {list(df.columns[-5:])}'
                )
        
        df = df.dropna(subset=[target_col]).copy()
        y = df[target_col].astype(np.float32)
        X = df.drop(columns=[target_col])

        if self.hparams.log_target:
            y = pd.Series(np.log1p(y.to_numpy()), index=y.index, name=target_col)

        return X, y

    def _build_preprocessor(self, X_train: pd.DataFrame) -> ColumnTransformer:
        num_cols = X_train.select_dtypes(include=[np.number, 'bool']).columns.tolist()
        cat_cols = self._categorical_columns(X_train)

        used_cols = set(num_cols) | set(cat_cols)
        unused_cols = [c for c in X_train.columns if c not in used_cols]
        if unused_cols:
            warnings.warn(
                f'Unused input columns (dropped by preprocessor): {unused_cols}',
                UserWarning,
                stacklevel=2,
            )
            
        num_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ])

        return ColumnTransformer(
            transformers=[
                ('num', num_pipe, num_cols),
                ('cat', cat_pipe, cat_cols),
            ],
            remainder='drop',
        )

    def _build_feature_group_map(self, cat_cols: list[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        cat_prefixes = sorted(cat_cols, key=len, reverse=True)

        for out_name in self.feature_names:
            if out_name.startswith('cat__'):
                rest = out_name.split('__', 1)[1]
                matched = next((c for c in cat_prefixes if rest.startswith(f'{c}_')), None)
                mapping[out_name] = matched if matched is not None else rest.split('_', 1)[0]
            else:
                mapping[out_name] = out_name.split('__', 1)[-1]
        return mapping

    def group_feature_name(self, name: str) -> str:
        if self.feature_group_map and name in self.feature_group_map:
            return self.feature_group_map[name]

        if name.startswith('cat__'):
            rest = name.split('__', 1)[1]
            return rest.split('_', 1)[0]

        return name.split('__', 1)[-1]
            
    def _make_dataset(self, X_transformed: np.ndarray, y_series: pd.Series) -> TensorDataset:
        X_tensor = torch.tensor(np.asarray(X_transformed, dtype=np.float32))
        y_tensor = torch.tensor(y_series.to_numpy(dtype=np.float32)).reshape(-1, 1)
        return TensorDataset(X_tensor, y_tensor)

    def setup(self, stage: str | None = None):
        if self.preprocessor is None or self._splits is None:
            X, y = self._load_dataframe()
    
            # Cast object/category columns to str so mixed NaN/category dtypes don't trip sklearn
            X = X.copy()
            cat_cols = self._categorical_columns(X)
            for col in cat_cols:
                X[col] = X[col].astype('string').fillna('Missing').astype(str)
    
            # Split, defaults to 70% train, 15% validation, 15% test
            temp_size = self.hparams.val_size + self.hparams.test_size
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=temp_size, random_state=self.hparams.seed
            )
            rel_test_size = self.hparams.test_size / temp_size
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=rel_test_size, random_state=self.hparams.seed
            )
    
            # Fit the preprocessor strictly on X_train to prevent leakage
            self.preprocessor = self._build_preprocessor(X_train)
            X_train_t = self.preprocessor.fit_transform(X_train)
            X_val_t = self.preprocessor.transform(X_val)
            X_test_t = self.preprocessor.transform(X_test)
    
            self.feature_names = list(self.preprocessor.get_feature_names_out())
            self.num_features = X_train_t.shape[1]
            self.feature_group_map = self._build_feature_group_map(cat_cols)
            missing_raw = set(X.columns) - set(self.feature_group_map.values())
            if missing_raw:
                warnings.warn(
                    f'Raw columns absent from feature_group_map: {sorted(missing_raw)}',
                    UserWarning,
                    stacklevel=2,
                )
            self._splits = (X_train_t, y_train, X_val_t, y_val, X_test_t, y_test)

        X_train_t, y_train, X_val_t, y_val, X_test_t, y_test = self._splits
        if stage in (None, 'fit'):
            self.train_dataset = self._make_dataset(X_train_t, y_train)
            self.val_dataset = self._make_dataset(X_val_t, y_val)

        if stage in (None, 'fit', 'test', 'predict'):
            self.test_dataset = self._make_dataset(X_test_t, y_test)
            self.predict_dataset = TensorDataset(
                torch.tensor(np.asarray(X_test_t, dtype=np.float32))
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
        )


# %%
class MLP(L.LightningModule):

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        bias_init: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Model parameters
        layers: list[nn.Module] = []
        prev_dim = in_features
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        head = nn.Linear(prev_dim, 1)
        nn.init.constant_(head.bias, bias_init)
        layers.append(head)
        self.model = nn.Sequential(*layers)

        # Per-epoch metrics
        scalar_metrics = torchmetrics.MetricCollection({
            'mae': torchmetrics.MeanAbsoluteError(),
            'r2': torchmetrics.R2Score(),
        })
        self.train_metrics = scalar_metrics.clone(prefix='train_')
        self.val_metrics = scalar_metrics.clone(prefix='val_')
        self.test_metrics = scalar_metrics.clone(prefix='test_')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str):
        x, y = batch
        y_pred = self(x)
        loss = F.mse_loss(y_pred, y)

        self.log(f'{stage}_loss', loss, prog_bar=False, logger=True)

        metrics = getattr(self, f'{stage}_metrics')
        metrics.update(y_pred, y)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=False, logger=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, 'val')

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, 'test')

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        return self(x)

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )


# %%
L.seed_everything(42, workers=True)

# %%
datamodule = AmesHousingDataModule(batch_size=32)
datamodule.setup()
y_mean = datamodule.train_dataset.tensors[1].mean().item()
model = MLP(in_features=datamodule.num_features, hidden_dims=(256, 128), dropout=0.1, lr=1e-3, weight_decay=1e-4, bias_init=y_mean)

# %%
model_name = model.__class__.__name__
run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
run_dir = Path('checkpoints') / model_name /run_id

custom_logger = CSVLogger(
    save_dir='checkpoints',
    name=model_name,
    version=run_id,
)

checkpoint_callback = ModelCheckpoint(
    dirpath=run_dir,
    filename='{epoch:02d}-{step}',
    monitor='val_loss',
    mode='min',  # 'min' for loss, 'max' for accuracy/F1
    save_top_k=1,
    #save_last=True,
)

early_stop_callback = EarlyStopping(
    monitor='val_loss',
    min_delta=1e-4,
    patience=5,
    mode='min',
    verbose=False,
)

progress_bar_callback = TextTQDMProgressBar(  # TQDMProgressBar, RichProgressBar 
    refresh_rate=10,
    leave=False
)

model_summary_callback = RichModelSummary(  # ModelSummary
    max_depth=1
)

lr_monitor_callback = LearningRateMonitor(logging_interval='epoch')

# %%
trainer = L.Trainer(
    # Hardware & scaling
    accelerator='auto',
    devices='auto',
    strategy='auto',

    # Speed & memory
    precision='32-true',  # 'bf16-mixed'
    accumulate_grad_batches=1,

    # Duration & stability
    max_epochs=100,
    val_check_interval=1.0,
    #gradient_clip_val=1.0,

    # Logging & checkpoints
    enable_checkpointing=True,
    logger=custom_logger,
    callbacks=[checkpoint_callback, early_stop_callback, progress_bar_callback,
               model_summary_callback,],  # lr_monitor_callback
    log_every_n_steps=10,
    #deterministic=True,

    # Debugging only
    #fast_dev_run=True,  # Crash-test on 1 batch only, no checkpointing or logging
    #overfit_batches=1,  # Run 1 batch only across multiple epochs, with checkpointing and logging
)

# %%
trainer.fit(model, datamodule=datamodule)

# %%
if early_stop_callback.stopped_epoch > 0:
  best_epoch = (
      early_stop_callback.stopped_epoch - early_stop_callback.wait_count
  )
  print(
      f"Early stopping triggered at epoch {early_stop_callback.stopped_epoch}"
      f" (best {early_stop_callback.monitor}:"
      f" {early_stop_callback.best_score:.6f} at epoch {best_epoch})"
  )

# %%
metrics_path = Path(custom_logger.log_dir) / 'metrics.csv'
df = pd.read_csv(metrics_path)
epoch_df = df.groupby('epoch').mean(numeric_only=True).reset_index()

_, y_train = datamodule.train_dataset.tensors
y_mean = y_train.mean()
mse_baseline = (y_train - y_mean).pow(2).mean().item()
mae_baseline = (y_train - y_train.median()).abs().mean().item()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

plot_train_val_metric(
    axes[0], epoch_df, 'train_loss', 'val_loss', 'Loss', 'MSE Loss', ylim=(0, None),
    ref_line=mse_baseline, ref_label=f'Mean baseline ({mse_baseline:.2f})'
)
plot_train_val_metric(
    axes[1], epoch_df, 'train_mae', 'val_mae', 'MAE', 'MAE', ylim=(0, None),
    ref_line=mae_baseline, ref_label=f'Median baseline ({mae_baseline:.2f})'
)
plot_train_val_metric(
    axes[2], epoch_df, 'train_r2', 'val_r2', 'R²', 'R²', ylim=(None, 1.05),
    ref_line=0.0, ref_label='Mean baseline (0.0)'
)

plt.tight_layout()
plt.show()

# %%
trainer.test(model, datamodule=datamodule, verbose=True)

# %%
# Calculate Integrated Gradients and Gradient SHAP attributions
was_training = model.training
model.eval()
try:
    device = next(model.parameters()).device
    X_test_t, _ = datamodule.test_dataset.tensors
    X_train_t, _ = datamodule.train_dataset.tensors

    x_test = X_test_t.to(device)
    x_np = X_test_t.detach().cpu().numpy()

    # Integrated Gradients (zero baseline in scaled/one-hot space)
    ig_baseline = torch.zeros((1, x_test.shape[1]), device=device)
    ig = IntegratedGradients(model)
    ig_attrs, ig_delta = ig.attribute(
        x_test,
        baselines=ig_baseline,
        n_steps=64,
        return_convergence_delta=True,
    )
    ig_attrs_np = ig_attrs.detach().cpu().numpy()

    # GradientSHAP (subset of training rows as empirical baseline distribution)
    rng_base = np.random.default_rng(42)
    n_bg = min(128, len(X_train_t))
    bg_idx = rng_base.choice(len(X_train_t), size=n_bg, replace=False)
    gs_baselines = X_train_t[bg_idx].to(device)

    gs = GradientShap(model)
    gs_attrs, gs_delta = gs.attribute(
        x_test,
        baselines=gs_baselines,
        n_samples=16,
        stdevs=0.0,
        return_convergence_delta=True,
    )
    gs_attrs_np = gs_attrs.detach().cpu().numpy()

    print(f'IG  mean |convergence delta|: {ig_delta.abs().mean().item():.5f}')
    print(f'GSHAP mean |convergence delta|: {gs_delta.abs().mean().item():.5f}')
finally:
    if was_training:  # Restore original model.training if needed
        model.train()

# Raw feature names
raw_feature_names = getattr(
    datamodule,
    'feature_names',
    [f'f_{i}' for i in range(ig_attrs_np.shape[1])],
)

# Separate figures for each (metric, aggregate) combination
runs = [
    (ig_attrs_np, 'Integrated Gradients', True),
    (ig_attrs_np, 'Integrated Gradients', False),
    (gs_attrs_np, 'GradientSHAP', True),
    (gs_attrs_np, 'GradientSHAP', False),
]

for attrs_np, method_name, aggregate in runs:
    plot_attribution_summary(
        attrs_np=attrs_np,
        x_np=x_np,
        feature_names=raw_feature_names,
        method_name=method_name,
        aggregate=aggregate,
        group_key_fn=datamodule.group_feature_name,
        top_k=15,
    )
