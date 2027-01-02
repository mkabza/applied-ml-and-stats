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

from applied_ml.lightning_utils import TextTQDMProgressBar
from applied_ml.plotting import plot_train_val_metric

from sklearn.model_selection import train_test_split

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
class LinearRegressionDataModule(L.LightningDataModule):

    def __init__(
        self,
        n: int = 100,
        w: float = 0.4,
        b: float = 0.6,
        x_range: tuple[float, float] = (-10.0, 10.0),
        noise_std: float = 0.5,
        batch_size: int = 16,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()
    
    def setup(self, stage=None):      
        rng = np.random.default_rng(self.hparams.seed)
        x_values = rng.uniform(self.hparams.x_range[0], self.hparams.x_range[1], self.hparams.n)
        noise = rng.normal(0.0, self.hparams.noise_std, self.hparams.n)
        y_values = self.hparams.w * x_values + self.hparams.b + noise
          
        # Reshape to (N, 1)
        X = x_values.reshape(-1, 1)
        y = y_values.reshape(-1, 1)
        
        # Split: 70% train, 15% validation, 15% test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=self.hparams.seed
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=self.hparams.seed
        )
        
        self.train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        self.val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32),
        )
        self.test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.float32),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.hparams.batch_size, shuffle=True
        )
    
    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.hparams.batch_size)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.hparams.batch_size)


# %%
class LinearRegression(L.LightningModule):

    def __init__(self, lr: float = 1e-2):
      
        super().__init__()
        self.save_hyperparameters()
        
        # Model parameters
        self.w = nn.Parameter(torch.empty(1, 1).uniform_(-1.0, 1.0))
        self.b = nn.Parameter(torch.empty(1).uniform_(-1.0, 1.0))
        
        # Per-epoch metrics
        scalar_metrics = torchmetrics.MetricCollection({
            'mae': torchmetrics.MeanAbsoluteError(),
            'r2': torchmetrics.R2Score(),
        })
        self.train_metrics = scalar_metrics.clone(prefix='train_')
        self.val_metrics = scalar_metrics.clone(prefix='val_')
        self.test_metrics = scalar_metrics.clone(prefix='test_')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b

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
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# %%
L.seed_everything(42, workers=True)

# %%
datamodule = LinearRegressionDataModule()
model = LinearRegression()

# %%
datamodule.setup()

fig, ax = plt.subplots(figsize=(8, 4.5))

# Data points by split
for name, ds, alpha, marker in [
    ('Train', datamodule.train_dataset, 0.75, 'o'),
    ('Val', datamodule.val_dataset, 0.85, '^'),
    ('Test', datamodule.test_dataset, 0.9, 's'),
]:
    x, y = ds.tensors
    ax.scatter(
        x.numpy().ravel(),
        y.numpy().ravel(),
        label=f'{name} (n={len(ds)})',
        alpha=alpha,
        marker=marker,
        s=28,
    )

# True line (reference)
x_grid = np.linspace(
    datamodule.hparams.x_range[0], datamodule.hparams.x_range[1], 200
)
y_true = datamodule.hparams.w * x_grid + datamodule.hparams.b
ax.plot(
    x_grid,
    y_true,
    color='black',
    linewidth=2,
    label=f'True: y = {datamodule.hparams.w}x + {datamodule.hparams.b}',
)

ax.set_title('Linear Regression Data & Splits')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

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
    log_every_n_steps=1,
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
(model.w.detach().squeeze().item(), model.b.detach().squeeze().item())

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
x_test, y_test = datamodule.test_dataset.tensors
x_grid = np.linspace(
    datamodule.hparams.x_range[0], datamodule.hparams.x_range[1], 200
)

w_hat = model.w.detach().item()
b_hat = model.b.detach().item()

fig, ax = plt.subplots(figsize=(8, 4.5))

# Test data points
ax.scatter(
    x_test.numpy().ravel(),
    y_test.numpy().ravel(),
    label=f'Test (n={len(datamodule.test_dataset)})',
    alpha=0.85,
)

# Fitted line
ax.plot(
    x_grid,
    w_hat * x_grid + b_hat,
    color='crimson',
    linewidth=2,
    label=f'Fitted: y = {w_hat:.3f}x + {b_hat:.3f}',
)

# True line (reference)
ax.plot(
    x_grid,
    datamodule.hparams.w * x_grid + datamodule.hparams.b,
    color='black',
    linestyle='--',
    alpha=0.7,
    label=f'True: y = {datamodule.hparams.w}x + {datamodule.hparams.b}',
)

ax.set_title('Test Split vs. Fitted Line')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
