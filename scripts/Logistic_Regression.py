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
class LogisticRegressionDataModule(L.LightningDataModule):

    def __init__(
        self,
        n: int = 200,
        mean_neg: tuple[float, float] = (3.0, 7.0),
        mean_pos: tuple[float, float] = (7.0, 3.0),
        cov_scale: float = 8.0,
        batch_size: int = 16,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage=None):
        rng = np.random.default_rng(self.hparams.seed)
        cov = np.eye(2) * self.hparams.cov_scale

        x_values_neg = rng.multivariate_normal(
            mean=np.array(self.hparams.mean_neg),
            cov=cov,
            size=self.hparams.n,
        )
        x_values_pos = rng.multivariate_normal(
            mean=np.array(self.hparams.mean_pos),
            cov=cov,
            size=self.hparams.n,
        )

        X = np.vstack((x_values_neg, x_values_pos))
        y = np.concatenate((
            np.zeros(self.hparams.n),
            np.ones(self.hparams.n),
        )).reshape(-1, 1)

        # Split: 70% train, 15% validation, 15% test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=self.hparams.seed,
            stratify=y,
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=self.hparams.seed,
            stratify=y_temp,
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
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
        )


# %%
class LogisticRegression(L.LightningModule):

    def __init__(self, lr: float = 1e-2):
      
        super().__init__()
        self.save_hyperparameters()
        
        # Model parameters
        self.W = nn.Parameter(torch.empty(2, 1).uniform_(-1.0, 1.0))
        self.b = nn.Parameter(torch.empty(1).uniform_(-1.0, 1.0))

        # Per-epoch metrics
        scalar_metrics = torchmetrics.MetricCollection({
            'acc': torchmetrics.Accuracy(task='binary'),
            'auroc': torchmetrics.AUROC(task='binary'),
            'f1': torchmetrics.F1Score(task='binary'),
            'prec': torchmetrics.Precision(task='binary'),
            'rec': torchmetrics.Recall(task='binary'),
        })
        self.train_metrics = scalar_metrics.clone(prefix='train_')
        self.val_metrics = scalar_metrics.clone(prefix='val_')
        self.test_metrics = scalar_metrics.clone(prefix='test_')
        self.test_roc = torchmetrics.ROC(task='binary')
        self.test_pr = torchmetrics.PrecisionRecallCurve(task='binary')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W + self.b

    def _shared_step(self, batch, stage: str):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        probs = torch.sigmoid(logits)
        y_long = y.long()
            
        self.log(f'{stage}_loss', loss, prog_bar=False, logger=True)

        metrics = getattr(self, f'{stage}_metrics')
        metrics.update(probs, y_long)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=False, logger=True)
        if stage == 'test':
            self.test_roc.update(probs, y_long) 
            self.test_pr.update(probs, y_long)
        
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, 'val')

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, 'test')

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        return torch.sigmoid(self(x))

    def on_test_epoch_end(self):
        self.last_test_auroc = self.test_metrics['auroc'].compute().detach().cpu().item()
        fpr, tpr, _ = self.test_roc.compute()
        prec, rec, _ = self.test_pr.compute()
        self.last_test_roc = (fpr.detach().cpu().numpy(), tpr.detach().cpu().numpy())
        self.last_test_pr = (prec.detach().cpu().numpy(), rec.detach().cpu().numpy())
        self.test_roc.reset()
        self.test_pr.reset()
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# %%
L.seed_everything(42, workers=True)

# %%
datamodule = LogisticRegressionDataModule()
model = LogisticRegression()

# %%
datamodule.setup()

fig, ax = plt.subplots(figsize=(8, 5.5))

class_colors = {0: 'tab:blue', 1: 'tab:orange'}
class_names = {0: 'Class 0', 1: 'Class 1'}

# Data points by split and class
for name, ds, alpha, marker in [
    ('Train', datamodule.train_dataset, 0.75, 'o'),
    ('Val', datamodule.val_dataset, 0.85, '^'),
    ('Test', datamodule.test_dataset, 0.9, 's'),
]:
    x, y = ds.tensors
    x_np = x.numpy()
    y_np = y.numpy().ravel()
    for cls in (0, 1):
        mask = y_np == cls
        ax.scatter(
            x_np[mask, 0],
            x_np[mask, 1],
            color=class_colors[cls],
            label=f'{name} - {class_names[cls]} (n={mask.sum()})',
            alpha=alpha,
            marker=marker,
            s=28,
        )

# Class centers and perpendicular bisector (Bayes decision boundary for equal isotropic cov)
mean_neg = np.array(datamodule.hparams.mean_neg)
mean_pos = np.array(datamodule.hparams.mean_pos)
midpoint = 0.5 * (mean_neg + mean_pos)
diff = mean_pos - mean_neg
normal_perp = np.array([-diff[1], diff[0]])

t = np.linspace(-15, 15, 200)
boundary = midpoint[:, None] + normal_perp[:, None] * t

ax.scatter(
    [mean_neg[0], mean_pos[0]],
    [mean_neg[1], mean_pos[1]],
    color=['tab:blue', 'tab:orange'],
    edgecolor='black',
    linewidth=1.2,
    marker='X',
    s=120,
    zorder=5,
    label='Class means',
)
ax.plot(
    boundary[0],
    boundary[1],
    color='black',
    linestyle='--',
    linewidth=2,
    label='Bayes decision boundary',
)

ax.set_xlim(-8, 18)
ax.set_ylim(-8, 18)
ax.set_title('Logistic Regression Data & Splits')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.legend(ncol=2, fontsize=8.5)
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
(model.W.detach().squeeze(), model.b.detach().squeeze().item())

# %%
metrics_path = Path(custom_logger.log_dir) / 'metrics.csv'
df = pd.read_csv(metrics_path)
epoch_df = df.groupby('epoch').mean(numeric_only=True).reset_index()

fig, axes = plt.subplots(3, 2, figsize=(12, 11.5))
num_classes = 2

plot_train_val_metric(
    axes[0, 0], epoch_df, 'train_loss', 'val_loss',
    'Loss', 'Binary Cross-Entropy Loss', ylim=(0, None),
    ref_line=np.log(num_classes),
    ref_label=f'Uniform init (ln({num_classes}) ≈ {np.log(num_classes):.2f})'
)
plot_train_val_metric(
    axes[0, 1], epoch_df, 'train_acc', 'val_acc', 'Accuracy', 'Accuracy', ylim=(0, 1.05),
    ref_line=1 / num_classes, ref_label=f'Uniform chance (1/{num_classes})'
)
plot_train_val_metric(
    axes[1, 0], epoch_df, 'train_auroc', 'val_auroc', 'AUROC', 'AUROC', ylim=(0, 1.05),
    ref_line=0.5, ref_label='Random ranking (0.5)'
)
plot_train_val_metric(
    axes[1, 1], epoch_df, 'train_f1', 'val_f1', 'F1', 'F1 Score', ylim=(0, 1.05)
)
plot_train_val_metric(
    axes[2, 0], epoch_df, 'train_prec', 'val_prec', 'Precision', 'Precision', ylim=(0, 1.05)
)
plot_train_val_metric(
    axes[2, 1], epoch_df, 'train_rec', 'val_rec', 'Recall', 'Recall', ylim=(0, 1.05)
)

plt.tight_layout()
plt.show()

# %%
trainer.test(model, datamodule=datamodule, verbose=True)

# %%
fpr, tpr = model.last_test_roc
prec, rec = model.last_test_pr
auroc = model.last_test_auroc

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))

# Test ROC curve
ax1.plot(fpr, tpr, linewidth=2, label=f'AUROC = {auroc:.3f}')
ax1.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.7)
ax1.set_title('Test ROC Curve')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Test precision-recall curve
ax2.plot(rec, prec, linewidth=2)
ax2.set_title('Test Precision-Recall Curve')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Test data
x_test, y_test = datamodule.test_dataset.tensors
x_test_np = x_test.numpy()
y_test_np = y_test.numpy().ravel()

# Test probabilities via Lightning predict loop
pred_batches = trainer.predict(model, dataloaders=datamodule.test_dataloader())
test_probs = torch.cat(pred_batches, dim=0).cpu().numpy().ravel()

# Grid for probability contour and decision boundaries
pad = 2.0
x_min = min(x_test_np[:, 0].min(), datamodule.hparams.mean_neg[0], datamodule.hparams.mean_pos[0]) - pad
x_max = max(x_test_np[:, 0].max(), datamodule.hparams.mean_neg[0], datamodule.hparams.mean_pos[0]) + pad
y_min = min(x_test_np[:, 1].min(), datamodule.hparams.mean_neg[1], datamodule.hparams.mean_pos[1]) - pad
y_max = max(x_test_np[:, 1].max(), datamodule.hparams.mean_neg[1], datamodule.hparams.mean_pos[1]) + pad

xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid_tensor = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
grid_loader = DataLoader(TensorDataset(grid_tensor), batch_size=2048)

grid_batches = trainer.predict(model, dataloaders=grid_loader)
probs = torch.cat(grid_batches, dim=0).cpu().numpy().reshape(xx.shape)

# Fitted decision boundary: W_0 * x1 + W_1 * x2 + b = 0
w_hat = model.W.detach().cpu().numpy().ravel()
b_hat = model.b.detach().cpu().item()

fig, ax = plt.subplots(figsize=(10.5, 6.5))

# Predicted probability surface
contour = ax.contourf(xx, yy, probs, levels=25, cmap='coolwarm', alpha=0.35)
fig.colorbar(contour, ax=ax, label='P(y = 1 | x)')

# Test points colored by true class, marked by correctness
class_colors = {0: 'tab:blue', 1: 'tab:orange'}
class_names = {0: 'Class 0', 1: 'Class 1'}
correct = (test_probs >= 0.5).astype(float) == y_test_np

for cls in (0, 1):
    cls_mask = y_test_np == cls
    ok_mask = cls_mask & correct
    err_mask = cls_mask & (~correct)

    ax.scatter(
        x_test_np[ok_mask, 0],
        x_test_np[ok_mask, 1],
        color=class_colors[cls],
        edgecolor='white',
        linewidth=0.6,
        marker='o',
        s=48,
        alpha=0.9,
        label=f'Test {class_names[cls]} ok (n={ok_mask.sum()})',
    )
    if err_mask.any():
        ax.scatter(
            x_test_np[err_mask, 0],
            x_test_np[err_mask, 1],
            color=class_colors[cls],
            edgecolor='black',
            linewidth=1.5,
            marker='X',
            s=95,
            zorder=6,
            label=f'Test {class_names[cls]} err (n={err_mask.sum()})',
        )

# Fitted decision boundary (P = 0.5)
x1_line = np.linspace(x_min, x_max, 200)
if abs(w_hat[1]) > 1e-6:
    x2_fitted = -(w_hat[0] * x1_line + b_hat) / w_hat[1]
    ax.plot(
        x1_line,
        x2_fitted,
        color='crimson',
        linewidth=2.2,
        label=f'Fitted: {w_hat[0]:.2f}x1 + {w_hat[1]:.2f}x2 + {b_hat:.2f} = 0',
    )

# Bayes decision boundary (reference)
mean_neg = np.array(datamodule.hparams.mean_neg)
mean_pos = np.array(datamodule.hparams.mean_pos)
midpoint = 0.5 * (mean_neg + mean_pos)
diff = mean_pos - mean_neg
normal_perp = np.array([-diff[1], diff[0]])
t = np.linspace(-25, 25, 200)
boundary_true = midpoint[:, None] + normal_perp[:, None] * t

ax.plot(
    boundary_true[0],
    boundary_true[1],
    color='black',
    linestyle='--',
    alpha=0.75,
    linewidth=1.8,
    label='Bayes boundary (ref)',
)

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_title(f'Test Split vs. Fitted Boundary (acc={correct.mean():.3f})')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False,
    fontsize=9.5,
)

ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.show()
