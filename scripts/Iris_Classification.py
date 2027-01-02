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
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import auc

import sys
import logging
import warnings
from tqdm import tqdm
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
class IrisDataModule(L.LightningDataModule):

    def __init__(self, batch_size: int = 16):
        super().__init__()
        self.save_hyperparameters()
        
    def setup(self, stage=None):
        iris = load_iris()
        X, y = iris.data, iris.target
    
        # Split: 70% train, 15% validation, 15% test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
    
        # Fit scaler only on training data to prevent data leakage
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
    
        self.train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        self.val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long),
        )
        self.test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long),
        )
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.hparams.batch_size, shuffle=True)
    
    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.hparams.batch_size)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.hparams.batch_size)


# %%
class IrisClassifier(L.LightningModule):

    def __init__(self, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()

        # Model parameters
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 3)
        )

        # Per-epoch metrics
        num_classes = 3
        scalar_metrics = torchmetrics.MetricCollection({
            'acc': torchmetrics.Accuracy(task='multiclass', num_classes=num_classes),
            'auroc': torchmetrics.AUROC(task='multiclass', num_classes=num_classes, average='macro'),
            'f1': torchmetrics.F1Score(task='multiclass', num_classes=num_classes, average='macro'),
            'prec': torchmetrics.Precision(task='multiclass', num_classes=num_classes, average='macro'),
            'rec': torchmetrics.Recall(task='multiclass', num_classes=num_classes, average='macro'),
        })
        self.train_metrics = scalar_metrics.clone(prefix='train_')
        self.val_metrics = scalar_metrics.clone(prefix='val_')
        self.test_metrics = scalar_metrics.clone(prefix='test_')
        self.test_roc = torchmetrics.ROC(task='multiclass', num_classes=num_classes)
        self.test_pr = torchmetrics.PrecisionRecallCurve(task='multiclass', num_classes=num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
    def _shared_step(self, batch, stage: str):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        probs = torch.softmax(logits, dim=1)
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
        return torch.softmax(self(x), dim=1)

    def on_test_epoch_end(self):
        fpr, tpr, _ = self.test_roc.compute()
        prec, rec, _ = self.test_pr.compute()
        self.last_test_roc = [
            (f.detach().cpu().numpy(), t.detach().cpu().numpy())
            for f, t in zip(fpr, tpr)
        ]
        self.last_test_ovr_auroc = [auc(f, t) for f, t in self.last_test_roc]
        self.last_test_pr = [
            (p.detach().cpu().numpy(), r.detach().cpu().numpy())
            for p, r in zip(prec, rec)
        ]
        self.test_roc.reset()
        self.test_pr.reset()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# %%
L.seed_everything(42, workers=True)

# %%
datamodule = IrisDataModule()
model = IrisClassifier()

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
    max_depth=2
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
metrics_path = Path(custom_logger.log_dir) / 'metrics.csv'
df = pd.read_csv(metrics_path)
epoch_df = df.groupby('epoch').mean(numeric_only=True).reset_index()

fig, axes = plt.subplots(3, 2, figsize=(12, 11.5))
num_classes = 3

plot_train_val_metric(
    axes[0, 0], epoch_df, 'train_loss', 'val_loss',
    'Loss', 'Cross-Entropy Loss', ylim=(0, None),
    ref_line=np.log(num_classes),
    ref_label=f'Uniform init (ln({num_classes}) ≈ {np.log(num_classes):.2f})'
)
plot_train_val_metric(
    axes[0, 1], epoch_df, 'train_acc', 'val_acc',
    'Accuracy', 'Accuracy', ylim=(0, 1.05),
    ref_line=1 / num_classes, ref_label=f'Uniform chance (1/{num_classes})'
)
plot_train_val_metric(
    axes[1, 0], epoch_df, 'train_auroc', 'val_auroc',
    'Macro AUROC', 'Macro AUROC (OvR)', ylim=(0, 1.05),
    ref_line=0.5, ref_label='Random ranking (0.5)'
)
plot_train_val_metric(
    axes[1, 1], epoch_df, 'train_f1', 'val_f1',
    'Macro F1', 'Macro F1 Score', ylim=(0, 1.05)
)
plot_train_val_metric(
    axes[2, 0], epoch_df, 'train_prec', 'val_prec',
    'Macro Precision', 'Macro Precision', ylim=(0, 1.05)
)
plot_train_val_metric(
    axes[2, 1], epoch_df, 'train_rec', 'val_rec',
    'Macro Recall', 'Macro Recall', ylim=(0, 1.05)
)

plt.tight_layout()
plt.show()

# %%
trainer.test(model, datamodule=datamodule, verbose=True)

# %%
class_idx = 0  # 0, 1, or 2
fpr, tpr = model.last_test_roc[class_idx]
prec, rec = model.last_test_pr[class_idx]
ovr_auroc = model.last_test_ovr_auroc[class_idx]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))

# Test ROC curve (class vs rest)
ax1.plot(fpr, tpr, linewidth=2, label=f'AUROC = {ovr_auroc:.3f}')
ax1.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.7)
ax1.set_title(f'Test ROC Curve (Class {class_idx} vs Rest)')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Test precision-recall curve (class vs rest)
ax2.plot(rec, prec, linewidth=2)
ax2.set_title(f'Test Precision-Recall Curve (Class {class_idx} vs Rest)')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
