import os
import copy
import time
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dual_hypergraph_gnn import DualSubspaceHGNN
from mlp_trainer import AurocResult, calculate_auroc, plt_auroc, plt_loss
from utils import seed_everything

import numpy as np


@dataclass
class HGTrainResult:
    model: DualSubspaceHGNN
    args_dict: dict
    train_auroc: float = 0.0
    val_auroc: float = 0.0
    test_auroc: float = 0.0
    train_acc: float = 0.0
    val_acc: float = 0.0
    test_acc: float = 0.0
    train_threshold: float = 0.0
    val_threshold: float = 0.0
    test_threshold: float = 0.0
    train_f1: float = 0.0
    val_f1: float = 0.0
    test_f1: float = 0.0
    train_time: float = 0.0
    inference_time: float = 0.0
    test_samples: int = 0


def validate_hg(model, data_loader, device, acc_threshold=None):
    """Validate the HG model, return AurocResult.

    Args:
        acc_threshold: if provided, use this fixed threshold for Acc/F1
                       (same approach as main.py: train threshold → val/test).
    """
    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            scores = torch.sigmoid(model(batch))
            all_scores.append(scores.cpu())
            all_labels.append(batch.y.cpu().view(-1))

    scores = torch.cat(all_scores).view(-1)
    labels = torch.cat(all_labels).view(-1)

    return calculate_auroc(scores, labels, acc_threshold=acc_threshold)


def train_hg(
    train_data: List,
    val_data: List,
    test_data: List,
    proj_dim: int,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.05,
    batch_size: int = 64,
    epochs: int = 120,
    step_log: int = 10,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    max_grad_norm: float = 2.0,
    random_seed: int = 42,
    device=None,
    auroc_img_save_folder: str = None,
    eval_interval: int = 5,
    patience: int = 10,
):
    args_dict = locals()

    seed_everything(seed=random_seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DualSubspaceHGNN(
        proj_dim=proj_dim, hidden_dim=hidden_dim, num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    # Reset RNG after model construction so optimizer/DataLoader state
    # is independent of model init RNG consumption (matches train_and_evaluate)
    seed_everything(seed=random_seed)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * (len(train_data) // batch_size + 1)
    warmup_steps = int(0.1 * total_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    total_step = 0

    # Early stopping state
    best_val_auroc = 0.0
    best_model_state = None
    best_epoch = 0
    patience_counter = 0

    # ---- Training phase ----
    t_train_start = time.perf_counter()

    for epoch in tqdm(range(epochs)):
        model.train()

        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch)
            labels = batch.y.view(-1).float().to(device)

            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            # LR schedule: warmup then cosine decay
            if total_step < warmup_steps:
                for pg in optimizer.param_groups:
                    pg['lr'] = lr * (total_step + 1) / warmup_steps
            else:
                scheduler.step()
            total_step += 1

            # Only trigger CUDA sync for loss when actually logging
            if total_step % step_log == 0:
                cur_lr = optimizer.param_groups[0]['lr']
                print(f"Step {total_step} | Loss: {loss.item():.4f} | LR: {cur_lr:.2e}")

        cur_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1} | LR: {cur_lr:.2e}")

        # Per-epoch validation on val set (10%)
        if (epoch + 1) % eval_interval == 0 or (epoch + 1) == epochs:
            val_auroc_res = validate_hg(model, val_loader, device)
            print(
                f"  [Eval@{epoch + 1}] Val AUROC:{val_auroc_res.roc_auc:.2%}"
            )

            if val_auroc_res.roc_auc > best_val_auroc:
                best_val_auroc = val_auroc_res.roc_auc
                best_model_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                patience_counter = 0
                print(f"  ** New best val AUROC: {best_val_auroc:.2%} **")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch + 1} (patience={patience})")
                    break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Restored best model from epoch {best_epoch} (Val AUROC: {best_val_auroc:.2%})")

    t_train_end = time.perf_counter()
    train_time = t_train_end - t_train_start

    # ---- Inference phase ----
    # Final evaluation: train + val + test
    # Same approach as main.py: train searches optimal threshold,
    # val/test use train's threshold for Acc/F1 (prevents threshold shift
    # caused by class imbalance in test set)
    print("Final evaluation with best model...")
    t_infer_start = time.perf_counter()
    train_auroc_res = validate_hg(model, train_loader, device)
    train_threshold = train_auroc_res.best_threshold
    val_auroc_res = validate_hg(model, val_loader, device, acc_threshold=train_threshold)
    test_auroc_res = validate_hg(model, test_loader, device, acc_threshold=train_threshold)
    print(
        f"Train AUROC:{train_auroc_res.roc_auc:.2%} Acc: {train_auroc_res.best_acc:.2%}"
        f"(Th={train_auroc_res.best_threshold:.3f}) F1: {train_auroc_res.best_f1:.2%}"
    )
    print(
        f"Val   AUROC:{val_auroc_res.roc_auc:.2%} Acc: {val_auroc_res.best_acc:.2%}"
        f"(Th={val_auroc_res.best_threshold:.3f}) F1: {val_auroc_res.best_f1:.2%}"
    )
    print(
        f"Test  AUROC:{test_auroc_res.roc_auc:.2%} Acc: {test_auroc_res.best_acc:.2%}"
        f"(Th={test_auroc_res.best_threshold:.3f}) F1: {test_auroc_res.best_f1:.2%}"
    )

    # Save plots
    if auroc_img_save_folder is not None:
        if not os.path.exists(auroc_img_save_folder):
            os.makedirs(auroc_img_save_folder)

        plt_auroc(
            fpr=test_auroc_res.fpr, tpr=test_auroc_res.tpr,
            roc_auc=test_auroc_res.roc_auc,
            save_path=os.path.join(auroc_img_save_folder, "test.png"),
        )
        plt_auroc(
            fpr=train_auroc_res.fpr, tpr=train_auroc_res.tpr,
            roc_auc=train_auroc_res.roc_auc,
            save_path=os.path.join(auroc_img_save_folder, "train.png"),
        )

    t_infer_end = time.perf_counter()
    inference_time = t_infer_end - t_infer_start
    n_test = len(test_data)

    # Final summary
    print("=" * 10)
    print("Training parameters:")
    for param_name, param_value in args_dict.items():
        if param_name in ["train_data", "val_data", "test_data"]:
            print(f"{param_name}: len({len(param_value)})")
        else:
            print(f"{param_name}: {param_value}")
    print("-" * 10)
    print(f"Best epoch: {best_epoch}")
    print(
        f"Train AUROC:{train_auroc_res.roc_auc:.2%} Threshold: {train_auroc_res.best_threshold:.3f}"
        f" Acc: {train_auroc_res.best_acc:.2%}"
    )
    print(
        f"Val   AUROC:{val_auroc_res.roc_auc:.2%} Threshold: {val_auroc_res.best_threshold:.3f}"
        f" Acc: {val_auroc_res.best_acc:.2%}"
    )
    print(
        f"Test  AUROC:{test_auroc_res.roc_auc:.2%} Threshold: {test_auroc_res.best_threshold:.3f}"
        f" Acc: {test_auroc_res.best_acc:.2%}"
    )
    print("-" * 10)
    print("train_confusion_matrix:")
    print(train_auroc_res.confusion_df)
    print("-" * 10)
    print("val_confusion_matrix:")
    print(val_auroc_res.confusion_df)
    print("-" * 10)
    print("test_confusion_matrix:")
    print(test_auroc_res.confusion_df)
    print("=" * 10)

    return HGTrainResult(
        model=model,
        args_dict=args_dict,
        train_auroc=train_auroc_res.roc_auc,
        val_auroc=val_auroc_res.roc_auc,
        test_auroc=test_auroc_res.roc_auc,
        train_acc=train_auroc_res.best_acc,
        val_acc=val_auroc_res.best_acc,
        test_acc=test_auroc_res.best_acc,
        train_threshold=train_auroc_res.best_threshold,
        val_threshold=val_auroc_res.best_threshold,
        test_threshold=test_auroc_res.best_threshold,
        train_f1=train_auroc_res.best_f1,
        val_f1=val_auroc_res.best_f1,
        test_f1=test_auroc_res.best_f1,
        train_time=train_time,
        inference_time=inference_time,
        test_samples=n_test,
    )
