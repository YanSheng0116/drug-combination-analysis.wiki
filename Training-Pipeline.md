This page describes each script’s role, how they interact, and the core training loop.

3.1 Entry Script: `drug_drug.py`

Purpose:
This is the main training script. It:

1. Parses command-line arguments (model type, whether to use CV, data paths, etc.).

2. Loads preprocessed data (X_reproduce.npy + y_reproduce.pkl).

3. Constructs PyTorch datasets & dataloaders (either a single 80/10/10 split or k-fold).

4. Instantiates the correct model (MLP vs. Attention).

5. Calls train_model(...) from `Model_training.py`.

6. After training, loads the best weights and evaluates on held-out test set (if applicable).

> import argparse
> import torch
> from torch.utils.data import DataLoader, TensorDataset
> import numpy as np
> from attention_model import TransSynergyAttnNet
> from model import TransSynergyNet
> from Model_training import train_model, evaluate
> from setting import batch_size, epochs, cv_folds, start_lr, lr_decay

> def parse_args():
>     parser = argparse.ArgumentParser()
>     parser.add_argument("--model_type", default="mlp", choices=["mlp", "attention"])
>     parser.add_argument("--use_cv", action="store_true", help="Use 5-fold cross-validation")
>     # ... possibly include data path, checkpoint_interval, etc.
>     return parser.parse_args()

> if __name__ == "__main__":
>     opt = parse_args()
>     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

>     # 1. Load data
>     X = np.load("data/new_reproduced/X_reproduce.npy")  # shape = (n_samples, 9608)
>     y = np.load("data/new_reproduced/y_reproduce.pkl")  # shape = (n_samples,)

>     # Wrap in TensorDataset
>     dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
>                             torch.tensor(y, dtype=torch.float32).unsqueeze(1))

>     if opt.use_cv:
>         # 2a. K-Fold cross-validation
>         from sklearn.model_selection import KFold
>         kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
>         fold_idx = 0
>         for train_idx, val_idx in kf.split(X):
>             fold_idx += 1
>             print(f"\n--- Fold {fold_idx}/{cv_folds} ---")

>             # Create train/val subsets
>             X_train = torch.tensor(X[train_idx], dtype=torch.float32)
>             y_train = torch.tensor(y[train_idx], dtype=torch.float32).unsqueeze(1)
>             X_val   = torch.tensor(X[val_idx],   dtype=torch.float32)
>             y_val   = torch.tensor(y[val_idx],   dtype=torch.float32).unsqueeze(1)

>             train_ds = TensorDataset(X_train, y_train)
>             val_ds   = TensorDataset(X_val,   y_val)
>             opt.train = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
>             opt.val   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
>             opt.fold_idx = fold_idx  # used in Model_training to name saved weights

>             # Instantiate model
>             if opt.model_type == "attention":
>                 model = TransSynergyAttnNet(input_dim=X.shape[1],
>                                             hidden_dim=2048,
>                                             attn_dim=512,
>                                             dropout=0.5).to(device)
>             else:
>                 model = TransSynergyNet(input_dim=X.shape[1],
>                                        hidden_dim=2048,
>                                        dropout=0.5).to(device)

>             # 3. Train and validate
>             train_model(model, opt)

>             # 4. Load best weights and evaluate on validation set
>             best_weights = torch.load(f"weights/best_fold{fold_idx}.pth")
>             model.load_state_dict(best_weights)
>             val_loss, val_mse, val_mae, val_r2 = evaluate(model, opt.val, criterion, device)
>             print(f"Fold {fold_idx} — Val MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, R2: {val_r2:.4f}")

>         # After all folds, average and report metrics

>     else:
>         # 2b. Simple 80/10/10 train/val/test split
>         N = len(dataset)
>         train_len = int(0.8 * N)
>         val_len   = int(0.1 * N)
>         test_len  = N - train_len - val_len
>         train_ds, val_ds, test_ds = torch.utils.data.random_split(
>             dataset, [train_len, val_len, test_len],
>             generator=torch.Generator().manual_seed(42)
>         )

>         opt.train = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
>         opt.val   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
>         opt.test  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

>         # Instantiate model
>         if opt.model_type == "attention":
>             model = TransSynergyAttnNet(input_dim=X.shape[1],
>                                         hidden_dim=2048,
>                                         attn_dim=512,
>                                         dropout=0.5).to(device)
>         else:
>             model = TransSynergyNet(input_dim=X.shape[1],
>                                    hidden_dim=2048,
>                                    dropout=0.5).to(device)

>         # 3. Train
>         train_model(model, opt)

>         # 4. Load best weights and test
>         best_weights = torch.load("weights/model_weights")
>         model.load_state_dict(best_weights)
>         test_loss, test_mse, test_mae, test_r2 = evaluate(model, opt.test, criterion, device)
>         print(f"Test — MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R2: {test_r2:.4f}")

* Key Points:

1. opt.train, opt.val, and (if non-CV) opt.test are PyTorch DataLoaders passed into `Model_training.py`.

2. The script checks opt.use_cv to decide between K-Fold CV or a single random 80/10/10 split.

3. Model instantiation switches between TransSynergyNet (MLP) and TransSynergyAttnNet (Attention).

4. Best model weights are saved per-fold (best_fold{i}.pth) or globally (model_weights).

3.2 Core Training Loop: Model_training.py

Purpose:
Implements the per-epoch, per-batch training logic:

* Forward pass

* Loss computation

* Backward pass

* Optimizer step

* Periodic checkpointing

* Validation (if opt.val exists)

* Best-weight saving

import time
import torch
import torch.nn.functional as F

def train_model(model, opt):
    print("=== Start training model ===")
    model.train()
    start_time = time.time()
    last_checkpoint = start_time
    best_val_mse = float("inf")

    for epoch in range(opt.epochs):
        epoch_loss = 0.0

        for i, (X_batch, y_batch) in enumerate(opt.train):
            X_batch = X_batch.to(device)    # [batch_size, 9608]
            y_batch = y_batch.to(device)    # [batch_size, 1]

            model.zero_grad()
            y_pred = model(X_batch)         # [batch_size, 1]
            loss = F.mse_loss(y_pred, y_batch)  # standard MSE loss
            loss.backward()
            opt.optimizer.step()

            epoch_loss += loss.item() * X_batch.size(0)

            # Print mini-progress every ~5% of an epoch
            if (i + 1) % (len(opt.train) // 20) == 0:
                percent = int((i+1) / len(opt.train) * 100)
                avg_loss = epoch_loss / ((i+1) * X_batch.size(0))
                print(f"Epoch {epoch+1} [{percent}%] train_loss={avg_loss:.4f}", end='\r')

        avg_epoch_loss = epoch_loss / len(opt.train.dataset)
        print(f"\nEpoch {epoch+1} completed. Avg train loss: {avg_epoch_loss:.4f}")

        # If a validation DataLoader exists, evaluate after each epoch
        if hasattr(opt, "val"):
            val_loss, val_mse, val_mae, val_r2 = evaluate(model, opt.val, criterion, device)
            print(f"→ Validation: loss={val_loss:.4f}, MSE={val_mse:.4f}, MAE={val_mae:.4f}, R2={val_r2:.4f}")
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                save_path = f"weights/best_fold{opt.fold_idx}.pth" if opt.use_cv else "weights/model_weights"
                torch.save(model.state_dict(), save_path)
                print("→ Saved new best weights.")

        # Checkpoint every opt.checkpoint minutes
        if opt.checkpoint > 0 and (time.time() - last_checkpoint) // 60 >= opt.checkpoint:
            save_path = f"weights/model_weights_epoch{epoch+1}.pth"
            torch.save(model.state_dict(), save_path)
            last_checkpoint = time.time()
            print(f"→ Checkpoint saved at epoch {epoch+1}")

    print("=== Training finished ===")


* Loss Function: Standard MSE (F.mse_loss). If using Keras version, the loss might be MSE + correlation penalty.

* Optimizer: Usually opt.optimizer = torch.optim.Adam(model.parameters(), lr=setting.start_lr, weight_decay=setting.lr_decay).

* Checkpointing: Every opt.checkpoint minutes, saves intermediate weights (file name includes epoch).

* Validation: If opt.val is set, runs evaluate(model, opt.val, criterion, device) to measure metrics on the validation fold and saves best weights.

* Best Weights: In CV mode, saved as weights/best_fold{fold_idx}.pth; otherwise as weights/model_weights.

3.3 Evaluation Function: evaluate(...) (also in `Model_training.py`)

def evaluate(model, loader, criterion, device):
    model.eval()
    preds, trues = [], []
    total_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * X_batch.size(0)
            preds.append(y_pred.cpu().numpy().reshape(-1))
            trues.append(y_batch.cpu().numpy().reshape(-1))

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    avg_loss = total_loss / len(loader.dataset)
    mse = mean_squared_error(trues, preds)
    mae = mean_absolute_error(trues, preds)
    r2  = r2_score(trues, preds)
    return avg_loss, mse, mae, r2


* Metrics Computed:

1. avg_loss: Average MSE loss across all samples

2. mse, mae, r2: Standard regression metrics

* Pearson/Spearman: May be computed separately if needed (not shown here)

