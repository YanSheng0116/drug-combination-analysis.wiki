This page describes how the authors performed 5-fold CV and how folds are split.


4.1 Five-Fold CV Overview

According to the TransSynergy paper, the authors evaluate performance via 5-fold cross-validation on the entire set of synergy-labelled drug–cell-line pairs (≈18,552 total):

1. Data size: ~18,552 (drugA + drugB + cell + synergy_score) samples.

2. Fold split:

* Split the 18,552 samples into 5 roughly equal subsets (≈3,710 samples each).

* Each fold’s data is used once as the validation set, while the remaining 4 folds (≈14,842 samples) form the training set.

* In each training fold, they optionally hold out 10% of the training subset as a small “internal validation” for early stopping—resulting effectively in an 80%/10%/10% split (train/val/test) for each of the 5 rounds.

3. Process per fold:

* Train on 80% (≈14,842 samples)

* Validate on 10% (≈1,855 samples) to select best epoch/avoid overfitting

* Test on the final 10% (≈1,855 samples) to report performance for that fold.

* Save best model weights to e.g. weights/best_fold{i}.pth.

* Compute metrics on that fold’s test set: MSE, MAE, R², Pearson, Spearman, etc.

4. Final reporting:

* Aggregate test-set metrics across all 5 folds, reporting mean ± standard deviation for each metric.

4.2 Code Snippet for K-Fold

Below is a distilled version of how `drug_drug.py` (or a similar script) implements 5-fold CV using `sklearn.model_selection.KFold`.

from sklearn.model_selection import KFold
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Suppose we have loaded
#    X_all : NumPy array of shape (18552, 9608)
#    y_all : NumPy array of shape (18552,)

kf = KFold(n_splits=setting.cv_folds, shuffle=True, random_state=42)
fold_idx = 0
all_fold_metrics = []

for train_idx, test_idx in kf.split(X_all):
    fold_idx += 1
    # Full training set for this fold
    X_train_full = X_all[train_idx]
    y_train_full = y_all[train_idx]
    # Final test set for this fold
    X_test = X_all[test_idx]
    y_test = y_all[test_idx]

    # Further split train_full into train/val for early stopping
    N_train_full = len(train_idx)
    n_val       = int(0.1 * N_train_full)
    n_train     = N_train_full - n_val

    np.random.seed(42)
    perm = np.random.permutation(N_train_full)
    train_sub_idx = perm[:n_train]
    val_sub_idx   = perm[n_train:]

    X_train = X_train_full[train_sub_idx]
    y_train = y_train_full[train_sub_idx]
    X_val   = X_train_full[val_sub_idx]
    y_val   = y_train_full[val_sub_idx]

    # Wrap into PyTorch DataLoaders
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
    val_ds   = TensorDataset(torch.tensor(X_val,   dtype=torch.float32),
                             torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1))
    test_ds  = TensorDataset(torch.tensor(X_test,  dtype=torch.float32),
                             torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1))

    opt.train = DataLoader(train_ds, batch_size=setting.batch_size, shuffle=True)
    opt.val   = DataLoader(val_ds,   batch_size=setting.batch_size, shuffle=False)
    opt.test  = DataLoader(test_ds,  batch_size=setting.batch_size, shuffle=False)
    opt.fold_idx = fold_idx

    # Instantiate and train model
    if opt.model_type == "attention":
        model = TransSynergyAttnNet(input_dim=X_all.shape[1], hidden_dim=2048, attn_dim=512, dropout=0.5).to(device)
    else:
        model = TransSynergyNet(input_dim=X_all.shape[1], hidden_dim=2048, dropout=0.5).to(device)

    train_model(model, opt)

    # Load best weights and evaluate on test set
    best_path = f"weights/best_fold{fold_idx}.pth"
    model.load_state_dict(torch.load(best_path))

    test_loss, test_mse, test_mae, test_r2 = evaluate(model, opt.test, criterion, device)
    all_fold_metrics.append((test_mse, test_mae, test_r2))
    print(f"Fold {fold_idx} — Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R2: {test_r2:.4f}")

# After all folds:
mse_list, mae_list, r2_list = zip(*all_fold_metrics)
print("===== 5-Fold CV Results =====")
print(f"MSE:  {np.mean(mse_list):.4f} ± {np.std(mse_list):.4f}")
print(f"MAE:  {np.mean(mae_list):.4f} ± {np.std(mae_list):.4f}")
print(f"R2:   {np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}")



* KFold(n_splits=5, shuffle=True, random_state=42) splits indices into 5 folds.

* Within each fold:

1. Use 4 folds as “train_full,” 1 fold as “test.”

2. Sub-split train_full into 90% train / 10% validation for early stopping.

3. Wrap each subset into a DataLoader.

4.3 Train/Val/Test Ratios per Fold

![image](https://github.com/user-attachments/assets/4ab927d7-b030-4428-b29e-13f04aaf0561)


> Total samples per fold:

* > 18,552 × 0.8 ≈ 14,842 train

* > 18,552 × 0.1 ≈ 1,855 validation

* > 18,552 × 0.1 ≈ 1,855 test

4.4 Final Reporting

After completing all 5 folds, the repository typically reports:

![image](https://github.com/user-attachments/assets/932a4b4f-935a-497f-836a-f864aaec95ef)
