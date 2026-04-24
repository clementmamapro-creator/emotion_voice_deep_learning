# =============================================================
#  src/train.py — Projet 2 : Émotions Vocales
#  Pipeline d'entraînement PyTorch avec early stopping manuel
# =============================================================

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE, WEIGHT_DECAY, MODELS_DIR

torch.manual_seed(SEED)
np.random.seed(SEED)

# Utiliser GPU si disponible, sinon CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device : {DEVICE}')


def to_tensor(X, y=None, dtype=torch.float32):
    """Convertit des arrays NumPy en tenseurs PyTorch."""
    X_t = torch.tensor(X, dtype=dtype).to(DEVICE)
    if y is not None:
        y_t = torch.tensor(y, dtype=torch.long).to(DEVICE)
        return X_t, y_t
    return X_t


def make_dataloader(X, y, batch_size=BATCH_SIZE, shuffle=True):
    """Crée un DataLoader PyTorch depuis des arrays NumPy."""
    X_t, y_t = to_tensor(X, y)
    dataset   = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_model(model, model_name, X_tr, y_tr, X_val, y_val):
    """
    Entraîne un modèle PyTorch avec :
    - CrossEntropyLoss (inclut softmax + log + NLL)
    - Optimiseur Adam avec weight decay (régularisation L2)
    - ReduceLROnPlateau : réduit le LR si val_loss stagne
    - Early stopping manuel

    Retourne : dict avec history, temps, n_params
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    model = model.to(DEVICE)

    # Préparation des données CNN 2D : (batch, H, W, 1) → (batch, 1, H, W)
    if model_name == 'CNN_2D':
        X_tr  = X_tr.squeeze(-1)[:, np.newaxis]
        X_val = X_val.squeeze(-1)[:, np.newaxis]

    loader_tr  = make_dataloader(X_tr,  y_tr,  shuffle=True)
    loader_val = make_dataloader(X_val, y_val, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=False)

    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    best_val_loss  = float('inf')
    patience_count = 0
    best_state     = None
    start_time     = time.time()

    print(f'\n{"="*50}')
    print(f'  Entraînement : {model_name}  |  Params : {sum(p.numel() for p in model.parameters()):,}')
    print(f'{"="*50}')

    for epoch in range(EPOCHS):
        # ── Phase entraînement ──────────────────────────────
        model.train()
        tr_loss, tr_correct, tr_total = 0, 0, 0

        for X_batch, y_batch in loader_tr:
            optimizer.zero_grad()           # réinitialiser les gradients
            outputs = model(X_batch)        # forward pass
            loss    = criterion(outputs, y_batch)  # calcul de la loss
            loss.backward()                 # backpropagation
            optimizer.step()                # mise à jour des poids

            tr_loss    += loss.item() * len(y_batch)
            preds       = outputs.argmax(dim=1)
            tr_correct += (preds == y_batch).sum().item()
            tr_total   += len(y_batch)

        tr_loss /= tr_total
        tr_acc   = tr_correct / tr_total

        # ── Phase validation ────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0

        with torch.no_grad():  # pas de calcul de gradient en validation
            for X_batch, y_batch in loader_val:
                outputs     = model(X_batch)
                loss        = criterion(outputs, y_batch)
                val_loss   += loss.item() * len(y_batch)
                preds       = outputs.argmax(dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total   += len(y_batch)

        val_loss /= val_total
        val_acc   = val_correct / val_total

        history['loss'].append(tr_loss)
        history['accuracy'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)

        scheduler.step(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f'  Epoch {epoch+1:3d}/{EPOCHS} | '
                  f'Loss={tr_loss:.4f} | Acc={tr_acc:.4f} | '
                  f'Val_Loss={val_loss:.4f} | Val_Acc={val_acc:.4f}')

        # ── Early stopping ──────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(MODELS_DIR, f'{model_name}_best.pt'))
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f'  Early stopping à l\'epoch {epoch+1}')
                break

    # Restaurer les meilleurs poids
    if best_state:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    print(f'  Temps : {elapsed:.1f}s | Meilleure val_loss : {best_val_loss:.4f}')

    return {
        'history'   : history,
        'time_s'    : round(elapsed, 1),
        'epochs_run': len(history['loss']),
        'n_params'  : sum(p.numel() for p in model.parameters()),
    }
