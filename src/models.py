# =============================================================
#  src/models.py — Projet 2 : Émotions Vocales
#  5 architectures PyTorch :
#    1. MLP sur MFCC
#    2. CNN 2D sur spectrogrammes Mel
#    3. LSTM sur séquences MFCC
#    4. GRU sur séquences MFCC
#    5. CNN + LSTM (hybride)
# =============================================================

import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import N_CLASSES, N_MFCC, IMG_SIZE


# ── Modèle 1 : MLP sur MFCC ──────────────────────────────────
class MLP(nn.Module):
    """
    MLP appliqué aux MFCC moyennés (vecteur de 40 valeurs).
    Entrée : (batch, 40)
    + Avantage : rapide, bonne baseline
    - Limite   : perd l'information temporelle dans le signal audio
    """
    def __init__(self, input_dim: int = N_MFCC, n_classes: int = N_CLASSES):
        super(MLP, self).__init__()

        self.network = nn.Sequential(
            # Couche 1
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),  # normalisation par batch
            nn.ReLU(),
            nn.Dropout(0.3),      # régularisation

            # Couche 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Couche 3
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Sortie : pas de softmax ici — CrossEntropyLoss l'intègre
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        return self.network(x)


# ── Modèle 2 : CNN 2D sur spectrogrammes ─────────────────────
class CNN2D(nn.Module):
    """
    CNN 2D appliqué aux spectrogrammes Mel (image 128×128×1).
    Traite le spectrogramme comme une image : fréquences (Y) × temps (X).
    Entrée : (batch, 1, 128, 128)
    + Avantage : capture les patterns fréquentiels ET temporels
    - Limite   : nécessite plus de mémoire que MFCC
    """
    def __init__(self, n_classes: int = N_CLASSES):
        super(CNN2D, self).__init__()

        self.features = nn.Sequential(
            # Bloc 1 : 1 → 32 canaux
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # padding=1 → conserve la taille
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 128×128 → 64×64
            nn.Dropout2d(0.25),

            # Bloc 2 : 32 → 64 canaux
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 64×64 → 32×32
            nn.Dropout2d(0.25),

            # Bloc 3 : 64 → 128 canaux
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 32×32 → 16×16
            nn.Dropout2d(0.25),
        )

        # Après 3 MaxPool(2), la taille est 128/8 = 16
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten : (batch, 128*16*16)
        return self.classifier(x)


# ── Modèle 3 : LSTM sur séquences MFCC ───────────────────────
class LSTMModel(nn.Module):
    """
    LSTM appliqué aux séquences MFCC (série temporelle de frames).
    Entrée : (batch, n_frames, N_MFCC) = (batch, 130, 40)
    + Avantage : capture l'évolution temporelle des MFCC
    - Limite   : plus lent que GRU
    """
    def __init__(self, input_size: int = N_MFCC, n_classes: int = N_CLASSES):
        super(LSTMModel, self).__init__()

        # batch_first=True : entrée de forme (batch, seq, features)
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        self.lstm2 = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        self.dropout = nn.Dropout(0.3)
        self.fc1     = nn.Linear(64, 64)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(64, n_classes)

    def forward(self, x):
        # x : (batch, seq_len, features)
        out, _ = self.lstm1(x)        # (batch, seq_len, 128)
        out, _ = self.lstm2(out)      # (batch, seq_len, 64)
        out    = out[:, -1, :]        # dernier état caché : (batch, 64)
        out    = self.dropout(out)
        out    = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Modèle 4 : GRU sur séquences MFCC ────────────────────────
class GRUModel(nn.Module):
    """
    GRU appliqué aux séquences MFCC.
    Entrée : (batch, n_frames, N_MFCC)
    + Avantage : plus rapide que LSTM, performances comparables
    - Limite   : mémoire légèrement plus courte
    """
    def __init__(self, input_size: int = N_MFCC, n_classes: int = N_CLASSES):
        super(GRUModel, self).__init__()

        self.gru1    = nn.GRU(input_size, 128, batch_first=True)
        self.gru2    = nn.GRU(128, 64,         batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1     = nn.Linear(64, 64)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(64, n_classes)

    def forward(self, x):
        out, _ = self.gru1(x)
        out, _ = self.gru2(out)
        out    = out[:, -1, :]  # dernier état
        out    = self.dropout(out)
        out    = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Modèle 5 : CNN + LSTM (hybride) ──────────────────────────
class CNNLSTMModel(nn.Module):
    """
    Architecture hybride :
    - CNN 1D extrait des patterns locaux depuis les séquences MFCC
    - LSTM modélise l'évolution temporelle de ces patterns
    Entrée : (batch, n_frames, N_MFCC)
    + Avantage : combine extraction locale et mémoire temporelle
    """
    def __init__(self, input_size: int = N_MFCC, n_classes: int = N_CLASSES):
        super(CNNLSTMModel, self).__init__()

        # CNN 1D : traite la séquence (batch, features, seq_len)
        # On transpose l'entrée pour Conv1d
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(64)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(2)
        self.drop  = nn.Dropout(0.3)

        # LSTM reçoit les feature maps du CNN
        self.lstm  = nn.LSTM(64, 128, batch_first=True)
        self.fc1   = nn.Linear(128, 64)
        self.fc2   = nn.Linear(64, n_classes)

    def forward(self, x):
        # x : (batch, seq_len, features)
        x = x.permute(0, 2, 1)          # → (batch, features, seq_len)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.drop(x)
        x = x.permute(0, 2, 1)          # → (batch, seq_len/2, 64)
        out, _ = self.lstm(x)
        out = out[:, -1, :]              # dernier état : (batch, 128)
        out = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Résumé des architectures ──────────────────────────────────
MODEL_CLASSES = {
    'MLP'     : MLP,
    'CNN_2D'  : CNN2D,
    'LSTM'    : LSTMModel,
    'GRU'     : GRUModel,
    'CNN+LSTM': CNNLSTMModel,
}

# Type d'entrée par modèle (pour router les bonnes données)
MODEL_INPUT_TYPE = {
    'MLP'     : 'mfcc',
    'CNN_2D'  : 'spec',
    'LSTM'    : 'seq',
    'GRU'     : 'seq',
    'CNN+LSTM': 'seq',
}
