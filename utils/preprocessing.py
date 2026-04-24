# =============================================================
#  utils/preprocessing.py — Projet 2 : Émotions Vocales
#  Responsabilité : Extraction MFCC, spectrogrammes, augmentation
# =============================================================

import numpy as np
import librosa
import librosa.display
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import (
    SEED, SAMPLE_RATE, N_MFCC, HOP_LENGTH, N_FFT, N_MELS,
    IMG_SIZE, TEST_SIZE, VAL_SIZE, N_CLASSES,
    AUGMENT, NOISE_FACTOR, PITCH_SHIFT, TIME_STRETCH
)


# ── Extraction MFCC ──────────────────────────────────────────
def extract_mfcc(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extrait les MFCC (Mel-Frequency Cepstral Coefficients) d'un signal audio.

    Les MFCC représentent le timbre du son sur l'échelle de Mel
    (qui imite la perception humaine des fréquences).
    On calcule la moyenne sur le temps → vecteur fixe de N_MFCC valeurs.

    Retourne : np.ndarray de forme (N_MFCC,) = (40,)
    """
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    # Moyenne sur l'axe temporel → vecteur compact
    return np.mean(mfcc.T, axis=0)


def extract_mfcc_sequence(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extrait les MFCC sous forme de séquence temporelle complète.
    Utile pour LSTM et GRU qui traitent les séquences.

    Retourne : np.ndarray de forme (n_frames, N_MFCC)
    """
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    return mfcc.T  # (n_frames, N_MFCC)


# ── Extraction Spectrogramme Mel ─────────────────────────────
def extract_melspectrogram(signal: np.ndarray,
                            sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Calcule le spectrogramme Mel du signal audio.

    Un spectrogramme représente l'énergie du signal en fonction
    du temps (axe X) et de la fréquence (axe Y).
    L'échelle Mel rapproche les fréquences graves et sépare les aigues,
    comme l'oreille humaine.

    Retourne : np.ndarray de forme (N_MELS, n_frames) redimensionné en IMG_SIZE
    """
    mel_spec = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )
    # Conversion en décibels (log scale) — plus lisible
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Normalisation [0, 1] pour l'entrée du CNN
    mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)

    # Redimensionner à IMG_SIZE (128×128) pour le CNN 2D
    import cv2
    resized = cv2.resize(mel_spec_norm, IMG_SIZE)

    return resized  # (128, 128)


# ── Data Augmentation ────────────────────────────────────────
def augment_signal(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> list:
    """
    Génère des versions augmentées du signal audio.
    L'augmentation artificielle multiplie la taille du dataset
    et améliore la généralisation du modèle.

    Techniques :
    1. Bruit gaussien    : simule des enregistrements bruités
    2. Time stretching   : accélère/ralentit la parole
    3. Pitch shifting    : monte/descend la tonalité

    Retourne : liste de signaux augmentés
    """
    augmented = []

    if AUGMENT:
        # 1. Ajout de bruit blanc gaussien
        noise = np.random.normal(0, NOISE_FACTOR, len(signal))
        augmented.append(signal + noise)

        # 2. Time stretching (étirement temporel sans changer la tonalité)
        stretched = librosa.effects.time_stretch(signal, rate=TIME_STRETCH)
        # Ajuster la longueur après stretching
        target_len = len(signal)
        if len(stretched) > target_len:
            stretched = stretched[:target_len]
        else:
            stretched = np.pad(stretched, (0, target_len - len(stretched)))
        augmented.append(stretched)

        # 3. Pitch shifting (décalage de tonalité)
        pitched = librosa.effects.pitch_shift(
            signal, sr=sample_rate, n_steps=PITCH_SHIFT
        )
        augmented.append(pitched)

    return augmented


# ── Pipeline complet ─────────────────────────────────────────
def build_feature_dataset(records: list, augment: bool = AUGMENT):
    """
    Construit les datasets de features à partir de la liste de fichiers.

    Pour chaque fichier :
    - Charge le signal audio
    - Extrait les MFCC (pour MLP)
    - Extrait le spectrogramme Mel (pour CNN 2D)
    - Extrait la séquence MFCC (pour LSTM/GRU)
    - Applique l'augmentation si demandée

    Retourne : dict avec X_mfcc, X_spec, X_seq, y
    """
    from utils.data_loader import load_audio

    X_mfcc, X_spec, X_seq, y = [], [], [], []

    print(f'Extraction des features ({len(records)} fichiers)...')
    for i, rec in enumerate(records):
        if i % 100 == 0:
            print(f'  {i}/{len(records)}', end='\r')

        signal = load_audio(rec['filepath'])
        label  = rec['emotion_idx']

        # Features du signal original
        X_mfcc.append(extract_mfcc(signal))
        X_spec.append(extract_melspectrogram(signal))
        X_seq.append(extract_mfcc_sequence(signal))
        y.append(label)

        # Augmentation
        if augment:
            for aug_signal in augment_signal(signal):
                X_mfcc.append(extract_mfcc(aug_signal))
                X_spec.append(extract_melspectrogram(aug_signal))
                X_seq.append(extract_mfcc_sequence(aug_signal))
                y.append(label)

    print(f'\nDataset construit : {len(y)} échantillons')

    # Uniformiser la longueur des séquences (padding/truncating)
    seq_len = min(130, min(x.shape[0] for x in X_seq))
    X_seq_pad = np.array([x[:seq_len] for x in X_seq])  # (n, seq_len, N_MFCC)

    return {
        'X_mfcc' : np.array(X_mfcc),          # (n, 40)
        'X_spec' : np.array(X_spec)[..., np.newaxis],  # (n, 128, 128, 1)
        'X_seq'  : X_seq_pad,                  # (n, seq_len, 40)
        'y'      : np.array(y),                # (n,)
    }


def normalize_and_split(data: dict):
    """
    Normalise les features et effectue le split train/val/test.
    Retourne un dict complet avec toutes les partitions.
    """
    y = data['y']

    # Split stratifié : train+val / test
    idx_trainval, idx_test = train_test_split(
        np.arange(len(y)), test_size=TEST_SIZE,
        random_state=SEED, stratify=y
    )
    # Split train / val
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=SEED, stratify=y[idx_trainval]
    )

    result = {}

    # Normalisation MFCC (features 1D pour MLP)
    sc = StandardScaler()
    mfcc_tr = sc.fit_transform(data['X_mfcc'][idx_train])
    mfcc_va = sc.transform(data['X_mfcc'][idx_val])
    mfcc_te = sc.transform(data['X_mfcc'][idx_test])

    result['mfcc'] = (mfcc_tr, mfcc_va, mfcc_te)

    # Spectrogrammes (pour CNN 2D) — déjà dans [0,1]
    result['spec'] = (
        data['X_spec'][idx_train],
        data['X_spec'][idx_val],
        data['X_spec'][idx_test]
    )

    # Séquences MFCC (pour LSTM/GRU)
    sc_seq = StandardScaler()
    n_tr, t, f = data['X_seq'][idx_train].shape
    seq_tr = sc_seq.fit_transform(data['X_seq'][idx_train].reshape(-1, f)).reshape(n_tr, t, f)
    n_va   = data['X_seq'][idx_val].shape[0]
    seq_va = sc_seq.transform(data['X_seq'][idx_val].reshape(-1, f)).reshape(n_va, t, f)
    n_te   = data['X_seq'][idx_test].shape[0]
    seq_te = sc_seq.transform(data['X_seq'][idx_test].reshape(-1, f)).reshape(n_te, t, f)

    result['seq'] = (seq_tr, seq_va, seq_te)

    # Labels
    result['y_train'] = y[idx_train]
    result['y_val']   = y[idx_val]
    result['y_test']  = y[idx_test]

    print(f'Split -> Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}')
    return result
