# =============================================================
#  config.py — Projet 2 : Reconnaissance d'Émotions Vocales
#  Framework : PyTorch
# =============================================================

import os

SEED = 42

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_RAW    = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")
METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")

# ----- Dataset : RAVDESS ------------------------------------
# 24 acteurs professionnels, 8 émotions, enregistrements studio
# Justification :
#   ✓ Qualité studio → moins de bruit parasite
#   ✓ Bien balancé entre acteurs masculins/féminins
#   ✓ Format WAV standard, facile à traiter avec librosa
#   ✓ Gratuit sur Zenodo (téléchargement direct)
#   ✗ TESS rejeté : seulement 2 actrices → peu de diversité
#   ✗ CREMA-D rejeté : 91 acteurs mais annotations moins précises

N_CLASSES    = 8   # neutral, calm, happy, sad, angry, fearful, disgust, surprised
SAMPLE_RATE  = 22050  # Hz
DURATION     = 3.0    # secondes (on tronque/padde à cette durée)
CLASS_NAMES  = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]

# ----- Extraction MFCC --------------------------------------
N_MFCC       = 40    # nombre de coefficients MFCC
HOP_LENGTH   = 512   # pas entre chaque frame
N_FFT        = 2048  # taille FFT

# ----- Spectrogrammes ---------------------------------------
N_MELS       = 128   # résolution fréquentielle pour Mel-spectrogramme
IMG_SIZE     = (128, 128)  # taille images spectrogrammes pour CNN 2D

# ----- Data Augmentation ------------------------------------
# Techniques pour augmenter artificiellement le dataset
AUGMENT      = True
NOISE_FACTOR = 0.005    # bruit blanc gaussien
PITCH_SHIFT  = 2        # décalage de tonalité (demi-tons)
TIME_STRETCH = 0.9      # étirement temporel

# ----- Entraînement -----------------------------------------
BATCH_SIZE     = 32
EPOCHS         = 60
LEARNING_RATE  = 0.0005
WEIGHT_DECAY   = 1e-4   # régularisation L2 (PyTorch optimizer)
EARLY_STOPPING = True
PATIENCE       = 15
TEST_SIZE      = 0.20
VAL_SIZE       = 0.10
