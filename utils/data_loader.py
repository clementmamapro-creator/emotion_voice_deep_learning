# =============================================================
#  utils/data_loader.py — Projet 2 : Émotions Vocales
#  Responsabilité : Télécharger et charger le dataset RAVDESS
#
#  Dataset : RAVDESS (Ryerson Audio-Visual Database)
#  Justification :
#    - Qualité studio, 24 acteurs professionnels
#    - 8 émotions, équilibre parfait hommes/femmes
#    - Annotations expertes, référence académique
#    - Accès libre sur Zenodo (téléchargement direct)
#    - TESS rejeté : 2 actrices seulement, peu de diversité
# =============================================================

import os
import zipfile
import requests
import numpy as np
from tqdm import tqdm
import librosa

# URL Zenodo — fichier audio uniquement (sans vidéo, plus léger)
RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"

# Mapping des codes RAVDESS vers les émotions
# Le nom du fichier encode toutes les infos, ex : 03-01-05-01-01-01-12.wav
# Position 3 (index 2) = émotion
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTION_MAP.values())}


def download_ravdess(dest_folder: str) -> str:
    """
    Télécharge et extrait le dataset RAVDESS si absent.
    Retourne le chemin vers le dossier extrait.
    """
    extract_path = os.path.join(dest_folder, 'RAVDESS')

    if os.path.exists(extract_path):
        print(f'Dataset déjà présent : {extract_path}')
        return extract_path

    os.makedirs(dest_folder, exist_ok=True)
    zip_path = os.path.join(dest_folder, 'RAVDESS.zip')

    print('Téléchargement RAVDESS depuis Zenodo...')
    response = requests.get(RAVDESS_URL, stream=True)
    total = int(response.headers.get('content-length', 0))

    with open(zip_path, 'wb') as f, tqdm(
        total=total, unit='B', unit_scale=True, desc='RAVDESS'
    ) as bar:
        for chunk in response.iter_content(8192):
            f.write(chunk)
            bar.update(len(chunk))

    print('Extraction...')
    os.makedirs(extract_path, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_path)

    os.remove(zip_path)
    print(f'Dataset extrait dans : {extract_path}')
    return extract_path


def parse_ravdess_filename(filepath: str) -> dict:
    """
    Décode les informations encodées dans le nom de fichier RAVDESS.
    Format : Modalité-Canal-Emotion-Intensité-Contenu-Répétition-Acteur.wav
    Ex    : 03-01-05-01-01-01-12.wav → émotion=angry, acteur=12

    Retourne un dict avec émotion, acteur, intensité.
    """
    filename = os.path.basename(filepath).replace('.wav', '')
    parts = filename.split('-')

    emotion_code = parts[2]        # 3ème segment = émotion
    actor_id     = int(parts[6])   # 7ème segment = numéro acteur
    intensity    = int(parts[3])   # 4ème segment = intensité (1=normal, 2=fort)

    return {
        'emotion'     : EMOTION_MAP.get(emotion_code, 'unknown'),
        'emotion_idx' : EMOTION_TO_IDX.get(EMOTION_MAP.get(emotion_code, ''), -1),
        'actor_id'    : actor_id,
        'intensity'   : intensity,
        'filepath'    : filepath,
    }


def collect_ravdess_files(ravdess_path: str) -> list:
    """
    Parcourt le dossier RAVDESS et retourne la liste de tous les fichiers WAV
    avec leurs métadonnées décodées.

    Structure RAVDESS : Actor_01/03-01-05-01-01-01-12.wav
    """
    records = []

    for root, _, files in os.walk(ravdess_path):
        for fname in files:
            if not fname.endswith('.wav'):
                continue
            fpath = os.path.join(root, fname)
            try:
                record = parse_ravdess_filename(fpath)
                if record['emotion_idx'] >= 0:
                    records.append(record)
            except (IndexError, ValueError):
                continue

    print(f'Fichiers collectés : {len(records)} fichiers WAV')
    return records


def load_audio(filepath: str, sample_rate: int = 22050, duration: float = 3.0) -> np.ndarray:
    """
    Charge un fichier audio et le tronque/padde à une durée fixe.

    Paramètres
    ----------
    filepath    : chemin vers le fichier WAV
    sample_rate : fréquence d'échantillonnage cible (22050 Hz par défaut)
    duration    : durée cible en secondes (3.0 par défaut)

    Retourne
    --------
    np.ndarray de forme (sample_rate * duration,) = (66150,)
    """
    target_length = int(sample_rate * duration)

    # librosa.load charge et ré-échantillonne automatiquement
    signal, _ = librosa.load(filepath, sr=sample_rate, duration=duration)

    # Padding si le signal est plus court que la durée cible
    if len(signal) < target_length:
        pad_width = target_length - len(signal)
        signal = np.pad(signal, (0, pad_width), mode='constant')
    else:
        signal = signal[:target_length]

    return signal
