"""
Filtrage en temps réel : entrée = 4 signaux bruts (µV), sortie =
    heog, veog : EOG après passe-bas 10 Hz + coupe-bande secteur (composante continue conservée, µV)
    jaw, brow  : enveloppe EMG après passe-bande 30–110 Hz + coupe-bande (RMS glissante, µV)
Les filtres gardent leur état : on peut envoyer les données bloc par bloc (temps réel) et le résultat
est identique à un traitement d'un seul coup (la même classe sert à l'analyse hors ligne).

Cette classe transforme le signal brut en deux types d'informations utiles :
1. Position du regard (EOG) : signal lent, lissé par le filtre
2. Force du muscle (EMG) : signal rapide, dont le filtre extrait la « taille » de la contraction
"""

import numpy as np
from scipy import signal

import config

# transforme le signal brut en signaux exploitables
class RealtimeProcessor:
    # initialise les filtres
    def __init__(self, rate=config.RATE, eog_highpass=None):
        self.rate = rate
        nyq = rate / 2
        # passe-haut optionnel très lent (config.EOG_HIGHPASS, 0 = désactivé) : enlève la dérive de l'EOG (voir config.py)
        fc = config.EOG_HIGHPASS if eog_highpass is None else eog_highpass
        self.sos_hp = signal.butter(1, fc / nyq, "high", output="sos") if fc and fc > 0 else None
        # passe-bas à 10 Hz pour le regard (EOG : tension quasi continue qui indique la position de l'œil)
        self.sos_eog = signal.butter(4, config.EOG_LOWPASS / nyq, "low", output="sos")
        hi = min(config.EMG_BAND[1], nyq * 0.9)
        # passe-bande EMG (config.EMG_BAND : 30–200 Hz eego, 30–110 Hz Enobio) : coupe le regard, ne garde que la partie rapide
        self.sos_emg = signal.butter(4, [config.EMG_BAND[0] / nyq, hi / nyq], "band", output="sos")
        # Coupe le secteur et ses harmoniques (50/100/150/200 Hz) : sur l'appareil, la voie EOG verticale montre
        # des harmoniques à 100 et 150 Hz qui relèvent le niveau de repos de l'enveloppe EMG
        # harmoniques du secteur (50 Hz) : le passe-bande laisse passer 50, 100, 150 et 200 Hz, il faut donc filtrer ces
        # interférences. Les seuils de décision partent du niveau de repos : s'il monte, l'écart avec le vrai geste diminue
        # et un geste faible comme les sourcils peut ne plus le dépasser ; un niveau de repos bas rend le geste plus détectable.
        secs = []
        f = config.NOTCH
        while f < nyq * 0.95:
            b, a = signal.iirnotch(f, 30, rate)
            secs.append(signal.tf2sos(b, a))
            f += config.NOTCH
        self.sos_notch = np.vstack(secs)
        # Après le passe-bande, le signal EMG est une oscillation rapide autour de zéro (moyenne nulle) : quand le geste
        # change, c'est l'amplitude qui change. On calcule donc une enveloppe pour obtenir cette amplitude : une RMS
        # (racine de la moyenne des carrés) sur une fenêtre glissante (config.EMG_ENV_WIN, environ 0,1 s) ; assez longue pour
        # ne pas suivre chaque oscillation, assez courte pour ne pas perdre les variations importantes.
        self.env_len = max(1, int(config.EMG_ENV_WIN * rate))
        self.reset()

    def reset(self):
        self.z_eog = None
        self.z_hp = None
        self.z_emg = None
        self.z_notch = None
        self.sq_hist = np.zeros((0, 2))

    # Les filtres sont récursifs (ils utilisent les échantillons précédents) : leur état est mémorisé, donc traiter les
    # données par blocs ou d'un seul coup donne le même résultat.
    def _init_states(self, first):
        # Initialise l'état du passe-bas avec le premier échantillon, pour éviter la longue montée de 0 jusqu'au niveau continu
        zi_eog = signal.sosfilt_zi(self.sos_eog)
        self.z_eog = zi_eog[:, :, None] * first[None, None, :2]
        self.z_notch = signal.sosfilt_zi(self.sos_notch)[:, :, None] * first[None, None, :]
        self.z_emg = np.zeros((self.sos_emg.shape[0], 2, 2))

    # raw : matrice (n, 4) en µV issue de source.py
    def process(self, raw):
        """raw : (n, 4) en µV, dans l'ordre de config.SIGNALS → (n, 4) signaux traités."""
        raw = np.asarray(raw, dtype=float)
        if raw.size == 0:
            return np.empty((0, 4))
        if self.z_eog is None:
            self._init_states(raw[0])  # premier échantillon
        # supprime le 50 Hz et ses harmoniques sur les 4 voies
        x, self.z_notch = signal.sosfilt(self.sos_notch, raw, axis=0, zi=self.z_notch)
        # colonnes 0-1 (regard) -> passe-bas ; colonnes 2-3 (muscle) -> passe-bande
        eog, self.z_eog = signal.sosfilt(self.sos_eog, x[:, :2], axis=0, zi=self.z_eog)
        if self.sos_hp is not None:
            if self.z_hp is None:
                # état initial = 1er échantillon : la sortie démarre à ~0, sans transitoire de la valeur continue (-17000 µV...)
                self.z_hp = signal.sosfilt_zi(self.sos_hp)[:, :, None] * eog[0][None, None, :]
            eog, self.z_hp = signal.sosfilt(self.sos_hp, eog, axis=0, zi=self.z_hp)
        emg, self.z_emg = signal.sosfilt(self.sos_emg, x[:, 2:], axis=0, zi=self.z_emg)
        # Enveloppe RMS glissante
        # le résultat de la RMS monte quand le muscle se contracte et redescend quand il se relâche
        sq = np.vstack([self.sq_hist, emg ** 2])
        c = np.cumsum(np.vstack([np.zeros((1, 2)), sq]), axis=0)
        L = self.env_len
        n = len(raw)
        start = len(sq) - n
        idx = np.arange(start, len(sq))
        lo = np.maximum(idx + 1 - L, 0)
        env = np.sqrt((c[idx + 1] - c[lo]) / (idx + 1 - lo)[:, None])
        self.sq_hist = sq[-(L - 1):] if L > 1 else np.zeros((0, 2))
        return np.hstack([eog, env])

# Sortie : matrice (n, 4) :
#   colonne 0 : heog filtré (µV, la composante continue est conservée)
#   colonne 1 : veog filtré
#   colonne 2 : enveloppe EMG des dents (µV)
#   colonne 3 : enveloppe EMG des sourcils (µV)
