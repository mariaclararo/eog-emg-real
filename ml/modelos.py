"""Réseaux de neurones du projet (PyTorch).

Ce fichier est utilisé tel quel par le notebook d'entraînement (treino_lstm_eog.ipynb) et par mouse_ia.py : ainsi le modèle
exporté est reconstruit exactement comme il a été entraîné.

Chaque réseau reçoit (x, s, n) et renvoie (logits des gestes, logits de la direction du regard) :
    x : (B, 4, 17, 12)  spectrogrammes de la fenêtre de 0,5 s
    s : (B, 250, 4)     séquence temporelle [EOG h, EOG v, enveloppe dents, enveloppe sourcils]
    n : (B, 2)          niveau moyen de l'EOG (horizontal, vertical)
La direction du regard est une classification (centre / gauche / droite / haut / bas) : sortie « softmax » (appliquée dans la
perte d'entropie croisée à l'entraînement, et explicitement dans mouse_ia.py), au lieu d'une régression de coordonnées avec tanh.
Chacun n'utilise que ce dont il a besoin (la CNN ignore s, le LSTM ignore x).
"""

import torch
import torch.nn as nn


DIRS = ["centro", "esquerda", "direita", "cima", "baixo"]      # classes de direction du regard (ordre fixe)


class Tetes(nn.Module):
    """Deux sorties : geste (classes) et direction du regard (5 classes). Ce sont des logits : softmax = probabilités."""

    def __init__(self, nin, n_classes, n_dir=len(DIRS)):
        super().__init__()
        self.ges = nn.Linear(nin, n_classes)
        self.dir = nn.Sequential(nn.Linear(nin, 32), nn.ReLU(), nn.Linear(32, n_dir))

    def forward(self, h):
        return self.ges(h), self.dir(h)


class CNN(nn.Module):
    """Convolutions 2D sur le spectrogramme (+ niveau de l'EOG en entrée supplémentaire)."""

    def __init__(self, n_classes=4, use_niv=True):
        super().__init__()
        self.use_niv = use_niv
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),    # 17x12 -> 8x6
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 8x6 -> 4x3
            nn.Flatten(), nn.Dropout(0.3))
        self.tetes = Tetes(32 * 4 * 3 + (2 if use_niv else 0), n_classes)

    def forward(self, x, s, n):
        h = self.conv(x)
        if self.use_niv:
            h = torch.cat([h, n], 1)
        return self.tetes(h)


class LSTMnet(nn.Module):
    """LSTM sur la séquence temporelle (le signe et le niveau de l'EOG sont conservés)."""

    def __init__(self, n_classes=4, h=64):
        super().__init__()
        self.pool = nn.AvgPool1d(5)                  # 250 -> 50 pas de temps (moyenne de 5 échantillons)
        self.lstm = nn.LSTM(4, h, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.tetes = Tetes(h, n_classes)

    def forward(self, x, s, n):
        s = self.pool(s.transpose(1, 2)).transpose(1, 2)       # (B, 50, 4)
        _, (hn, _) = self.lstm(s)
        return self.tetes(self.drop(hn[-1]))


class CNNLSTM(nn.Module):
    """CNN sur les fréquences de chaque tranche de temps du spectrogramme, puis LSTM sur les 12 tranches."""

    def __init__(self, n_classes=4, h=64, use_niv=True):
        super().__init__()
        self.use_niv = use_niv
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),   # fréquences 17 -> 8, temps conservé
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 1)))  # 8 -> 4
        self.lstm = nn.LSTM(32 * 4, h, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.tetes = Tetes(h + (2 if use_niv else 0), n_classes)

    def forward(self, x, s, n):
        f = self.conv(x)                              # (B, 32, 4, 12)
        f = f.permute(0, 3, 1, 2).flatten(2)          # (B, 12, 128) : 12 pas de temps lus dans l'ordre par le LSTM
        _, (hn, _) = self.lstm(f)
        h = self.drop(hn[-1])
        if self.use_niv:
            h = torch.cat([h, n], 1)
        return self.tetes(h)


class LSTMEOG(nn.Module):
    """LSTM dédié à la direction du regard (EOG), version « petite données » :
    - n'utilise que les 2 canaux EOG de la séquence (les canaux EMG n'apportent que du bruit pour la direction) ;
    - AvgPool1d(10) : 250 -> 25 pas de temps (moyenne de 10 échantillons, plus lisse) ;
    - mémoire 32, bidirectionnel ;
    - moyenne de tous les pas de temps (out.mean) au lieu du seul dernier état ;
    - le niveau moyen de l'EOG (n) est ajouté avant les têtes, comme pour la CNN.
    Il a aussi une tête « geste » (nécessaire à l'interface commune) mais elle n'est PAS entraînée (w_ges = 0) : sa ligne « gestes » est sans valeur."""

    w_ges = 0.0          # poids de la perte des gestes : 0 = ce réseau n'apprend QUE la direction (comme dans l'Hybride)
    clip = 1.0           # écrêtage du gradient (norme max), lu par entrainer()
    lr = 1e-3            # taux d'apprentissage plus bas que le reste (LR du notebook = 2e-3)
    wd = 1e-2            # weight decay plus fort

    def __init__(self, n_classes=4, h=32, canaux=2, use_niv=True):
        super().__init__()
        self.canaux, self.use_niv = canaux, use_niv
        self.pool = nn.AvgPool1d(10)
        self.lstm = nn.LSTM(canaux, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.tetes = Tetes(2 * h + (2 if use_niv else 0), n_classes)

    def forward(self, x, s, n):
        s = s[:, :, :self.canaux]
        s = self.pool(s.transpose(1, 2)).transpose(1, 2)       # (B, 25, canaux)
        out, _ = self.lstm(s)                                  # (B, 25, 2h)
        h = self.drop(out.mean(1))
        if self.use_niv:
            h = torch.cat([h, n], 1)
        return self.tetes(h)


class Hybride(nn.Module):
    """Deux réseaux en parallèle : CNN pour les GESTES, LSTM-EOG pour la DIRECTION du regard.
    Les paramètres sont disjoints, et entrainer() donne à chaque sous-réseau SES propres lr / weight decay / clipping
    (via sous_reseaux()) : le LSTM-EOG est donc entraîné exactement comme le modèle « LSTM-EOG » seul."""

    def __init__(self, n_classes=4, use_niv=True):
        super().__init__()
        self.gestes = CNN(n_classes, use_niv)
        self.direction = LSTMEOG(n_classes, use_niv=use_niv)

    def sous_reseaux(self):
        return [self.gestes, self.direction]

    def forward(self, x, s, n):
        return self.gestes(x, s, n)[0], self.direction(x, s, n)[1]


def construire(arch, n_classes=4, use_niv=True):
    """Crée le réseau à partir de son nom : « CNN », « LSTM », « CNN+LSTM », « LSTM-EOG » ou « Hybride »."""
    if arch == "CNN":
        return CNN(n_classes, use_niv)
    if arch == "LSTM":
        return LSTMnet(n_classes)
    if arch == "CNN+LSTM":
        return CNNLSTM(n_classes, use_niv=use_niv)
    if arch == "LSTM-EOG":
        return LSTMEOG(n_classes, use_niv=use_niv)
    if arch == "Hybride":
        return Hybride(n_classes, use_niv=use_niv)
    raise ValueError(f"architecture inconnue : {arch}")
