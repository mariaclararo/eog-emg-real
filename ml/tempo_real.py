"""Chaîne temps réel pour utiliser un réseau entraîné (sans PyTorch : testable partout).

JanelaTempoReal : reproduit EXACTEMENT, en continu, ce que montar_base.py a fait pour fabriquer la base d'entraînement
    (mêmes dérivations, même dsp.RealtimeProcessor avec le même passe-haut EOG, mêmes fenêtres de 250 échantillons, même
    spectrogramme, même normalisation par le repos, et même prétraitement CAUSAL de l'EOG : dérive, échelle, voie H cassée ;
    classe PretraitementCausal de normalisation.py, la même que dans le notebook). Si le prétraitement diffère de l'entraînement, le réseau reçoit des données qu'il n'a
    jamais vues : c'est la première cause d'un modèle « qui marche dans le notebook mais pas en vrai ».
ControleIA : transforme les sorties du réseau (probabilités des gestes + probabilités de DIRECTION du regard) en actions de souris :
    le curseur avance par petits pas dans la direction prédite (gauche / droite / haut / bas), et s'arrête au centre.
"""

import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import para_espectrograma  # noqa: E402
from dsp import RealtimeProcessor        # noqa: E402
from normalisation import stats_repos, normaliser, PretraitementCausal  # noqa: E402


def appliquer_echelle(a, p):
    """Même normalisation robuste que le notebook (apply_scale) : (a - médiane) / échelle, limitée à ±8."""
    med, ech = np.asarray(p[0], dtype=float), np.asarray(p[1], dtype=float)
    return np.clip((a - med) / ech, -8, 8).astype(np.float32)


class JanelaTempoReal:
    def __init__(self, eog_hp, px, ps, pn, rate=500, n=250, norm_repos=False, pretrait=None):
        self.n = n
        self.px, self.ps, self.pn = px, ps, pn
        self.norm_repos = norm_repos      # le modèle a été entraîné avec la normalisation par repos (normalisation.py)
        # pretrait : paramètres du prétraitement causal de l'EOG enregistrés dans le .pt (None = ancien modèle, sans ce prétraitement)
        self.pre = PretraitementCausal(**pretrait) if pretrait else None
        self.voie_h_cassee = False        # état de la voie EOG horizontale (mis à jour à chaque fenêtre)
        self.st = None                    # niveaux de repos de CETTE session (calculés par finir_repos)
        self._repos = []                  # fenêtres brutes mises de côté pendant la calibration du repos
        self.proc = RealtimeProcessor(rate, eog_highpass=eog_hp)
        self.raw = deque(maxlen=n)      # signaux dérivés bruts (heog, veog, jaw, brow), pour le spectrogramme
        self.y = deque(maxlen=n)        # sortie de RealtimeProcessor : [EOG h, EOG v (passe-haut), enveloppe dents, enveloppe sourcils]

    def pousser(self, bloc):
        bloc = np.asarray(bloc, dtype=float)
        if bloc.size == 0:
            return
        y = self.proc.process(bloc)
        self.raw.extend(bloc)
        self.y.extend(y)

    def pret(self):
        return len(self.raw) >= self.n

    def brutes(self):
        """Fenêtre actuelle, avant normalisation : X (4,17,12), seq (250,4), niv (2)."""
        y = np.asarray(self.y)
        return (para_espectrograma(np.asarray(self.raw)).astype(np.float32),
                y.astype(np.float32),
                y[:, :2].mean(axis=0).astype(np.float32))

    def garder_repos(self):
        """À appeler (toutes les 0,1 s) pendant les secondes de repos du début, regard au centre, sans geste."""
        self._repos.append(self.brutes())

    def calibration(self):
        """True si le modèle a besoin des secondes de repos au démarrage (normalisation par repos et/ou prétraitement causal)."""
        return self.norm_repos or self.pre is not None

    def finir_repos(self):
        """Calcule les niveaux de repos de la session à partir des fenêtres gardées (même calcul que normalisation.normaliser_base).
        Puis « rejoue » ces fenêtres de repos dans le prétraitement causal : son historique (médiane de dérive, échelle) démarre
        ainsi rempli de repos, comme au début d'une session de la base d'entraînement."""
        X = np.stack([a for a, _, _ in self._repos])
        ENV = np.stack([b[:, 2:4].mean(axis=0) for _, b, _ in self._repos])
        NIV = np.stack([c for _, _, c in self._repos])
        self.st = stats_repos(X, ENV, NIV)
        if self.pre is not None:
            for niv in NIV:
                self.pre.fenetre(niv - self.st["niv"] if self.norm_repos else niv)
        return len(self._repos)

    def entrees(self):
        """Entrées du réseau, normalisées avec les paramètres de l'entraînement : (1,4,17,12), (1,250,4), (1,2).
        À appeler une fois par fenêtre : si le modèle a un prétraitement causal, chaque appel avance son historique."""
        X, seq, niv = self.brutes()
        if self.calibration() and self.st is None:
            raise RuntimeError("calibration du repos non faite (garder_repos / finir_repos)")
        if self.norm_repos:
            Xn, Sn, _, Nn = normaliser(X[None], seq[None], seq[:, 2:4].mean(axis=0)[None], niv[None], self.st)
            X, seq, niv = Xn[0], Sn[0], Nn[0]
        if self.pre is not None:       # à appeler UNE seule fois par fenêtre (toutes les 0,1 s) : le prétraitement garde un historique
            niv, seq, self.voie_h_cassee = self.pre.fenetre(niv, seq)
        x = appliquer_echelle(X[None], self.px)
        s = appliquer_echelle(seq[None], self.ps) if self.ps is not None else np.zeros((1, self.n, 4), np.float32)
        n = appliquer_echelle(niv[None], self.pn)
        return x, s, n


class ControleIA:
    """Actions de souris à partir des prédictions du réseau.

    Direction : DÉCISION ACCUMULÉE DANS LE TEMPS. On fait la moyenne des probabilités de direction (centro / esquerda / direita /
                cima / baixo) sur les dernières `janela_dir` secondes (3 s par défaut) ; si la direction la plus probable n'est pas
                « centro » et que sa probabilité moyenne dépasse `seuil_dir`, le curseur avance dans cette direction à vitesse
                constante (petits pas), et s'arrête dès que « centro » redevient la plus probable. Dans le notebook, la précision
                équilibrée de la direction passe d'environ 0,26 (fenêtre de 0,5 s seule) à environ 0,33 (moyenne sur 3-5 s) : une
                seule fenêtre est trop bruitée, la moyenne annule une partie des erreurs. Contrepartie : 1 à 2 s de retard.
                janela_dir = 0 : ancien comportement (lissage exponentiel `suavizacao` de la dernière prédiction).
    Gestes : un geste doit être prédit avec une probabilité >= seuil sur n_confirm prédictions de suite pour déclencher une
             action : dents = clic gauche, sourcils = clic droit, boca = pause / reprise. Ensuite, période réfractaire.
    """

    VECTEURS = {"esquerda": (-1.0, 0.0), "direita": (1.0, 0.0), "cima": (0.0, -1.0), "baixo": (0.0, 1.0)}   # écran : y vers le bas

    def __init__(self, nomes, dirs, vitesse=150.0, seuil_dir=0.35, suavizacao=0.5, seuil=0.8, n_confirm=2,
                 refratario=0.8, congelar=0.5, so_olhar=False, so_gestos=False, sem_pausa=False, janela_dir=3.0):
        self.nomes = list(nomes)
        self.dirs = list(dirs)
        self.vitesse, self.seuil_dir, self.suav = vitesse, seuil_dir, suavizacao
        self.janela_dir = float(janela_dir)
        self.hist_dir = deque()          # (instant, probabilités de direction) des dernières janela_dir secondes
        self.seuil, self.n_confirm, self.refrat, self.congelar = seuil, n_confirm, refratario, congelar
        self.so_olhar, self.so_gestos, self.sem_pausa = so_olhar, so_gestos, sem_pausa
        self.pd = np.zeros(len(self.dirs))
        self.pd[0] = 1.0                # on part de « centro »
        self.dir_atual = "centro"
        self.probs = np.zeros(len(self.nomes))
        self.serie, self.serie_classe = 0, -1     # nombre de prédictions consécutives du même geste
        self.t = 0.0
        self.bloque_jusqua = 0.0        # pas de déclenchement avant cet instant
        self.fige_jusqua = 0.0          # curseur figé (artefact EOG pendant un geste)
        self.paused = False
        self.reste = np.zeros(2)        # fractions de pixel non encore envoyées

    def passo(self, dt, pred=None):
        """dt : temps écoulé depuis l'appel précédent (s) ; pred : (probs geste, probs direction) si le réseau vient de prédire.
        Renvoie une liste d'actions : ("move", dx, dy), ("click", "left"|"right"), ("pause", bool)."""
        self.t += dt
        acoes = []
        if pred is not None:
            probs, pdir = pred
            self.probs = np.asarray(probs, float)
            pdir = np.asarray(pdir, float)
            if self.janela_dir > 0:
                self.hist_dir.append((self.t, pdir))
                while self.hist_dir and self.t - self.hist_dir[0][0] > self.janela_dir:
                    self.hist_dir.popleft()
                self.pd = np.mean([q for _, q in self.hist_dir], axis=0)
                if self.t - self.hist_dir[0][0] < 0.5 * self.janela_dir:       # fenêtre encore trop courte : on attend un peu avant de décider
                    self.pd = np.eye(len(self.dirs))[0]
            else:
                self.pd = (1 - self.suav) * self.pd + self.suav * pdir
            c = int(self.pd.argmax())
            self.dir_atual = self.dirs[c] if (c != 0 and self.pd[c] >= self.seuil_dir) else "centro"
            geste = self.probs.copy()
            geste[0] = 0.0                                  # la classe 0 est le repos
            c = int(geste.argmax())
            if geste[c] >= 0.5:
                self.fige_jusqua = max(self.fige_jusqua, self.t + 0.3)      # le geste perturbe l'EOG : on fige le curseur
            if geste[c] >= self.seuil:                      # même geste prédit plusieurs fois de suite = confirmé
                self.serie = self.serie + 1 if c == self.serie_classe else 1
                self.serie_classe = c
            else:
                self.serie, self.serie_classe = 0, -1
            if not self.so_olhar and self.serie >= self.n_confirm and self.t >= self.bloque_jusqua:
                nome = self.nomes[c]
                self.bloque_jusqua = self.t + self.refrat
                self.fige_jusqua = self.t + self.congelar
                self.serie, self.serie_classe = 0, -1
                if nome == "boca":
                    if not self.sem_pausa:          # --sem-pausa : la bouche ne fait plus rien (F8 reste la pause)
                        self.paused = not self.paused
                        acoes.append(("pause", self.paused))
                elif not self.paused and nome == "dentes":
                    acoes.append(("click", "left"))
                elif not self.paused and nome == "sobrancelha":
                    acoes.append(("click", "right"))
        if not self.paused and not self.so_gestos and self.t >= self.fige_jusqua and self.dir_atual in self.VECTEURS:
            vx, vy = self.VECTEURS[self.dir_atual]
            d = np.array([vx, vy]) * self.vitesse * dt + self.reste
            pix = np.trunc(d)
            self.reste = d - pix
            if pix.any():
                acoes.append(("move", int(pix[0]), int(pix[1])))
        return acoes
