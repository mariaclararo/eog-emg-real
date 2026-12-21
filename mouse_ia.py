"""Souris mains libres pilotée par le réseau de neurones entraîné dans treino_lstm_eog.ipynb (fichier modelo_*.pt).

    python mouse_ia.py --modelo modelo_Hybride.pt --dry-run --so-olhar    # affiche seulement, la souris ne bouge pas (1er essai)
    python mouse_ia.py --modelo modelo_Hybride.pt --so-olhar              # le curseur bouge (réseau), pas de clic
    python mouse_ia.py --modelo ... --so-gestos                            # teste seulement les clics (le curseur ne bouge pas)
    python mouse_ia.py --modelo modelo.pt                         # tout : curseur + clics
    python mouse_ia.py --modelo ... --sim                                  # simulateur de signaux (flèches, J, B)

Fonctionnement : au démarrage, 10 s de REPOS (regard au centre, visage détendu, sans bouger) calibrent le niveau de repos de la
session (même normalisation que l'entraînement) et remplissent l'historique du prétraitement causal de l'EOG. Ensuite, toutes les 0,1 s, la dernière fenêtre de 0,5 s (250 échantillons) passe
dans le réseau, qui prédit (softmax) :
    - la DIRECTION du regard : centro / esquerda / direita / cima / baixo -> le curseur avance par petits pas dans cette direction
    - le geste : repos / dents / boca / sourcils -> dents = clic gauche, sourcils = clic droit, boca = pause / reprise
Le prétraitement (dérivations, filtre dsp.py avec le même passe-haut EOG, spectrogramme, normalisation par le repos, puis
prétraitement causal de l'EOG : dérive retirée, échelle automatique, voie horizontale cassée mise à 0) est celui de l'entraînement
(ml/tempo_real.py, ml/normalisation.py). Échap = quitter, F8 = pause / reprise. Nécessite PyTorch (pip install torch ; CPU suffit).
Pas de calibration.json : le réseau a déjà appris l'échelle des signaux.
"""

import argparse
import os
import sys
import time

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ml"))

import config                                                                  # noqa: E402
from source import make_source                                                 # noqa: E402
from mouse_control import (move_mouse, click, beep, key_pressed, user32,       # noqa: E402
                           VK_ESCAPE, VK_F8)
from tempo_real import JanelaTempoReal, ControleIA                             # noqa: E402


def charger(chemin):
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch n'est pas installé : lancer  pip install torch  (la version CPU suffit)")
    import modelos
    try:
        paquet = torch.load(chemin, map_location="cpu", weights_only=True)
    except TypeError:                       # anciennes versions de torch sans weights_only
        paquet = torch.load(chemin, map_location="cpu")
    if "dirs" not in paquet:
        raise SystemExit("Ce modèle est une ancienne version (sans direction du regard) : réentraîner avec le notebook mis à jour")
    modele = modelos.construire(paquet["arch"], paquet["n_classes"], paquet["use_niv"])
    modele.load_state_dict(paquet["etat"])
    modele.eval()
    return torch, modele, paquet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="fichier modelo_*.pt exporté par le notebook")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="ne bouge pas la souris, affiche seulement")
    ap.add_argument("--so-gestos", action="store_true", help="seulement les clics : le curseur ne bouge pas")
    ap.add_argument("--so-olhar", action="store_true", help="seulement le curseur : aucun clic ni pause")
    ap.add_argument("--sem-pausa", action="store_true", help="la bouche ne met plus en pause (seuls les dents et sourcils cliquent) ; F8 reste la pause")
    ap.add_argument("--vitesse", type=float, default=150.0, help="vitesse du curseur (pixels/s) dans la direction prédite ; plus petit = plus lent")
    ap.add_argument("--seuil-dir", type=float, default=0.35, help="probabilité MOYENNE minimale (0 à 1) d'une direction pour faire avancer le curseur (la moyenne sur --janela-dir secondes d'un réseau peu sûr dépasse rarement 0,5)")
    ap.add_argument("--janela-dir", type=float, default=3.0, help="durée (s) sur laquelle on moyenne les probabilités de direction avant de décider ; 0 = ancien lissage seul")
    ap.add_argument("--repos", type=float, default=10.0, help="durée (s) de la calibration du repos au démarrage")
    ap.add_argument("--seuil", type=float, default=0.8, help="probabilité minimale pour confirmer un geste")
    ap.add_argument("--confirmer", type=int, default=2, help="nombre de prédictions (0,1 s chacune) de suite pour confirmer un geste")
    ap.add_argument("--lissage", type=float, default=0.5, help="lissage des probabilités de direction (0 à 1) ; plus petit = plus lisse mais plus lent")
    args = ap.parse_args()

    torch, modele, p = charger(args.modelo)
    torch.set_num_threads(2)
    if p["eog_hp"] <= 0:
        raise SystemExit("Ce modèle a été entraîné sans passe-haut EOG : régénérer la base avec montar_base.py (passa-alta 0.05)")
    arr = lambda v: None if v is None else [np.array(a) for a in v]
    jan = JanelaTempoReal(p["eog_hp"], arr(p["px"]), arr(p["ps"]), arr(p["pn"]), rate=config.RATE, n=p["janela"],
                          norm_repos=p.get("norm_repos", False), pretrait=p.get("pretrait"))
    ctl = ControleIA(p["nomes"], p["dirs"], vitesse=args.vitesse, seuil_dir=args.seuil_dir, seuil=args.seuil,
                     n_confirm=args.confirmer, suavizacao=args.lissage, janela_dir=args.janela_dir, so_olhar=args.so_olhar, so_gestos=args.so_gestos,
                     sem_pausa=args.sem_pausa)
    W, H = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    print(f"Modèle : {p['arch']} | gestes {p['nomes']} | directions {p['dirs']} | passe-haut EOG {p['eog_hp']} Hz"
          f" | normalisation par repos : {p.get('norm_repos', False)} | prétraitement causal EOG : {'oui' if p.get('pretrait') else 'non'}")
    print("dents = clic gauche | sourcils = clic droit | boca = pause/reprise | Échap = quitter | F8 = pause")
    key_pressed(VK_ESCAPE), key_pressed(VK_F8)          # efface l'historique des touches

    def predire():
        x, s, n = jan.entrees()
        with torch.no_grad():
            lg, gz = modele(torch.from_numpy(x), torch.from_numpy(s), torch.from_numpy(n))
        return torch.softmax(lg, 1)[0].numpy(), torch.softmax(gz, 1)[0].numpy()      # softmax : probabilités gestes / directions

    with make_source(args.sim) as src:
        print(f"Source de données : {src.info}")
        src.read()
        if jan.calibration():
            print(f"\nCALIBRATION DU REPOS ({args.repos:.0f} s) : regardez le CENTRE de l'écran, visage détendu, ne bougez pas.")
            beep(700, 200)
            t_ini = time.time()
            t_fin, nouveaux = t_ini + args.repos, 0
            while time.time() < t_fin:
                time.sleep(config.CONTROL["loop_dt"])
                bloc = src.read()
                jan.pousser(bloc)
                nouveaux += len(bloc)
                if jan.pret() and nouveaux >= 50 and time.time() - t_ini > 1.5:    # on ignore 1,5 s (démarrage des filtres)
                    nouveaux = 0
                    jan.garder_repos()
            if jan.finir_repos() < 10:
                raise SystemExit("Calibration du repos trop courte : augmenter --repos (au moins 5 s)")
            print("Repos calibré. Regardez à gauche / droite / haut / bas pour faire bouger le curseur.")
            beep(1000, 200)
        else:
            print("Regardez le centre de l'écran quelques secondes...")
        nouveaux, dernier, derniere_ligne = 0, time.time(), 0.0
        moved = np.zeros(2)
        while True:
            time.sleep(config.CONTROL["loop_dt"])
            if key_pressed(VK_ESCAPE):
                print("\nÉchap : sortie")
                break
            if key_pressed(VK_F8):
                ctl.paused = not ctl.paused
                print(f"\nF8 : {'pause' if ctl.paused else 'reprise'}")
                beep(440 if ctl.paused else 880)
            bloc = src.read()
            jan.pousser(bloc)
            nouveaux += len(bloc)
            maintenant = time.time()
            dt, dernier = maintenant - dernier, maintenant
            pred = None
            if jan.pret() and nouveaux >= 50:          # une prédiction toutes les 0,1 s
                nouveaux = 0
                pred = predire()
            if not jan.pret():
                continue
            for act in ctl.passo(dt, pred):
                if act[0] == "move":
                    moved += act[1:]
                    if not args.dry_run:
                        move_mouse(act[1], act[2], W, H)
                else:
                    print(f"\nAction : {act}")
                    if act[0] == "click" and not args.dry_run:
                        click(act[1])
                    elif act[0] == "pause":
                        beep(440 if act[1] else 880, 250)
                    elif act[0] == "click":
                        beep(1000, 80)
            if maintenant - derniere_ligne > 0.2:
                derniere_ligne = maintenant
                pr = ctl.probs
                fleche = ("←" if moved[0] < -3 else "→" if moved[0] > 3 else " ") + ("↑" if moved[1] < -3 else "↓" if moved[1] > 3 else " ")
                moved[:] = 0
                etat = "PAUSE" if ctl.paused else "ACTIF"
                prob = "  ".join(f"{n} {v:.2f}" for n, v in zip(p["nomes"][1:], pr[1:])) if len(pr) else ""
                pdir = " ".join(f"{n[:3]} {v:.2f}" for n, v in zip(p["dirs"], ctl.pd))
                etat += " | EOG-H CASSÉ (gauche/droite désactivés)" if jan.voie_h_cassee else ""
                print(f"\r[{etat}] curseur {fleche} {ctl.dir_atual:8s} | dir: {pdir} | {prob}   ", end="", flush=True)


if __name__ == "__main__":
    main()
