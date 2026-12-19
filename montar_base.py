"""
Construit la base de données d'entraînement (base.npz) à partir des enregistrements de gravar_sync.py.

    python montar_base.py dados/*.npz                       # -> base.npz
    python montar_base.py dados/maria_s1_*.npz dados/maria_s2_*.npz --saida base.npz --janela 0.5 --passo 0.1
    python montar_base.py dados/*.npz --passa-alta 0.02     # autre fréquence de coupure du passe-haut EOG (défaut : 0,05 Hz)

Pour chaque enregistrement :
  1. les 8 voies brutes -> 4 signaux dérivés (heog, veog, jaw, brow), selon config.ENOBIO["derivations"] ;
  2. filtrage temps réel (dsp.RealtimeProcessor) avec le passe-haut EOG --passa-alta : c'est le même filtre que celui de mouse_ia.py ;
  3. découpage en fenêtres glissantes (0,5 s, pas de 0,1 s par défaut) ;
  4. étiquette de chaque fenêtre :
        - classe : repouso / olhar / dentes / boca / sobrancelha, donnée par le SCÉNARIO. On ne garde que les fenêtres situées
          dans la partie stable de la phase (on écarte le temps de réaction au début) ;
        - regard (x, y) dans [-1, 1] : position du POINT-CIBLE de l'écran, décalée de --lag-olhar (0,25 s, temps de réaction de l'œil) ;
  5. la caméra sert de VÉRIFICATION : si elle voit à peine la bouche ouverte pendant une phase « boca », la fenêtre est écartée
     (--sem-filtro-camera pour désactiver) ; les mesures de la caméra sont conservées dans la base ;
  6. pour chaque fenêtre : spectrogramme des 4 signaux (entrée de la CNN), séquence temporelle (entrée du LSTM), niveau de l'EOG et
     enveloppe EMG.

Les enregistrements sont regroupés par « nom_sX » (champs nome et sessao du .npz) : l'entraînement et le test se séparent par session.

Sortie base.npz :
    X (N, 4, F, T)   spectrogrammes des 4 signaux (entrée du CNN)
    seq (N, W, 4)    signal temporel de la fenêtre : heog et veog relatifs au repos, jaw et brow (entrée du LSTM)
    niv (N, 2)       niveau de l'EOG filtré (heog, veog)         env (N, 2)   enveloppe EMG (jaw, brow)
    y (N,)           classe (indice dans « classes »)            classes      repouso / olhar / dentes / boca / sobrancelha
    gesto (N,)       classe « geste » : 0 repouso (repouso + olhar), 1 dentes, 2 boca, 3 sobrancelha
    gestos           noms des 4 gestes (repouso, dentes, boca, sobrancelha)
    olhar (N, 2)     regard cible [-1, 1] (0 si la fenêtre n'est pas « olhar »)   olhar_mask (N,)   estavel (N,)
    fase (N,)        indice de la phase du scénario d'où vient la fenêtre
    grupo (N,)       « nom_sX » : l'enregistrement d'origine (sert à séparer entraînement/test, JAMAIS par fenêtre)
    pessoa (N,)      t (N,)    cam_hx, cam_vy, cam_jaw_open, cam_brow_up (N,)
    passa_alta       fréquence de coupure (Hz) du passe-haut EOG utilisée ; mouse_ia.py doit refaire la même
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ml"))

import config                                   # noqa: E402
from dsp import RealtimeProcessor               # noqa: E402
from features import para_espectrograma         # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

CLASSES = ["repouso", "olhar", "dentes", "boca", "sobrancelha"]
# anciens enregistrements (sans point mobile) : direction fixe, en fraction de l'écran
ANCIEN = {"direita": (0.93, 0.5), "esquerda": (0.07, 0.5), "cima": (0.5, 0.10), "baixo": (0.5, 0.90)}
ATRASO_FASE = {"repouso": 0.8, "olhar": 0.5, "dentes": 0.6, "boca": 0.6, "sobrancelha": 0.6}   # s écartées au début
ANCIEN_ATRASO = 0.8


def derivar(eeg):
    """(n, 8) brut -> (n, 4) heog, veog, jaw, brow, avec les dérivations de config.ENOBIO."""
    d = config.ENOBIO["derivations"]
    return np.column_stack([eeg[:, d[s][0]] - eeg[:, d[s][1]] for s in config.SIGNALS])


def processar(caminho, janela_s, passo_s, lag, filtro_camera, jaw_min, passa_alta=0.05):
    z = np.load(caminho, allow_pickle=True)
    et = z["eeg_t"]
    rate = float(z["rate"])
    deriv = derivar(z["eeg"].astype(float))
    y = RealtimeProcessor(int(round(rate)), eog_highpass=passa_alta).process(deriv)          # (n, 4) : eog_h, eog_v, env_jaw, env_brow
    nome, sessao = str(z["nome"]), int(z["sessao"])
    grupo = f"{nome}_s{sessao}"

    fnomes, ft0, ft1 = list(z["fase_nomes"]), z["fase_t0"], z["fase_t1"]
    fmodos = list(z["fase_modos"]) if "fase_modos" in z.files else [""] * len(fnomes)
    tem_alvo = "alvo_t" in z.files and len(z["alvo_t"]) > 1
    ct = z["cam_t"]
    cam = {k: z["cam_" + k] for k in ("hx", "vy", "jaw_open", "brow_up")}

    # niveau de repos de l'EOG de cet enregistrement (référence pour « niv »)
    m_rep = np.zeros(len(et), bool)
    for n, a, b in zip(fnomes, ft0, ft1):
        if n == "repouso":
            m_rep |= (et >= a + ATRASO_FASE["repouso"]) & (et < b)
    base = np.median(y[m_rep, :2], axis=0) if m_rep.sum() > 50 else np.median(y[:, :2], axis=0)
    if passa_alta > 0:
        base = np.zeros(2)      # le passe-haut de dsp.py ramène déjà le niveau de repos vers 0

    nw, step = int(round(janela_s * rate)), int(round(passo_s * rate))
    starts = np.arange(0, len(et) - nw + 1, step)
    t_a, t_b = et[starts], et[starts + nw - 1]
    t_c = (t_a + t_b) / 2

    saida = {k: [] for k in ("X", "seq", "fase", "niv", "env", "y", "olhar", "olhar_mask", "estavel", "t", "cam_hx", "cam_vy",
                             "cam_jaw_open", "cam_brow_up")}
    descartadas = 0
    for fi, (n, modo, a, b) in enumerate(zip(fnomes, fmodos, ft0, ft1)):    # fi = numéro de la phase (répétition)
        if n in ANCIEN:
            classe, atraso = "olhar", ANCIEN_ATRASO
        elif n in CLASSES:
            classe, atraso = n, ATRASO_FASE[n]
        else:
            continue
        sel = np.where((t_a >= a + atraso) & (t_b <= b + 0.05))[0]
        for w in sel:
            i0 = starts[w]
            i1 = i0 + nw
            ja, jb = np.searchsorted(ct, [t_a[w], t_b[w]]) if len(ct) else (0, 0)
            c = {k: (float(np.nanmean(v[ja:jb])) if jb - ja > 2 and np.isfinite(v[ja:jb]).any() else np.nan)
                 for k, v in cam.items()}
            if filtro_camera and classe == "boca" and np.isfinite(c["jaw_open"]) and c["jaw_open"] < jaw_min:
                descartadas += 1
                continue
            gx = gy = 0.0
            est, tem = True, False
            if classe == "olhar":
                t_ref = t_c[w] - lag
                if n in ANCIEN:
                    fx, fy = ANCIEN[n]
                    gx, gy, tem = 2 * fx - 1, 1 - 2 * fy, True
                elif tem_alvo:
                    gx = float(np.interp(t_ref, z["alvo_t"], z["alvo_x"]))
                    gy = float(np.interp(t_ref, z["alvo_t"], z["alvo_y"]))
                    tem = True
                    ia, ib = np.searchsorted(z["alvo_t"], [t_ref - 0.6, t_ref])
                    if ib - ia > 2:
                        est = bool(max(np.ptp(z["alvo_x"][ia:ib]), np.ptp(z["alvo_y"][ia:ib])) < 0.02)
            saida["X"].append(para_espectrograma(deriv[i0:i1]).astype(np.float32))
            saida["niv"].append(y[i0:i1, :2].mean(axis=0) - base)
            saida["env"].append(y[i0:i1, 2:4].mean(axis=0))
            # séquence temporelle pour le LSTM : EOG (niveau et signe conservés, moins le repos) + enveloppes EMG
            saida["seq"].append(np.column_stack([y[i0:i1, :2] - base, y[i0:i1, 2:4]]).astype(np.float32))
            saida["fase"].append(fi)
            saida["y"].append(CLASSES.index(classe))
            saida["olhar"].append((gx, gy)); saida["olhar_mask"].append(tem); saida["estavel"].append(est)
            saida["t"].append(t_c[w])
            for k in ("hx", "vy", "jaw_open", "brow_up"):
                saida["cam_" + k].append(c[k])
    n_w = len(saida["y"])
    print(f"  {Path(caminho).name:40s} {n_w:5d} fenêtres" + (f" ({descartadas} écartées par la caméra)" if descartadas else ""))
    arr = {k: np.array(v) for k, v in saida.items()}
    arr["grupo"] = np.array([grupo] * n_w)
    arr["pessoa"] = np.array([nome] * n_w)
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="+", help="enregistrements .npz (jokers acceptés : dados/*.npz)")
    ap.add_argument("--saida", default="base.npz")
    ap.add_argument("--janela", type=float, default=0.5, help="durée d'une fenêtre (s)")
    ap.add_argument("--passo", type=float, default=0.1, help="pas entre deux fenêtres (s)")
    ap.add_argument("--lag-olhar", type=float, default=0.25, help="décalage (s) entre le point et l'œil")
    ap.add_argument("--jaw-min", type=float, default=0.10, help="ouverture minimale vue par la caméra pour garder une fenêtre « boca »")
    ap.add_argument("--sem-filtro-camera", action="store_true")
    ap.add_argument("--passa-alta", type=float, default=0.05,
                    help="fréquence de coupure (Hz) du passe-haut sur l'EOG qui enlève la dérive ; 0 = désactivé")
    args = ap.parse_args()

    arquivos = sorted({f for p in args.arquivos for f in (glob.glob(p) or [p])})
    print(f"{len(arquivos)} enregistrement(s) :")
    partes = [processar(f, args.janela, args.passo, args.lag_olhar, not args.sem_filtro_camera, args.jaw_min, args.passa_alta) for f in arquivos]
    partes = [p for p in partes if len(p["y"])]
    if not partes:
        raise SystemExit("Aucune fenêtre étiquetée : vérifier que les fichiers viennent de gravar_sync.py")
    base = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    base["classes"] = np.array(CLASSES)
    # Tâche 1 « geste du visage » : le regard n'est pas un geste (regarder au centre = repos), donc « olhar » compte comme
    # « repouso ». Tâche 2 « regard » : régression sur olhar (x, y), avec olhar_mask.
    base["gestos"] = np.array(["repouso", "dentes", "boca", "sobrancelha"])
    base["gesto"] = np.array([0, 0, 1, 2, 3])[base["y"]]
    base["passa_alta"] = np.array(args.passa_alta)     # passe-haut EOG utilisé : mouse_ia.py doit refaire le même
    np.savez_compressed(args.saida, **base)

    print(f"\nSauvegardé : {args.saida}  ({len(base['y'])} fenêtres, X de forme {base['X'].shape})")
    print("\nTâche « geste du visage » : repouso + olhar comptent comme « repouso » (gesto). Tâche « regard » : fenêtres olhar.")
    print(f"\n{'groupe':18s}" + "".join(f"{c:>13s}" for c in CLASSES))
    for g in dict.fromkeys(base["grupo"]):
        m = base["grupo"] == g
        print(f"{g:18s}" + "".join(f"{int((base['y'][m] == i).sum()):13d}" for i in range(len(CLASSES))))
    tot = [int((base["y"] == i).sum()) for i in range(len(CLASSES))]
    print(f"{'TOTAL':18s}" + "".join(f"{t:13d}" for t in tot))
    faibles = [c for c, t in zip(CLASSES, tot) if t < 60]
    if faibles:
        print(f"\nATTENTION : peu de fenêtres pour {', '.join(faibles)} : enregistrer plus (--reps 3) avant d'entraîner.")
    if len(set(base["grupo"])) < 2:
        print("ATTENTION : un seul enregistrement : le test se fera par blocs de temps (moins fiable). "
              "Idéal : plusieurs sessions / personnes pour séparer l'entraînement du test.")


if __name__ == "__main__":
    main()
