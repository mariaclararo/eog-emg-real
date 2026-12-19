"""Simulateur de sessions : fabrique un enregistrement .npz FAUX au même format que gravar_sync.py.

    python simular_sessao.py --sessao 1                      # dados/sim_s1_<date>.npz
    python simular_sessao.py --sessao 2 --semente 7          # une autre « session » (autres gains, autre niveau de repos)
    python montar_base.py dados/sim_s*.npz                   # puis la suite habituelle (notebook, mouse_ia...)

⚠ DONNÉES SIMULÉES : elles servent UNIQUEMENT à tester la chaîne complète (base, notebook, export du modèle, mouse_ia) sans
casque. Aucun résultat obtenu avec elles ne prouve que le système marche sur de vrais signaux : ne jamais les présenter comme
des résultats. Le nom du groupe commence par « sim » pour qu'on ne les confonde pas avec de vraies sessions.

Le modèle de signal est volontairement simple :
  - EOG : la différence de potentiel entre les électrodes suit la position du regard (avec un retard de 0,25 s), avec un gain,
    une composante continue et une dérive lente DIFFÉRENTS à chaque session (c'est le problème réel entre sessions) ;
  - clignements : impulsions sur la voie verticale ;
  - EMG : bruit à large bande 30-110 Hz pendant les gestes (dents fort, bouche faible, sourcils moyen + saut du potentiel vertical),
    sur les mêmes paires d'électrodes que config.ENOBIO["derivations"] ;
  - secteur 50 Hz et bruit blanc.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config                                                      # noqa: E402
from gravar_sync import construire_roteiro, posicao_alvo, CAM_FIELDS   # noqa: E402

RATE = 500
LAG = 0.25          # s entre le point et l'œil


def bruit_emg(rng, n, fc=(30.0, 110.0)):
    sos = signal.butter(4, [fc[0] / (RATE / 2), fc[1] / (RATE / 2)], "band", output="sos")
    b = signal.sosfilt(sos, rng.normal(0, 1, n))
    return b / b.std()


# ------------------------------------------------------------------------------------------------ profil mesuré sur les VRAIES données
# Mesures sur teste_s2 / teste_s3 (Enobio, 9 déc.) et sur calib_raw.npz / calibration.json (calibration du joystick, 9 déc.).
# Chaque session simulée tire ses propriétés dans ces plages, pour reproduire la variabilité d'une session à l'autre :
#   - niveau continu de l'EOG : de -18 000 à +6 000 µV (s2 : -17650 / -4866 ; calibration : +5917 / -17763) ;
#   - gain du regard (µV par unité de position, après passe-haut 0,05 Hz) : s2 h 153, v 185 (corr. 0,96 / 0,86) ; calibration h ~385 ;
#   - dérive lente de l'EOG : 4000 µV d'amplitude pic à pic en 4,5 min (s2), davantage dans une mauvaise session (s3) ;
#   - clignements : ~1 toutes les 5 s, ~565 µV sur la voie verticale (s2) ;
#   - EMG (30-110 Hz, paire « dents ») : repos 0,6-3 µV, dents 16-34 µV ; la bouche est QUASI INVISIBLE (3,9 contre 3,0 au repos) ;
#   - EMG (paire « sourcils ») : repos 1,5-5 µV, sourcils 6-10 µV ;
#   - sauts du potentiel continu pendant les gestes : sourcils h +522 / v +1441 µV (s2) ; dents v -55 ; bouche v -120 (± grands écarts) ;
#   - secteur 50 Hz : 0,6 µV (s2) jusqu'à 312 µV (s3, mauvais contact).
PROFIL = {
    "gain_h": (110, 380), "gain_v": (60, 220), "h_quebrado_p": 0.4, "dc": (-18000, 6000),
    "deriva_ptp": (3000, 7000), "clig_amp": (100, 450), "clig_periode": 6.0,
    "emg_repos_jaw": (0.6, 3.5), "emg_repos_brow": (1.5, 5.5),
    "dentes_rms": (12, 34), "boca_fator": (1.0, 1.5), "sobr_fator": (1.2, 6.0),
    "saut_sobr_h": (300, 700), "saut_sobr_v": (150, 1700), "saut_dentes_v": 60, "saut_boca_v": 200,
    "secteur": (0.5, 6), "secteur_ruim": 10,
}


def simuler(args):
    rng = np.random.default_rng(args.semente if args.semente is not None else args.sessao)
    P = PROFIL
    U = lambda k: rng.uniform(*P[k])
    ruim = (args.qualidade == "ruim") or (args.qualidade == "aleatoria" and rng.random() < 0.25)   # 1 session sur 4 : mauvais contact (comme s3)
    gain_h, gain_v = U("gain_h"), U("gain_v")
    dc = rng.uniform(*P["dc"], 2)
    derive = U("deriva_ptp") * args.deriva * (2.0 if ruim else 1.0)
    emg_j0, emg_b0 = U("emg_repos_jaw") * args.bruit, U("emg_repos_brow") * args.bruit
    dentes_rms = U("dentes_rms")
    boca_f, sobr_f = U("boca_fator"), U("sobr_fator")
    sinal = lambda: 1.0 if rng.random() > 0.25 else -1.0       # le signe des sauts change d'une session à l'autre (géométrie des électrodes)
    saut_sobr = np.array([sinal() * U("saut_sobr_h"), sinal() * U("saut_sobr_v")])
    secteur = P["secteur_ruim"] if ruim else float(np.exp(rng.uniform(np.log(P["secteur"][0]), np.log(P["secteur"][1]))))

    roteiro = getattr(args, "roteiro", None) or construire_roteiro(args.reps)
    t_ini = 1000.0 + args.sessao * 1e4
    t = t_ini
    f_nomes, f_modos, f_t0, f_t1 = [], [], [], []
    for nome, dur, modo in roteiro:
        f_nomes.append(nome); f_modos.append(modo or ""); f_t0.append(t); f_t1.append(t + dur); t += dur
    t_fim = t + 1.0
    n = int((t_fim - t_ini) * RATE)
    et = t_ini + np.arange(n) / RATE

    # --- cible (50 Hz) ---
    at = np.arange(t_ini, t_fim, 0.02)
    ax = np.zeros(len(at)); ay = np.zeros(len(at))
    fase_i = np.searchsorted(np.array(f_t1), at, side="right").clip(0, len(roteiro) - 1)
    for k, tk in enumerate(at):
        i = fase_i[k]
        modo_i = roteiro[i][2]
        if modo_i and str(modo_i).startswith("calib:"):                      # point fixe de l'écran de calibrate.py (fractions de l'écran)
            pos = tuple(float(v) for v in modo_i[6:].split(","))
        else:
            pos = posicao_alvo(roteiro[i][0], modo_i, tk - f_t0[i])
        ax[k], ay[k] = 2 * pos[0] - 1, 1 - 2 * pos[1]

    # --- regard (avec retard), lissé : les yeux ne sautent pas instantanément ---
    gx = np.interp(et - LAG, at, ax); gy = np.interp(et - LAG, at, ay)
    sos_lp = signal.butter(2, 6 / (RATE / 2), "low", output="sos")
    gx, gy = signal.sosfilt(sos_lp, gx), signal.sosfilt(sos_lp, gy)

    # --- dérive lente (marche aléatoire filtrée) ---
    sos_d = signal.butter(2, 0.05 / (RATE / 2), "low", output="sos")
    def deriv(ptp):
        w = signal.sosfilt(sos_d, np.cumsum(rng.normal(0, 1, n)))
        w = w - w.mean()
        w = w / (np.ptp(w) + 1e-9) * ptp * rng.uniform(0.6, 1.0)
        return w
    # le gain n'est pas constant pendant la session (impédance des électrodes, peau qui sèche) : modulation lente de ±10-20 %
    mod_gain = lambda: 1.0 + rng.uniform(0.05, 0.12) * signal.sosfilt(sos_d, rng.normal(0, 1, n)) / (signal.sosfilt(sos_d, rng.normal(0, 1, n)).std() + 1e-9)
    heog = gain_h * np.clip(mod_gain(), 0.6, 1.4) * gx + dc[0] + deriv(derive)
    veog = gain_v * np.clip(mod_gain(), 0.6, 1.4) * gy + dc[1] + deriv(derive)
    # 0 à 2 « sauts » d'électrode par session (déplacement du câble, mouvement de tête) : marche brusque du niveau continu, 100-600 µV
    for _ in range(rng.integers(0, 3)):
        i = int(rng.uniform(0.1, 0.9) * n)
        heog[i:] += rng.choice([-1, 1]) * rng.uniform(60, 350)
        veog[i:] += rng.choice([-1, 1]) * rng.uniform(60, 350)

    # --- canal horizontal « cassé » : dans les VRAIES sessions s3, s4 et s5 (3 sur 4), la voie 0 dérive de 3,5e5 à 6e5 µV pic à pic (niveau
    # continu 115 000 - 140 000 µV) : contact perdu / saturation. L'EOG horizontal est alors noyé ; seul le vertical reste utilisable
    # (corrélation 0,65-0,82 dans ces sessions). On le reproduit avec la probabilité h_quebrado_p (--h-quebrado oui/non/auto).
    hq = {"oui": True, "non": False}.get(getattr(args, "h_quebrado", "auto"), rng.random() < P["h_quebrado_p"])
    if hq:
        sos_g = signal.butter(2, 0.15 / (RATE / 2), "low", output="sos")
        g = signal.sosfilt(sos_g, np.cumsum(rng.normal(0, 1, n)))
        g = (g - g.mean()) / (np.ptp(g) + 1e-9) * rng.uniform(3.5e5, 6.3e5)
        heog = heog + g + rng.uniform(-20000, 140000)
        heog += rng.normal(0, 400, n)
    # --- clignements (voie verticale surtout) ---
    for tb in np.cumsum(rng.exponential(P["clig_periode"], int(t_fim - t_ini))):
        i = int(tb * RATE)
        if i + 120 < n:
            amp = rng.uniform(*P["clig_amp"]) * rng.choice([1, 1, 1, -1])
            veog[i:i + 120] += amp * np.hanning(120)
            heog[i:i + 120] += 0.1 * amp * np.hanning(120)

    # --- EMG de repos + gestes (paire « dents » = heog, paire « sourcils » = veog en 5 électrodes) ---
    emg_j = emg_j0 * bruit_emg(rng, n)
    emg_b = emg_b0 * bruit_emg(rng, n)
    cam_t = np.arange(t_ini, t_fim, 1 / 30)
    jaw_open = np.full(len(cam_t), 0.01) + rng.normal(0, 0.005, len(cam_t))
    brow_up = np.full(len(cam_t), 0.12) + rng.normal(0, 0.02, len(cam_t))
    sos_saut = signal.butter(2, 4 / (RATE / 2), "low", output="sos")         # les sauts de potentiel montent en ~0,1 s, pas instantanément
    tau_rec = rng.uniform(2.0, 5.0)                                # après le geste, le potentiel revient vers le repos
    for nome, a, b in zip(f_nomes, f_t0, f_t1):
        if nome not in ("dentes", "boca", "sobrancelha"):
            continue
        m = (et >= a + 0.25) & (et < b - 0.1)
        k = np.flatnonzero(m)
        if len(k) == 0:
            continue
        mc = (cam_t >= a + 0.2) & (cam_t < b)
        env = np.hanning(m.sum()) ** 0.3
        # saut du potentiel continu : montée rapide, puis retour exponentiel après le geste
        def saut(dh, dv):
            prof = np.zeros(n)
            prof[k] = env
            tail = np.arange(1, int(8 * RATE) + 1)
            fin = k[-1]
            hi = min(n, fin + 1 + len(tail))
            prof[fin + 1:hi] = np.exp(-tail[:hi - fin - 1] / (tau_rec * RATE))
            prof = signal.sosfilt(sos_saut, prof)
            heog[:] += dh * prof
            veog[:] += dv * prof
        if nome == "dentes":
            emg_j[m] += dentes_rms * env * bruit_emg(rng, m.sum())
            emg_b[m] += dentes_rms * rng.uniform(0.45, 0.65) * env * bruit_emg(rng, m.sum())      # diaphonie vers la paire « sourcils »
            saut(rng.normal(0, 150), rng.normal(-P["saut_dentes_v"], 60))
        elif nome == "boca":
            emg_j[m] += emg_j0 * (boca_f - 1.0) * 2.0 * env * bruit_emg(rng, m.sum())              # presque invisible, comme dans les vraies données
            emg_b[m] += emg_b0 * 0.4 * env * bruit_emg(rng, m.sum())
            saut(rng.normal(0, 100), rng.normal(-120, P["saut_boca_v"]))
            jaw_open[mc] = 0.5
        elif nome == "sobrancelha":
            emg_b[m] += emg_b0 * (sobr_f - 1.0) * env * bruit_emg(rng, m.sum())
            saut(saut_sobr[0] * rng.uniform(0.7, 1.3), saut_sobr[1] * rng.uniform(0.7, 1.3))
            brow_up[mc] = 0.65

    # --- 8 canaux : les paires de config.ENOBIO["derivations"] redonnent heog/veog et les EMG ---
    d = config.ENOBIO["derivations"]
    eeg = rng.normal(0, 0.3, (n, 8))                                         # bruit blanc de fond (faible : le niveau d'EMG de repos est réglé plus haut)
    mains = secteur * np.sin(2 * np.pi * 50 * et + rng.uniform(0, 6.28))
    eeg += mains[:, None] * rng.uniform(0.5, 1.0, 8)[None, :]
    ref = np.zeros((n, 8))
    ref[:, d["heog"][0]] += heog;          ref[:, d["veog"][0]] += veog
    ref[:, d["jaw"][0]] += emg_j;          ref[:, d["brow"][0]] += emg_b
    eeg = (eeg + ref).astype(np.float32)

    # --- caméra (30 Hz) ---
    hx = 0.5 + 0.2 * np.interp(cam_t, et, gx) + rng.normal(0, 0.02, len(cam_t))
    vy = 0.5 - 0.15 * np.interp(cam_t, et, gy) + rng.normal(0, 0.02, len(cam_t))
    cam = {k: np.zeros(len(cam_t), np.float32) for k in CAM_FIELDS}
    cam.update(hx=hx.astype(np.float32), vy=vy.astype(np.float32), jaw_open=jaw_open.astype(np.float32),
               brow_up=brow_up.astype(np.float32))
    cam["open"][:] = 0.3
    dados = {"eeg": eeg, "eeg_t": et, "alvo_t": at, "alvo_x": ax.astype(np.float32), "alvo_y": ay.astype(np.float32),
             "cam_t": cam_t, "fase_nomes": np.array(f_nomes), "fase_modos": np.array(f_modos),
             "fase_t0": np.array(f_t0), "fase_t1": np.array(f_t1),
             "nome": args.nome, "sessao": args.sessao, "rate": float(RATE), "t_inicio": t_ini}
    for k in CAM_FIELDS:
        dados["cam_" + k] = cam[k]
    return dados, dict(h_quebrado=hq, ruim=ruim, gain_h=gain_h, gain_v=gain_v, dc=dc, derive=derive, emg_rep_jaw=emg_j0, emg_rep_brow=emg_b0,
                       dentes=dentes_rms, sobr_fator=sobr_f, saut_sobr=saut_sobr, secteur=secteur)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default="sim", help="nom du groupe ; garder « sim » pour ne pas confondre avec de vraies données")
    ap.add_argument("--sessao", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--semente", type=int, default=None, help="graine (défaut : le numéro de session)")
    ap.add_argument("--deriva", type=float, default=1.0, help="facteur sur la dérive lente de l'EOG (1 = comme les vraies données)")
    ap.add_argument("--qualidade", choices=["aleatoria", "boa", "ruim"], default="aleatoria",
                    help="« ruim » = mauvais contact (dérive x2, secteur 300 µV, comme la session s3) ; « aleatoria » : 1 session sur 4")
    ap.add_argument("--h-quebrado", dest="h_quebrado", choices=["auto", "oui", "non"], default="auto",
                    help="canal horizontal cassé (comme s3-s5 réelles) : auto = 40 %% des sessions")
    ap.add_argument("--bruit", type=float, default=1.0, help="facteur sur le bruit EMG de repos")
    ap.add_argument("--out")
    args = ap.parse_args()
    dados, par = simuler(args)
    out = Path(args.out) if args.out else HERE / "dados" / f"{args.nome}_s{args.sessao}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **dados)
    print(f"SIMULÉ (pas de vraies données) : {out}")
    print("  propriétés de la session :", {k: (np.round(v, 1) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in par.items()})


if __name__ == "__main__":
    main()
