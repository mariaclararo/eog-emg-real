"""
Autotest de l'Enobio via NIC2 : à lancer en premier, après avoir activé le serveur LSL dans NIC2.

    python check_enobio.py                       # liste les flux LSL, puis 10 s de données

    python check_enobio.py --seconds 30 --save test.npz
    python check_enobio.py --name NIC-EEG        # choisir le flux par son nom exact

Affiche :
  1. tous les flux LSL visibles sur le réseau (nom, type, voies, fréquence)
  2. pour le flux choisi : nombre de voies, fréquence nominale ET mesurée, µV moyen / RMS / crête à crête par voie
  3. les 4 signaux dérivés (heog, veog, jaw, brow) tels que le reste du programme les reçoit
"""

import argparse
import sys
import time

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=config.ENOBIO["stream_name"], help="nom exact du flux LSL (défaut : premier flux de type EEG)")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--timeout", type=float, default=8)
    ap.add_argument("--save", default=None, help="enregistrer les voies brutes en .npz")
    args = ap.parse_args()

    try:
        import pylsl
    except ImportError:
        sys.exit("pylsl n'est pas installé :  pip install pylsl")

    print(f"Recherche des flux LSL pendant {args.timeout:g} s ...")
    streams = pylsl.resolve_streams(wait_time=args.timeout)
    if not streams:
        sys.exit("Aucun flux LSL trouvé. Dans NIC2 : appareil connecté (USE THIS DEVICE), protocole chargé et démarré, "
                 "LSL activé dans les paramètres du protocole. Vérifier aussi le pare-feu Windows (réseau privé).")
    for s in streams:
        print(f"  - nom={s.name()!r}  type={s.type()!r}  voies={s.channel_count()}  "
              f"fréquence={s.nominal_srate():g} Hz  source={s.source_id()!r}")

    if args.name:
        sel = [s for s in streams if s.name() == args.name]
    else:
        sel = [s for s in streams if s.type() == config.ENOBIO["stream_type"]]
    if not sel:
        sys.exit("Le flux voulu n'est pas dans la liste ci-dessus (voir --name).")
    info = sel[0]
    n_ch = info.channel_count()
    print(f"\nFlux choisi : {info.name()!r}, {n_ch} voies, {info.nominal_srate():g} Hz")
    if abs(info.nominal_srate() - config.RATE) > 1:
        print(f"!! la fréquence ({info.nominal_srate():g} Hz) diffère de config.RATE ({config.RATE} Hz)")

    inlet = pylsl.StreamInlet(info)
    print(f"Acquisition de {args.seconds:g} s ... (ne bougez pas d'abord, puis serrez les dents / bougez les yeux)")
    rows, stamps = [], []
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        chunk, ts = inlet.pull_chunk(timeout=0.2, max_samples=4096)
        if len(chunk):
            rows.append(np.asarray(chunk, float))
            stamps.append(np.asarray(ts, float))
    inlet.close_stream()
    if not rows:
        sys.exit("Aucun échantillon reçu : le flux est annoncé mais n'envoie rien (protocole non démarré dans NIC2 ?).")
    d, t = np.vstack(rows), np.concatenate(stamps)
    meas = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else float("nan")
    print(f"\n{len(d)} échantillons, fréquence mesurée ≈ {meas:.1f} Hz")
    print("\nvoie   moyenne(µV)    RMS autour de la moyenne   crête à crête")
    for c in range(n_ch):
        x = d[:, c]
        print(f"{c:>4} {x.mean():>12.1f} {x.std():>16.2f} {np.ptp(x):>20.1f}")
    print("\nSignaux dérivés (config.ENOBIO['derivations']) :")
    for s in config.SIGNALS:
        a, b = config.ENOBIO["derivations"][s]
        if max(a, b) >= n_ch:
            print(f"  {s:<5} voie {a} − voie {b} : impossible, le flux n'a que {n_ch} voies")
            continue
        x = d[:, a] - d[:, b]
        print(f"  {s:<5} voie {a} − voie {b} : moyenne {x.mean():9.1f}  RMS {x.std():8.2f}  crête à crête {np.ptp(x):9.1f} µV")
    big = [c for c in range(n_ch) if np.ptp(d[:, c]) > 100000]
    if big:
        print(f"\n!! voies {big} : crête à crête > 100 000 µV, électrode probablement non connectée ou mal posée")
    if args.save:
        np.savez(args.save, data=d, t=t)
        print(f"enregistré dans {args.save}")


if __name__ == "__main__":
    main()
