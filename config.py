from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------- Matériel ----------
import os
DLL_PATH = os.environ.get("EEGO_DLL", str(HERE / "sdk" / "windows" / "64bit" / "eego-SDK.dll"))
RATE = 500                 # Hz ; l'EE-410 accepte 500/512/1000/1024/2000/2048 ; l'EMG monte jusqu'à 200 Hz, sous la fréquence de Nyquist (250 Hz)
BIPOLAR_RANGE = 1.5        # V ; choix 4 / 1.5 / 0.7 / 0.35 ; 1.5 suffit pour EOG + EMG sans saturer

# Fonction → voie de l'amplificateur (à partir de 0 : la « voie 1 » du XE-293 = 0)
# "5pads" quand on a peu d'électrodes : seulement les voies 1, 2 et GND (5 électrodes) ;
#   l'EMG des dents est pris dans les hautes fréquences de la voie 1 (les électrodes des coins des yeux
#   sont sur le muscle temporal, qui se contracte quand on serre les dents),
#   l'EMG des sourcils dans les hautes fréquences de la voie 2 (l'électrode au-dessus du sourcil est sur le frontal).
# "9pads" quand on a assez d'électrodes : voies 3 et 4 posées séparément sur le masséter et le frontal, EMG plus propre.
LAYOUT = os.environ.get("EEGO_LAYOUT", "5pads")
CHANNELS = {
    "9pads": {"heog": 0, "veog": 1, "jaw": 2, "brow": 3},
    "5pads": {"heog": 0, "veog": 1, "jaw": 0, "brow": 1},
}[LAYOUT]
SIGNALS = ["heog", "veog", "jaw", "brow"]   # ordre interne des signaux

# ---------- Choix de l'équipement ----------
#   "eego"   : amplificateur eemagine EE-410 (SDK C, voir eego.py)            [défaut]
#   "enobio" : Neuroelectrics Enobio, via le logiciel NIC2 et le flux LSL (voir source.EnobioSource)
# Pour changer sans modifier le fichier :  set EEG_DEVICE=enobio
DEVICE = os.environ.get("EEG_DEVICE", "enobio")

# Enobio : chaque voie du flux LSL est mesurée par rapport au CMS (référence commune), alors que les voies de l'eego
# étaient bipolaires. Un signal bipolaire est donc la différence de deux voies (a, b) : signal = voie[a] − voie[b]
# (voies numérotées à partir de 0, dans l'ordre du flux). Mêmes polarités que le montage eego :
#   heog = voie 0 (coin externe de l'œil droit) − voie 1 (coin externe de l'œil gauche)
#   veog = voie 2 (au-dessus du sourcil gauche) − voie 3 (sous l'œil gauche)
# "5pads" : 4 électrodes + CMS/DRL ; l'EMG est pris dans les hautes fréquences des mêmes paires que l'EOG
# "9pads" : jaw = voies 4 − 5 (masséter), brow = voies 6 − 7 (front), ce qui utilise les 8 voies de l'Enobio 8
ENOBIO = {
    "stream_name": os.environ.get("ENOBIO_STREAM"),   # nom complet du flux LSL, par ex. "NIC-EEG" ; None = chercher le type "EEG"
    "stream_type": "EEG",
    "timeout": 15.0,                                  # s ; attente du flux LSL
    "derivations": {
        "5pads": {"heog": (0, 1), "veog": (2, 3), "jaw": (0, 1), "brow": (2, 3)},
        "9pads": {"heog": (0, 1), "veog": (2, 3), "jaw": (4, 5), "brow": (6, 7)},
    }[LAYOUT],
}

# ---------- Filtrage ----------
EOG_LOWPASS = 10.0         # Hz ; l'EOG ne garde que les variations lentes (composante continue conservée)
# Passe-haut très lent sur l'EOG (Hz) ; 0 = désactivé (comportement d'origine). L'EOG de l'Enobio dérive de centaines de µV
# pendant une session, bien plus que le signal utile (±60 µV) : 0.05 Hz enlève cette dérive, mais un regard tenu décroît
# alors avec une constante de temps d'environ 3 s. La valeur doit être IDENTIQUE à l'enregistrement de la
# base (montar_base.py --passa-alta) et à l'utilisation. Pour l'activer : set EEG_EOG_HP=0.05.
EOG_HIGHPASS = float(os.environ.get("EEG_EOG_HP", "0"))
EMG_BAND = (30.0, 110.0) if DEVICE == "enobio" else (30.0, 200.0)   # Hz ; passe-bande EMG
NOTCH = 50.0               # Hz ; secteur (50 Hz en Europe/Chine) et ses harmoniques
EMG_ENV_WIN = 0.10         # s ; fenêtre de l'enveloppe EMG (RMS glissante)

CONTROL = {"loop_dt": 0.02}   # s ; période de la boucle de contrôle (utilisée par mouse_ia.py)