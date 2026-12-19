
import ctypes
import sys
import threading

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


user32 = ctypes.windll.user32  # bibliothèque de fenêtres de Windows
VK_ESCAPE, VK_F8 = 0x1B, 0x77
LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP = 0x02, 0x04, 0x08, 0x10


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def move_mouse(dx, dy, W, H):
    p = POINT()
    user32.GetCursorPos(ctypes.byref(p))  # lit la position actuelle, ajoute le déplacement, puis SetCursorPos borné à l'écran (np.clip)
    user32.SetCursorPos(int(np.clip(p.x + dx, 0, W - 1)), int(np.clip(p.y + dy, 0, H - 1)))


# mouse_event envoie des événements (appui et relâchement)
def click(button):
    down, up = (LEFTDOWN, LEFTUP) if button == "left" else (RIGHTDOWN, RIGHTUP)
    user32.mouse_event(down, 0, 0, 0, 0)
    user32.mouse_event(up, 0, 0, 0, 0)

# winsound.Beep est bloquant : on l'exécute dans un thread
def beep(freq, ms=120):
    import winsound
    threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()


# GetAsyncKeyState lit le clavier de tout le système (même sans fenêtre au premier plan) : F8 et Échap restent utilisables.
# & 0x0001 : la touche a-t-elle été pressée depuis la dernière interrogation ?
def key_pressed(vk):
    return bool(user32.GetAsyncKeyState(vk) & 0x0001)   # pressée depuis la dernière interrogation



