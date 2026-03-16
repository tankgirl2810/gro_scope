"""
Vinyl Scope - Desktop Simulator
================================
Play music on your computer, visualize it as an oscilloscope.
Keyboard: ←→ H-Scale | ↑↓ V-Scale | Tab Mode | S Shuffle | F Fullscreen | Esc Quit

Usage:
  pip install pygame numpy sounddevice
  python vinyl_scope_desktop.py [--device ID] [--list-devices] [--fullscreen]
"""

import sys, math, argparse, threading
import numpy as np
import pygame
import sounddevice as sd

#Config 
RATE, BUFSZ, SIZE = 44100, 2048, (1280, 720)
MODES = ["Waveform", "Lissajous", "Frequency Bars", "Circular Scope"]
COLORS = [(0, 255, 100), (0, 200, 255), (255, 140, 0), (255, 0, 200)]

#State
state = dict(h=1.0, v=1.0, mode=0, shuffle=False, silence=0)
buf = np.zeros(BUFSZ)
lock = threading.Lock()


def audio_cb(indata, frames, t, status):
    global buf
    with lock:
        buf = indata[:, 0].copy()


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def detect_silence(data, thresh=0.01, need=215): # test the need to be higher for transitions
    rms = np.sqrt(np.mean(data ** 2))
    state["silence"] = state["silence"] + 1 if rms < thresh else 0
    return state["silence"] >= need


# Drawing Helpers
def grid(surf, w, h, color, cols=10, rows=8):
    for i in range(cols + 1):
        pygame.draw.line(surf, color, (w * i // cols, 0), (w * i // cols, h))
    for i in range(rows + 1):
        pygame.draw.line(surf, color, (0, h * i // rows), (w, h * i // rows))


def traced_line(surf, color, points, width=2, glow=5):
    if len(points) < 2:
        return
    r, g, b = color
    pygame.draw.lines(surf, (r // 3, g // 3, b // 3), False, points, glow)
    pygame.draw.lines(surf, color, False, points, width)


def fade(surf, alpha=40):
    f = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    f.fill((5, 5, 5, alpha))
    surf.blit(f, (0, 0))


# Visualisers
def draw_waveform(surf, data, w, h):
    surf.fill((5, 5, 5))
    grid(surf, w, h, (0, 30, 0))
    mid, n = h // 2, max(10, int(len(data) * state["h"]))
    step = max(1, len(data) // n)
    pts = [(int(i / n * w), clamp(int(mid - data[i] * state["v"] * mid), 0, h - 1))
           for i in range(0, min(n, len(data)), step)]
    traced_line(surf, COLORS[0], pts)


def draw_lissajous(surf, data, w, h):
    fade(surf)
    cx, cy, d = w // 2, h // 2, len(data) // 4
    v = state["v"]
    pts = [(int(cx + data[i] * v * cx * .8), int(cy + data[i + d] * v * cy * .8))
           for i in range(0, len(data) - d, 2)]
    traced_line(surf, COLORS[1], pts)


def draw_freq_bars(surf, data, w, h):
    surf.fill((5, 5, 5))
    grid(surf, w, h, (20, 15, 0))
    fft = np.abs(np.fft.rfft(data * np.hanning(len(data))))[: len(data) // 4]
    nbars = clamp(int(32 * state["h"]), 8, 128)
    bw, chunk = w // nbars, max(1, len(fft) // nbars)
    for i in range(nbars):
        mag = np.mean(fft[i * chunk: (i + 1) * chunk])
        bh = min(int(mag * state["v"] * h * 4), h)
        ratio = bh / h
        r, g = min(255, int(ratio * 510)), min(255, int((1 - ratio) * 400))
        pygame.draw.rect(surf, (r // 4, g // 4, 0), (i * bw + 2, h - bh - 2, max(1, bw - 4), bh + 4))
        pygame.draw.rect(surf, (r, g, 0), (i * bw + 2, h - bh, max(1, bw - 4), bh))


def draw_circular(surf, data, w, h):
    fade(surf, 50)
    cx, cy, base = w // 2, h // 2, min(w, h) * 0.2
    step, v = max(1, len(data) // 360), state["v"]
    pts = []
    for deg in range(360):
        a = math.radians(deg)
        r = base + data[min(deg * step, len(data) - 1)] * v * base * 1.5
        pts.append((int(cx + r * math.cos(a)), int(cy + r * math.sin(a))))
    if len(pts) > 2:
        r, g, b = COLORS[3]
        pygame.draw.polygon(surf, (r // 3, g // 3, b // 3), pts, 5)
        pygame.draw.polygon(surf, COLORS[3], pts, 2)


DRAWERS = [draw_waveform, draw_lissajous, draw_freq_bars, draw_circular]

# Key Bindings
KEYS = {
    pygame.K_LEFT:  lambda: state.update(h=clamp(state["h"] - 0.25, 0.25, 4)),
    pygame.K_RIGHT: lambda: state.update(h=clamp(state["h"] + 0.25, 0.25, 4)),
    pygame.K_UP:    lambda: state.update(v=clamp(state["v"] + 0.25, 0.25, 4)),
    pygame.K_DOWN:  lambda: state.update(v=clamp(state["v"] - 0.25, 0.25, 4)),
    pygame.K_TAB:   lambda: state.update(mode=(state["mode"] + 1) % len(MODES)),
    pygame.K_s:     lambda: state.update(shuffle=not state["shuffle"]),
}


# Main
def main():
    parser = argparse.ArgumentParser(description="Vinyl Scope Desktop")
    parser.add_argument("--device", default=None, help="Audio device name or index")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        sys.exit(0)

    dev = args.device
    try:
        dev = int(dev)
    except (TypeError, ValueError):
        pass

    stream = sd.InputStream(device=dev, samplerate=RATE, channels=1,
                            blocksize=BUFSZ, callback=audio_cb)
    pygame.init()
    fs = args.fullscreen
    screen = pygame.display.set_mode(SIZE, pygame.FULLSCREEN if fs else 0)
    pygame.display.set_caption("Vinyl Scope")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 16)
    hint_font = pygame.font.SysFont("monospace", 13)
    persist = pygame.Surface(SIZE)
    persist.fill((5, 5, 5))

    stream.start()
    running = True

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_f:
                    fs = not fs
                    screen = pygame.display.set_mode(SIZE, pygame.FULLSCREEN if fs else 0)
                elif ev.key in KEYS:
                    KEYS[ev.key]()

        with lock:
            data = buf.copy()

        if state["shuffle"] and detect_silence(data):
            state["mode"] = (state["mode"] + 1) % len(MODES)

        w, h = screen.get_size()
        m = state["mode"]

        if m in (1, 3):  # trail modes use persistent surface
            if persist.get_size() != (w, h):
                persist = pygame.Surface((w, h))
                persist.fill((5, 5, 5))
            DRAWERS[m](persist, data, w, h)
            screen.blit(persist, (0, 0))
        else:
            DRAWERS[m](screen, data, w, h)
            persist.fill((5, 5, 5))

        # HUD
        screen.blit(font.render(MODES[m], True, COLORS[m]), (16, 12))
        info = f"H:{state['h']:.2f}x  V:{state['v']:.2f}x  Shuffle:{'ON' if state['shuffle'] else 'OFF'}"
        screen.blit(font.render(info, True, (60, 60, 60)), (16, h - 28))
        for i, t in enumerate(["←→ H-Scale", "↑↓ V-Scale", "Tab Mode", "S Shuffle", "F Full", "Esc Quit"]):
            txt = hint_font.render(t, True, (35, 35, 35))
            screen.blit(txt, (w - txt.get_width() - 16, 12 + i * 18))

        pygame.display.flip()
        clock.tick(60)

    stream.stop()
    pygame.quit()


if __name__ == "__main__":
    main()