"""Interactive layout tool for an origami-crane wall spiral (all units in cm).

Run:  .venv/bin/python crane_wall.py
Save: .venv/bin/python crane_wall.py --save out.png

AUTO view:   every spiral arm holds ONE colour, sorted small -> large from the centre out.
MANUAL view: drag cranes out of the tray onto the wall; scroll (or A / D) rotates the
             crane under the cursor; drop a crane back in the tray to remove it.
"Save" writes crane_wall_settings.json and crane_wall_positions.csv next to this script.
"""
import sys
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "crane_wall_settings.json"
POSITIONS_FILE = HERE / "crane_wall_positions.csv"

# ---------- crane data ----------
SIZES = {"L": 15.0, "M": 13.0, "S": 10.5}           # paper side, cm
SIZE_NAME = {"L": "Large", "M": "Medium", "S": "Small"}
WING_RATIO = 12.0 / 15.0                             # wingspan / paper side (given)
LENGTH_RATIO = 0.90                                  # beak-to-tail / paper side (estimate)

COLORS = {
    "p1": "#F6C5DA", "p2": "#D79FD3", "p3": "#9C62B0",   # pink -> lavender (p3 darkest)
    "y1": "#FBF0A6", "y2": "#F1D064", "y3": "#D4AF37",   # pale yellow -> gold
    "G": "#A6E3C8", "B": "#A8D4F2",                      # minors: mint, light blue
}
COLOR_KEYS = list(COLORS)
MAJORS = ["p1", "p2", "p3", "y1", "y2", "y3"]
STOCK_MAJOR = {"S": 2, "M": 2, "L": 2}
STOCK_MINOR = {"S": 1, "M": 1, "L": 2}
N_MAX = 24             # upper limit of the per-arm crane slider
DEFAULT_ORDER = ["p1", "y1", "p2", "y2", "p3", "y3", "G", "B"]
MAX_ARMS = 12
ART_W, ART_H = 100.0, 80.0                           # target artwork rectangle
TRAY = (58.0, -60.0, 54.0, 120.0)                    # manual-view tray box: x0, y0, w, h
AUTO_VIEW = ((-75, 75), (-60, 60))
MANUAL_VIEW = ((-62, 114), (-62, 62))


def stock_sizes(col, extra_major=0, extra_minor=0):
    """Sizes available for a colour, small -> large. Extras are added per size."""
    if col in MAJORS:
        stock = {k: v + extra_major for k, v in STOCK_MAJOR.items()}
    else:
        stock = {k: v + extra_minor for k, v in STOCK_MINOR.items()}
    return [sz for sz in "SML" for _ in range(stock[sz])]


def new_arm(color, **kw):
    a = dict(color=color, n=99, dang=0.0, dr=0.0, dpitch=0.0,
             dgap=0.0, dtilt=0.0, mirror=False)
    a.update(kw)
    return a


# ---------- presets ----------
PRESETS = {
    # pink family p1->p3 on one side, yellow family y3->y1 on the other; the mint and
    # blue arms sit where the two gradients meet (dark meets dark, light meets light)
    "Two-tone halves": dict(
        g=dict(arms=8, r0=12.0, pitch=80.0, gap=2.5, tilt=0.0, rot=0.0),
        arms=[new_arm(c) for c in ["p1", "p2", "p3", "G", "y3", "y2", "y1", "B"]]),
    # pink and yellow arms alternate, each family deepening around the circle
    "Alternating": dict(
        g=dict(arms=6, r0=12.0, pitch=70.0, gap=2.0, tilt=0.0, rot=0.0),
        arms=[new_arm(c) for c in ["p1", "y1", "p2", "y2", "p3", "y3"]]),
}


# ---------- geometry ----------
def crane_polys(size):
    """Top-down outlines (body, wingL, wingR) in local coords, head toward +x."""
    s = size
    L = LENGTH_RATIO * s
    hw = WING_RATIO * s / 2
    x = lambda f: f * L
    body = [(x(-.5), 0), (x(-.2), .09 * s), (x(.15), .08 * s),
            (x(.38), .025 * s), (x(.5), 0), (x(.38), -.025 * s),
            (x(.15), -.08 * s), (x(-.2), -.09 * s)]
    wing_r = [(x(.12), .04 * s), (x(-.28), hw), (x(-.30), hw * .93), (x(-.22), .05 * s)]
    wing_l = [(a, -b) for a, b in wing_r]
    return body, wing_l, wing_r


def shade(hexc, f):
    c = np.array(matplotlib.colors.to_rgb(hexc))
    return tuple(np.clip(c * f, 0, 1))


def layout(arms, g):
    """Returns (placed, paths). placed: list of dicts, paths: one xy array per arm."""
    k = len(arms)
    users = {}
    for i, a in enumerate(arms):
        users.setdefault(a["color"], []).append(i)
    placed, paths = [], []
    for i, a in enumerate(arms):
        col = a["color"]
        mates = users[col]
        items = stock_sizes(col, g.get("eM", 0), g.get("em", 0))[mates.index(i)::len(mates)]
        n = min(int(a["n"]), len(items))
        if n < len(items):
            idx = np.linspace(0, len(items) - 1, n).round().astype(int) if n else []
            items = [items[t] for t in idx]
        r0 = max(g["r0"] + a["dr"], 1.0)
        b = (g["pitch"] + a["dpitch"]) / (2 * np.pi)
        sg = -1 if a["mirror"] else 1
        base = 2 * np.pi * i / k + np.radians(g["rot"] + a["dang"])
        phi = np.radians(g["tilt"] + a["dtilt"])
        gap = g["gap"] + a["dgap"]
        theta, prev = 0.0, None
        for j, sz in enumerate(items):
            s = SIZES[sz]
            ext = LENGTH_RATIO * s * abs(np.cos(phi)) + WING_RATIO * s * abs(np.sin(phi))
            ext = max(ext, 0.35 * s)
            if prev is not None:
                d = max(0.5 * (ext + prev) * 0.8 + gap, 0.5)
                for _ in range(3):
                    r = max(r0 + b * theta, 1.0)
                    theta += d / np.hypot(r, b) / 3
            prev = ext
            r = max(r0 + b * theta, 1.0)
            ang = base + sg * theta
            heading = ang + np.arctan2(sg * r, b) + phi
            placed.append(dict(x=r * np.cos(ang), y=r * np.sin(ang), h=heading, col=col,
                               sz=sz, arm=i + 1, idx=j + 1, n=len(items), r=r))
        th = np.linspace(0, theta, 40)
        rr = np.maximum(r0 + b * th, 1.0)
        paths.append(np.c_[rr * np.cos(base + sg * th), rr * np.sin(base + sg * th)])
    return placed, paths


def make_polys(placed):
    polys, colors, edges = [], [], []
    for p in placed:
        body, wl, wr = crane_polys(SIZES[p["sz"]])
        c, s_ = np.cos(p["h"]), np.sin(p["h"])
        R = np.array([[c, -s_], [s_, c]])
        sc = p.get("scale", 1.0)
        base = COLORS[p["col"]]
        for pts, f in ((wl, 0.88), (wr, 1.0), (body, 0.72)):
            polys.append(np.array(pts) * sc @ R.T + [p["x"], p["y"]])
            colors.append(shade(base, f))
            edges.append(shade(base, 0.55))
    return polys, colors, edges


def nearest_crane(cranes, x, y, reach=0.4):
    """Crane whose centre is closest to (x, y), if within `reach` of its drawn paper size."""
    best, bd = None, 1e9
    for p in cranes:
        d = np.hypot(p["x"] - x, p["y"] - y)
        if d < reach * SIZES[p["sz"]] * p.get("scale", 1.0) and d < bd:
            best, bd = p, d
    return best


def size_line(p):
    s = SIZES[p["sz"]]
    return f"{p['col']}  {SIZE_NAME[p['sz']]} ({s:g} cm paper, {WING_RATIO * s:.1f} cm wingspan)"


def where_lines(p):
    return (f"x {p['x']:.1f}, y {p['y']:.1f} cm from origin\n"
            f"wall: {p['x'] + ART_W / 2:.1f} right, {p['y'] + ART_H / 2:.1f} up from bottom-left\n"
            f"facing {np.degrees(p['h']) % 360:.0f} deg")


def tooltip(p):
    return (f"{size_line(p)}\narm {p['arm']}, crane {p['idx']} of {p['n']} from centre\n"
            f"{where_lines(p)}\nradius {p['r']:.1f} cm")


def tooltip_manual(p):
    if p["tray"]:
        return f"{size_line(p)}\n{p['id']}  (in tray, drag it onto the wall)"
    return f"{size_line(p)}\n{p['id']}\n{where_lines(p)}"


def tray_slots(n):
    """Grid slot centres + drawn scale for n cranes inside the tray box."""
    x0, y0, w, h = TRAY
    pad, title = 3.0, 7.0
    aw, ah = w - 2 * pad, h - 2 * pad - title
    cell = min(11.0, (aw * ah / max(n, 1)) ** 0.5 * 0.97)
    while True:
        cols = max(1, int(aw // cell))
        rows = int(np.ceil(n / cols)) if n else 0
        if rows * cell <= ah or cell < 3:
            break
        cell *= 0.95
    left = x0 + pad + (aw - cols * cell) / 2
    top = y0 + h - pad - title
    slots = [(left + (i % cols + 0.5) * cell, top - (i // cols + 0.5) * cell) for i in range(n)]
    return slots, 0.8 * cell / SIZES["L"]


# ---------- UI ----------
def main():
    fig = plt.figure(figsize=(15, 8.6))
    fig.patch.set_facecolor("#222")
    ax = fig.add_axes([0.37, 0.05, 0.62, 0.92], facecolor="#444")
    ax.add_patch(Rectangle((-ART_W / 2, -ART_H / 2), ART_W, ART_H, color="black", zorder=0))
    tray_box = Rectangle(TRAY[:2], TRAY[2], TRAY[3], fc="#1b1b1b", ec="#8a6", lw=1.5, zorder=0, visible=False)
    ax.add_patch(tray_box)
    tray_title = ax.text(TRAY[0] + TRAY[2] / 2, TRAY[1] + TRAY[3] - 4.5, "CRANE TRAY", color="#8a6",
                         ha="center", fontsize=9, weight="bold", visible=False)
    ax.set_aspect("equal")
    ax.grid(True, color="#777", lw=0.4, alpha=0.6)
    ax.tick_params(colors="#ccc")
    ax.set_xlim(*AUTO_VIEW[0]); ax.set_ylim(*AUTO_VIEW[1])
    ax.set_xlabel("cm", color="#ccc")
    pc = PolyCollection([], linewidths=0.4, zorder=2)
    ax.add_collection(pc)
    (armline,) = ax.plot([], [], color="white", lw=0.8, ls="--", alpha=0.6, zorder=3)
    (ring,) = ax.plot([], [], "o", mfc="none", mec="white", ms=22, mew=1.5, zorder=4)
    armtxt = [ax.text(0, 0, "", color="white", fontsize=9, ha="center", va="center", zorder=6,
                      bbox=dict(boxstyle="circle,pad=0.2", fc="#555", ec="none")) for _ in range(MAX_ARMS)]
    info = ax.text(0.01, 0.01, "", transform=ax.transAxes, color="#ddd", fontsize=8, va="bottom", zorder=7)
    tip = ax.annotate("", xy=(0, 0), xytext=(14, 14), textcoords="offset points", fontsize=8,
                      color="white", zorder=10, va="bottom", annotation_clip=False,
                      bbox=dict(boxstyle="round", fc="#111", ec="#aaa", alpha=0.92))
    tip.set_visible(False)
    status = fig.text(0.012, 0.015, "", color="#fd6", fontsize=8)

    state = dict(arms=[], sel=0, placed=[], hover=None, hover_c=None, busy=False,
                 mode="auto", manual=[], drag=None)

    def mk_slider(label, lo, hi, v0, step, x, y):
        sax = fig.add_axes([x, y, 0.07, 0.022])
        s = Slider(sax, label, lo, hi, valinit=v0, valstep=step, color="#8a6")
        s.label.set_color("#ddd"); s.valtext.set_color("#ddd"); s.label.set_fontsize(8)
        return s

    def mk_button(rect, text):
        b = Button(fig.add_axes(rect), text, color="#444", hovercolor="#666")
        b.label.set_color("#ddd"); b.label.set_fontsize(8)
        return b

    def quiet_set(slider, v):
        slider.eventson = False
        slider.set_val(v)
        slider.eventson = True

    fig.text(0.015, 0.965, "GLOBAL", color="#8a6", fontsize=9, weight="bold")
    gspec = [("arms", 1, MAX_ARMS, 8, 1), ("start radius", 0, 40, 12, 0.5), ("pitch", 0, 160, 80, 0.5),
             ("crane gap", -6, 12, 2.5, 0.25), ("tilt", -180, 180, 0, 1), ("rotate", 0, 360, 0, 1),
             ("extra major", 0, 4, 0, 1), ("extra minor", 0, 6, 0, 1)]
    G = {}
    for i, (lab, lo, hi, v0, st) in enumerate(gspec):
        G[lab] = mk_slider(lab, lo, hi, v0, st, 0.075, 0.93 - i * 0.045)

    fig.text(0.015, 0.56, "PATTERN PRESET", color="#8a6", fontsize=9, weight="bold")
    pax = fig.add_axes([0.012, 0.45, 0.14, 0.10], facecolor="#333")
    preset_radio = RadioButtons(pax, list(PRESETS), active=0)
    for t in preset_radio.labels:
        t.set_color("#ddd"); t.set_fontsize(8)

    mode_btn = mk_button([0.012, 0.385, 0.14, 0.04], "switch to MANUAL view")
    save_btn = mk_button([0.012, 0.335, 0.067, 0.04], "save")
    load_btn = mk_button([0.085, 0.335, 0.067, 0.04], "load")
    fig.text(0.015, 0.295, "MANUAL VIEW", color="#8a6", fontsize=9, weight="bold")
    copy_btn = mk_button([0.012, 0.24, 0.14, 0.04], "copy auto layout")
    tray_btn = mk_button([0.012, 0.19, 0.14, 0.04], "all cranes to tray")
    fig.text(0.015, 0.075, "drag: move crane\nscroll or A / D: rotate\ndrop in tray: remove\n"
             "sliders do not affect manual view;\n'all to tray' re-reads the extras",
             color="#aaa", fontsize=7.5, va="bottom")

    fig.text(0.185, 0.965, "SELECTED ARM", color="#8a6", fontsize=9, weight="bold")
    A = {}
    aspec = [("edit arm", 1, 8, 1, 1), ("arm cranes", 0, N_MAX, N_MAX, 1), ("d angle", -180, 180, 0, 1),
             ("d radius", -20, 20, 0, 0.5), ("d pitch", -40, 40, 0, 0.5), ("d gap", -6, 12, 0, 0.25),
             ("d tilt", -180, 180, 0, 1)]
    for i, (lab, lo, hi, v0, st) in enumerate(aspec):
        A[lab] = mk_slider(lab, lo, hi, v0, st, 0.255, 0.93 - i * 0.045)
    A["edit arm"].valtext.set_color("#fd6")

    fig.text(0.185, 0.60, "arm colour", color="#ddd", fontsize=8)
    cax = fig.add_axes([0.185, 0.36, 0.08, 0.235], facecolor="#333")
    color_radio = RadioButtons(cax, COLOR_KEYS, active=0)
    for t, c in zip(color_radio.labels, COLOR_KEYS):
        t.set_color(COLORS[c]); t.set_fontsize(9)
    max_ = fig.add_axes([0.285, 0.52, 0.08, 0.05], facecolor="#333")
    mirror_cb = CheckButtons(max_, ["mirror arm"], [False])
    mirror_cb.labels[0].set_color("#ddd"); mirror_cb.labels[0].set_fontsize(8)
    reset_btn = mk_button([0.285, 0.46, 0.075, 0.04], "reset arm")

    def sel_arm():
        return state["arms"][state["sel"]]

    def gvals():
        return dict(arms=int(G["arms"].val), r0=G["start radius"].val, pitch=G["pitch"].val,
                    gap=G["crane gap"].val, tilt=G["tilt"].val, rot=G["rotate"].val,
                    eM=int(G["extra major"].val), em=int(G["extra minor"].val))

    def sync_arm_ui():
        """Push the selected arm's values into the per-arm widgets."""
        k = len(state["arms"])
        state["sel"] = min(state["sel"], k - 1)
        a = sel_arm()
        state["busy"] = True
        es = A["edit arm"]
        es.valmax = max(k, 2); es.ax.set_xlim(es.valmin, es.valmax)
        quiet_set(es, state["sel"] + 1)
        for lab, key in (("arm cranes", "n"), ("d angle", "dang"), ("d radius", "dr"),
                         ("d pitch", "dpitch"), ("d gap", "dgap"), ("d tilt", "dtilt")):
            quiet_set(A[lab], min(a[key], N_MAX) if key == "n" else a[key])
        color_radio.set_active(COLOR_KEYS.index(a["color"]))
        if mirror_cb.get_status()[0] != a["mirror"]:
            mirror_cb.set_active(0)
        state["busy"] = False

    def clear_hover():
        state["hover"] = None; state["hover_c"] = None
        ring.set_data([], []); tip.set_visible(False)

    # ----- auto view -----
    def update_auto():
        placed, paths = layout(state["arms"], gvals())
        state["placed"] = placed
        polys, fc, ec = make_polys(placed)
        pc.set_verts(polys); pc.set_facecolor(fc); pc.set_edgecolor(ec)
        sp = paths[state["sel"]]
        armline.set_data(sp[:, 0], sp[:, 1])
        for i, t in enumerate(armtxt):
            if i < len(paths):
                end = paths[i][-1]
                r = np.hypot(*end) or 1
                t.set_position(end * (1 + 11 / r)); t.set_text(str(i + 1))
                t.set_color("#fd6" if i == state["sel"] else "white"); t.set_visible(True)
            else:
                t.set_visible(False)
        w = h = 0
        if polys:
            allp = np.concatenate(polys)
            w = np.ptp(allp[:, 0]); h = np.ptp(allp[:, 1])
        nmaj = sum(1 for p in placed if p["col"] in MAJORS)
        sz = {s: sum(1 for p in placed if p["sz"] == s) for s in "LMS"}
        info.set_text(f"AUTO: placed {len(placed)} cranes (L {sz['L']}, M {sz['M']}, S {sz['S']}; "
                      f"majors {nmaj}, minors {len(placed) - nmaj})   "
                      f"extent {w:.0f} x {h:.0f} cm   target {ART_W:.0f} x {ART_H:.0f}\n"
                      + "  ".join(f"arm{i + 1}:{a['color']}x{sum(1 for p in placed if p['arm'] == i + 1)}"
                                  for i, a in enumerate(state["arms"])))
        clear_hover()
        fig.canvas.draw_idle()

    # ----- manual view -----
    def retray():
        tr = [c for c in state["manual"] if c["tray"]]
        tr.sort(key=lambda c: (COLOR_KEYS.index(c["col"]), "SML".index(c["sz"]), c["id"]))
        slots, sc = tray_slots(len(tr))
        for c, (x, y) in zip(tr, slots):
            c.update(x=x, y=y, h=np.pi / 2, scale=sc)
        for c in state["manual"]:
            if not c["tray"]:
                c["scale"] = 1.0

    def reset_manual(copy_auto):
        g = gvals()
        manual, counts = [], {}
        for col in COLOR_KEYS:
            for sz in stock_sizes(col, g["eM"], g["em"]):
                counts[(col, sz)] = counts.get((col, sz), 0) + 1
                manual.append(dict(id=f"{col}-{sz}{counts[(col, sz)]}", col=col, sz=sz, x=0.0, y=0.0,
                                   h=np.pi / 2, tray=True, scale=1.0))
        if copy_auto:
            free = {}
            for c in manual:
                free.setdefault((c["col"], c["sz"]), []).append(c)
            for p in layout(state["arms"], g)[0]:
                c = free[(p["col"], p["sz"])].pop(0)
                c.update(x=float(p["x"]), y=float(p["y"]), h=float(p["h"]), tray=False)
        state["manual"] = manual
        retray()

    def update_manual():
        order = [c for c in state["manual"] if c["tray"]] + \
                [c for c in state["manual"] if not c["tray"] and c is not state["drag"]]
        if state["drag"] is not None:
            order.append(state["drag"])
        polys, fc, ec = make_polys(order)
        pc.set_verts(polys); pc.set_facecolor(fc); pc.set_edgecolor(ec)
        on_wall = [c for c in state["manual"] if not c["tray"]]
        w = h = 0
        if on_wall:
            allp = np.concatenate(make_polys(on_wall)[0])
            w = np.ptp(allp[:, 0]); h = np.ptp(allp[:, 1])
        nmaj = sum(1 for c in on_wall if c["col"] in MAJORS)
        tray_left = {k: sum(1 for c in state["manual"] if c["tray"] and c["col"] == k) for k in COLOR_KEYS}
        info.set_text(f"MANUAL: {len(on_wall)} on wall (majors {nmaj}, minors {len(on_wall) - nmaj}), "
                      f"{len(state['manual']) - len(on_wall)} in tray   extent {w:.0f} x {h:.0f} cm   "
                      f"target {ART_W:.0f} x {ART_H:.0f}\nin tray: "
                      + "  ".join(f"{k}:{n}" for k, n in tray_left.items()))
        fig.canvas.draw_idle()

    def update(_=None):
        if state["busy"] or state["mode"] != "auto":
            return
        update_auto()

    def set_mode(mode):
        state["mode"] = mode
        manual = mode == "manual"
        view = MANUAL_VIEW if manual else AUTO_VIEW
        ax.set_xlim(*view[0]); ax.set_ylim(*view[1])
        tray_box.set_visible(manual); tray_title.set_visible(manual)
        armline.set_visible(not manual)
        for t in armtxt:
            t.set_visible(False)
        mode_btn.label.set_text("switch to AUTO view" if manual else "switch to MANUAL view")
        clear_hover()
        if manual:
            if not state["manual"]:
                reset_manual(copy_auto=True)
            update_manual()
        else:
            update_auto()

    # ----- auto-view callbacks -----
    def apply_preset(name):
        pr = PRESETS[name]
        state["arms"] = [dict(a) for a in pr["arms"]]
        state["sel"] = 0
        state["busy"] = True
        for lab, key in (("arms", "arms"), ("start radius", "r0"), ("pitch", "pitch"),
                         ("crane gap", "gap"), ("tilt", "tilt"), ("rotate", "rot")):
            quiet_set(G[lab], pr["g"][key])
        quiet_set(G["extra major"], pr["g"].get("eM", 0))
        quiet_set(G["extra minor"], pr["g"].get("em", 0))
        state["busy"] = False
        sync_arm_ui()
        update()

    def on_arms(_):
        k = int(G["arms"].val)
        while len(state["arms"]) < k:
            state["arms"].append(new_arm(DEFAULT_ORDER[len(state["arms"]) % len(DEFAULT_ORDER)]))
        del state["arms"][k:]
        sync_arm_ui()
        update()

    def on_sel(_):
        if state["busy"]:
            return
        state["sel"] = int(A["edit arm"].val) - 1
        sync_arm_ui()
        update()

    def arm_setter(key):
        def f(v):
            if state["busy"]:
                return
            sel_arm()[key] = v
            update()
        return f

    def on_color(label):
        if state["busy"]:
            return
        sel_arm()["color"] = label
        sync_arm_ui(); update()

    def on_mirror(_):
        if state["busy"]:
            return
        sel_arm()["mirror"] = mirror_cb.get_status()[0]
        update()

    def on_reset(_):
        a = sel_arm()
        a.update(new_arm(a["color"]))
        sync_arm_ui(); update()

    # ----- save / load -----
    def current_positions():
        if state["mode"] == "manual":
            return [dict(id=c["id"], col=c["col"], sz=c["sz"], x=c["x"], y=c["y"], h=c["h"], arm="")
                    for c in state["manual"] if not c["tray"]]
        return [dict(id=f"arm{p['arm']}-{p['idx']}", col=p["col"], sz=p["sz"], x=p["x"], y=p["y"],
                     h=p["h"], arm=p["arm"]) for p in state["placed"]]

    def on_save(_):
        data = dict(mode=state["mode"], globals=gvals(), arms=state["arms"],
                    manual=[{k: (float(v) if isinstance(v, (float, np.floating)) else v)
                             for k, v in c.items() if k != "scale"} for c in state["manual"]])
        SETTINGS_FILE.write_text(json.dumps(data, indent=2))
        rows = current_positions()
        with POSITIONS_FILE.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["id", "colour", "size", "paper_cm", "x_from_origin_cm", "y_from_origin_cm",
                         "x_from_wall_bottom_left_cm", "y_from_wall_bottom_left_cm", "heading_deg", "arm"])
            for r in rows:
                wr.writerow([r["id"], r["col"], SIZE_NAME[r["sz"]], SIZES[r["sz"]], f"{r['x']:.1f}", f"{r['y']:.1f}",
                             f"{r['x'] + ART_W / 2:.1f}", f"{r['y'] + ART_H / 2:.1f}",
                             f"{np.degrees(r['h']) % 360:.0f}", r["arm"]])
        print(json.dumps(data["globals"]), f"\narms: {[a['color'] for a in state['arms']]}")
        print(f"saved {SETTINGS_FILE} and {POSITIONS_FILE}")
        status.set_text(f"saved {SETTINGS_FILE.name} + {POSITIONS_FILE.name}")
        fig.canvas.draw_idle()

    def on_load(_):
        if not SETTINGS_FILE.exists():
            status.set_text("no saved settings yet"); fig.canvas.draw_idle(); return
        data = json.loads(SETTINGS_FILE.read_text())
        g = data["globals"]
        state["arms"] = [new_arm(a["color"], **{k: v for k, v in a.items() if k != "color"}) for a in data["arms"]]
        state["manual"] = data.get("manual", [])
        state["sel"] = 0
        state["busy"] = True
        for lab, key in (("arms", "arms"), ("start radius", "r0"), ("pitch", "pitch"),
                         ("crane gap", "gap"), ("tilt", "tilt"), ("rotate", "rot"),
                         ("extra major", "eM"), ("extra minor", "em")):
            quiet_set(G[lab], g[key])
        state["busy"] = False
        sync_arm_ui()
        if state["manual"]:
            retray()
        set_mode(data.get("mode", "auto"))
        status.set_text(f"loaded {SETTINGS_FILE.name}")

    # ----- mouse / keyboard -----
    def toolbar_busy():
        tb = getattr(fig.canvas, "toolbar", None)
        return tb is not None and str(getattr(tb, "mode", "")) != ""

    def hover_candidates():
        if state["mode"] == "manual":
            return [c for c in state["manual"] if not c["tray"]] + [c for c in state["manual"] if c["tray"]]
        return state["placed"]

    def on_move(ev):
        if state["drag"] is not None:
            if ev.inaxes is ax:
                d = state["drag"]
                d["x"], d["y"] = ev.xdata + state["off"][0], ev.ydata + state["off"][1]
                update_manual()
            return
        if ev.inaxes is not ax:
            if state["hover"] is not None:
                clear_hover(); fig.canvas.draw_idle()
            return
        p = nearest_crane(hover_candidates(), ev.xdata, ev.ydata)
        key = None if p is None else (p.get("id") or (p["arm"], p["idx"]))
        if key == state["hover"]:
            return
        state["hover"] = key; state["hover_c"] = p
        if p is None:
            ring.set_data([], []); tip.set_visible(False)
        else:
            ring.set_data([p["x"]], [p["y"]])
            tip.xy = (p["x"], p["y"])
            tip.set_text(tooltip_manual(p) if state["mode"] == "manual" else tooltip(p))
            tip.set_visible(True)
        fig.canvas.draw_idle()

    def on_press(ev):
        if state["mode"] != "manual" or ev.inaxes is not ax or ev.button != 1 or toolbar_busy():
            return
        c = nearest_crane([c for c in state["manual"] if not c["tray"]], ev.xdata, ev.ydata, 0.45) \
            or nearest_crane([c for c in state["manual"] if c["tray"]], ev.xdata, ev.ydata, 0.5)
        if c is None:
            return
        if c["tray"]:
            c.update(tray=False, scale=1.0, x=ev.xdata, y=ev.ydata)
            state["off"] = (0.0, 0.0)
        else:
            state["off"] = (c["x"] - ev.xdata, c["y"] - ev.ydata)
        state["drag"] = c
        clear_hover()
        update_manual()

    def on_release(ev):
        c = state["drag"]
        if c is None:
            return
        x0, y0, w, h = TRAY
        if x0 <= c["x"] <= x0 + w and y0 <= c["y"] <= y0 + h:
            c["tray"] = True
        state["drag"] = None
        retray()
        update_manual()

    def rotate_under(step):
        c = state["drag"] or state["hover_c"]
        if state["mode"] != "manual" or c is None or c.get("tray"):
            return
        c["h"] += np.radians(5 * step)
        update_manual()

    def on_scroll(ev):
        if ev.inaxes is ax and not state["drag"]:
            p = nearest_crane([c for c in state["manual"] if not c["tray"]], ev.xdata, ev.ydata, 0.45)
            state["hover_c"] = p or state["hover_c"]
        rotate_under(1 if ev.step > 0 else -1)

    def on_key(ev):
        if ev.key in ("a", "d"):
            rotate_under(1 if ev.key == "a" else -1)

    G["arms"].on_changed(on_arms)
    for lab in ("start radius", "pitch", "crane gap", "tilt", "rotate", "extra major", "extra minor"):
        G[lab].on_changed(update)
    A["edit arm"].on_changed(on_sel)
    for lab, key in (("arm cranes", "n"), ("d angle", "dang"), ("d radius", "dr"),
                     ("d pitch", "dpitch"), ("d gap", "dgap"), ("d tilt", "dtilt")):
        A[lab].on_changed(arm_setter(key))
    color_radio.on_clicked(on_color)
    mirror_cb.on_clicked(on_mirror)
    reset_btn.on_clicked(on_reset)
    preset_radio.on_clicked(apply_preset)
    mode_btn.on_clicked(lambda _: set_mode("auto" if state["mode"] == "manual" else "manual"))
    save_btn.on_clicked(on_save)
    load_btn.on_clicked(on_load)
    copy_btn.on_clicked(lambda _: (reset_manual(True), set_mode("manual")))
    tray_btn.on_clicked(lambda _: (reset_manual(False), set_mode("manual")))
    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)

    apply_preset(list(PRESETS)[0])
    if "--save" in sys.argv:
        fig.savefig(sys.argv[sys.argv.index("--save") + 1], dpi=100, facecolor=fig.get_facecolor())
    else:
        plt.show()
    return dict(fig=fig, ax=ax, state=state, set_mode=set_mode, on_press=on_press, on_move=on_move,
                on_release=on_release, on_save=on_save, on_load=on_load, rotate=rotate_under, reset_manual=reset_manual)


if __name__ == "__main__":
    main()
