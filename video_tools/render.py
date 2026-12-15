"""Side-by-side video of recorded episodes (record.py output). Cairo frames piped to ffmpeg (H.264).
Usage: python video_tools/render.py OUT.mp4 "Title" a.npz "Left label" [b.npz "Right label" ...] [--tmax SECONDS] [--stills 0.2,0.5,0.8]
One recording per panel (1-3 panels). Needs a Cairo binding (pip install cairocffi, or pycairo on Windows) and ffmpeg
(on the PATH, or pip install imageio-ffmpeg)."""
import sys, pickle, subprocess, math, shutil
from pathlib import Path
import numpy as np
try:
    import cairocffi as cairo
except ImportError:                     # pycairo has the same API and ships Cairo itself on Windows
    import cairo
ROOT = Path(__file__).resolve().parents[1]


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe: return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

SEP = 0.1524                      # km, separation standard
W, Hh = 1920, 1080
FPS, SUB = 30, 2                  # 2 frames per simulated second at 30 fps -> 15x real time
TRAIL = 12                        # seconds of trail
BG = (0.97, 0.97, 0.98)
GHOST_MIN = 0.040                 # km: a sensed position is drawn only when this far from the true one
CORR_FILL = (0.80, 0.86, 0.93); CORR_EDGE = (0.45, 0.55, 0.68)
BLUE = (0.10, 0.45, 0.95); GHOST = (0.45, 0.30, 0.60); ORANGE = (1.0, 0.55, 0.0); RED = (0.85, 0.08, 0.10); INK = (0.12, 0.12, 0.15); MUTED = (0.42, 0.42, 0.48)

def load(f):
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in ("pos", "theta", "active", "pref", "exe")}
    d["tubes"] = pickle.loads(z["tubes"].item()); d["meta"] = list(z["meta"])
    d["goals"] = z["goals"] if "goals" in z.files else None
    d["sense"] = z["sense"] if "sense" in z.files else None
    ex = d["meta"][5] if len(d["meta"]) > 5 else ""
    tok = ex.split(); val = lambda k: float(tok[tok.index(k) + 1]) if k in tok else 0.0
    d["show_sense"] = d["sense"] is not None and (val("--cbf_sense_pos_sigma") > 0 or val("--cbf_sense_delay") > 0)
    d["seed"] = d["meta"][4] if len(d["meta"]) > 4 else "11"
    d["goals_visible"] = d["meta"][0] in ("three_phase_graph_sequential", "working_three_phase_graph") and d["goals"] is not None
    # an episode that ends early is followed by the simulator's automatic reset: aircraft never become active
    # again within an episode, so cut the recording where the number of active aircraft rises
    L0 = len(d["active"])
    sys.path.insert(0, str(ROOT)); _argv = sys.argv; sys.argv = ["x"]
    import holiday_chain as H; sys.argv = _argv
    eplen = H.eplen(d["meta"][0], int(d["meta"][1]))
    na = d["active"].sum(1); cut = np.where(np.diff(na) > 0)[0]
    if len(cut):
        for k in ("pos", "theta", "active", "pref", "exe"): d[k] = d[k][:cut[0] + 1]
        if d["sense"] is not None: d["sense"] = d["sense"][:cut[0] + 1]
        if d["goals"] is not None: d["goals"] = d["goals"][:cut[0] + 1]
    d["ended"] = bool(len(cut)) and L0 < eplen        # reset before the time limit = every aircraft finished
    T, N = d["active"].shape
    # losses per step: pairs of flying aircraft closer than SEP
    d["pairs"] = []
    for t in range(T):
        idx = np.where(d["active"][t])[0]; pr = []
        if len(idx) > 1:
            p = d["pos"][t][idx]; dd = np.linalg.norm(p[:, None] - p[None], axis=-1)
            ii, jj = np.where(np.triu(dd < SEP, 1)); pr = [(idx[i], idx[j]) for i, j in zip(ii, jj)]
        d["pairs"].append(pr)
    d["cum_los"] = np.cumsum([len(p) for p in d["pairs"]])
    d["over"] = (d["pref"] != d["exe"]) & d["active"] & (d["pref"] >= 0)
    d["cum_over"] = np.cumsum(d["over"].sum(1))
    # arrived = was active, now inactive
    d["arrived"] = (~d["active"]).sum(1)
    return d

def tube_corners(t):
    ent, e, n, L, hw = t
    return [ent + n * hw, ent + n * hw + e * L, ent - n * hw + e * L, ent - n * hw]

def bounds(ds, frac=0.10, pad=0.4):
    pts = np.concatenate([np.array(tube_corners(t)) for d in ds for t in d["tubes"]])
    lo, hi = pts.min(0), pts.max(0)
    span = hi - lo; lo = lo - frac * span - pad; hi = hi + frac * span + pad
    return lo, hi

class Panel:
    def __init__(self, x0, y0, w, h, lo, hi, side=0):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.side = side                              # width of a counter column on the right (0 = counters along the bottom)
        self.mx0, self.mw = x0, w - side              # map area
        s = min(self.mw / (hi[0] - lo[0]), h / (hi[1] - lo[1])); self.s = s
        cx, cy = (lo + hi) / 2; self.cx, self.cy = cx, cy
    def inside(self, p):
        x, y = self.xy(p); return self.mx0 <= x <= self.mx0 + self.mw and self.y0 <= y <= self.y0 + self.h
    def xy(self, p):
        return (self.mx0 + self.mw / 2 + (p[0] - self.cx) * self.s, self.y0 + self.h / 2 - (p[1] - self.cy) * self.s)

def text(cr, x, y, s, size, color=INK, bold=False, align="left"):
    cr.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size); cr.set_source_rgb(*color)
    xb, yb, tw, th, _, _ = cr.text_extents(s)
    if align == "center": x -= tw / 2 + xb
    elif align == "right": x -= tw + xb
    cr.move_to(x, y); cr.show_text(s)

def draw_static(cr, P, d):
    for t in d["tubes"]:
        c = [P.xy(p) for p in tube_corners(t)]
        cr.move_to(*c[0]); [cr.line_to(*q) for q in c[1:]]; cr.close_path()
        cr.set_source_rgb(*CORR_FILL); cr.fill_preserve(); cr.set_source_rgb(*CORR_EDGE); cr.set_line_width(1.5); cr.stroke()
        ent, e, n, L, hw = t                          # direction chevrons along the centre line
        k = max(2, int(L / 0.45))
        for i in range(1, k):
            m = ent + e * (L * i / k); a = 0.07
            p1, p2, p3 = P.xy(m - e * a + n * a), P.xy(m), P.xy(m - e * a - n * a)
            cr.move_to(*p1); cr.line_to(*p2); cr.line_to(*p3)
            cr.set_source_rgba(*CORR_EDGE, 0.45); cr.set_line_width(1.1); cr.stroke()

def frame(cr, panels, ds, labels, title, f):
    tsec = f / SUB
    cr.set_source_rgb(*BG); cr.paint()
    text(cr, W / 2, 52, title, 30, bold=True, align="center")
    for P, d, lab in zip(panels, ds, labels):
        T = len(d["pos"]); t0 = min(int(math.floor(tsec)), T - 1); t1 = min(t0 + 1, T - 1); a = tsec - t0 if t1 > t0 else 0.0
        cr.save(); cr.rectangle(P.mx0, P.y0, P.mw, P.h); cr.clip()
        draw_static(cr, P, d)
        if d["goals_visible"] and len(d["goals"][t0]):
            groups = {}
            for g in d["goals"][t0]:
                groups.setdefault((round(g[0] / 0.02), round(g[1] / 0.02)), []).append(g)
            for gs in groups.values():
                if not P.inside(np.mean(gs, 0)): continue
                x, y = P.xy(np.mean(gs, 0)); r = 7
                cr.move_to(x - r, y - r); cr.line_to(x + r, y + r); cr.move_to(x - r, y + r); cr.line_to(x + r, y - r)
                cr.set_source_rgba(0.35, 0.10, 0.55, 0.85); cr.set_line_width(2.5); cr.stroke()
                if len(gs) > 1:
                    lbl = f"{len(gs)} goal points"; cr.set_font_size(16); tw = cr.text_extents(lbl)[2]
                    if x + 11 + tw < P.x0 + P.w - 6: text(cr, x + 11, y + 6, lbl, 16, (0.35, 0.10, 0.55))
                    else: text(cr, x - 11, y + 6, lbl, 16, (0.35, 0.10, 0.55), align="right")
        act = d["active"][t0].copy()
        if d["ended"] and tsec > T - 1: act[:] = False          # episode over: everyone has landed
        pos = (1 - a) * d["pos"][t0] + a * d["pos"][t1]
        # trails
        for i in np.where(act)[0]:
            ts = range(max(0, t0 - TRAIL), t0 + 1)
            pts = [P.xy(d["pos"][k][i]) for k in ts] + [P.xy(pos[i])]
            if len(pts) > 1:
                cr.move_to(*pts[0]); [cr.line_to(*q) for q in pts[1:]]
                cr.set_source_rgba(*MUTED, 0.35); cr.set_line_width(1.2); cr.stroke()
        # losses of separation this second
        bad = set()
        for i, j in d["pairs"][t0]:
            if not (act[i] and act[j]): continue
            bad |= {i, j}
            pi, pj = P.xy(pos[i]), P.xy(pos[j])
            cr.move_to(*pi); cr.line_to(*pj); cr.set_source_rgb(*RED); cr.set_line_width(2.5); cr.stroke()
        for i in bad:
            x, y = P.xy(pos[i]); cr.arc(x, y, SEP / 2 * P.s, 0, 2 * math.pi)
            cr.set_source_rgba(*RED, 0.18); cr.fill_preserve(); cr.set_source_rgba(*RED, 0.8); cr.set_line_width(1.5); cr.stroke()
        # where the other aircraft sense each aircraft (noise / delay), as a hollow marker linked to the true one
        if d["show_sense"]:
            sp = (1 - a) * d["sense"][t0] + a * d["sense"][t1]
            for i in np.where(act)[0]:
                if not np.all(np.isfinite(sp[i])) or np.linalg.norm(sp[i] - pos[i]) < GHOST_MIN: continue
                x, y = P.xy(pos[i]); gx, gy = P.xy(sp[i])
                cr.move_to(x, y); cr.line_to(gx, gy); cr.set_source_rgba(*GHOST, 0.55); cr.set_line_width(1.2); cr.stroke()
                cr.arc(gx, gy, 5.5, 0, 2 * math.pi); cr.set_source_rgba(*GHOST, 0.9); cr.set_line_width(1.8); cr.stroke()
        # aircraft
        th0, th1 = d["theta"][t0], d["theta"][t1]
        dth = (th1 - th0 + np.pi) % (2 * np.pi) - np.pi; th = th0 + a * dth
        for i in np.where(act)[0]:
            x, y = P.xy(pos[i]); h = -th[i]; L, Wd = 11, 6
            col = RED if i in bad else (ORANGE if d["over"][t0][i] else BLUE)
            cr.save(); cr.translate(x, y); cr.rotate(h)
            cr.move_to(L, 0); cr.line_to(-L * 0.6, Wd); cr.line_to(-L * 0.35, 0); cr.line_to(-L * 0.6, -Wd); cr.close_path()
            cr.set_source_rgb(*col); cr.fill_preserve(); cr.set_source_rgba(1, 1, 1, 0.9); cr.set_line_width(0.8); cr.stroke()
            cr.restore()
        cr.restore()
        cr.rectangle(P.x0, P.y0, P.w, P.h); cr.set_source_rgb(*CORR_EDGE); cr.set_line_width(1); cr.stroke()
        # panel header and counters (on a light backing so trails never run through the text)
        cr.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cr.set_font_size(24)
        cr.rectangle(P.x0 + 1, P.y0 + 1, cr.text_extents(lab)[2] + 28, 46); cr.set_source_rgba(*BG, 0.92); cr.fill()
        narrow = P.w < 800
        nb = 4 if narrow else 2; lh = 24 if narrow else 28; fs = 17 if narrow else 19
        if P.side:
            cr.move_to(P.x0 + P.w - P.side, P.y0 + 12); cr.line_to(P.x0 + P.w - P.side, P.y0 + P.h - 12)
            cr.set_source_rgba(*CORR_EDGE, 0.5); cr.set_line_width(1); cr.stroke()
        else:
            cr.rectangle(P.x0 + 1, P.y0 + P.h - nb * lh - 18, P.w - 2, nb * lh + 17); cr.set_source_rgba(*BG, 0.92); cr.fill()
        text(cr, P.x0 + 14, P.y0 + 34, lab, 21 if narrow else 24, bold=True)
        if tsec > T - 1 and d["ended"]:
            note = "all aircraft arrived: episode complete"
            cr.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cr.set_font_size(21 if narrow else 24)
            wl = cr.text_extents(lab)[2]; cr.select_font_face("DejaVu Sans"); cr.set_font_size(20); wn = cr.text_extents(note)[2]
            if wl + wn + 60 < P.w: text(cr, P.x0 + P.w - 14, P.y0 + 34, note, 20, MUTED, align="right")
            else: text(cr, P.x0 + 14, P.y0 + 66, note, 20, MUTED)
        seen = d["seen"][P.key][t0]
        offs = [i for i in np.where(act)[0] if not P.inside(pos[i])]
        appr = sum(1 for i in offs if not seen[i]); gone = sum(1 for i in offs if seen[i])
        N = d["active"].shape[1]; arr = N if (d["ended"] and tsec > T - 1) else int(d["arrived"][t0])
        lines = [(f"Losses of separation so far: {int(d['cum_los'][t0])} pair-seconds", RED if d["cum_los"][t0] else INK),
                 (f"Aircraft arrived: {arr} / {N}", INK)]
        appr_l = (f"Approaching, off-screen: {appr}", MUTED)
        gone_l = (f"Flown off without landing: {gone}", RED) if gone else None
        over_l = (f"Filter overrides so far: {int(d['cum_over'][t0])}", MUTED) if (d["over"].any() or "filter" in d["meta"][3]) else None
        y1, y2 = P.y0 + P.h - 20 - lh, P.y0 + P.h - 20
        if P.side:                                    # counter column on the right
            items = lines + [appr_l] + [x for x in (gone_l, over_l) if x]
            for k, (s_, c) in enumerate(items):
                text(cr, P.x0 + P.w - P.side + 22, P.y0 + P.h / 2 - (len(items) - 1) * 15 + k * 30 + 6, s_, 19, c)
        elif narrow:                                  # one item per line, left-aligned
            items = lines + [appr_l] + [x for x in (gone_l, over_l) if x]
            for k, (s_, c) in enumerate(items):
                text(cr, P.x0 + 14, P.y0 + P.h - 20 - (len(items) - 1 - k) * lh, s_, fs, c)
        else:                                         # left: losses / arrived; right: approaching / overrides; centre: flown off
            text(cr, P.x0 + 14, y1, lines[0][0], fs, lines[0][1])
            text(cr, P.x0 + 14, y2, lines[1][0], fs, lines[1][1])
            text(cr, P.x0 + P.w - 14, y1, appr_l[0], fs, appr_l[1], align="right")
            if over_l: text(cr, P.x0 + P.w - 14, y2, over_l[0], fs, over_l[1], align="right")
            if gone_l: text(cr, P.x0 + P.w / 2, y2, gone_l[0], fs, gone_l[1], align="center")

    text(cr, W / 2, 92, f"t = {int(tsec):4d} s   (15x real time)", 20, MUTED, align="center")
    # legend
    lx, ly = 60, Hh - 30
    has_f = any(d["over"].any() or "filter" in d["meta"][3] for d in ds)
    leg = [(BLUE, "aircraft")] + ([(ORANGE, "move overridden by the filter this second")] if has_f else []) + [(RED, "loss of separation (< 152.4 m)")]
    for col, lab in leg:
        cr.save(); cr.translate(lx, ly - 6); cr.move_to(11, 0); cr.line_to(-6.6, 6); cr.line_to(-3.9, 0); cr.line_to(-6.6, -6); cr.close_path()
        cr.set_source_rgb(*col); cr.fill(); cr.restore()
        text(cr, lx + 20, ly, lab, 18); cr.select_font_face("DejaVu Sans"); cr.set_font_size(18)
        lx += 40 + cr.text_extents(lab)[2]
    if any(d["goals_visible"] for d in ds):
        x, y, r = lx, ly - 6, 5
        cr.move_to(x - r, y - r); cr.line_to(x + r, y + r); cr.move_to(x - r, y + r); cr.line_to(x + r, y - r)
        cr.set_source_rgba(0.35, 0.10, 0.55, 0.9); cr.set_line_width(2); cr.stroke()
        text(cr, lx + 14, ly, "goal point in the policy's graph", 18)
    if any(d["show_sense"] for d in ds):
        cr.new_path(); cr.arc(lx + 5, ly - 6, 5.5, 0, 2 * math.pi); cr.set_source_rgba(*GHOST, 0.9); cr.set_line_width(1.8); cr.stroke()
        text(cr, lx + 18, ly, "where others sense it (if > 40 m off)", 18)
    sd = sorted(set(d["seed"] for d in ds))
    text(cr, W - 40, ly, f"Evaluation seed {sd[0]}, episode 1: identical starts in every panel" if len(sd) == 1 else
         "Evaluation seeds " + ", ".join(sd) + ", episode 1", 16, MUTED, align="right")

def main():
    a = sys.argv[1:]; stills = None; tmax = None
    if "--tmax" in a:
        i = a.index("--tmax"); tmax = int(a[i + 1]); a = a[:i] + a[i + 2:]
    if "--stills" in a:
        i = a.index("--stills"); stills = [float(x) for x in a[i + 1].split(",")]; a = a[:i] + a[i + 2:]
    out, title = a[0], a[1]; files, labels = a[2::2], a[3::2]
    ds = [load(f) for f in files]
    lo, hi = bounds(ds)
    k = len(ds); top, bot, gap = 115, 60, 24
    if (hi[0] - lo[0]) / (hi[1] - lo[1]) > 1.6:          # wide layout: stack the panels top and bottom
        pw = W - 80
        if k >= 3:                                        # thin strips: tighter framing, counters in a side column
            lo, hi = bounds(ds, 0.04, 0.25); gap = 14; side = 470
        else: side = 0
        ph = (Hh - top - bot - gap * (k - 1)) / k
        panels = [Panel(40, top + i * (ph + gap), pw, ph, lo, hi, side) for i in range(k)]
    else:
        pw = (W - 2 * 40 - gap * (k - 1)) / k; ph = Hh - top - bot
        panels = [Panel(40 + i * (pw + gap), top, pw, ph, lo, hi) for i in range(k)]
    for i, (P, d) in enumerate(zip(panels, ds)):     # has each aircraft been inside the view yet?
        P.key = i; ins = np.array([[P.inside(q) for q in d["pos"][t]] for t in range(len(d["pos"]))])
        d.setdefault("seen", {})[i] = np.maximum.accumulate(ins, axis=0)
    T = max(len(d["pos"]) for d in ds)
    if not tmax:                                      # trim a dull tail: nothing left in view, nothing changing
        last = 0
        for P, d in zip(panels, ds):
            Td = len(d["pos"]); ev = [int(np.max(np.where(np.diff(d["arrived"]) != 0)[0], initial=0)) + 1,
                                      int(np.max(np.where(np.diff(d["cum_los"]) != 0)[0], initial=0)) + 1]
            vis = [t for t in range(Td) if any(P.inside(d["pos"][t][i]) for i in np.where(d["active"][t])[0])]
            if vis: ev.append(vis[-1])
            last = max(last, max(ev) if not d["ended"] else Td)
        if last + 12 < T: tmax = last + 12; print("auto-trim at", tmax, "s")
    if tmax: T = min(T, tmax)
    nf = (T - 1) * SUB + 1
    if not tmax and any(d["ended"] for d in ds): nf += SUB      # one more second so the final state shows
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, Hh); cr = cairo.Context(surf)
    cr.set_antialias(cairo.ANTIALIAS_BEST)
    if stills:
        for s in stills:
            f = int(s * (nf - 1)); frame(cr, panels, ds, labels, title, f); surf.write_to_png(f"{out[:-4]}_still{int(s*100):02d}.png")
        return
    ff = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{Hh}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                          stdin=subprocess.PIPE)
    for f in range(nf):
        frame(cr, panels, ds, labels, title, f); surf.flush()
        ff.stdin.write(bytes(surf.get_data()))
    # hold the last frame for 2 s
    for _ in range(2 * FPS): ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); print("wrote", out, nf, "frames")

if __name__ == "__main__":
    main()
