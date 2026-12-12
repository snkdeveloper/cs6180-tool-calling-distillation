"""Widen the pitch range of a recorded narration (less monotone) without changing words or timing.

Classic Praat PSOLA manipulation (not a generative model): measure the speaker's own pitch contour,
scale each point's distance from the median pitch by k (in semitones, clamped), and resynthesize the
same recording by pitch-synchronous overlap-add. Duration is unchanged, so video lip-sync is kept.

Optional --emph spans.json ([[start, end], ...] seconds, e.g. the words marked as stressed in the reading
copy): those words get an extra smooth pitch lift (--emph-st semitones) and gain (--emph-db), 40 ms ramps.

Usage: python voice_inflect.py in.wav out.wav --k 1.5 [--floor 75 --ceiling 300 --clamp 3]
       python voice_inflect.py in.wav out.wav --k 1.5 --emph spans.json --emph-st 2 --emph-db 1.5
       python voice_inflect.py in.wav --stats      (print pitch variation only)
"""
import argparse
import json

import numpy as np
import parselmouth
from parselmouth.praat import call


def pitch_points(snd, floor, ceiling):
    manip = call(snd, "To Manipulation", 0.01, floor, ceiling)
    tier = call(manip, "Extract pitch tier")
    n = int(call(tier, "Get number of points"))
    t = np.array([call(tier, "Get time from index", i) for i in range(1, n + 1)])
    f = np.array([call(tier, "Get value at index", i) for i in range(1, n + 1)])
    return manip, t, f


def bump(times, spans, ramp=0.04):
    """1 inside each span, raised-cosine ramps of `ramp` s on both sides, 0 elsewhere."""
    b = np.zeros_like(times, dtype=float)
    for s, e in spans:
        x = np.clip(np.minimum(times - (s - ramp), (e + ramp) - times) / ramp, 0, 1)
        b = np.maximum(b, 0.5 - 0.5 * np.cos(np.pi * x))
    return b


def semitone_sd(f):
    st = 12 * np.log2(f / np.median(f))
    return float(np.std(st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--k", type=float, default=1.5)
    ap.add_argument("--floor", type=float, default=75)
    ap.add_argument("--ceiling", type=float, default=300)
    ap.add_argument("--clamp", type=float, default=3.0, help="max semitones ADDED at any point")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--emph", help="JSON list of [start, end] spans to emphasise")
    ap.add_argument("--emph-st", type=float, default=2.0)
    ap.add_argument("--emph-db", type=float, default=1.5)
    a = ap.parse_args()

    snd = parselmouth.Sound(a.inp)
    manip, t, f = pitch_points(snd, a.floor, a.ceiling)
    med = float(np.median(f))
    print(f"pitch points {len(f)}, median {med:.1f} Hz, sd {semitone_sd(f):.2f} semitones")
    if a.stats or not a.out:
        return
    st = 12 * np.log2(f / med)
    st_new = st + np.clip(st * (a.k - 1), -a.clamp, a.clamp)  # cap only the added inflection; natural falls kept
    spans = json.load(open(a.emph)) if a.emph else []
    if spans:
        st_new = st_new + a.emph_st * bump(t, spans)
    f_new = med * 2 ** (st_new / 12)
    tier = call("Create PitchTier", "new", snd.xmin, snd.xmax)
    for ti, fi in zip(t, f_new):
        call(tier, "Add point", float(ti), float(fi))
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    if spans and a.emph_db:
        x = out.values[0]
        g = 10 ** (a.emph_db * bump(out.xs(), spans) / 20)
        out = parselmouth.Sound(np.clip(x * g, -1, 1), sampling_frequency=out.sampling_frequency)
    out.save(a.out, "WAV")
    print(f"k={a.k}, {len(spans)} emphasis spans: new sd {semitone_sd(f_new):.2f} semitones -> {a.out} ({out.xmax - out.xmin:.2f}s)")


if __name__ == "__main__":
    main()
