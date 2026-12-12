"""Terminal-style captures of REAL project output for the poster/deck "screenshots" (re-run any time).
Each image shows the command and an excerpt of the actual file it reads; emoji in BFCL output are
dropped because the monospace font has no glyphs for them. Writes results/screen_{train,label,eval}.png.
"""
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MONO = "/System/Library/Fonts/Menlo.ttc"
BG, FG, DIM, OK, PROMPT = (30, 30, 30), (230, 230, 230), (150, 150, 150), (120, 220, 120), (240, 120, 120)


def sh(cmd):
    return subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True).stdout.rstrip("\n").splitlines()


def render(name, title, cmd, lines, highlight=(), size=30, cols=None):
    f = ImageFont.truetype(MONO, size)
    fb = ImageFont.truetype(MONO, size, index=1)  # Menlo Bold
    lh = int(size * 1.45)
    body = [("$ " + cmd, PROMPT)] + [(l, OK if any(h in l for h in highlight) else FG) for l in lines]
    w = int(max(f.getlength(t) for t, _ in body)) + 2 * 34
    w = max(w, int(fb.getlength(title)) + 2 * int(30 + size * 3))  # keep title clear of the window buttons
    bar = int(size * 1.6)
    h = bar + 26 + lh * len(body) + 22
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, bar), fill=(58, 58, 58))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        r = size * 0.33
        cx, cy = 30 + i * size * 1.05, bar / 2
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
    d.text((w / 2, bar / 2), title, font=fb, fill=DIM, anchor="mm")
    y = bar + 26
    for t, col in body:
        d.text((34, y), t, font=fb if col is PROMPT else f, fill=col)
        y += lh
    im.save(RES / f"screen_{name}.png", dpi=(250, 250))
    print("wrote", RES / f"screen_{name}.png", im.size)


def main():
    # 1) LoRA training runs on Modal (columns: kind, run, GPU, seconds, est. USD, details)
    rows = [l for l in sh("grep 'loss=0' results/modal_log.csv") if l.split(",")[2] in
            ("s500_seed0", "s2500_seed0", "s10000_seed0", "s94000_seed0")]
    rows = list({r.split(",")[2]: ",".join(r.split(",")[1:]) for r in rows}.values())  # last run per name (2-epoch)
    render("train", "Modal: LoRA training on one A100", "grep 'loss=0' results/modal_log.csv", rows,
           highlight=("s94000",))
    # 2) teacher labelling with the OpenAI API
    render("label", "OpenAI API: teacher labelling", "tail -4 results/label_retry.log",
           sh("tail -4 results/label_retry.log"), highlight=("8169/8169",))
    # 3) official BFCL scorer on one student
    out = []
    for l in sh("grep -a -E 'Test completed|^DONE s10000_seed0' results/sweep_mid.log"):
        out.append(re.sub(r"[^\x20-\x7E]", "", l).strip())
    i = out.index(next(l for l in out if l.startswith("DONE s10000_seed0")))
    block = [l.replace("  ", " ") for l in out[i - 5:i]]
    render("eval", "BFCL: official scorer, student s10000_seed0", "grep -a 'Test completed' results/sweep_mid.log",
           block, highlight=("Accuracy",))


if __name__ == "__main__":
    main()
