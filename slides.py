"""Shared carousel helpers: 1080x1350 (4:5) slides rendered with matplotlib into one PDF."""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

W, H = 10.8, 13.5  # inches at 100 dpi -> 1080x1350
BG = "#0F172A"
FG = "#F8FAFC"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
WARN = "#F97316"
GOOD = "#22C55E"
GRID = "#1E293B"
AUTHOR = "Talha Tahir  ·  Data & BI Analytics"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": MUTED, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 1, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 15, "axes.titlesize": 20,
})


def _frame(fig, n, total):
    fig.text(0.06, 0.03, AUTHOR, color=MUTED, fontsize=13)
    fig.text(0.94, 0.03, f"{n}/{total}", color=MUTED, fontsize=13, ha="right")


def _wrap(s, width):
    return "\n".join(textwrap.fill(p, width) if p else "" for p in s.split("\n"))


class Deck:
    def __init__(self, path):
        self.path = path
        self.slides = []  # callables taking (fig)

    def text(self, kicker, title, body="", big=None, big_color=ACCENT):
        def draw(fig):
            fig.text(0.07, 0.90, kicker.upper(), color=ACCENT, fontsize=16, weight="bold")
            t = _wrap(title, 26)
            fig.text(0.07, 0.86, t, fontsize=42, weight="bold", va="top", linespacing=1.15)
            y = 0.86 - 0.052 * (t.count("\n") + 1) - 0.05
            if big:
                fig.text(0.07, y, big, fontsize=110, weight="bold", color=big_color, va="top")
                y -= 0.14
            fig.text(0.07, y, _wrap(body, 46), fontsize=22, va="top", color=FG, linespacing=1.5)
        self.slides.append(draw)

    def chart(self, kicker, title, plot, caption=""):
        def draw(fig):
            fig.text(0.07, 0.93, kicker.upper(), color=ACCENT, fontsize=16, weight="bold")
            fig.text(0.07, 0.905, _wrap(title, 34), fontsize=32, weight="bold", va="top", linespacing=1.15)
            ax = fig.add_axes([0.12, 0.27, 0.82, 0.50])
            ax.set_axisbelow(True)
            plot(ax)
            if caption:
                fig.text(0.07, 0.20, _wrap(caption, 52), fontsize=19, va="top", color=FG, linespacing=1.45)
        self.slides.append(draw)

    def save(self, png_dir=None):
        total = len(self.slides)
        with PdfPages(self.path) as pdf:
            for i, draw in enumerate(self.slides, 1):
                fig = plt.figure(figsize=(W, H), dpi=100)
                draw(fig)
                _frame(fig, i, total)
                pdf.savefig(fig)
                if png_dir:
                    fig.savefig(f"{png_dir}/slide_{i:02d}.png", dpi=100)
                plt.close(fig)
