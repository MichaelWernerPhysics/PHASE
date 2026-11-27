"""
Creates the Mach-Zehnder figure of the README (light and dark version) in the colors of the logo.

Run with `pixi run python docs/make_readme_figure.py`. The figures are saved to docs/images.
"""

from decimal import Decimal
from pathlib import Path

import matplotlib
import numpy as np
import scipy.constants as scp

from phase import mach_zehnder, numerical_phases

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "images"

BLUE, BLUE_DARK_MODE, GOLD = "#33609a", "#6a9ee8", "#e8a813"   # Logo colors, the gold slightly darker for contrast on white
RED, RED_DARK_MODE = "#d1242f", "#ff7b72"                       # Laser pulses

# The Mach-Zehnder gravimeter of the README quickstart: Rb-87 Raman pulses, T = 1 s, launched upwards from z = 0 m with 10 m/s
k_eff = Decimal(4 * scp.pi / 780e-9)
T = Decimal(1)
mzi = mach_zehnder(T = T, k_vector = [k_eff / 2, k_eff / 2])
phases = numerical_phases(interferometer = mzi, initial_height = 0, initial_velocity = 10,
                          include_FSL_contribution = False, include_Doppler_effect = False)


def arm(trajectory: list) -> tuple[np.ndarray, np.ndarray]:
    """ Times and heights of one arm. Both arms start at z = 0 at t = 0. """
    times = np.concatenate(([0.0], np.cumsum([float(entry[1]) for entry in trajectory])))
    heights = np.array([0.0] + [float(entry[0]) for entry in trajectory])
    return times, heights


t_upper, z_upper = arm(phases[3])
t_lower, z_lower = arm(phases[4])
z_lower_on_upper_grid = np.interp(t_upper, t_lower, z_lower)
z_mid = (z_upper + z_lower_on_upper_grid) / 2


def draw(path: Path, dark: bool) -> None:
    foreground = "#e6edf3" if dark else "#1f2328"                # GitHub text colors
    muted = "#7d8590" if dark else "#656d76"
    blue = BLUE_DARK_MODE if dark else BLUE
    red = RED_DARK_MODE if dark else RED
    plt.rcParams.update({"font.size": 13, "text.color": foreground, "axes.labelcolor": foreground, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": muted, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    figure, (fountain, separation) = plt.subplots(1, 2, figsize = (12, 4.6), gridspec_kw = dict(width_ratios = [1, 1.15], wspace = 0.28))
    for axes in (fountain, separation):
        axes.set_facecolor("none")
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for pulse in range(3):
            axes.axvline(pulse * float(T), color = RED, alpha = 0.35, lw = 2.5, zorder = 0)

    # Left: both arms in the fountain, with the mirror, the laser and the pulses
    lower_laser = float(mzi.lower_laser_height)
    upper_laser = lower_laser + float(mzi.baseline)
    for height, name in ((lower_laser, "mirror"), (upper_laser, "laser")):
        fountain.axhline(height, color = muted, lw = 3)
        fountain.text(2.06, height, name, va = "center", ha = "left", color = muted, fontsize = 11)
    for pulse, label in enumerate((r"$\pi/2$", r"$\pi$", r"$\pi/2$")):
        fountain.text(pulse * float(T), upper_laser + 0.45, label, ha = "center", va = "bottom", color = red)
    fountain.plot(t_lower, z_lower, color = GOLD, lw = 6, solid_capstyle = "round")   # Drawn wider: the arms are only mm apart
    fountain.plot(t_upper, z_upper, color = blue, lw = 2.5)
    fountain.set_xlim(-0.12, 2.05)
    fountain.set_ylim(lower_laser - 0.6, upper_laser + 1.6)
    fountain.set_yticks(range(0, 11, 2))
    fountain.set_xlabel("time $t$ (s)")
    fountain.set_ylabel("height $z$ (m)")
    fountain.set_title("Atomic fountain", loc = "left", fontsize = 13, color = foreground, pad = 12)

    # Right: both arms relative to their midpoint
    upper_mm = (z_upper - z_mid) * 1e3
    lower_mm = (z_lower_on_upper_grid - z_mid) * 1e3
    separation.fill_between(t_upper, lower_mm, upper_mm, color = blue, alpha = 0.10, lw = 0)
    separation.plot(t_upper, upper_mm, color = blue, lw = 2.5, label = "upper arm")
    separation.plot(t_upper, lower_mm, color = GOLD, lw = 2.5, label = "lower arm")
    separation.axhline(0, color = muted, lw = 0.8, ls = ":")
    separation.set_xlim(-0.08, 2.08)
    separation.set_xlabel("time $t$ (s)")
    separation.set_ylabel(r"$z - \bar z$ (mm)")
    separation.set_title("Arm separation", loc = "left", fontsize = 13, color = foreground, pad = 12)
    separation.legend(loc = "lower right", frameon = False, fontsize = 11)

    figure.savefig(path, dpi = 160, bbox_inches = "tight", pad_inches = 0.15, transparent = True)
    plt.close(figure)


if __name__ == "__main__":
    OUTPUT_DIRECTORY.mkdir(parents = True, exist_ok = True)
    draw(OUTPUT_DIRECTORY / "mzi_figure.png", dark = False)
    draw(OUTPUT_DIRECTORY / "mzi_figure_dark.png", dark = True)
    print(f"Figures saved to {OUTPUT_DIRECTORY}")
