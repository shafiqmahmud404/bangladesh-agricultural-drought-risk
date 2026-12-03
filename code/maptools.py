"""Map furniture shared by all map figures: a compass rose (as in the study area map) and a scale bar."""
import numpy as np
from matplotlib.patches import Polygon, Circle


def compass(ax, x, y, r, fontsize=9, lw=0.8, zorder=20):
    """Eight-point compass rose centred at (x, y) with radius r (data units of a lon/lat map with equal aspect).
    Each point is a kite split along its axis into a black and a white half; N, E, S and W are labelled."""
    def point(angle, length, width):
        a = np.radians(angle)
        tip = (x + length * np.sin(a), y + length * np.cos(a))
        left = (x + width * np.sin(a - np.pi / 2), y + width * np.cos(a - np.pi / 2))
        right = (x + width * np.sin(a + np.pi / 2), y + width * np.cos(a + np.pi / 2))
        ax.add_patch(Polygon([(x, y), tip, left], closed=True, facecolor='black', edgecolor='black', lw=lw, zorder=zorder))
        ax.add_patch(Polygon([(x, y), tip, right], closed=True, facecolor='white', edgecolor='black', lw=lw, zorder=zorder))

    # rings behind the points
    ax.add_patch(Circle((x, y), r * 0.62, facecolor='white', edgecolor='black', lw=lw * 2.2, zorder=zorder - 1))
    ax.add_patch(Circle((x, y), r * 0.52, facecolor='none', edgecolor='black', lw=lw, zorder=zorder - 1))
    for ang in (45, 135, 225, 315):                       # intercardinal points (shorter)
        point(ang, r * 0.62, r * 0.12)
    for ang in (0, 90, 180, 270):                         # cardinal points
        point(ang, r, r * 0.16)
    ax.add_patch(Circle((x, y), r * 0.05, facecolor='black', edgecolor='black', zorder=zorder + 1))
    for lab, ang in (('N', 0), ('E', 90), ('S', 180), ('W', 270)):
        a = np.radians(ang)
        ax.text(x + r * 1.28 * np.sin(a), y + r * 1.28 * np.cos(a), lab, ha='center', va='center', fontsize=fontsize,
                family='DejaVu Serif', fontweight='bold', zorder=zorder + 1)


def scale_bar(ax, x0, y0, km=100, lat=23.5, fontsize=7, lw=1.6):
    """Alternating black and white scale bar of `km` kilometres starting at (x0, y0)."""
    d = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([x0, x0 + d], [y0, y0], color='k', lw=lw, solid_capstyle='butt', zorder=20)
    ax.plot([x0, x0 + d / 2], [y0, y0], color='white', lw=lw * 0.5, solid_capstyle='butt', zorder=21)
    for xx, t in [(x0, '0'), (x0 + d / 2, f'{km // 2}'), (x0 + d, f'{km} km')]:
        ax.text(xx, y0 + 0.12, t, ha='center', fontsize=fontsize, zorder=21)
