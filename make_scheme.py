# -*- coding: utf-8 -*-
"""Схема установки для видеоизмерения деформации образца горной породы."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

rng = np.random.default_rng(3)


def speckle(ax, x0, y0, w, h, n=260, dark="#2b2b2b"):
    for _ in range(n):
        x = x0 + rng.uniform(0, w)
        y = y0 + rng.uniform(0, h)
        r = rng.uniform(0.015, 0.05)
        ax.add_patch(Circle((x, y), r, fc=dark, ec="none", alpha=0.85))


def lamp(ax, x, y, tx, ty, side="left"):
    ax.add_patch(Rectangle((x - 0.12, y - 0.12), 0.24, 0.24, fc="#f2c744", ec="k", lw=0.8))
    ax.add_patch(FancyArrowPatch((x, y), (tx, ty), arrowstyle="-|>",
                                 mutation_scale=12, color="#f2a83b", alpha=0.65, lw=1.2))


fig = plt.figure(figsize=(14.5, 8.2), dpi=150)

# ---------------- панель а) установка ----------------
ax = fig.add_axes([0.02, 0.04, 0.56, 0.9])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("а) Установка (вид спереди)", fontsize=13, loc="left")

# нижняя плита пресса + основание
ax.add_patch(Rectangle((3.0, 2.0), 4.0, 0.45, fc="#5a5a5a", ec="k"))
ax.add_patch(Rectangle((2.2, 1.4), 5.6, 0.6, fc="#7d7d7d", ec="k"))
ax.text(5.0, 1.05, "плита пресса (сжатие)", ha="center", fontsize=10)

# образец (куб) со спеклом на боковой грани
ax.add_patch(Rectangle((4.25, 2.45), 1.5, 1.5, fc="#d9c8a8", ec="k", lw=1.2))
speckle(ax, 4.25, 2.45, 1.5, 1.5)
ax.annotate("образец 30×30 / 40×40 мм,\nспекл на боковой грани", xy=(4.25, 3.1),
            xytext=(2.5, 2.75), fontsize=9, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.9))

# верхняя плита + сферическое седло
ax.add_patch(Rectangle((3.0, 3.95), 4.0, 0.45, fc="#5a5a5a", ec="k"))
ax.add_patch(Circle((5.0, 4.52), 0.34, fc="#8f8f8f", ec="k"))
ax.text(7.25, 4.55, "сферическое седло", fontsize=9, va="center")

# сила
ax.add_patch(FancyArrowPatch((5.0, 9.3), (5.0, 5.1), arrowstyle="-|>",
                             mutation_scale=22, color="#d62728", lw=2.5))
ax.add_patch(FancyArrowPatch((5.0, 0.9), (5.0, 1.35), arrowstyle="-|>",
                             mutation_scale=18, color="#d62728", lw=2.0))
ax.text(5.18, 8.9, "F", color="#d62728", fontsize=16, fontweight="bold")

# линейка рядом с образцом (в плоскости грани)
ax.add_patch(Rectangle((6.05, 2.45), 0.22, 1.5, fc="white", ec="k", lw=0.8))
for yy in np.arange(2.55, 3.95, 0.1):
    ax.plot([6.05, 6.05 + (0.09 if round(yy, 1) * 10 % 5 == 0 else 0.05)], [yy, yy], color="k", lw=0.7)
ax.text(6.42, 3.2, "линейка (или шкала)\nв плоскости грани —\nкалибровка мм/px", fontsize=9, va="center")

# камера на штативе
ax.add_patch(Rectangle((0.7, 3.1), 0.95, 0.62, fc="#333333", ec="k"))
ax.add_patch(Circle((1.65, 3.41), 0.14, fc="#111111", ec="k"))
ax.plot([1.65, 2.9, 2.9], [3.41, 3.41, 3.41], color="#1f77b4", lw=1.0, ls="--")
ax.text(2.95, 3.41, "оптическая ось ⊥ грани", fontsize=8.5, va="bottom", color="#1f77b4")
ax.plot([1.17, 0.75, 1.6], [3.1, 1.45, 1.45], color="k", lw=2.0)
ax.plot([1.17, 1.17], [3.1, 2.6], color="k", lw=2.0)
ax.text(0.35, 4.0, "камера: телефон ≥1080p\nили USB-камера;\nштатив, фокус/экспозиция\nфиксированные", fontsize=9)

# лампы
lamp(ax, 2.35, 1.0, 4.0, 2.7)
lamp(ax, 7.65, 1.0, 6.0, 2.7)
ax.text(2.0, 0.62, "LED-свет 45°\n(матовый, без бликов)", fontsize=9, ha="center")
ax.text(7.7, 0.62, "LED-свет 45°", fontsize=9, ha="center")

# компьютер
ax.add_patch(Rectangle((8.3, 7.6), 1.4, 1.0, fc="#e8eef7", ec="k"))
ax.text(9.0, 8.1, "ноутбук:\nвидео + сила\n(CSV)", ha="center", fontsize=9)
ax.plot([9.0, 9.0, 7.05], [7.6, 6.7, 6.7], color="#666666", lw=0.8, ls=":")
ax.text(7.15, 6.9, "датчик силы /\nманометр пресса", fontsize=9)

# ---------------- панель б) грань и зоны ----------------
ax2 = fig.add_axes([0.62, 0.04, 0.37, 0.9])
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10.5)
ax2.axis("off")
ax2.set_title("б) Боковая грань: зона измерения", fontsize=13, loc="left")

# куб 1:1
ax2.add_patch(Rectangle((0.6, 4.6), 2.7, 2.7, fc="#d9c8a8", ec="k", lw=1.2))
speckle(ax2, 0.6, 4.6, 2.7, 2.7)
ax2.add_patch(Rectangle((1.0, 5.27), 1.9, 1.35, fill=False, ec="#d62728", lw=1.6, ls="--"))
ax2.annotate("зона: центр грани,\n≈1/2 высоты (торцевые\nэффекты исключаем)", xy=(2.9, 5.9),
             xytext=(3.6, 6.6), fontsize=9,
             arrowprops=dict(arrowstyle="->", lw=0.9, color="#d62728"), color="#d62728")
ax2.text(1.95, 4.25, "куб 1:1 (30×30 или 40×40)", ha="center", fontsize=10)

# столбик 1:2
ax2.add_patch(Rectangle((6.4, 3.0), 2.7, 5.4, fc="#d9c8a8", ec="k", lw=1.2))
speckle(ax2, 6.4, 3.0, 2.7, 5.4)
ax2.add_patch(Rectangle((6.8, 4.35), 1.9, 2.7, fill=False, ec="#d62728", lw=1.6, ls="--"))
ax2.text(7.75, 2.65, "столбик 1:2 (30×60 / 40×80)\n— предпочтительнее (ISRM: h/d 2.5–3)", ha="center", fontsize=9)
ax2.annotate("база спекл-сетки", xy=(6.8, 5.7), xytext=(3.6, 3.6), fontsize=9,
             arrowprops=dict(arrowstyle="->", lw=0.9, color="#d62728"), color="#d62728")

ax2.text(0.6, 9.6, "Спекл: матовая белая база + чёрные пятна 0.1–0.3 мм\n"
                   "(или естественная текстура породы, если контрастная).\n"
                   "Пятна ≈ 3–10 px; рядом линейка в плоскости грани.", fontsize=9, va="top")

fig.savefig("video_extensometer/scheme.png", bbox_inches="tight", facecolor="white")
print("Сохранено: video_extensometer/scheme.png")
