# -*- coding: utf-8 -*-
"""
Простой видеоэкстензометр (2 метки) на Python + OpenCV.

Измеряет деформацию образца по видео (телефон / USB-камера): отслеживает две
контрастные метки, считает изменение расстояния между ними (базу) и
относительную деформацию. При наличии синхронной записи силы (CSV) строит
диаграмму «напряжение — деформация» и вычисляет модуль Юнга по наклону
линейного участка.

Подкоманды:
  demo  [DIR]        — синтетическое видео с известной деформацией + проверка точности
  setup VIDEO        — интерактивно выделить две метки, сохранить config.json
  run   VIDEO        — трекинг меток, CSV, график деформации, (опц.) модуль Юнга
  setup VIDEO --zone — выделить зону со спеклом (для спекл-режима)
  speckle VIDEO      — спекл-режим: сетка патчей, осевая/поперечная деформация, E и ν
  demo-speckle [DIR] — проверка спекл-режима на синтетике

Примеры:
  python video_extensometer.py demo demo_out
  python video_extensometer.py setup test.mp4 --config config.json
  python video_extensometer.py run test.mp4 --config config.json --gauge-mm 50 --out-prefix test1
  python video_extensometer.py run test.mp4 --config config.json --force force.csv --area-mm2 20
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("Не установлен OpenCV. Выполните: pip install opencv-python")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


# ------------------------------- утилиты ----------------------------------

def clamp_crop(img, x, y, w, h):
    """Фрагмент изображения с обрезкой по границам кадра."""
    H, W = img.shape[:2]
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(W, int(round(x + w)))
    y1 = min(H, int(round(y + h)))
    return img[y0:y1, x0:x1]


def parse_roi(text):
    try:
        parts = [int(round(float(v))) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("ROI задаётся как x,y,w,h")
    if len(parts) != 4 or min(parts) < 0:
        raise argparse.ArgumentTypeError("ROI задаётся как x,y,w,h (целые, >= 0)")
    return parts


def parse_frac_pair(text):
    try:
        p = [float(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("формат f1,f2 (например 0.1,0.5)")
    if len(p) != 2 or not (0.0 <= p[0] < p[1] <= 1.0):
        raise argparse.ArgumentTypeError("нужно 0 <= f1 < f2 <= 1, например 0.1,0.5")
    return (p[0], p[1])


def open_writer(path, fps, size):
    """VideoWriter: сначала качественный MJPG/AVI (меньше артефактов сжатия),
    затем mp4 как запасной вариант."""
    root, _ = os.path.splitext(path)
    for fourcc, ext, quality in (("MJPG", ".avi", 100), ("mp4v", ".mp4", None)):
        p = root + ext
        wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if wr.isOpened():
            if quality is not None:
                try:
                    wr.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)
                except Exception:
                    pass
            return wr, p
    sys.exit("Не удалось создать видеофайл — нет доступных кодеков.")


# ------------------------------ трекер метки -------------------------------

def open_capture(video_path):
    """VideoCapture: шаблон кадров (frame_%%04d.png) — как последовательность
    изображений, иначе как видео."""
    if "%" in video_path:
        return cv2.VideoCapture(video_path, cv2.CAP_IMAGES)
    return cv2.VideoCapture(video_path)


def to_gray(frame):
    """Кадр в градации серого (учёт уже одноканальных кадров)."""
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


class MarkerTracker:
    """Трекер одной метки: корреляция шаблона в окне поиска + субпиксельная
    доводка пика параболой. Шаблон медленно адаптируется к изменению вида
    метки (освещение, блики)."""

    def __init__(self, frame_gray, roi, margin=20, thresh=0.55, adapt=0.05):
        x, y, w, h = [int(v) for v in roi]
        self.margin = int(margin)
        self.thresh = float(thresh)
        self.adapt = float(adapt)
        self.w, self.h = w, h
        self.pos = [float(x), float(y)]  # левый верхний угол шаблона, px
        patch = clamp_crop(frame_gray, x, y, w, h)
        if patch.shape[0] < h or patch.shape[1] < w:
            sys.exit("ROI %s выходит за границы кадра." % (roi,))
        self.tpl = patch.astype(np.float32)
        self.corr = 1.0

    def _subpix_patch(self, gray):
        """Патч, выровненный субпиксельно: patch(u,v) = gray(pos+u, pos+v).
        Если брать патч по целым пикселям, смешивание шаблонов даёт
        систематический недосчёт перемещения (лаг при равномерном движении)."""
        ix, iy = int(math.floor(self.pos[0])), int(math.floor(self.pos[1]))
        fx, fy = self.pos[0] - ix, self.pos[1] - iy
        pad = 2
        big = clamp_crop(gray, ix - pad, iy - pad, self.w + 2 * pad, self.h + 2 * pad)
        if big.shape[0] < self.h + 2 * pad or big.shape[1] < self.w + 2 * pad:
            return None
        M = np.float32([[1, 0, pad + fx], [0, 1, pad + fy]])
        return cv2.warpAffine(big, M, (self.w, self.h),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    def match(self, gray, tpl):
        """Сопоставить заданный шаблон в окне вокруг текущей позиции.
        Обновляет pos/corr; возвращает коэффициент корреляции."""
        sx = int(round(self.pos[0])) - self.margin
        sy = int(round(self.pos[1])) - self.margin
        search = clamp_crop(gray, sx, sy, self.w + 2 * self.margin, self.h + 2 * self.margin)
        if search.shape[0] <= self.h or search.shape[1] <= self.w:
            self.corr = 0.0
            return 0.0
        res = cv2.matchTemplate(search.astype(np.float32), tpl, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(res), res, -1.0)
        _, maxv, _, maxloc = cv2.minMaxLoc(res)
        mx, my = maxloc
        c0 = float(maxv)
        self.corr = c0
        dx = dy = 0.0
        if 0 < mx < res.shape[1] - 1:
            cm, cp = float(res[my, mx - 1]), float(res[my, mx + 1])
            den = cm + cp - 2.0 * c0
            if den < -1e-9:
                dx = max(-0.5, min(0.5, (cm - cp) / (2.0 * den)))
        if 0 < my < res.shape[0] - 1:
            cm, cp = float(res[my - 1, mx]), float(res[my + 1, mx])
            den = cm + cp - 2.0 * c0
            if den < -1e-9:
                dy = max(-0.5, min(0.5, (cm - cp) / (2.0 * den)))
        self.pos = [sx + mx + dx, sy + my + dy]
        return c0

    def step(self, gray):
        """Сдвиг на один кадр; возвращает коэффициент корреляции."""
        c0 = self.match(gray, self.tpl)
        if c0 >= self.thresh and self.adapt > 0:
            patch = self._subpix_patch(gray)
            if patch is not None:
                self.tpl = (1.0 - self.adapt) * self.tpl + self.adapt * patch
        return c0

    def center(self):
        return (self.pos[0] + (self.w - 1) / 2.0, self.pos[1] + (self.h - 1) / 2.0)


# ------------------------------ конвейер -----------------------------------

def track_video(video_path, rois, margin=20, thresh=0.55, adapt=0.05, display=False,
                progress=None):
    """Трекинг двух меток по всему видео. Возвращает (rows, d0, fps).
    progress(v) — необязательный колбэк хода выполнения (v: 0..1)."""
    cap = open_capture(video_path)
    if not cap.isOpened():
        sys.exit("Не удалось открыть видео: %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 1.0:
        fps = 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not total or total != total or total < 1:
        total = 0.0
    rows = []
    tr1 = tr2 = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = to_gray(frame)
        if tr1 is None:
            tr1 = MarkerTracker(gray, rois[0], margin, thresh, adapt)
            tr2 = MarkerTracker(gray, rois[1], margin, thresh, adapt)
        c1 = tr1.step(gray)
        c2 = tr2.step(gray)
        x1, y1 = tr1.center()
        x2, y2 = tr2.center()
        d = math.hypot(x2 - x1, y2 - y1)
        rows.append({"frame": i, "time_s": i / fps, "x1": x1, "y1": y1,
                     "x2": x2, "y2": y2, "dist_px": d, "corr1": c1, "corr2": c2})
        if progress is not None and total:
            progress(min(1.0, (i + 1) / total))
        if display:
            vis = frame.copy()
            cv2.circle(vis, (int(round(x1)), int(round(y1))), 4, (0, 0, 255), -1)
            cv2.circle(vis, (int(round(x2)), int(round(y2))), 4, (0, 255, 0), -1)
            cv2.line(vis, (int(round(x1)), int(round(y1))),
                     (int(round(x2)), int(round(y2))), (255, 0, 0), 1)
            cv2.imshow("video_extensometer", vis)
            if cv2.waitKey(1) & 0xFF == 27:  # Esc
                break
        i += 1
    cap.release()
    if display:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    if len(rows) < 3:
        sys.exit("Слишком мало кадров (%d) — видео не прочиталось?" % len(rows))
    n0 = min(5, len(rows))
    d0 = float(np.median([r["dist_px"] for r in rows[:n0]]))
    for r in rows:
        r["eps"] = r["dist_px"] / d0 - 1.0
    return rows, d0, float(fps)


def write_results_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "x1_px", "y1_px", "x2_px", "y2_px",
                     "dist_px", "strain", "corr1", "corr2"])
        for r in rows:
            wr.writerow([r["frame"], "%.4f" % r["time_s"],
                         "%.3f" % r["x1"], "%.3f" % r["y1"],
                         "%.3f" % r["x2"], "%.3f" % r["y2"],
                         "%.4f" % r["dist_px"], "%.6f" % r["eps"],
                         "%.4f" % r["corr1"], "%.4f" % r["corr2"]])


def plot_strain(rows, path, title=""):
    t = [r["time_s"] for r in rows]
    e = [100.0 * r["eps"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(t, e, lw=1.5, color="#1f77b4")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Деформация, %")
    ax.set_title(title or "Деформация от времени")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def read_force_csv(path, fps, force_dt=0.01):
    """CSV с колонками время/сила.

    Понимает: кодировки utf-8 / cp1251 / utf-16; разделители ; , таб;
    десятичную запятую; русские и английские заголовки (Время/Сила,
    time_s/force_N); файлы без заголовка (тогда столбцы 0/1).
    Если колонки времени нет (например только «Сила») — время
    восстанавливается по шагу force_dt (по умолчанию 0,01 с = 100 Гц).
    """
    raw = open(path, "rb").read()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1251")
    lines = text.splitlines()
    head = next((ln for ln in lines if ln.strip()), "")
    if ";" in head:
        delim = ";"
    elif "\t" in head:
        delim = "\t"
    else:
        delim = ","
    rows = [[c.strip() for c in row] for row in csv.reader(lines, delimiter=delim)]
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        sys.exit("Файл силы пуст: %s" % path)

    def num(s):
        return float(str(s).replace(",", ".").replace("\u00a0", ""))

    ti = fi = None
    # заголовок? Выгрузки машины имеют преамбулу (серия, № образца, L, A),
    # поэтому ищем строку с «Время/time/кадр» в первых 40 строках.
    hdr = None
    for i in range(min(40, len(rows))):
        low = [str(c).lower() for c in rows[i]]
        if any(("врем" in c) or ("time" in c) or ("кадр" in c) or ("frame" in c)
               for c in low):
            hdr = i
            break
    if hdr is not None:
        first = rows[hdr]
        names = [c.lower() for c in first]
        for k, c in enumerate(names):
            if ti is None and ("time" in c or c.startswith("t") or "врем" in c
                               or "кадр" in c or "frame" in c):
                ti = k
            if fi is None and ("force" in c or "сила" in c or "нагруз" in c
                               or c in ("p", "f", "н")):
                fi = k
        if fi is None:
            sys.exit("Файл силы: в заголовке нет колонки силы: %s" % first)
        data_rows = rows[hdr + 1:]
        headerless = False
    else:
        first = rows[0]
        try:
            num(first[0])
            headerless = True
        except (ValueError, IndexError):
            headerless = False
        if headerless:
            if len(first) >= 2:
                ti, fi = 0, 1
            else:
                ti, fi = None, 0
            data_rows = rows
        else:
            names = [c.lower() for c in first]
            for k, c in enumerate(names):
                if ti is None and ("time" in c or c.startswith("t") or "врем" in c
                                   or "кадр" in c or "frame" in c):
                    ti = k
                if fi is None and ("force" in c or "сила" in c or "нагруз" in c
                                   or c in ("p", "f", "н")):
                    fi = k
            if fi is None and len(first) >= 2:
                ti, fi = 0, 1
            if fi is None:
                sys.exit("Файл силы: не найдены колонки силы в заголовке: %s" % first)
            data_rows = rows[1:]
    if ti is None:
        print("Файл силы без колонки времени — время восстановлено по шагу %.3f с (%.0f Гц)"
              % (force_dt, 1.0 / force_dt))
    times, forces = [], []
    for row in data_rows:
        try:
            fv = num(row[fi])
        except (ValueError, IndexError):
            continue
        try:
            tv = num(row[ti]) if ti is not None else len(times) * force_dt
        except (ValueError, IndexError):
            continue
        times.append(tv)
        forces.append(fv)
    if len(times) < 2:
        sys.exit("В файле силы меньше 2 корректных строк.")
    times = np.asarray(times, dtype=float)
    forces = np.asarray(forces, dtype=float)
    order = np.argsort(times)
    return times[order], forces[order]


def stress_from_force(rows, force_csv, area_mm2, fps, t_offset=0.0, force_dt=0.01):
    """Синхронизация силы с кадрами: напряжение (МПа) на каждый кадр.
    t_offset: t_маш = t_видео + t_offset. force_dt — шаг для файлов без времени."""
    ft, ff = read_force_csv(force_csv, fps, force_dt=force_dt)
    t = np.asarray([r["time_s"] for r in rows]) + t_offset
    force = np.interp(t, ft, ff, left=np.nan, right=np.nan)
    return force / area_mm2  # Н / мм² = МПа


def compute_modulus(rows, force_csv, area_mm2, fit_min, fit_max, fps, out_prefix,
                    eps_key="eps", eps_sign=1.0, fit_stress=None, stress=None,
                    title=None, t_offset=0.0, force_dt=0.01):
    """Линейная регрессия напряжение—деформация на выбранном окне -> E (МПа).

    fit_stress=(f1, f2): окно задаётся долями от максимального напряжения —
    как в ISRM: секущий модуль до 50 % прочности, хорда 10–50 % и т.п.
    eps_sign=-1.0 — для сжатия (осевая деформация отрицательная).
    t_offset — сдвиг синхронизации: t_маш = t_видео + t_offset.
    force_dt — шаг времени для файлов силы без колонки времени.
    """
    if stress is None:
        if not force_csv:
            sys.exit("Нужен файл силы (--force) или готовый массив напряжений.")
        stress = stress_from_force(rows, force_csv, area_mm2, fps,
                                   t_offset=t_offset, force_dt=force_dt)
    e = eps_sign * np.asarray([r[eps_key] for r in rows])
    stress = np.asarray(stress, dtype=float)
    smax = float(np.nanmax(stress))
    if fit_stress is not None:
        f1, f2 = fit_stress
        mask = np.isfinite(stress) & np.isfinite(e) & (stress >= f1 * smax) & (stress <= f2 * smax)
        win_desc = "%.3g–%.3g σmax (σmax = %.1f МПа)" % (f1, f2, smax)
    else:
        mask = np.isfinite(stress) & np.isfinite(e) & (e >= fit_min) & (e <= fit_max)
        win_desc = "%.3g–%.3g %% деформации" % (100 * fit_min, 100 * fit_max)
    n = int(mask.sum())
    if n < 5:
        s_fin = stress[np.isfinite(stress)]
        e_fin = e[np.isfinite(e) & np.isfinite(stress)]
        diag = []
        if s_fin.size:
            diag.append("кадры с силой: %d, σ %.1f–%.1f МПа"
                        % (s_fin.size, float(s_fin.min()), float(s_fin.max())))
        else:
            diag.append("ни один кадр не попадает в диапазон записи силы — "
                        "проверьте поля «Нагружение на видео начинается с» и "
                        "«Обрабатывать видео, с»")
        if e_fin.size:
            diag.append("деформация там: %.4f–%.4f %%" % (100 * e_fin.min(), 100 * e_fin.max()))
        sys.exit("На окне (%s) мало точек с силой (%d). %s. "
                 "Проверьте синхронизацию видео и силы и параметры окна "
                 "(--fit-min/--fit-max или --fit-stress f1,f2)."
                 % (win_desc, n, "; ".join(diag)))
    slope, intercept = np.polyfit(e[mask], stress[mask], 1)
    pred = slope * e[mask] + intercept
    ss_res = float(np.sum((stress[mask] - pred) ** 2))
    ss_tot = float(np.sum((stress[mask] - np.mean(stress[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    path = out_prefix + "_stress_strain.png"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(100 * e, stress, ".", ms=3, color="#9ecae1", label="опыт")
    xs = np.linspace(float(np.min(e[mask])), float(np.max(e[mask])), 50)
    ax.plot(100 * xs, slope * xs + intercept, "-", color="#d62728", lw=2,
            label="аппроксимация на окне")
    if abs(slope) > 1e-12:
        if fit_stress is not None:
            for f in fit_stress:
                e_at = (f * smax - intercept) / slope
                ax.axvline(100 * e_at, color="#d62728", ls="--", lw=0.8, alpha=0.6)
        else:
            ax.axvline(100 * fit_min, color="#d62728", ls="--", lw=0.8, alpha=0.6)
            ax.axvline(100 * fit_max, color="#d62728", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Деформация, %")
    ax.set_ylabel("Напряжение, МПа")
    ax.set_title(title or ("Диаграмма: E = %.1f МПа (R² = %.5f)" % (slope, r2)))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"E_MPa": float(slope), "E_GPa": float(slope / 1000.0), "R2": float(r2),
            "n_points": n, "window": win_desc,
            "fit_strain_min": float(fit_min), "fit_strain_max": float(fit_max),
            "stress_max_MPa": smax, "plot": path}


def compute_poisson(rows, fit_min, fit_max, fit_stress=None, stress=None):
    """Коэффициент Пуассона: наклон εxx (поперечная) к εaxial = −εyy на окне."""
    e_ax = -np.asarray([r["eps_yy"] for r in rows], dtype=float)
    e_lat = np.asarray([r["eps_xx"] for r in rows], dtype=float)
    mask = np.isfinite(e_ax) & np.isfinite(e_lat)
    if fit_stress is not None:
        if stress is None:
            return None
        stress = np.asarray(stress, dtype=float)
        smax = float(np.nanmax(stress))
        f1, f2 = fit_stress
        mask &= (stress >= f1 * smax) & (stress <= f2 * smax)
    else:
        mask &= (e_ax >= fit_min) & (e_ax <= fit_max)
    n = int(mask.sum())
    if n < 5:
        return None
    slope, intercept = np.polyfit(e_ax[mask], e_lat[mask], 1)
    pred = slope * e_ax[mask] + intercept
    ss_res = float(np.sum((e_lat[mask] - pred) ** 2))
    ss_tot = float(np.sum((e_lat[mask] - np.mean(e_lat[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"nu": float(slope), "R2": float(r2), "n_points": n}


def moving_avg(x, w):
    """Скользящее среднее с сохранением длины (края — с повторением крайних значений)."""
    x = np.asarray(x, dtype=float)
    if w <= 1:
        return x.copy()
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    xp = np.concatenate([np.full(pad_l, x[0]), x, np.full(pad_r, x[-1])])
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def smooth_strain_rows(rows, w):
    """Скользящее среднее деформаций по кадрам (пропуски интерполируются)."""
    if w <= 1:
        return
    for key in ("eps_yy", "eps_xx"):
        arr = np.asarray([r[key] for r in rows], dtype=float)
        fin = np.flatnonzero(np.isfinite(arr))
        if len(fin) > 2 * w:
            arr = np.interp(np.arange(len(arr)), fin, arr[fin])
            arr = moving_avg(arr, w)
            for r, v in zip(rows, arr):
                r[key] = float(v)


def robust_gradient(A, v, min_pts=8, iters=2):
    """МНК с отбраковкой выбросов по невязкам (спекл-патчи иногда
    перепрыгивают на соседние пятна — их надо исключать, а не усреднять)."""
    sel = np.ones(len(v), dtype=bool)
    sol = None
    for _ in range(iters + 1):
        if int(sel.sum()) < min_pts:
            return None
        sol, _, _, _ = np.linalg.lstsq(A[sel], v[sel], rcond=None)
        res = v - A @ sol
        sigma = 1.4826 * float(np.median(np.abs(res[sel])))
        new_sel = np.abs(res) <= max(3.0 * sigma, 0.05)
        if int(new_sel.sum()) < min_pts:
            break
        if bool((new_sel == sel).all()):
            break
        sel = new_sel
    return sol


def track_speckle(video_path, zone, nx=8, ny=8, subset=40, margin=16, thresh=0.5,
                  adapt=0.0, display=False, progress=None, seed_frame=None,
                  stride=1, start_s=None, end_s=None):
    """Спекл-режим: сетка патчей в зоне на грани. Деформации — наклоны
    линейной аппроксимации поля смещений: eps_yy = d(u_y)/dy,
    eps_xx = d(u_x)/dx. Жёсткий сдвиг и малый поворот исключаются сами.
    Внимание: adapt=0.0 — на самоподобном спекле адаптация даёт увод.

    seed_frame: кадр, с которого создаются шаблоны. None — авто: сканируется
    до 60% видео и берётся первый кадр, где зона уже имеет ≥ 80% максимальной
    текстуры (защита от «пустого» кадра 0 — настройка камеры).
    stride: обрабатывать каждый stride-й кадр (1 — все; >1 — быстрый
    диагностический прогон).
    start_s/end_s: диапазон обработки в секундах видео (None — весь ролик);
    служебная заставка в начале просто не попадает в диапазон."""
    if nx < 2 or ny < 2:
        sys.exit("Сетка минимум 2x2 патчей.")
    cap = open_capture(video_path)
    if not cap.isOpened():
        sys.exit("Не удалось открыть видео: %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 1.0:
        fps = 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not total or total != total or total < 1:
        total = 0.0
    zx, zy, zw, zh = [int(v) for v in zone]
    if zw < subset or zh < subset:
        sys.exit("Зона %dx%d px меньше патча (%d px) — увеличьте зону или уменьшите --subset."
                 % (zw, zh, subset))
    step_x = zw / float(nx)
    step_y = zh / float(ny)
    # ---- авто-выбор стартового кадра (кадр 0 часто «мимо» — настройка камеры)
    if seed_frame is None:
        scan = []
        if total:
            stp = max(10, int(total // 400))
            for fr in range(0, int(total * 0.6) + 1, stp):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
                ok, frame = cap.read()
                if not ok:
                    break
                g = to_gray(frame)
                crop = g[zy:zy + zh, zx:zx + zw]
                if crop.size:
                    scan.append((fr, float(crop.std())))
        seed = 0
        if scan:
            smax = max(s for _, s in scan)
            for fr, s in scan:
                if s >= 0.8 * smax:
                    seed = fr
                    break
    else:
        seed = int(seed_frame)
    # диапазон обработки (секунды видео)
    if start_s is not None:
        seed = max(seed, int(round(float(start_s) * fps)))
    stop = int(round(float(end_s) * fps)) if end_s is not None else None
    cap.set(cv2.CAP_PROP_POS_FRAMES, seed)
    print("Спекл: стартовый кадр %d из %d" % (seed, int(total) if total else -1))
    trackers = []
    rows = []
    cx0 = cy0 = None
    corr_hist = []
    valid_hist = []
    i = seed
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if stop is not None and i > stop:
            break
        gray = to_gray(frame)
        if not trackers:
            for j in range(ny):
                for k in range(nx):
                    cx = zx + (k + 0.5) * step_x
                    cy = zy + (j + 0.5) * step_y
                    x0 = int(round(cx - subset / 2.0))
                    y0 = int(round(cy - subset / 2.0))
                    trackers.append(MarkerTracker(gray, (x0, y0, int(subset), int(subset)),
                                                  margin, thresh, adapt))
        cx_list = np.empty(len(trackers))
        cy_list = np.empty(len(trackers))
        corrs = np.empty(len(trackers))
        for idx, tr in enumerate(trackers):
            corrs[idx] = tr.step(gray)
            cx_list[idx], cy_list[idx] = tr.center()
        if cx0 is None:
            cx0 = cx_list.copy()
            cy0 = cy_list.copy()
        good = corrs >= thresh
        nvalid = int(good.sum())
        eps_yy = float("nan")
        eps_xx = float("nan")
        if nvalid >= max(8, (nx * ny) // 2):
            ux = cx_list - cx0
            uy = cy_list - cy0
            A = np.stack([cy0, cx0, np.ones_like(cx0)], axis=1)
            sol_y = robust_gradient(A, uy)
            sol_x = robust_gradient(A, ux)
            if sol_y is not None:
                eps_yy = float(sol_y[0])   # d(u_y)/dy — осевая (при вертикальном нагружении)
            if sol_x is not None:
                eps_xx = float(sol_x[1])   # d(u_x)/dx — поперечная
            # Второй проход: шаблоны, деформированные найденной деформацией.
            # Без этого жёсткий шаблон недосчитывает градиент (strain bias):
            # текстура внутри патча сама сжимается/растягивается на ε.
            if np.isfinite(eps_yy) and np.isfinite(eps_xx) and \
                    (abs(eps_yy) > 1e-6 or abs(eps_xx) > 1e-6):
                for _ in range(2):
                    inv = np.float32([[1.0 / (1.0 + eps_xx), 0.0, 0.0],
                                      [0.0, 1.0 / (1.0 + eps_yy), 0.0]])
                    for idx, tr in enumerate(trackers):
                        tpl_d = cv2.warpAffine(tr.tpl, inv, (tr.w, tr.h),
                                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                               borderMode=cv2.BORDER_REPLICATE)
                        corrs[idx] = tr.match(gray, tpl_d)
                        cx_list[idx], cy_list[idx] = tr.center()
                    good = corrs >= thresh
                    if int(good.sum()) < max(8, (nx * ny) // 2):
                        break
                    nvalid = int(good.sum())
                    ux = cx_list - cx0
                    uy = cy_list - cy0
                    sol_y = robust_gradient(A, uy)
                    sol_x = robust_gradient(A, ux)
                    if sol_y is not None:
                        eps_yy = float(sol_y[0])
                    if sol_x is not None:
                        eps_xx = float(sol_x[1])
        rows.append({"frame": i, "time_s": i / fps, "eps_yy": eps_yy, "eps_xx": eps_xx,
                     "n_valid": nvalid, "n_total": nx * ny,
                     "corr_mean": float(corrs.mean()), "corr_min": float(corrs.min())})
        corr_hist.append(corrs.copy())
        valid_hist.append(good.astype(np.float64))
        span = max(1.0, ((stop - seed) if stop is not None else (total - seed)))
        if progress is not None and span > 0:
            progress(min(1.0, (i - seed + 1) / span))
        if display:
            vis = frame.copy()
            cv2.rectangle(vis, (zx, zy), (zx + zw, zy + zh), (255, 0, 0), 1)
            for idx, tr in enumerate(trackers):
                if good[idx]:
                    px, py = tr.center()
                    cv2.circle(vis, (int(round(px)), int(round(py))), 2, (0, 255, 0), -1)
            cv2.imshow("speckle", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        i += stride
        if stride > 1:
            for _ in range(stride - 1):
                if not cap.grab():
                    break
    cap.release()
    if display:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    if len(rows) < 3:
        sys.exit("Слишком мало кадров (%d) — видео не прочиталось?" % len(rows))
    corr_arr = np.asarray(corr_hist)
    valid_arr = np.asarray(valid_hist)
    subset_stats = []
    for idx in range(len(trackers)):
        subset_stats.append({"id": idx, "cx0": float(cx0[idx]), "cy0": float(cy0[idx]),
                             "corr_mean": float(corr_arr[:, idx].mean()),
                             "valid_frac": float(valid_arr[:, idx].mean())})
    return rows, float(fps), subset_stats


def write_speckle_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "strain_yy", "strain_xx",
                     "n_valid", "n_total", "corr_mean", "corr_min"])
        for r in rows:
            wr.writerow([r["frame"], "%.4f" % r["time_s"],
                         "%.8f" % r["eps_yy"], "%.8f" % r["eps_xx"],
                         r["n_valid"], r["n_total"],
                         "%.4f" % r["corr_mean"], "%.4f" % r["corr_min"]])


def plot_speckle_strain(rows, path, title=""):
    t = [r["time_s"] for r in rows]
    ey = [100.0 * r["eps_yy"] if np.isfinite(r["eps_yy"]) else float("nan") for r in rows]
    ex = [100.0 * r["eps_xx"] if np.isfinite(r["eps_xx"]) else float("nan") for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(t, ey, lw=1.5, color="#1f77b4", label="εyy (осевая)")
    ax.plot(t, ex, lw=1.5, color="#ff7f0e", label="εxx (поперечная)")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Деформация, %")
    ax.set_title(title or "Деформации зоны (спекл-режим)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def estimate_speckle(gray, roi=None):
    """Оценка качества спекла по кадру/зоне: размер пятен, покрытие, контраст.

    Возвращает dict: ok, n_dots, diam_med, diam_p25, diam_p75, diam_max,
    coverage, bg, fg, contrast, threshold. Пятна, касающиеся краёв области,
    не учитываются (их размер недостоверен). Оценка в ПИКСЕЛЯХ кадра —
    именно она нужна для выбора параметров трекинга."""
    img = gray
    if roi is not None:
        x, y, w, h = [int(v) for v in roi]
        h2, w2 = img.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w2, x + w), min(h2, y + h)
        if x1 - x0 < 40 or y1 - y0 < 40:
            return {"ok": False, "reason": "область меньше 40x40 px — выделите больше"}
        img = img[y0:y1, x0:x1]
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    h_, w_ = bw.shape
    areas = []
    for i in range(1, n):
        sx, sy, sw, sh, a = stats[i]
        if sx == 0 or sy == 0 or sx + sw >= w_ or sy + sh >= h_:
            continue
        areas.append(float(a))
    areas = np.asarray(areas, dtype=float)
    if areas.size == 0:
        return {"ok": False, "reason": "пятна не найдены — проверьте кадр"}
    diam = 2.0 * np.sqrt(areas / np.pi)
    cover = float((bw > 0).mean())
    bg = float(img[bw == 0].mean())
    fg = float(img[bw > 0].mean())
    return {"ok": True, "threshold": float(thr), "n_dots": int(areas.size),
            "diam_med": float(np.median(diam)),
            "diam_p25": float(np.percentile(diam, 25)),
            "diam_p75": float(np.percentile(diam, 75)),
            "diam_max": float(diam.max()),
            "coverage": cover, "bg": bg, "fg": fg, "contrast": bg - fg}


def write_summary(path, summary):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def make_report(summary_path, out_path, obj_name="", material="",
                operator="", notes="", area_mm2=None, length_mm=None):
    """Формирует протокол испытания (.docx): параметры, результаты, графики.

    summary_path — *_summary.json из speckle/run; графики берутся рядом
    (*_strain.png, *_stress_strain.png)."""
    try:
        import docx
        from docx.shared import Cm, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        sys.exit("Для отчёта нужен python-docx: pip install python-docx")
    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)
    if summary_path.endswith("_summary.json"):
        prefix = summary_path[:-len("_summary.json")]
    else:
        prefix = os.path.splitext(summary_path)[0]
    strain_png = prefix + "_strain.png"
    ss_png = prefix + "_stress_strain.png"

    doc = docx.Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    title = doc.add_heading("Протокол испытания: деформация и модуль Юнга", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. Объект и параметры", level=1)
    rows = [("Объект", obj_name or "—"),
            ("Материал", material or "—"),
            ("Оператор", operator or "—"),
            ("Дата", time.strftime("%d.%m.%Y")),
            ("Режим", "спекл-сетка" if "zone" in s else "две метки")]
    if area_mm2:
        rows.append(("Площадь сечения A, мм²", "%.2f" % area_mm2))
    if length_mm:
        rows.append(("База/длина L, мм", "%.1f" % length_mm))
    if "zone" in s:
        z = s["zone"]
        rows.append(("Зона измерения, px", "%dx%d" % (z[2], z[3])))
        rows.append(("Сетка патчей", "%dx%d, патч %d px"
                     % (s["grid"][0], s["grid"][1], s.get("subset", 0))))
    if s.get("mm_per_px"):
        rows.append(("Масштаб, мм/px", "%.4f" % s["mm_per_px"]))
    rows.append(("Кадров обработано", str(s.get("n_frames", "—"))))
    t = doc.add_table(rows=len(rows), cols=2)
    t.style = "Table Grid"
    for i, (k, v) in enumerate(rows):
        t.cell(i, 0).text = k
        t.cell(i, 1).text = v

    if "modulus" in s and s["modulus"]:
        m = s["modulus"]
        doc.add_heading("2. Результаты", level=1)
        res = [("Модуль Юнга E", "%.0f МПа = %.2f ГПа" % (m["E_MPa"], m["E_GPa"])),
               ("R² регрессии", "%.5f" % m["R2"]),
               ("Окно расчёта", m.get("window", "—")),
               ("Точек в окне", str(m.get("n_points", "—")))]
        if "poisson" in s and s["poisson"]:
            p = s["poisson"]
            res.append(("Коэффициент Пуассона ν", "%.4f (R² = %.4f)" % (p["nu"], p["R2"])))
        t = doc.add_table(rows=len(res), cols=2)
        t.style = "Table Grid"
        for i, (k, v) in enumerate(res):
            t.cell(i, 0).text = k
            t.cell(i, 1).text = v

    doc.add_heading("3. Графики", level=1)
    if os.path.exists(strain_png):
        doc.add_picture(strain_png, width=Cm(16))
        doc.add_paragraph("Рис. 1. Деформация во времени.", style="Caption")
    if os.path.exists(ss_png):
        doc.add_picture(ss_png, width=Cm(16))
        doc.add_paragraph("Рис. 2. Диаграмма напряжение–деформация.", style="Caption")

    doc.add_heading("4. Примечания", level=1)
    p = doc.add_paragraph(notes or
                          "Деформация измерена оптически по боковой грани образца "
                          "(видеоэкстензометр);модуль Юнга — линейная регрессия "
                          "σ–ε на выбранном окне. Подробнее — RASCHETY.md.")
    doc.add_paragraph("Протокол сформирован автоматически, %s." % time.strftime("%d.%m.%Y %H:%M"))
    doc.save(out_path)
    return out_path


# ------------------------------ подкоманды ---------------------------------

def cmd_setup(args):
    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Не удалось прочитать видео: %s" % args.video)
    if args.zone:
        print("Мышью выделите ЗОНУ со спеклом (центральная часть грани): "
              "Enter — подтвердить, C — отмена.")
        z = cv2.selectROI("zone", frame, showCrosshair=True)
        cv2.destroyAllWindows()
        zone = [int(v) for v in z]
        if zone[2] < 30 or zone[3] < 30:
            sys.exit("Зона слишком мала (или выбор отменён) — выделите участок грани целиком.")
        cfg = {"video": os.path.abspath(args.video), "zone": zone,
               "grid": [8, 8], "subset": 40, "margin": 16, "thresh": 0.5, "adapt": 0.0}
        with open(args.config, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        vis = frame.copy()
        cv2.rectangle(vis, (zone[0], zone[1]),
                      (zone[0] + zone[2], zone[1] + zone[3]), (0, 0, 255), 2)
        prev = os.path.splitext(args.config)[0] + "_preview.png"
        cv2.imwrite(prev, vis)
        print("Сохранено: %s (превью: %s)" % (args.config, prev))
        print("Далее: python video_extensometer.py speckle %s --config %s"
              % (args.video, args.config))
        return
    print("1) Мышью выделите ПЕРВУЮ метку (рамка с небольшим запасом фона): "
          "Enter — подтвердить, C — отмена.")
    r1 = cv2.selectROI("marker 1", frame, showCrosshair=True)
    print("2) Теперь выделите ВТОРУЮ метку.")
    r2 = cv2.selectROI("marker 2", frame, showCrosshair=True)
    cv2.destroyAllWindows()
    r1 = [int(v) for v in r1]
    r2 = [int(v) for v in r2]
    if min(r1[2], r1[3], r2[2], r2[3]) < 3:
        sys.exit("ROI слишком малы (или выбор отменён) — обведите метки целиком.")
    cfg = {"video": os.path.abspath(args.video), "roi1": r1, "roi2": r2,
           "margin": 20, "thresh": 0.55, "adapt": 0.05}
    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    vis = frame.copy()
    for r, col in ((r1, (0, 0, 255)), (r2, (0, 255, 0))):
        cv2.rectangle(vis, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), col, 2)
    prev = os.path.splitext(args.config)[0] + "_preview.png"
    cv2.imwrite(prev, vis)
    print("Сохранено: %s (превью: %s)" % (args.config, prev))
    print("Далее: python video_extensometer.py run %s --config %s" % (args.video, args.config))


def cmd_run(args):
    if args.roi1 and args.roi2:
        rois = (args.roi1, args.roi2)
    elif args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        rois = (cfg["roi1"], cfg["roi2"])
    else:
        sys.exit("Укажите --roi1/--roi2 или --config (создаётся командой setup).")

    rows, d0, fps = track_video(args.video, rois, args.margin, args.thresh,
                                args.adapt, args.display)
    prefix = args.out_prefix
    csv_path = prefix + ".csv"
    plot_path = prefix + "_strain.png"
    write_results_csv(rows, csv_path)
    plot_strain(rows, plot_path)

    mmpp = args.mm_per_px
    gauge_note = ""
    if args.gauge_mm:
        mmpp = args.gauge_mm / d0
        gauge_note = " (из длины базы %.4g мм)" % args.gauge_mm

    c1m = float(np.mean([r["corr1"] for r in rows]))
    c2m = float(np.mean([r["corr2"] for r in rows]))
    c1min = min(r["corr1"] for r in rows)
    c2min = min(r["corr2"] for r in rows)

    print("Кадров: %d, FPS: %.3f" % (len(rows), fps))
    if mmpp:
        print("Начальная база: %.3f px; масштаб: %.5f мм/px%s" % (d0, mmpp, gauge_note))
    else:
        print("Начальная база: %.3f px (масштаб не задан — деформация от этого не зависит)"
              % d0)
    print("Корреляция: метка1 ср. %.4f (мин %.4f); метка2 ср. %.4f (мин %.4f)"
          % (c1m, c1min, c2m, c2min))
    print("CSV: %s" % csv_path)
    print("График деформации: %s" % plot_path)

    summary = {"video": os.path.abspath(args.video), "n_frames": len(rows),
               "fps": fps, "d0_px": d0, "mm_per_px": mmpp,
               "rois": {"roi1": rois[0], "roi2": rois[1]},
               "corr_mean": [c1m, c2m], "corr_min": [c1min, c2min],
               "results_csv": csv_path, "strain_plot": plot_path}

    if args.force:
        if not args.area_mm2:
            sys.exit("Для напряжений укажите площадь сечения: --area-mm2")
        fit = compute_modulus(rows, args.force, args.area_mm2,
                              args.fit_min, args.fit_max, fps, prefix,
                              fit_stress=args.fit_stress,
                              t_offset=-float(getattr(args, "sync", 0.0)))
        summary["modulus"] = fit
        print("Модуль Юнга (окно: %s): E = %.1f МПа = %.3f ГПа; "
              "R² = %.5f; точек: %d"
              % (fit["window"], fit["E_MPa"],
                 fit["E_GPa"], fit["R2"], fit["n_points"]))
        print("Диаграмма: %s" % fit["plot"])

    js = prefix + "_summary.json"
    write_summary(js, summary)
    print("Сводка: %s" % js)


def draw_subpixel_rect(img, x0, y0, x1, y1, fg, bg):
    """Прямоугольник с дробными координатами на сером float-изображении:
    граничные пиксели получают частичное покрытие (антиалиасинг)."""
    H, W = img.shape
    cols = np.arange(W, dtype=np.float64)
    rows = np.arange(H, dtype=np.float64)
    covx = np.clip(np.minimum(cols + 1.0, x1) - np.maximum(cols, x0), 0.0, 1.0)
    covy = np.clip(np.minimum(rows + 1.0, y1) - np.maximum(rows, y0), 0.0, 1.0)
    img += (fg - bg) * np.outer(covy, covx).astype(np.float32)


def cmd_demo(args):
    outdir = args.dir
    os.makedirs(outdir, exist_ok=True)
    W, H, FPS, N = 640, 480, 30, 150
    L0 = 240.0        # база между метками, px
    EPS_MAX = 0.03    # максимальная деформация 3 %
    E_REF = 70000.0   # МПа — модуль, заложенный в синтетические данные
    A0 = 20.0         # мм² — площадь сечения «образца»

    # --- генерация видео: две тёмные метки на светлом фоне, нижняя неподвижна
    video_path = os.path.join(outdir, "demo_video.mp4")
    wr, video_path = open_writer(video_path, FPS, (W, H))
    rng = np.random.default_rng(7)
    truth = []
    for i in range(N):
        eps = EPS_MAX * i / 119.0 if i < 120 else EPS_MAX
        d = L0 * eps
        img = np.full((H, W), 205.0, np.float32)
        y_top = 120.0 - d             # верхняя метка уходит вверх, дробные координаты
        y_bot = 360.0                 # нижняя неподвижна
        draw_subpixel_rect(img, 302.0, y_top - 13.0, 338.0, y_top + 13.0, 35.0, 205.0)
        draw_subpixel_rect(img, 302.0, y_bot - 13.0, 338.0, y_bot + 13.0, 35.0, 205.0)
        img = cv2.GaussianBlur(img, (5, 5), 1.2)
        noise = rng.normal(0.0, 1.0, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        wr.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        truth.append((i, i / FPS, eps, d))
    wr.release()

    truth_path = os.path.join(outdir, "ground_truth.csv")
    with open(truth_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "eps_true", "disp_px_true"])
        for (i, t, eps, d) in truth:
            w.writerow([i, "%.4f" % t, "%.6f" % eps, "%.4f" % d])

    force_path = os.path.join(outdir, "force.csv")
    with open(force_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "force_N"])
        for (i, t, eps, d) in truth:
            w.writerow(["%.4f" % t, "%.2f" % (eps * E_REF * A0)])

    # --- трекинг «как на реальном видео»
    rois = ([300, 105, 40, 34], [300, 345, 40, 34])
    rows, d0, fps = track_video(video_path, rois, margin=20, thresh=0.5, adapt=0.05)

    n = min(len(rows), len(truth))
    eps_meas = np.asarray([r["eps"] for r in rows[:n]])
    eps_true = np.asarray([t[2] for t in truth[:n]])
    err = eps_meas - eps_true
    mean_err = float(np.mean(np.abs(err)))
    max_err = float(np.max(np.abs(err)))

    prefix = os.path.join(outdir, "demo")
    write_results_csv(rows, prefix + ".csv")
    plot_strain(rows, prefix + "_strain.png", "Демо: деформация от времени (синтетика)")
    fit = compute_modulus(rows, force_path, A0, 0.002, 0.025, fps, prefix)

    e_err_pct = 100.0 * abs(fit["E_MPa"] - E_REF) / E_REF
    print("")
    print("===== Проверка конвейера на синтетике =====")
    print("Заложено: база %.0f px (= 60 мм), деформация 0→3 %%, E = %.0f МПа, площадь %.0f мм²"
          % (L0, E_REF, A0))
    print("Восстановлено: база %.3f px; ошибка деформации: средняя %.2e, макс %.2e "
          "(%.2f %% от диапазона 3 %%)" % (d0, mean_err, max_err, 100 * max_err / EPS_MAX))
    print("Модуль Юнга: E = %.1f МПа (истина %.0f) — ошибка %.2f %%; R² = %.5f; точек: %d"
          % (fit["E_MPa"], E_REF, e_err_pct, fit["R2"], fit["n_points"]))
    print("")
    print("Файлы в папке %s:" % outdir)
    print("  %s           — демо-видео (0→3 %% растяжения, 5 с)" % os.path.basename(video_path))
    print("  demo.csv / demo_strain.png / demo_stress_strain.png / demo_summary.json")
    print("  ground_truth.csv, force.csv — эталонные данные для сравнения")
    print("")
    print("Дальше: снимите своё видео и выполните setup + run (см. README.md).")

    write_summary(prefix + "_summary.json", {
        "video": video_path, "n_frames": len(rows), "fps": fps, "d0_px": d0,
        "eps_error_mean_abs": mean_err, "eps_error_max_abs": max_err,
        "E_ref_MPa": E_REF, "modulus": fit, "area_mm2": A0,
        "gauge_mm_assumed": 60.0, "truth_csv": truth_path, "force_csv": force_path,
    })


def cmd_speckle(args):
    if args.zone:
        zone = args.zone if isinstance(args.zone, (list, tuple)) else parse_roi(args.zone)
    elif args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "zone" not in cfg:
            sys.exit("В %s нет зоны — для спекл-режима создайте конфиг командой setup --zone."
                     % args.config)
        zone = cfg["zone"]
    else:
        sys.exit("Укажите --zone x,y,w,h или --config (создаётся командой setup --zone).")
    try:
        nx, ny = [int(v) for v in args.grid.split(",")]
    except ValueError:
        sys.exit("--grid формат nx,ny (например 8,8)")
    rows, fps, subset_stats = track_speckle(
        args.video, zone, nx, ny, args.subset, args.margin, args.thresh, args.adapt,
        args.display, start_s=getattr(args, "start", None),
        end_s=getattr(args, "end", None))
    smooth_strain_rows(rows, args.smooth)
    prefix = args.out_prefix
    csv_path = prefix + "_speckle.csv"
    plot_path = prefix + "_strain.png"
    sub_csv = prefix + "_subsets.csv"
    write_speckle_csv(rows, csv_path)
    plot_speckle_strain(rows, plot_path)
    with open(sub_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "cx0_px", "cy0_px", "corr_mean", "valid_frac"])
        for s in subset_stats:
            w.writerow([s["id"], "%.2f" % s["cx0"], "%.2f" % s["cy0"],
                        "%.4f" % s["corr_mean"], "%.3f" % s["valid_frac"]])
    ok_frames = [r for r in rows if np.isfinite(r["eps_yy"])]
    zx, zy, zw, zh = zone
    print("Кадров: %d, FPS: %.3f; зона %dx%d px; сетка %dx%d, патч %d px"
          % (len(rows), fps, zw, zh, nx, ny, args.subset))
    if args.mm_per_px:
        print("Размер зоны: %.2f × %.2f мм (масштаб %.4f мм/px)"
              % (zw * args.mm_per_px, zh * args.mm_per_px, args.mm_per_px))
    print("Кадров с достоверной сеткой: %d из %d" % (len(ok_frames), len(rows)))
    print("CSV: %s; качество патчей: %s" % (csv_path, sub_csv))
    print("График деформаций: %s" % plot_path)
    summary = {"video": os.path.abspath(args.video), "zone": zone, "grid": [nx, ny],
               "subset": args.subset, "n_frames": len(rows), "fps": fps,
               "n_valid_frames": len(ok_frames), "results_csv": csv_path,
               "strain_plot": plot_path, "subsets_csv": sub_csv}
    stress = None
    if args.force:
        if not args.area_mm2:
            sys.exit("Для напряжений укажите площадь сечения: --area-mm2")
        stress = stress_from_force(rows, args.force, args.area_mm2, fps,
                                   t_offset=-float(getattr(args, "sync", 0.0)))
        fit = compute_modulus(rows, None, args.area_mm2, args.fit_min, args.fit_max,
                              fps, prefix, eps_key="eps_yy", eps_sign=-1.0,
                              fit_stress=args.fit_stress, stress=stress)
        summary["modulus"] = fit
        print("Модуль Юнга (окно: %s): E = %.1f МПа = %.3f ГПа; R² = %.5f; точек: %d"
              % (fit["window"], fit["E_MPa"], fit["E_GPa"], fit["R2"], fit["n_points"]))
        print("Диаграмма: %s" % fit["plot"])
        nu = compute_poisson(rows, args.fit_min, args.fit_max,
                             fit_stress=args.fit_stress, stress=stress)
        if nu:
            summary["poisson"] = nu
            print("Коэффициент Пуассона (то же окно): ν = %.4f; R² = %.4f; точек: %d"
                  % (nu["nu"], nu["R2"], nu["n_points"]))
        else:
            print("Коэффициент Пуассона не посчитан — мало точек на окне.")
    js = prefix + "_summary.json"
    write_summary(js, summary)
    print("Сводка: %s" % js)


def draw_dot_aa(img, x, y, r, g, bg):
    """Пятно с дробным центром: частичное покрытие пикселей (антиалиасинг)."""
    H, W = img.shape
    x0 = int(np.floor(x - r - 1.0))
    x1 = int(np.ceil(x + r + 1.0))
    y0 = int(np.floor(y - r - 1.0))
    y1 = int(np.ceil(y + r + 1.0))
    X0, Y0 = max(0, x0), max(0, y0)
    X1, Y1 = min(W - 1, x1), min(H - 1, y1)
    if X1 < X0 or Y1 < Y0:
        return
    xs = np.arange(X0, X1 + 1, dtype=np.float32)
    ys = np.arange(Y0, Y1 + 1, dtype=np.float32)
    dist = np.sqrt((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2)
    cov = np.clip(r + 0.5 - dist, 0.0, 1.0)
    img[Y0:Y1 + 1, X0:X1 + 1] += (g - bg) * cov


def cmd_demo_speckle(args):
    outdir = args.dir
    os.makedirs(outdir, exist_ok=True)
    W, H, FPS, N = 640, 480, 30, 150
    zone = (150, 100, 340, 280)
    NX, NY, SUBSET = 8, 8, 40
    E_REF = 30000.0   # МПа, заложено в синтетику
    NU_REF = 0.25
    A0 = 900.0        # мм² (куб 30×30 мм)
    EPS_MAX = 0.004   # осевая деформация 0.4 % (сжатие)
    rng = np.random.default_rng(11)
    zx, zy, zw, zh = zone
    ccx, ccy = zx + zw / 2.0, zy + zh / 2.0
    # Спекл рисуется каждый кадр заново с антиалиасингом (как реальная матрица
    # камеры наблюдает движущиеся пятна) — без промежуточного ресемплинга,
    # который вносит систематическую погрешность peak-locking.
    dots = []
    for _ in range(700):
        dots.append((float(rng.uniform(8, W - 9)), float(rng.uniform(8, H - 9)),
                     float(rng.uniform(1.2, 3.6)), float(rng.uniform(30, 90))))
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    truth = []
    for i in range(N):
        ey = -EPS_MAX * i / 119.0 if i < 120 else -EPS_MAX
        ex = -NU_REF * ey
        img = np.full((H, W), 200.0, np.float32)
        for (bx, by, r, g) in dots:
            x = ccx + (1.0 + ex) * (bx - ccx)
            y = ccy + (1.0 + ey) * (by - ccy)
            draw_dot_aa(img, x, y, r, g, 200.0)
        img = cv2.GaussianBlur(img, (5, 5), 1.0)
        noise = rng.normal(0.0, 1.0, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(frames_dir, "frame_%04d.png" % i), img)
        truth.append((i, i / FPS, ey, ex))
    video_path = os.path.join(frames_dir, "frame_%04d.png")  # PNG-последовательность (без потерь)

    truth_path = os.path.join(outdir, "ground_truth_speckle.csv")
    with open(truth_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "eps_yy_true", "eps_xx_true"])
        for (i, t, ey, ex) in truth:
            w.writerow([i, "%.4f" % t, "%.8f" % ey, "%.8f" % ex])

    force_path = os.path.join(outdir, "force_speckle.csv")
    with open(force_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "force_N"])
        for (i, t, ey, ex) in truth:
            w.writerow(["%.4f" % t, "%.1f" % (-ey * E_REF * A0)])

    rows, fps, subset_stats = track_speckle(video_path, zone, NX, NY, SUBSET,
                                            margin=12, thresh=0.5, adapt=0.0)
    smooth_strain_rows(rows, 5)

    n = min(len(rows), len(truth))
    ey_meas = np.asarray([r["eps_yy"] for r in rows[:n]])
    ey_true = np.asarray([t[2] for t in truth[:n]])
    err = ey_meas - ey_true
    mean_err = float(np.nanmean(np.abs(err)))
    max_err = float(np.nanmax(np.abs(err)))

    prefix = os.path.join(outdir, "demo_speckle")
    write_speckle_csv(rows, prefix + "_speckle.csv")
    plot_speckle_strain(rows, prefix + "_strain.png",
                        "Демо-спекл: деформации зоны (синтетика)")
    stress = stress_from_force(rows, force_path, A0, fps)
    fit = compute_modulus(rows, None, A0, 0.001, 0.003, fps, prefix,
                          eps_key="eps_yy", eps_sign=-1.0,
                          fit_stress=(0.1, 0.5), stress=stress)
    nu = compute_poisson(rows, 0.001, 0.003, fit_stress=(0.1, 0.5), stress=stress)
    e_err_pct = 100.0 * abs(fit["E_MPa"] - E_REF) / E_REF
    print("")
    print("===== Проверка спекл-режима на синтетике =====")
    print("Заложено: зона %dx%d px, сетка %dx%d, патч %d px; осевая деформация 0→0.4 %% (сжатие)"
          % (zw, zh, NX, NY, SUBSET))
    print("ν = %.2f, E = %.0f МПа, куб 30×30 мм (площадь %.0f мм²)" % (NU_REF, E_REF, A0))
    print("Ошибка осевой деформации: средняя %.2e, макс %.2e" % (mean_err, max_err))
    print("Модуль Юнга (окно %s): E = %.1f МПа — ошибка %.2f %%; R² = %.5f"
          % (fit["window"], fit["E_MPa"], e_err_pct, fit["R2"]))
    if nu:
        nu_err_pct = 100.0 * abs(nu["nu"] - NU_REF) / NU_REF
        print("Пуассон: ν = %.3f — ошибка %.2f %%; R² = %.4f"
              % (nu["nu"], nu_err_pct, nu["R2"]))
    print("")
    print("Файлы в папке %s: frames/frame_0000.png … (PNG, без потерь)," % outdir)
    print("  demo_speckle_speckle.csv, demo_speckle_strain.png, demo_speckle_stress_strain.png,")
    print("  demo_speckle_subsets.csv, demo_speckle_summary.json, ground_truth_speckle.csv, force_speckle.csv")

    write_summary(prefix + "_summary.json", {
        "video": video_path, "zone": zone, "grid": [NX, NY], "subset": SUBSET,
        "n_frames": len(rows), "fps": fps,
        "eps_error_mean_abs": mean_err, "eps_error_max_abs": max_err,
        "E_ref_MPa": E_REF, "nu_ref": NU_REF, "area_mm2": A0,
        "modulus": fit, "poisson": nu,
        "truth_csv": truth_path, "force_csv": force_path,
    })


# --------------------------------- CLI -------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Простой видеоэкстензометр: две метки -> деформация -> модуль Юнга.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("demo", help="сгенерировать демо-видео и проверить точность конвейера")
    pd.add_argument("dir", nargs="?", default="demo_out", help="папка результатов")
    pd.set_defaults(func=cmd_demo)

    pds = sub.add_parser("demo-speckle", help="синтетика для спекл-режима: εyy/εxx, E и ν")
    pds.add_argument("dir", nargs="?", default="demo_speckle_out", help="папка результатов")
    pds.set_defaults(func=cmd_demo_speckle)

    ps = sub.add_parser("setup", help="интерактивно выделить две метки, сохранить config")
    ps.add_argument("video", help="путь к видео (mp4/avi/mov...)")
    ps.add_argument("--config", default="config.json", help="куда сохранить конфиг")
    ps.add_argument("--zone", action="store_true",
                    help="режим спекл: выделить одну зону вместо двух меток")
    ps.set_defaults(func=cmd_setup)

    pr = sub.add_parser("run", help="трекинг меток, деформация и (опц.) модуль Юнга")
    pr.add_argument("video", help="путь к видео")
    pr.add_argument("--config", default=None, help="config.json из команды setup")
    pr.add_argument("--roi1", type=parse_roi, default=None, help="x,y,w,h первой метки")
    pr.add_argument("--roi2", type=parse_roi, default=None, help="x,y,w,h второй метки")
    pr.add_argument("--margin", type=int, default=20, help="запас поиска метки, px")
    pr.add_argument("--thresh", type=float, default=0.55, help="порог корреляции")
    pr.add_argument("--adapt", type=float, default=0.05, help="скорость адаптации шаблона")
    pr.add_argument("--out-prefix", default="extensometer", help="префикс файлов результатов")
    pr.add_argument("--gauge-mm", type=float, default=None,
                    help="реальная база между метками, мм (для масштаба мм/px)")
    pr.add_argument("--mm-per-px", type=float, default=None, help="масштаб напрямую")
    pr.add_argument("--force", default=None, help="CSV силы: time_s,force_N (или frame,force_N)")
    pr.add_argument("--area-mm2", type=float, default=None, help="площадь сечения, мм²")
    pr.add_argument("--fit-min", type=float, default=0.0005,
                    help="низ окна деформаций для регрессии (доли ед.)")
    pr.add_argument("--fit-max", type=float, default=0.003,
                    help="верх окна деформаций для регрессии (доли ед.)")
    pr.add_argument("--fit-stress", type=parse_frac_pair, default=None,
                    help="окно по напряжению: f1,f2 доли σmax (например 0.1,0.5)")
    pr.add_argument("--sync", type=float, default=0.0,
                    help="секунда видео, на которой началось нагружение (t=0 силы)")
    pr.add_argument("--display", action="store_true", help="показывать трекинг в окне")
    pr.set_defaults(func=cmd_run)

    psk = sub.add_parser("speckle",
                         help="спекл-режим: сетка патчей, осевая/поперечная деформация, E и ν")
    psk.add_argument("video", help="путь к видео")
    psk.add_argument("--config", default=None, help="config.json из команды setup --zone")
    psk.add_argument("--zone", type=parse_roi, default=None, help="x,y,w,h зоны со спеклом")
    psk.add_argument("--grid", default="8,8", help="сетка патчей nx,ny (по умолчанию 8,8)")
    psk.add_argument("--subset", type=int, default=40, help="размер патча, px")
    psk.add_argument("--margin", type=int, default=16, help="запас поиска патча, px")
    psk.add_argument("--thresh", type=float, default=0.5, help="порог корреляции патча")
    psk.add_argument("--adapt", type=float, default=0.0,
                     help="скорость адаптации шаблонов (для спекла 0 — рекомендуется)")
    psk.add_argument("--smooth", type=int, default=1,
                     help="скользящее среднее деформаций по кадрам (1 — выкл)")
    psk.add_argument("--out-prefix", default="speckle", help="префикс файлов результатов")
    psk.add_argument("--mm-per-px", type=float, default=None,
                     help="масштаб для отчёта размера зоны, мм/px")
    psk.add_argument("--force", default=None, help="CSV силы: time_s,force_N (или frame,force_N)")
    psk.add_argument("--area-mm2", type=float, default=None, help="площадь сечения, мм²")
    psk.add_argument("--fit-min", type=float, default=0.0005, help="низ окна деформаций (доли ед.)")
    psk.add_argument("--fit-max", type=float, default=0.003, help="верх окна деформаций (доли ед.)")
    psk.add_argument("--fit-stress", type=parse_frac_pair, default=None,
                     help="окно по напряжению: f1,f2 доли σmax (например 0.1,0.5)")
    psk.add_argument("--display", action="store_true", help="показывать трекинг в окне")
    psk.add_argument("--sync", type=float, default=0.0,
                     help="секунда видео, на которой началось нагружение (t=0 силы)")
    psk.add_argument("--start", type=float, default=None,
                     help="начало обрабатываемого диапазона видео, с")
    psk.add_argument("--end", type=float, default=None,
                     help="конец обрабатываемого диапазона видео, с")
    psk.set_defaults(func=cmd_speckle)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
