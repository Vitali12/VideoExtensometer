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


def _num_or_none(s):
    """Число из ячейки (точка или запятая, неразрывные пробелы) или None."""
    try:
        return float(str(s).replace(",", ".").replace("\u00a0", "").strip())
    except (ValueError, TypeError):
        return None


def _col_letter(idx):
    """0-based индекс колонки -> буква Excel (0 -> A, 7 -> H)."""
    s = ""
    idx += 1
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def _grid_from_text(path):
    """Сетка строк текстового CSV/TXT: декодирование + выбор разделителя."""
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
    head = next((ln for ln in text.splitlines() if ln.strip()), "")
    if ";" in head:
        delim = ";"
    elif "\t" in head:
        delim = "\t"
    else:
        delim = ","
    rows = [[c.strip() for c in row]
            for row in csv.reader(text.splitlines(), delimiter=delim)]
    return [r for r in rows if any(c for c in r)]


def _grid_from_xlsx(path):
    """Сетка строк первого листа .xlsx/.xlsm стандартной библиотекой
    (zipfile + ElementTree) — внешние зависимости не нужны."""
    import zipfile
    from xml.etree import ElementTree as ET
    NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    NS_PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        sys.exit("Не удалось открыть Excel-файл силы: %s" % path)
    with z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(NS + "si"):
                shared.append("".join(t.text or "" for t in si.iter(NS + "t")))
        try:
            wb = ET.fromstring(z.read("xl/workbook.xml"))
        except KeyError:
            sys.exit("В Excel-файле силы нет xl/workbook.xml: %s" % path)
        sheets = wb.find(NS + "sheets")
        if sheets is None or len(sheets) == 0:
            sys.exit("В Excel-файле силы нет листов: %s" % path)
        first = sheets[0]
        rid = first.attrib.get(NS_REL + "id", "")
        target = None
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        for rel in rels.findall(NS_PKG + "Relationship"):
            if rel.attrib.get("Id") == rid:
                target = rel.attrib.get("Target", "")
                break
        if not target:
            sys.exit("В Excel-файле силы не найден первый лист: %s" % path)
        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        try:
            sroot = ET.fromstring(z.read(target))
        except KeyError:
            sys.exit("В Excel-файле силы нет файла листа %s: %s" % (target, path))
        cells = {}
        maxr = maxc = -1
        for c in sroot.iter(NS + "c"):
            ref = c.attrib.get("r", "")
            letters = []
            for ch in ref:
                if ch.isalpha():
                    letters.append(ch)
                else:
                    break
            if not letters:
                continue
            ci = 0
            for ch in "".join(letters):
                ci = ci * 26 + (ord(ch.upper()) - 64)
            ci -= 1
            digits = "".join(ch for ch in ref if ch.isdigit())
            ri = (int(digits) - 1) if digits else -1
            if ri < 0 or ci < 0 or ci > 63 or ri > 200000:
                continue
            t = c.attrib.get("t")
            if t == "inlineStr":
                is_ = c.find(NS + "is")
                val = "".join(x.text or "" for x in is_.iter(NS + "t")) if is_ is not None else ""
            else:
                v = c.find(NS + "v")
                if v is None:
                    val = ""
                elif t == "s":
                    try:
                        val = shared[int(v.text)]
                    except (ValueError, IndexError):
                        val = ""
                else:
                    val = v.text or ""
            if val != "":
                cells[(ri, ci)] = val
                maxr = max(maxr, ri)
                maxc = max(maxc, ci)
        if maxr < 0:
            return []
        return [[cells.get((r, c), "") for c in range(maxc + 1)]
                for r in range(maxr + 1)]


def _load_force_grid(path):
    """Сетка строк файла силы: .xlsx/.xlsm или текстовый CSV/TXT."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        return _grid_from_xlsx(path)
    if ext == ".xls":
        sys.exit("Старый формат .xls не поддерживается — пересохраните как .xlsx или CSV.")
    return _grid_from_text(path)


def _looks_time(cell):
    c = str(cell).lower().strip()
    if not c:
        return False
    return (("врем" in c) or ("time" in c) or ("кадр" in c) or ("frame" in c)
            or c.startswith("t") or c in ("t,с", "t_с", "t,c", "t_c", "t (с)", "t (s)"))


def _looks_force(cell):
    c = str(cell).lower().strip()
    if not c:
        return False
    return (("force" in c) or ("сила" in c) or ("нагруз" in c)
            or c in ("p", "f", "н", "p,н", "f,н", "p,n", "f,n", "p (н)", "f (n)"))


def _series_label(grid, header_row, c0, c1, pos):
    """Подпись серии: ближайшие сверху номер/текст в полосе колонок серии.
    Номер 0..99 -> «Образец N»; иначе текст; иначе «Серия k (колонка X)»."""
    text_lbl = None
    num_lbl = None
    for r in range(header_row - 1, max(-1, header_row - 9), -1):
        if r >= len(grid):
            continue
        for c in range(c0, min(c1 + 1, len(grid[r]))):
            s = str(grid[r][c]).strip()
            if not s:
                continue
            v = _num_or_none(s)
            if v is not None:
                if num_lbl is None and float(v).is_integer() and 0 <= v <= 99:
                    num_lbl = int(v)
            elif text_lbl is None and any(ch.isalpha() for ch in s) and not _is_header_word(s):
                text_lbl = s[:40]
        if text_lbl is not None:
            break
    if num_lbl is not None:
        return "Образец %d" % num_lbl
    if text_lbl:
        return text_lbl
    return "Серия %d (колонка %s)" % (pos + 1, _col_letter(c1))


def _find_number_row(grid, header_row, strips):
    """Строка с номерами образцов: в полосе каждой серии — одно целое 0..99,
    числа по сериям различны и идут подряд (0,1,2,3,4 или 1,2,3,4)."""
    for r in range(header_row - 1, max(-1, header_row - 9), -1):
        if r >= len(grid):
            continue
        vals = []
        ok = True
        for (c0, c1) in strips:
            vs = []
            for c in range(c0, min(c1 + 1, len(grid[r]))):
                v = _num_or_none(grid[r][c])
                if v is not None and float(v).is_integer() and 0 <= v <= 99:
                    vs.append(int(v))
            if not vs or len(set(vs)) != 1:
                ok = False
                break
            vals.append(vs[0])
        if ok and len(set(vals)) == len(vals) and max(vals) - min(vals) == len(vals) - 1:
            return vals
    return None


_UNIT_WORDS = {"с", "сек", "мм", "см", "м", "н", "кн", "кн/н", "н/мм", "мпa", "мпа", "%", "сек.", "deg", "град"}
_HEADER_WORDS = {"ход", "stroke", "disp", "displacement", "перемещение", "перем", "displ."}


def _is_header_word(s):
    c = str(s).lower().strip().rstrip(",.")
    return c in _HEADER_WORDS or c.startswith("ход")


def _common_text_row(grid, r, strips):
    """Общий текст для всех серий в строке r (например материал).
    Единицы, слова время/сила/ход и пустые ячейки игнорируются; у части
    серий текст может отсутствовать (как у первой тройки колонок)."""
    texts = []
    for (c0, c1) in strips:
        ts = []
        for c in range(c0, min(c1 + 1, len(grid[r]))):
            s = str(grid[r][c]).strip()
            if s and any(ch.isalpha() for ch in s):
                if _looks_time(s) or _looks_force(s) or _is_header_word(s):
                    continue
                if s.lower().strip(".") in _UNIT_WORDS:
                    continue
                ts.append(s)
        texts.append(ts[0] if ts else "")
    nonempty = [t for t in texts if t]
    if nonempty and len(set(nonempty)) == 1:
        return nonempty[0][:40]
    return None


def _series_label_vertical(grid, header_row, pos):
    """Подпись вертикальной серии: текстовая ячейка непосредственно над
    повторяющейся шапкой (например «Образец 2»)."""
    for r in range(header_row - 1, max(-1, header_row - 5), -1):
        if r >= len(grid):
            continue
        for c in range(min(len(grid[r]), 4)):
            s = str(grid[r][c]).strip()
            if s and any(ch.isalpha() for ch in s):
                if _looks_time(s) or _looks_force(s):
                    continue
                return s[:40]
    return "Серия %d" % (pos + 1)


def _find_series_groups(grid):
    """Найти серии «Время/Сила» в файле силы.

    Раскладки: несколько образцов РЯДОМ (триплеты/пары колонок с шапкой,
    как в выгрузках пресса), серии ДРУГ ПОД ДРУГОМ с повторяющимися
    заголовками, одна серия с заголовком. Возвращает список dict
    (label, header_row, end_row, t_col, f_col, has_time)."""
    nrow = len(grid)
    if nrow == 0:
        return []
    ncol = max(len(r) for r in grid)
    if ncol == 0:
        return []

    def counts(r):
        tc = fc = 0
        tcols, fcols = [], []
        for c, cell in enumerate(grid[r]):
            if _looks_time(cell):
                tc += 1
                tcols.append(c)
            elif _looks_force(cell):
                fc += 1
                fcols.append(c)
        return tc, fc, tcols, fcols

    # 1) горизонтальная раскладка: одна строка шапки с >= 2 «Время» и >= 2 «Сила»
    best = None
    for r in range(min(nrow, 80)):
        tc, fc, tcols, fcols = counts(r)
        if tc >= 2 and fc >= 2:
            if best is None or (tc + fc) > best[1]:
                best = (r, tc + fc, tcols, fcols)
    if best:
        r, _, tcols, fcols = best
        # полосы серий: от колонки «Время» серии до колонки «Время» следующей
        strips = []
        for i, tc_ in enumerate(tcols):
            nxt = tcols[i + 1] if i + 1 < len(tcols) else ncol
            fc_ = next((f for f in fcols if f > tc_ and f < nxt), None)
            if fc_ is not None and fc_ - tc_ <= 2:
                strips.append((tc_, max(fc_, min(nxt - 1, tc_ + 3))))
        nums = _find_number_row(grid, r, strips) if len(strips) >= 2 else None
        mat = None
        if nums:
            for rr in range(r - 1, max(-1, r - 10), -1):
                if rr >= len(grid):
                    continue
                mat = _common_text_row(grid, rr, strips)
                if mat:
                    break
        groups = []
        for i, (tc_, fc_) in enumerate([(s[0], next(f for f in fcols if f > s[0] and f < (tcols[i + 1] if i + 1 < len(tcols) else ncol)))
                                         for s in strips]):
            if nums is not None:
                lbl = ("%s — образец %d" % (mat, nums[i])) if mat else ("Образец %d" % nums[i])
            else:
                lbl = _series_label(grid, r, tc_, fc_, i)
            groups.append({"label": lbl,
                           "header_row": r, "end_row": nrow,
                           "t_col": tc_, "f_col": fc_, "has_time": True})
        return groups

    # 2) вертикальная раскладка: повторяющиеся шапки «Время/Сила»
    hdr_rows = []
    for r in range(min(nrow, 400)):
        tc, fc, tcols, fcols = counts(r)
        if tc == 1 and fc == 1:
            hdr_rows.append((r, tcols[0], fcols[0]))
    if len(hdr_rows) >= 2:
        t_set = {t for _, t, _ in hdr_rows}
        f_set = {f for _, _, f in hdr_rows}
        if len(t_set) == 1 and len(f_set) == 1:
            groups = []
            for i, (r, tc_, fc_) in enumerate(hdr_rows):
                end = hdr_rows[i + 1][0] if i + 1 < len(hdr_rows) else nrow
                groups.append({"label": _series_label_vertical(grid, r, len(groups)),
                               "header_row": r, "end_row": end,
                               "t_col": tc_, "f_col": fc_, "has_time": True})
            return groups

    # 3) одиночная шапка
    for r in range(min(nrow, 80)):
        tc, fc, tcols, fcols = counts(r)
        if tc >= 1 and fc >= 1:
            return [{"label": _series_label(grid, r, tcols[0], fcols[0], 0),
                     "header_row": r, "end_row": nrow,
                     "t_col": tcols[0], "f_col": fcols[0], "has_time": True}]
        if tc == 0 and fc >= 1:
            return [{"label": _series_label(grid, r, fcols[0], fcols[0], 0),
                     "header_row": r, "end_row": nrow,
                     "t_col": None, "f_col": fcols[0], "has_time": False}]
    return []


def _extract_series(grid, g, force_dt=0.01):
    """Данные одной серии: (times, forces) — массивы numpy, либо None."""
    times, forces = [], []
    fc = g["f_col"]
    tc = g["t_col"] if g["has_time"] else None
    for r in grid[g["header_row"] + 1: g["end_row"]]:
        f = _num_or_none(r[fc]) if fc < len(r) else None
        if f is None:
            continue
        t = None
        if tc is not None and tc < len(r):
            t = _num_or_none(r[tc])
        if t is None:
            t = len(times) * force_dt
        times.append(t)
        forces.append(f)
    if len(times) < 2:
        return None
    times = np.asarray(times, dtype=float)
    forces = np.asarray(forces, dtype=float)
    order = np.argsort(times)
    return times[order], forces[order]


def list_specimens(path, force_dt=0.01):
    """Список серий (образцов) в файле силы.

    Файл силы может содержать данные серии испытаний: несколько образцов
    рядом (например триплеты «Время/Сила/Ход» с номерами образцов в шапке)
    или друг под другом. Возвращает список dict:
      index, label, n_points, t_min, t_max, f_min, f_max, t_peak, f_peak.
    Пустой список — нестандартный одиночный файл (читается прежним кодом)."""
    grid = _load_force_grid(path)
    out = []
    for g in _find_series_groups(grid):
        res = _extract_series(grid, g, force_dt)
        if res is None:
            continue
        t, f = res
        ipk = int(np.argmax(f))
        out.append({"index": len(out), "label": g["label"], "t_col": g["t_col"],
                    "f_col": g["f_col"], "header_row": g["header_row"],
                    "has_time": g["has_time"], "n_points": int(t.size),
                    "t_min": float(t[0]), "t_max": float(t[-1]),
                    "f_min": float(f.min()), "f_max": float(f.max()),
                    "t_peak": float(t[ipk]), "f_peak": float(f[ipk])})
    return out


def read_force_csv(path, fps, force_dt=0.01, specimen=None):
    """CSV/Excel с колонками время/сила.

    Понимает: кодировки utf-8 / cp1251 / utf-16; разделители ; , таб;
    десятичную запятую; русские и английские заголовки (Время/Сила,
    time_s/force_N); файлы без заголовка (тогда столбцы 0/1);
    Excel-файлы .xlsx/.xlsm (первый лист).
    Если колонки времени нет (например только «Сила») — время
    восстанавливается по шагу force_dt (по умолчанию 0,01 с = 100 Гц).

    specimen: номер серии/образца в файле с несколькими записями
        (список серий — list_specimens()). None — одиночная серия;
        в многосерийном файле без указания образца будет ошибка
        с перечнем найденных серий.
    """
    grid = _load_force_grid(path)
    series = []
    for g in _find_series_groups(grid):
        res = _extract_series(grid, g, force_dt)
        if res is not None:
            series.append((g, res))
    if not series:
        # нестандартный файл без узнаваемых шапок — прежние эвристики
        return _read_force_csv_text_legacy(path, fps, force_dt)
    names = "; ".join("%d) %s" % (i + 1, g["label"]) for i, (g, _) in enumerate(series))
    if specimen is None:
        if len(series) == 1:
            return series[0][1]
        sys.exit("В файле силы %d серий (образцов): %s. Укажите нужный образец: "
                 "в GUI — список «Образец из файла силы», в CLI — --specimen N "
                 "(нумерация с 0)." % (len(series), names))
    if not (0 <= specimen < len(series)):
        sys.exit("Образец с номером %s не найден: в файле %d серий: %s "
                 "(нумерация с 0)." % (specimen, len(series), names))
    return series[specimen][1]


def _read_force_csv_text_legacy(path, fps, force_dt=0.01):
    """CSV с колонками время/сила (эвристики для нестандартных файлов).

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


def stress_from_force(rows, force_csv, area_mm2, fps, t_offset=0.0, force_dt=0.01,
                      specimen=None):
    """Синхронизация силы с кадрами: напряжение (МПа) на каждый кадр.
    t_offset: t_маш = t_видео + t_offset. force_dt — шаг для файлов без времени."""
    ft, ff = read_force_csv(force_csv, fps, force_dt=force_dt, specimen=specimen)
    t = np.asarray([r["time_s"] for r in rows]) + t_offset
    force = np.interp(t, ft, ff, left=np.nan, right=np.nan)
    return force / area_mm2  # Н / мм² = МПа


def compute_modulus(rows, force_csv, area_mm2, fit_min, fit_max, fps, out_prefix,
                    eps_key="eps", eps_sign=1.0, fit_stress=None, stress=None,
                    title=None, t_offset=0.0, force_dt=0.01, specimen=None):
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
                                   t_offset=t_offset, force_dt=force_dt,
                                   specimen=specimen)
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
                  stride=1, start_s=None, end_s=None,
                  map_interval_s=None, map_dir=None):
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
    служебная заставка в начале просто не попадает в диапазон.
    map_interval_s: карта поля нагружения — каждые N секунд сохранять мгновенный
    снимок сетки (позиции всех патчей) + фоновый кадр зоны в map_dir; из них
    дальше строятся карты распределения деформаций (write_field_outputs)."""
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
    field = None
    snap_every = 0
    if map_interval_s and float(map_interval_s) > 0 and nx >= 3 and ny >= 3:
        snap_every = max(1, int(round(float(map_interval_s) * fps)))
        if map_dir:
            os.makedirs(map_dir, exist_ok=True)
        field = {"zone": [zx, zy, zw, zh], "nx": nx, "ny": ny, "fps": float(fps),
                 "map_interval_s": float(map_interval_s), "snaps": []}
        print("Карта поля: снимок сетки каждые %.1f с" % float(map_interval_s))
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
        if field is not None:
            due = (not field["snaps"]) or ((i - field["snaps"][-1]["frame"]) >= snap_every)
            if due:
                bg_path = None
                if map_dir:
                    crop = clamp_crop(frame, zx, zy, zw, zh)
                    if crop.size == 0:
                        crop = gray[zy:zy + zh, zx:zx + zw]
                    if crop.size:
                        scale = min(1.0, 640.0 / max(1, crop.shape[1]))
                        if scale < 1.0:
                            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                               interpolation=cv2.INTER_AREA)
                        bg_path = os.path.join(map_dir, "bg_%04d.jpg" % len(field["snaps"]))
                        cv2.imwrite(bg_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                field["snaps"].append({"frame": i, "time_s": i / fps,
                                       "cx": cx_list.copy(), "cy": cy_list.copy(),
                                       "good": good.copy(), "bg": bg_path})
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
    if field is not None:
        if not field["snaps"]:
            field = None
        else:
            field["cx0"] = cx0.copy()
            field["cy0"] = cy0.copy()
            if map_dir:
                field["map_dir"] = os.path.abspath(map_dir)
    return rows, subset_stats, float(fps), field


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



# ------------------------- карта поля нагружения ---------------------------

def _field_neighbor_lists(nx, ny, radius):
    """Соседи узла сетки (квадрат радиуса radius в узлах)."""
    nb = []
    for j in range(ny):
        for k in range(nx):
            lst = []
            for jj in range(max(0, j - radius), min(ny, j + radius + 1)):
                for kk in range(max(0, k - radius), min(nx, k + radius + 1)):
                    lst.append(jj * nx + kk)
            nb.append(lst)
    return nb


def field_local_maps(field, radius=1, min_pts=5):
    """Локальные деформации по узлам сетки для каждого снимка поля.

    Для каждого узла по соседям (окно radius x radius узлов, только патчи с
    достоверной корреляцией) строится плоскость смещений: наклон по вертикали —
    осевая деформация, по горизонтали — поперечная. Сжатие даёт e_ax > 0.
    Возвращает список dict: frame, time_s, bg, e_ax (ny x nx), e_xx (ny x nx).
    """
    nx, ny = field["nx"], field["ny"]
    cx0, cy0 = np.asarray(field["cx0"]), np.asarray(field["cy0"])
    nb = _field_neighbor_lists(nx, ny, radius)
    out = []
    for snap in field["snaps"]:
        ux = snap["cx"] - cx0
        uy = snap["cy"] - cy0
        good = snap["good"]
        e_ax = np.full((ny, nx), np.nan)
        e_xx = np.full((ny, nx), np.nan)
        for j in range(ny):
            for k in range(nx):
                lst = [q for q in nb[j * nx + k] if good[q]]
                if len(lst) < min_pts:
                    continue
                X = np.column_stack([cy0[lst], cx0[lst], np.ones(len(lst))])
                sy = robust_gradient(X, uy[lst], min_pts=min_pts)
                sx = robust_gradient(X, ux[lst], min_pts=min_pts)
                if sy is not None:
                    e_ax[j, k] = -float(sy[0])
                if sx is not None:
                    e_xx[j, k] = float(sx[1])
        out.append({"frame": snap["frame"], "time_s": snap["time_s"],
                    "bg": snap.get("bg"), "e_ax": e_ax, "e_xx": e_xx})
    return out


def field_metrics(m, cx0, cy0, nx, ny):
    """Метрики равномерности нагружения для одной карты (e_ax: сжатие > 0).

    e_ax_mean — средняя осевая деформация; cv — коэффициент вариации по узлам;
    tilt — относительный перекос по ширине (наклон e_ax по нормированному x,
    делённый на среднее; >0 — правая сторона сжата сильнее); thirds — средние
    по третям высоты [верх, середина, низ]; edge_excess — относительное
    превышение деформации у торцов над серединой (смятие у плит)."""
    e = m["e_ax"]
    v = e[np.isfinite(e)]
    nan = float("nan")
    r = {"frame": m["frame"], "time_s": m["time_s"], "n_nodes": int(v.size)}
    if v.size < 4:
        r.update({"e_ax_mean": nan, "cv": nan, "tilt": nan, "edge_excess": nan})
        r["thirds"] = [nan, nan, nan]
        return r
    e_mean = float(v.mean())
    r["e_ax_mean"] = e_mean
    r["cv"] = float(v.std() / abs(e_mean)) if abs(e_mean) > 1e-12 else nan
    xs = ((np.asarray(cx0).reshape(ny, nx) - float(np.mean(cx0)))
          / max(1e-9, float(np.ptp(cx0))))
    fin = np.isfinite(e)
    if int(fin.sum()) >= 4:
        A = np.column_stack([xs[fin], np.ones(int(fin.sum()))])
        sol, _, _, _ = np.linalg.lstsq(A, e[fin], rcond=None)
        r["tilt"] = float(sol[0] / e_mean) if abs(e_mean) > 1e-12 else nan
    else:
        r["tilt"] = nan
    n3 = max(1, ny // 3)
    top = e[:n3, :]
    mid = e[n3:ny - n3, :] if ny - n3 > n3 else e[n3 // 2: n3 // 2 + 1, :]
    bot = e[ny - n3:, :]
    thirds = []
    for band in (top, mid, bot):
        thirds.append(float(np.nanmean(band)) if np.isfinite(band).any() else nan)
    r["thirds"] = thirds
    if all(np.isfinite(thirds)) and abs(thirds[1]) > 1e-12:
        r["edge_excess"] = float(((thirds[0] + thirds[2]) / 2.0 - thirds[1])
                                 / abs(thirds[1]))
    else:
        r["edge_excess"] = float("nan")
    return r


def _field_common_scale(maps):
    """Общая шкала цвета для всех кадров анимации (в процентах)."""
    vals = []
    for m in maps:
        v = m["e_ax"][np.isfinite(m["e_ax"])]
        if v.size:
            vals.append(v)
    if not vals:
        return 0.0, 1.0
    allv = np.concatenate(vals) * 100.0
    vmax = float(np.percentile(np.abs(allv), 99.0))
    vmax = max(vmax, 1e-3)
    med = float(np.median(allv))
    vmin = 0.0 if med >= 0 else -vmax
    return vmin, vmax


def smooth_field_render(arr, radius):
    """Сглаживание карты деформаций ТОЛЬКО для отрисовки (радиус в узлах сетки).

    NaN-устойчивое взвешенное усреднение по окну (2*radius+1)x(2*radius+1)
    узлов, вес убывает с расстоянием. Узлы без данных остаются NaN, если
    вокруг нет ни одного достоверного соседа. Применяется после расчёта
    метрик — сами метрики (CV, перекос, торцы/центр) не сглаживаются."""
    r = int(radius)
    if r <= 0 or not np.isfinite(arr).any():
        return arr
    ny, nx = arr.shape
    out = np.full_like(arr, np.nan, dtype=float)
    for j in range(ny):
        for k in range(nx):
            num = 0.0
            den = 0.0
            for jj in range(max(0, j - r), min(ny, j + r + 1)):
                for kk in range(max(0, k - r), min(nx, k + r + 1)):
                    v = arr[jj, kk]
                    if not np.isfinite(v):
                        continue
                    w = 1.0 / (1.0 + (jj - j) ** 2 + (kk - k) ** 2)
                    num += w * v
                    den += w
            if den > 0.0:
                out[j, k] = num / den
    return out


def write_field_outputs(prefix, field, stress_by_frame=None, mm_per_px=None,
                        field_smooth=0):
    """Построить все выдачи карты поля: PNG-кадры, анимация .avi, CSV метрик,
    график неравномерности во времени. Возвращает dict-сводку."""
    import glob
    zx, zy, zw, zh = field["zone"]
    nx, ny = field["nx"], field["ny"]
    cx0 = np.asarray(field["cx0"]).reshape(ny, nx)
    cy0 = np.asarray(field["cy0"]).reshape(ny, nx)
    maps = field_local_maps(field)
    if not maps:
        sys.exit("Карта поля: снимков нет.")
    metrics = [field_metrics(m, field["cx0"], field["cy0"], nx, ny) for m in maps]
    if field_smooth and int(field_smooth) > 0:
        fs = int(field_smooth)
        maps = [dict(m, e_ax=smooth_field_render(m["e_ax"], fs),
                     e_xx=smooth_field_render(m["e_xx"], fs)) for m in maps]
    out_dir = field.get("map_dir") or (prefix + "_field")
    os.makedirs(out_dir, exist_ok=True)
    vmin, vmax = _field_common_scale(maps)

    # --- PNG-кадры карты ---
    png_paths = []
    for si, (m, met) in enumerate(zip(maps, metrics)):
        fig = plt.figure(figsize=(10.0, 5.8), dpi=110)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0], hspace=0.42, wspace=0.30)
        ax = fig.add_subplot(gs[:, 0])
        bg = None
        if m.get("bg") and os.path.exists(m["bg"]):
            bg = cv2.cvtColor(cv2.imread(m["bg"]), cv2.COLOR_BGR2RGB)
        if bg is not None:
            ax.imshow(bg, extent=[0, zw, zh, 0], cmap="gray")
        else:
            ax.set_facecolor("0.85")
        pc = ax.pcolormesh(cx0 - zx, cy0 - zy, 100.0 * m["e_ax"],
                           cmap="turbo", alpha=0.55, vmin=vmin, vmax=vmax,
                           shading="nearest")
        ax.set_xlim(0, zw); ax.set_ylim(zh, 0)
        ax.set_xticks([]); ax.set_yticks([])
        unit = "мм" if mm_per_px else "px"
        ax.set_xlabel("ширина зоны, %s" % unit)
        ax.set_ylabel("высота зоны, %s" % unit)
        sig_txt = ""
        if stress_by_frame and m["frame"] in stress_by_frame \
                and np.isfinite(stress_by_frame[m["frame"]]):
            sig_txt = ", σ = %.1f МПа" % stress_by_frame[m["frame"]]
        ttl = ("t = %.1f с%s\nε осевая = %.3f %%" % (m["time_s"], sig_txt, 100.0 * met["e_ax_mean"]))
        if np.isfinite(met.get("tilt", float("nan"))):
            ttl += ", перекос %.2f" % met["tilt"]
        if np.isfinite(met.get("edge_excess", float("nan"))):
            ttl += ", торцы/центр %.2f" % met["edge_excess"]
        ax.set_title(ttl, fontsize=9)
        cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("осевая деформация, %", fontsize=9)
        # правая верхняя: профиль по высоте (трети)
        ax2 = fig.add_subplot(gs[0, 1])
        rows = np.nanmean(100.0 * m["e_ax"], axis=1)
        ys = np.arange(ny) + 0.5
        ax2.plot(rows, ys, ".-", color="#1f77b4")
        ax2.set_ylim(ny, 0)
        ax2.set_title("деформация по высоте", fontsize=9)
        ax2.set_xlabel("ε, %", fontsize=9); ax2.set_ylabel("ряд (верх→низ)", fontsize=9)
        ax2.tick_params(labelsize=8); ax2.grid(True, alpha=0.3)
        # правая нижняя: профиль по ширине (перекос)
        ax3 = fig.add_subplot(gs[1, 1])
        cols = np.nanmean(100.0 * m["e_ax"], axis=0)
        ax3.plot(np.arange(nx) + 0.5, cols, ".-", color="#d62728")
        ax3.set_title("деформация по ширине (изгиб)", fontsize=9)
        ax3.set_xlabel("столбец (лево→право)", fontsize=9)
        ax3.set_ylabel("ε, %", fontsize=9)
        ax3.tick_params(labelsize=8); ax3.grid(True, alpha=0.3)
        fig.suptitle("Карта поля нагружения — снимок %d/%d" % (si + 1, len(maps)), fontsize=10)
        p = os.path.join(out_dir, "map_%04d.png" % si)
        fig.savefig(p); plt.close(fig)
        png_paths.append(p)

    # --- анимация (MJPG .avi) ---
    interval = field.get("map_interval_s") or 1.0
    anim_fps = max(1, int(round(1.0 / max(0.2, float(interval)))))
    anim_path = prefix + "_field.avi"
    img0 = cv2.imread(png_paths[0])
    wr = cv2.VideoWriter(anim_path, cv2.VideoWriter_fourcc(*"MJPG"),
                         anim_fps, (img0.shape[1], img0.shape[0]))
    if not wr.isOpened():
        root, _ = os.path.splitext(anim_path)
        anim_path = root + ".avi"
        wr = cv2.VideoWriter(anim_path, cv2.VideoWriter_fourcc(*"MJPG"),
                             anim_fps, (img0.shape[1], img0.shape[0]))
    for p in png_paths:
        wr.write(cv2.imread(p))
    wr.release()

    # --- CSV метрик ---
    csv_path = prefix + "_field_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "sigma_MPa", "e_axial_mean_pct", "cv",
                    "tilt_rel", "edge_excess", "e_top_pct", "e_mid_pct",
                    "e_bot_pct", "n_nodes"])
        for m, met in zip(maps, metrics):
            sig = ""
            if stress_by_frame and m["frame"] in stress_by_frame:
                sv = stress_by_frame[m["frame"]]
                sig = "%.4f" % sv if np.isfinite(sv) else ""
            th = met.get("thirds", [float("nan")] * 3)
            def pct(x):
                return "%.6f" % (100.0 * x) if np.isfinite(x) else ""
            w.writerow([m["frame"], "%.3f" % m["time_s"], sig,
                        pct(met.get("e_ax_mean", float("nan"))),
                        "%.4f" % met["cv"] if np.isfinite(met.get("cv", float("nan"))) else "",
                        "%.4f" % met["tilt"] if np.isfinite(met.get("tilt", float("nan"))) else "",
                        "%.4f" % met["edge_excess"] if np.isfinite(met.get("edge_excess", float("nan"))) else "",
                        pct(th[0]), pct(th[1]), pct(th[2]), met["n_nodes"]])

    # --- график метрик во времени ---
    plot_path = prefix + "_field_uniformity.png"
    ts = [m["time_s"] for m in maps]
    em = [100.0 * met.get("e_ax_mean", float("nan")) for met in metrics]
    cv = [met.get("cv", float("nan")) for met in metrics]
    tl = [met.get("tilt", float("nan")) for met in metrics]
    ex = [met.get("edge_excess", float("nan")) for met in metrics]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150)
    ax = axes[0][0]
    ax.plot(ts, em, color="#1f77b4", lw=1.5)
    ax.set_ylabel("средняя осевая ε, %")
    sig_seq = [stress_by_frame.get(m["frame"], float("nan")) if stress_by_frame else float("nan")
               for m in maps]
    if stress_by_frame and np.any(np.isfinite(sig_seq)):
        ax2 = ax.twinx()
        ax2.plot(ts, sig_seq, color="#7f7f7f", lw=1.0, ls="--", label="σ")
        ax2.set_ylabel("σ, МПа", color="#7f7f7f")
    ax.set_title("деформация и напряжение")
    ax.grid(True, alpha=0.3)
    ax = axes[0][1]
    ax.plot(ts, cv, color="#ff7f0e", lw=1.5)
    ax.set_ylabel("коэф. вариации ε по поверхности")
    ax.set_title("неравномерность (CV)")
    ax.grid(True, alpha=0.3)
    ax = axes[1][0]
    ax.plot(ts, tl, color="#d62728", lw=1.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("перекос (наклон ε по ширине / среднее)")
    ax.set_title("асимметрия изгиба")
    ax.grid(True, alpha=0.3)
    ax = axes[1][1]
    ax.plot(ts, ex, color="#2ca02c", lw=1.5)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("(торцы − центр) / центр")
    ax.set_title("смятие у торцов")
    ax.set_xlabel("время, с")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    return {"n_snaps": len(maps), "map_dir": os.path.abspath(out_dir),
            "animation": anim_path, "metrics_csv": csv_path,
            "uniformity_plot": plot_path, "interval_s": field.get("map_interval_s")}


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

def cmd_specimens(args):
    """Показать серии (образцы), найденные в файле силы, с диапазонами и пиками."""
    if not os.path.exists(args.file):
        sys.exit("Файл не найден: %s" % args.file)
    items = list_specimens(args.file, force_dt=args.force_dt)
    if not items:
        print("Серии с заголовками «Время/Сила» не найдены — файл будет читаться "
              "как одиночная запись (стандартные эвристики time_s,force_N).")
        return
    print("Файл: %s" % args.file)
    print("Найдено серий (образцов): %d" % len(items))
    print("%-4s %-28s %-9s %-13s %-13s %-11s %-11s" %
          ("№", "подпись", "точек", "t, с", "F макс, Н", "пик t, с", "колонки"))
    for it in items:
        cols = (("%s" % _col_letter(it["t_col"]) if it["has_time"] else "—") + "/"
                + _col_letter(it["f_col"]))
        print("%-4d %-28s %-9d %-13.2f %-13.1f %-11.2f %-11s" %
              (it["index"], it["label"][:28], it["n_points"],
               it["t_min"], it["f_max"], it["t_peak"], cols))
    print("\nИспользование: в GUI выберите образец в списке «Образец из файла силы»; "
          "в CLI добавьте --specimen N (нумерация с 0).")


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
                              t_offset=-float(getattr(args, "sync", 0.0)),
                              specimen=getattr(args, "specimen", None))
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
    map_interval = float(getattr(args, "map", 0.0) or 0.0)
    map_dir = args.out_prefix + "_field" if map_interval > 0 else None
    rows, subset_stats, fps, field = track_speckle(
        args.video, zone, nx, ny, args.subset, args.margin, args.thresh, args.adapt,
        args.display, start_s=getattr(args, "start", None),
        end_s=getattr(args, "end", None),
        map_interval_s=(map_interval or None), map_dir=map_dir)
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
                                   t_offset=-float(getattr(args, "sync", 0.0)),
                                   specimen=getattr(args, "specimen", None))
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
    if field is not None:
        stress_by_frame = None
        if stress is not None:
            stress_by_frame = {r["frame"]: s for r, s in zip(rows, stress)}
        fsum = write_field_outputs(prefix, field,
                                   stress_by_frame=stress_by_frame,
                                   mm_per_px=args.mm_per_px,
                                   field_smooth=getattr(args, "field_smooth", 0))
        summary["field_map"] = fsum
        print("")
        print("===== Карта поля нагружения =====")
        print("Снимков: %d (каждые %.1f с)" % (fsum["n_snaps"], fsum["interval_s"]))
        print("Анимация: %s" % fsum["animation"])
        print("Кадры карт: %s" % fsum["map_dir"])
        print("Метрики: %s" % fsum["metrics_csv"])
        if getattr(args, "field_smooth", 0):
            print("Отрисовка карт сглажена (радиус %d узлов); метрики не сглаживались."
                  % args.field_smooth)
        print("График неравномерности: %s" % fsum["uniformity_plot"])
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

    rows, subset_stats, fps, _field = track_speckle(video_path, zone, NX, NY, SUBSET,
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

    psp = sub.add_parser("specimens",
                         help="показать список образцов/серий в файле силы (xlsx/csv)")
    psp.add_argument("file", help="файл силы (.xlsx/.xlsm/.csv/.txt)")
    psp.add_argument("--force-dt", type=float, default=0.01,
                     help="шаг времени, с, для файлов без колонки времени (0.01 = 100 Гц)")
    psp.set_defaults(func=cmd_specimens)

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
    pr.add_argument("--specimen", type=int, default=None,
                    help="номер образца/серии в файле силы, 0..N-1 (если в файле несколько записей; список: python video_extensometer.py specimens FILE)")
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
    psk.add_argument("--specimen", type=int, default=None,
                     help="номер образца/серии в файле силы, 0..N-1")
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
    psk.add_argument("--map", type=float, default=0.0,
                     help="карта поля нагружения: снимок каждые N секунд (0 — выкл); "
                          "итог: анимация <префикс>_field.avi, папка <префикс>_field, "
                          "CSV метрик равномерности")
    psk.add_argument("--field-smooth", type=int, default=0,
                     help="сглаживание карт поля при отрисовке, радиус в узлах сетки "
                          "(0 — выкл; 1–2 достаточно; сами метрики не сглаживаются)")
    psk.set_defaults(func=cmd_speckle)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
