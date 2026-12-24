# -*- coding: utf-8 -*-
"""
Графический интерфейс видеоэкстензометра.

Запуск:   python gui.py
Зависимость (если ещё нет):  pip install PySide6

Порядок работы лаборанта:
  1. «Выбрать видео» — появится первый кадр.
  2. Мышью выделить зону со спеклом (центральная часть грани) или две метки.
  3. Указать CSV силы и площадь сечения (если нужен модуль Юнга).
  4. «Запустить обработку». Результаты (CSV, графики PNG, сводка JSON)
     появятся в выбранной папке; графики можно открыть прямо из окна.
"""

import contextlib
import io
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
from PySide6.QtCore import Qt, QRect, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QVBoxLayout, QWidget)

import video_extensometer as ve

def app_dir():
    """Папка приложения (в сборке PyInstaller — рядом с exe, настройки переносимы)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


SETTINGS_FILE = os.path.join(app_dir(), "gui_settings.json")
PREVIEW_W, PREVIEW_H = 880, 440

HELP_TEXT = """\
ОКНО ПО ДОЛЯМ σmax (например 0.1,0.5)
Диапазон напряжений, на котором ищется наклон прямой σ = E·ε — это и есть E.
0.1,0.5 — хордовый модуль (рекомендация в духе ISRM);
0.4,0.6 — почти касательный модуль при 50 % прочности;
0.05,0.95 — средний модуль всего прямолинейного участка.
Влияние: окно выше ~0.6–0.7 σmax попадает на нелинейность (E занижается,
R² падает); слишком низко — заметнее шумы датчика силы и посадки плит.
Подбирайте так, чтобы красная линия на диаграмме лежала на прямом участке
точек. Критерий годности: R² ≥ 0.999.

ОКНО ПО ДЕФОРМАЦИИ (min, max, доли ед.)
То же самое, но диапазон задаётся по осевой деформации. Удобно, когда σmax
заранее неизвестно или запись силы шумная. Ориентиры: металлы 0.0005–0.003;
горные породы 0.0002–0.002; мягкие материалы — шире.

СГЛАЖИВАНИЕ (КАДРОВ)
Скользящее среднее деформаций по N кадрам. Шум падает примерно в √N раз,
систематики при равномерном нагружении нет. 1 = выкл; 5–9 — обычный выбор.
Большое N «тупит» кривую (запаздывание ~N/2 кадров) — при медленном
нагружении некритично.

СЕТКА nx,ny
Сколько патчей по ширине/высоте зоны. Больше патчей — усреднение лучше
(шум ~1/√N) и надёжнее отбраковка выбросов, но обработка медленнее.
8×8 — стандарт; 10×10–12×12 имеет смысл для 4K или больших зон.

ПАТЧ, px
Размер фрагмента текстуры, который отслеживается. В патче должно быть
≥ 10 пятен (считает кнопка «Оценить спекл»). Больше патч — надёжнее захват,
но требует большей зоны и сильнее усредняет локальные деформации.
40 px — стандарт при пятнах 3–10 px.

ЗАПАС, px
Насколько далеко патч может сместиться за один кадр от прежней позиции.
Должен быть больше реального смещения за кадр плюс дрейф кадра. Малый запас —
потеря патчей; избыточный — чуть выше шанс «перепрыгнуть» на соседние пятна
(страхует робастная регрессия). При штативе 12–24 достаточно.

ПОРОГ КОРР. (0.5)
Если корреляция патча ниже порога — патч считается потерянным и исключается.
Понижать не рекомендуется (мусорные патчи); повышать (> 0.8) — только на
очень контрастном спекле.

АДАПТАЦИЯ ШАБЛОНОВ
Скорость подстройки шаблона под текущий вид метки/патча. В СПЕКЛ-режиме
держать 0: на самоподобной текстуре адаптация даёт систематический увод
смещений. В режиме меток 0.05 помогает при плавающем освещении или
загрязнении меток.

МАСШТАБ, мм/px
На расчёт НЕ влияет — только для показа размеров зоны и пятен в миллиметрах.
Вся математика идёт в пикселях.

СИНХРОНИЗАЦИЯ И ДИАПАЗОН ОБРАБОТКИ
Если видео и нагружение включены не одновременно: найдите по кадру (вспышка
или отметка) секунду ВИДЕО, на которой началось нагружение (т.е. там, где в
журнале силы t = 0), и впишите её в поле «Нагружение на видео начинается с, с».
Тогда сила привяжется к кадрам правильно (разница 2–3 с некритична, но лучше
указать). Поля «Обрабатывать видео, с» позволяют пропустить служебную
карточку в начале и мусор в конце, не редактируя ролик.

КАРТА ПОЛЯ КАЖДЫЕ, с (0 — ВЫКЛ)
Нагрузка распределяется по грани неравномерно: эксцентриситет плит, смятие у
торцов, изгиб образца. Каждые N секунд сохраняется мгновенное состояние всей
сетки патчей, и по нему строится карта осевой деформации по поверхности
(сжатие — тёплые цвета). Итог: анимация <префикс>_field.avi, папка с кадрами
карт, CSV метрик и график неравномерности во времени. Метрики: CV — разброс
деформации по узлам (коэффициент вариации); перекос — наклон деформации по
ширине (изгиб/эксцентриситет, 0 = идеально); торцы/центр — превышение
деформации у верхней и нижней трети над серединой (смятие у плит > 0).
Трекинг по-прежнему идёт по всем кадрам — N задаёт только частоту СНИМКОВ.
Рекомендуется 1 с: при 2–3 мин нагружения это 120–180 снимков.

ОБРАЗЕЦ ИЗ ФАЙЛА СИЛЫ
Если файл силы содержит несколько записей — серию образцов рядом
(триплеты «Время/Сила/Ход» с номерами, как в выгрузках пресса) или друг
под другом с повторяющимися заголовками — после выбора файла появится
список «Образец из файла силы» с найденными записями (подпись, число точек,
пик силы). Выберите тот образец, который снят на видео: расчёт (σ(t), E, ν)
будет выполнен именно по его данным. Список читается и для CSV/TXT, и для
Excel (.xlsx/.xlsm); работает и в CLI: --specimen N (нумерация с 0),
показ всех серий: python video_extensometer.py specimens ФАЙЛ.
"""


class ImageLabel(QLabel):
    """Предпросмотр первого кадра; прямоугольники выделяются мышью,
    координаты пересчитываются в пиксели видео."""
    rectSelected = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(PREVIEW_W, PREVIEW_H)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setStyleSheet("border: 1px solid #888; background: #202020;")
        self.scale = 1.0
        self._pixmap = None
        self.zone = None
        self.roi1 = None
        self.roi2 = None
        self._drag_start = None
        self._drag_cur = None

    def setFrame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        s = min(PREVIEW_W / float(w), PREVIEW_H / float(h), 2.0)
        self.scale = s
        self._pixmap = QPixmap.fromImage(img)
        self.setPixmap(self._pixmap.scaled(int(w * s), int(h * s),
                                           Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.zone = self.roi1 = self.roi2 = None
        self.update()

    def _to_orig(self, pt):
        return (max(0, int(round(pt.x() / self.scale))),
                max(0, int(round(pt.y() / self.scale))))

    def mousePressEvent(self, ev):
        if self._pixmap is not None and ev.button() == Qt.LeftButton:
            self._drag_start = ev.position().toPoint()
            self._drag_cur = self._drag_start

    def mouseMoveEvent(self, ev):
        if self._drag_start is not None:
            self._drag_cur = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._drag_start is None:
            return
        p0 = self._to_orig(self._drag_start)
        p1 = self._to_orig(ev.position().toPoint())
        self._drag_start = None
        self._drag_cur = None
        x0, y0 = p0
        x1, y1 = p1
        rx0, rx1 = sorted((x0, x1))
        ry0, ry1 = sorted((y0, y1))
        roi = [rx0, ry0, rx1 - rx0, ry1 - ry0]
        if roi[2] < 4 or roi[3] < 4:
            return
        self.rectSelected.emit(roi)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._pixmap is None:
            return
        p = QPainter(self)

        def draw(roi, color, text=""):
            if not roi:
                return
            p.setPen(QPen(QColor(color), 2))
            p.drawRect(int(roi[0] * self.scale), int(roi[1] * self.scale),
                       int(roi[2] * self.scale), int(roi[3] * self.scale))
            if text:
                p.drawText(int(roi[0] * self.scale) + 4,
                           int(roi[1] * self.scale) + 15, text)

        draw(self.zone, "#ff8c00", "зона")
        draw(self.roi1, "#ff4444", "метка 1")
        draw(self.roi2, "#33cc55", "метка 2")
        if self._drag_start is not None and self._drag_cur is not None:
            p.setPen(QPen(QColor("#ffffff"), 1, Qt.DashLine))
            p.drawRect(QRect(self._drag_start, self._drag_cur))
        p.end()


class Worker(QThread):
    progress = Signal(int)
    done = Signal(bool, str, list)

    def __init__(self, kind, params, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.params = params

    def run(self):
        buf = io.StringIO()
        plots = []
        ok = True
        try:
            import argparse
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if self.kind == "demo":
                    ve.cmd_demo(argparse.Namespace(dir=self.params["dir"]))
                elif self.kind == "demo-speckle":
                    ve.cmd_demo_speckle(argparse.Namespace(dir=self.params["dir"]))
                else:
                    plots = self._process()
        except BaseException as e:
            ok = False
            buf.write("\n=== ОШИБКА ===\n%r\n%s" % (e, traceback.format_exc(limit=6)))
        self.done.emit(ok, buf.getvalue(), plots)

    def _report(self, v):
        self.progress.emit(int(round(100.0 * max(0.0, min(1.0, v)))))

    def _process(self):
        p = self.params
        base = os.path.splitext(os.path.basename(p["video"]))[0]
        prefix = os.path.join(p["outdir"], "%s_%s_%s" % (base, p["mode"],
                                                         time.strftime("%H%M%S")))
        plots = []
        if p["mode"] == "speckle":
            print("Спекл-режим: трекинг %dx%d патчей…" % (p["nx"], p["ny"]))
            map_interval = float(p.get("map", 0.0) or 0.0)
            map_dir = (prefix + "_field") if map_interval > 0 else None
            rows, stats, fps, field = ve.track_speckle(p["video"], p["zone"], p["nx"], p["ny"],
                                                       p["subset"], p["margin"], p["thresh"],
                                                       p["adapt"], progress=self._report,
                                                       start_s=p["start"], end_s=p["end"],
                                                       map_interval_s=(map_interval or None),
                                                       map_dir=map_dir)
            ve.smooth_strain_rows(rows, p["smooth"])
            csv_path = prefix + "_speckle.csv"
            plot = prefix + "_strain.png"
            sub_csv = prefix + "_subsets.csv"
            ve.write_speckle_csv(rows, csv_path)
            ve.plot_speckle_strain(rows, plot)
            import csv as _csv
            with open(sub_csv, "w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f)
                w.writerow(["id", "cx0_px", "cy0_px", "corr_mean", "valid_frac"])
                for s in stats:
                    w.writerow([s["id"], "%.2f" % s["cx0"], "%.2f" % s["cy0"],
                                "%.4f" % s["corr_mean"], "%.3f" % s["valid_frac"]])
            zx, zy, zw, zh = p["zone"]
            print("Кадров: %d, FPS: %.3f; зона %dx%d px; патч %d px"
                  % (len(rows), fps, zw, zh, p["subset"]))
            if p["mmpp"]:
                print("Размер зоны: %.2f × %.2f мм" % (zw * p["mmpp"], zh * p["mmpp"]))
            plots.append(plot)
            fit = None
            if p["force"]:
                stress = ve.stress_from_force(rows, p["force"], p["area"], fps,
                                              t_offset=-p["sync"],
                                              specimen=p.get("specimen"))
                fit = ve.compute_modulus(rows, None, p["area"], p["fit_min"], p["fit_max"],
                                         fps, prefix, eps_key="eps_yy", eps_sign=-1.0,
                                         fit_stress=p["fit_stress"], stress=stress,
                                         t_offset=-p["sync"])
                print("Модуль Юнга (окно: %s):" % fit["window"])
                print("  E = %.1f МПа = %.3f ГПа;  R² = %.5f; точек: %d"
                      % (fit["E_MPa"], fit["E_GPa"], fit["R2"], fit["n_points"]))
                plots.append(fit["plot"])
                nu = ve.compute_poisson(rows, p["fit_min"], p["fit_max"],
                                        fit_stress=p["fit_stress"], stress=stress)
                if nu:
                    print("  Коэффициент Пуассона: ν = %.4f (R² = %.4f)"
                          % (nu["nu"], nu["R2"]))
            else:
                print("Сила не задана — считалась только деформация.")
            fsum = None
            if field is not None:
                stress_by_frame = None
                if p["force"]:
                    stress_by_frame = {r["frame"]: s for r, s in zip(rows, stress)}
                fsum = ve.write_field_outputs(prefix, field,
                                              stress_by_frame=stress_by_frame,
                                              mm_per_px=(p["mmpp"] or None),
                                              field_smooth=p.get("fsmooth", 0))
                print("")
                print("===== Карта поля нагружения =====")
                print("Снимков: %d (каждые %.1f с)" % (fsum["n_snaps"], fsum["interval_s"]))
                print("Анимация: %s" % fsum["animation"])
                print("Кадры карт: %s" % fsum["map_dir"])
                print("Метрики равномерности: %s" % fsum["metrics_csv"])
                print("График неравномерности: %s" % fsum["uniformity_plot"])
                plots.append(fsum["uniformity_plot"])
            try:
                ve.write_summary(prefix + "_summary.json",
                                 {"video": p["video"], "zone": p["zone"],
                                  "n_frames": len(rows), "fps": fps,
                                  "force_file": os.path.basename(p["force"]),
                                  "force_specimen": p.get("specimen_label"),
                                  "results_csv": csv_path, "modulus": fit,
                                  "field_map": fsum})
            except Exception:
                pass
        else:
            print("Режим меток: трекинг двух меток…")
            rows, d0, fps = ve.track_video(p["video"], [p["roi1"], p["roi2"]],
                                           p["margin"], p["thresh"], p["adapt"],
                                           progress=self._report)
            csv_path = prefix + ".csv"
            plot = prefix + "_strain.png"
            ve.write_results_csv(rows, csv_path)
            ve.plot_strain(rows, plot)
            plots.append(plot)
            print("Кадров: %d, FPS: %.3f; начальная база: %.1f px" % (len(rows), fps, d0))
            if p["mmpp"]:
                print("Масштаб: %.4f мм/px" % p["mmpp"])
            if p["force"]:
                fit = ve.compute_modulus(rows, p["force"], p["area"], p["fit_min"],
                                         p["fit_max"], fps, prefix,
                                         fit_stress=p["fit_stress"],
                                         t_offset=-p["sync"],
                                         specimen=p.get("specimen"))
                print("Модуль Юнга (окно: %s):" % fit["window"])
                print("  E = %.1f МПа = %.3f ГПа;  R² = %.5f; точек: %d"
                      % (fit["E_MPa"], fit["E_GPa"], fit["R2"], fit["n_points"]))
                plots.append(fit["plot"])
            else:
                print("Сила не задана — считалась только деформация.")
        print("\nРезультаты записаны в папку:\n  %s" % p["outdir"])
        self.result_prefix = prefix
        return plots


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Видеоэкстензометр — деформация и модуль Юнга по видео")
        self.resize(1160, 950)
        self.video_path = ""
        self.force_path = ""
        self._specs = []
        self._last_spec_index = 0
        self.plots = []
        self.worker = None
        self._swap = False
        self._build_ui()
        self._load_settings()

    # ---------------------------- построение интерфейса --------------------
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setSpacing(7)

        row = QHBoxLayout()
        self.rb_speckle = QRadioButton("Спекл (зона на грани) — осевая + поперечная деформация, E и ν")
        self.rb_marks = QRadioButton("Две метки — осевая деформация")
        self.rb_speckle.setChecked(True)
        self.rb_speckle.toggled.connect(self._mode_changed)
        self.rb_marks.toggled.connect(self._mode_changed)
        row.addWidget(self.rb_speckle)
        row.addWidget(self.rb_marks)
        row.addStretch(1)
        root.addLayout(row)

        rowv = QHBoxLayout()
        b = QPushButton("Выбрать видео…")
        b.clicked.connect(self._pick_video)
        rowv.addWidget(b)
        self.lbl_video = QLabel("видео не выбрано")
        self.lbl_video.setStyleSheet("color:#aaa;")
        rowv.addWidget(self.lbl_video, 1)
        root.addLayout(rowv)

        self.img = ImageLabel()
        self.img.rectSelected.connect(self._on_rect)
        root.addWidget(self.img)
        self.lbl_hint = QLabel("")
        self.lbl_hint.setWordWrap(True)
        root.addWidget(self.lbl_hint)
        self.btn_speck = QPushButton("Оценить спекл (размер пятен, покрытие, контраст)")
        self.btn_speck.clicked.connect(self._estimate_speckle)
        self.btn_speck.setToolTip("Автоматическая оценка качества спекла по предпросмотру: "
                                  "медианный размер пятен в px, покрытие, контраст, "
                                  "пятен в патче. Оценивается выделенная зона, без неё — весь кадр.")
        root.addWidget(self.btn_speck)

        box = QGroupBox("Сила и расчёт модуля (без силы считается только деформация)")
        g = QGridLayout(box)
        g.addWidget(QLabel("Сила (CSV: time_s,force_N):"), 0, 0)
        bf = QPushButton("Выбрать…")
        bf.clicked.connect(self._pick_force)
        g.addWidget(bf, 0, 1)
        self.lbl_force = QLabel("—")
        g.addWidget(self.lbl_force, 0, 2)
        g.addWidget(QLabel("Образец из файла силы:"), 1, 0)
        self.cb_specimen = QComboBox()
        self.cb_specimen.setFixedWidth(240)
        self.cb_specimen.setEnabled(False)
        self.cb_specimen.setToolTip("Если в файле силы несколько записей (серия "
                                   "образцов), здесь появится список — выберите тот "
                                   "образец, который снят на видео.")
        g.addWidget(self.cb_specimen, 1, 1)
        self.lbl_spec_info = QLabel("—")
        self.lbl_spec_info.setStyleSheet("color:#888;")
        g.addWidget(self.lbl_spec_info, 1, 2, 1, 2)
        self.cb_specimen.currentIndexChanged.connect(self._show_spec_info)
        g.addWidget(QLabel("Площадь сечения, мм²:"), 2, 0)
        self.ed_area = QLineEdit("900")
        self.ed_area.setFixedWidth(110)
        g.addWidget(self.ed_area, 2, 1)
        g.addWidget(QLabel("Масштаб, мм/px (опц.):"), 2, 2)
        self.ed_mmpp = QLineEdit("")
        self.ed_mmpp.setFixedWidth(110)
        g.addWidget(self.ed_mmpp, 2, 3)
        self.rb_win_stress = QRadioButton("Окно по долям σmax (например 0.1,0.5 — в духе ISRM):")
        self.rb_win_strain = QRadioButton("Окно по деформации (доли ед.):")
        self.rb_win_stress.setChecked(True)
        g.addWidget(self.rb_win_stress, 3, 0)
        self.ed_fit_stress = QLineEdit("0.1,0.5")
        self.ed_fit_stress.setFixedWidth(110)
        g.addWidget(self.ed_fit_stress, 3, 1)
        g.addWidget(self.rb_win_strain, 4, 0)
        self.ed_fit_min = QLineEdit("0.0002")
        self.ed_fit_max = QLineEdit("0.002")
        self.ed_fit_min.setFixedWidth(110)
        self.ed_fit_max.setFixedWidth(110)
        g.addWidget(self.ed_fit_min, 4, 1)
        g.addWidget(self.ed_fit_max, 4, 2)
        g.addWidget(QLabel("Сглаживание (кадров):"), 5, 0)
        self.ed_smooth = QLineEdit("5")
        self.ed_smooth.setFixedWidth(110)
        g.addWidget(self.ed_smooth, 5, 1)
        g.addWidget(QLabel("Нагружение на видео начинается с, с:"), 6, 0)
        self.ed_sync = QLineEdit("0")
        self.ed_sync.setFixedWidth(110)
        g.addWidget(self.ed_sync, 6, 1)
        g.addWidget(QLabel("Обрабатывать видео, с (от–до; пусто = весь):"), 7, 0)
        self.ed_start = QLineEdit("")
        self.ed_start.setFixedWidth(110)
        g.addWidget(self.ed_start, 7, 1)
        self.ed_end = QLineEdit("")
        self.ed_end.setFixedWidth(110)
        g.addWidget(self.ed_end, 7, 2)
        g.addWidget(QLabel("Объект / материал:"), 8, 0)
        self.ed_obj = QLineEdit("")
        g.addWidget(self.ed_obj, 8, 1)
        g.addWidget(QLabel("Карта поля каждые, с (0 — выкл):"), 9, 0)
        self.ed_map = QLineEdit("1")
        self.ed_map.setFixedWidth(110)
        g.addWidget(self.ed_map, 9, 1)
        self.ed_map.setToolTip("Карта поля нагружения: каждые N секунд сохраняется мгновенное "
                               "состояние сетки патчей. Итог: анимация <префикс>_field.avi, "
                               "папка с кадрами карт, CSV метрик равномерности (CV, перекос, "
                               "смятие у торцов) и график метрик во времени. "
                               "Рекомендуется 1 с (при 3-мин нагружении ~180 снимков).")
        g.addWidget(QLabel("Сглаживание карты, узлы:"), 9, 2)
        self.ed_fsmooth = QLineEdit("1")
        self.ed_fsmooth.setFixedWidth(110)
        g.addWidget(self.ed_fsmooth, 9, 3)
        self.ed_fsmooth.setToolTip("Сглаживание карт поля ТОЛЬКО при отрисовке: радиус в "
                                   "узлах сетки (0 — выкл, 1–2 обычно достаточно). Метрики "
                                   "равномерности считаются без сглаживания.")
        self.ed_obj.setToolTip("Попадёт в шапку протокола Word (например: «Гранит Нигрозеро 4, №2»)")
        self.ed_sync.setToolTip("Если видео включили НЕ одновременно с нагружением: укажите "
                                "секунду ВИДЕО, на которой началось нагружение (там, где в "
                                "журнале силы t = 0). Разница 2–3 с некритична.")
        self.ed_start.setToolTip("Обрабатывать видео с этой секунды (служебная карточка "
                                 "в начале пропускается). Пусто = весь ролик.")
        self.ed_end.setToolTip("Обрабатывать видео до этой секунды. Пусто = до конца.")
        root.addWidget(box)

        adv = QGroupBox("Дополнительно")
        ga = QHBoxLayout(adv)
        for cap, obj, wd, val in (("Сетка nx,ny:", "ed_grid", 70, "8,8"),
                                  ("Патч, px:", "ed_subset", 55, "40"),
                                  ("Запас, px:", "ed_margin", 55, "16"),
                                  ("Порог корр.:", "ed_thresh", 55, "0.5"),
                                  ("Адаптация шабл.:", "ed_adapt", 55, "0.0")):
            ga.addWidget(QLabel(cap))
            le = QLineEdit(val)
            le.setFixedWidth(wd)
            setattr(self, obj, le)
            ga.addWidget(le)
        self.ed_grid.setToolTip("Сколько патчей по ширине/высоте зоны (8,8 = 64 патча). "
                                "Больше — лучше усреднение, но медленнее.")
        self.ed_subset.setToolTip("Размер фрагмента текстуры, px. В патче должно быть ≥ 10 пятен "
                                  "(кнопка «Оценить спекл» считает).")
        self.ed_margin.setToolTip("Насколько далеко патч может сместиться за 1 кадр, px. "
                                  "При штативе 12–24 достаточно.")
        self.ed_thresh.setToolTip("Порог корреляции: ниже — патч считается потерянным. "
                                  "Не понижайте без необходимости.")
        self.ed_adapt.setToolTip("Скорость подстройки шаблонов. В спекл-режиме держать 0! "
                                 "В режиме меток 0.05 — при плавающем освещении.")
        ga.addStretch(1)
        bh = QPushButton("Справка по параметрам")
        bh.clicked.connect(self._show_help)
        ga.addWidget(bh)
        root.addWidget(adv)

        rowo = QHBoxLayout()
        rowo.addWidget(QLabel("Папка результатов:"))
        bo = QPushButton("Выбрать…")
        bo.clicked.connect(self._pick_outdir)
        rowo.addWidget(bo)
        self.ed_outdir = QLineEdit(os.path.join(os.path.expanduser("~"),
                                                "Desktop", "extensometer_results"))
        rowo.addWidget(self.ed_outdir, 1)
        self.cb_open = QCheckBox("Открыть папку по завершении")
        self.cb_open.setChecked(True)
        rowo.addWidget(self.cb_open)
        root.addLayout(rowo)

        rowa = QHBoxLayout()
        self.btn_run = QPushButton("▶  Запустить обработку")
        self.btn_run.setMinimumHeight(36)
        self.btn_run.setStyleSheet("font-weight: bold;")
        self.btn_run.clicked.connect(self._start_run)
        rowa.addWidget(self.btn_run)
        self.btn_demo = QPushButton("Демо-проверка (метки)")
        self.btn_demo.clicked.connect(self._start_demo)
        rowa.addWidget(self.btn_demo)
        self.btn_demo2 = QPushButton("Демо-проверка (спекл)")
        self.btn_demo2.clicked.connect(self._start_demo_speckle)
        rowa.addWidget(self.btn_demo2)
        rowa.addStretch(1)
        root.addLayout(rowa)

        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        root.addWidget(self.pbar)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(170)
        self.log.setPlaceholderText("Журнал и результаты появятся здесь…")
        root.addWidget(self.log, 1)

        rowr = QHBoxLayout()
        self.btn_folder = QPushButton("Открыть папку результатов")
        self.btn_folder.setEnabled(False)
        self.btn_folder.clicked.connect(self._open_folder)
        rowr.addWidget(self.btn_folder)
        self.btn_plots = QPushButton("Открыть графики")
        self.btn_plots.setEnabled(False)
        self.btn_plots.clicked.connect(self._open_plots)
        rowr.addWidget(self.btn_plots)
        self.btn_report = QPushButton("Отчёт Word")
        self.btn_report.setEnabled(False)
        self.btn_report.clicked.connect(self._make_report)
        rowr.addWidget(self.btn_report)
        rowr.addStretch(1)
        root.addLayout(rowr)

        self.setCentralWidget(central)

    # ---------------------------- обработчики ------------------------------
    def _mode_changed(self):
        if self.rb_speckle.isChecked():
            self.lbl_hint.setText("Мышью выделите зону со спеклом: центральная часть "
                                  "грани (~½ высоты, подальше от торцов). Новый прямоугольник заменяет старый.")
            self.ed_grid.setText("8,8")
            self.ed_subset.setText("40")
            self.ed_margin.setText("16")
            self.ed_thresh.setText("0.5")
            self.ed_adapt.setText("0.0")
        else:
            self.lbl_hint.setText("Мышью выделите метку 1, затем метку 2 (поперечные "
                                  "линии/точки на рабочей части образца).")
            self.ed_margin.setText("20")
            self.ed_thresh.setText("0.55")
            self.ed_adapt.setText("0.05")
        self.img.update()

    def _on_rect(self, roi):
        if self.rb_speckle.isChecked():
            self.img.zone = roi
            self.lbl_hint.setText("Зона: x=%d, y=%d, размер %dx%d px. Можно перевыделить."
                                  % tuple(roi))
        else:
            if self.img.roi1 is None:
                self.img.roi1 = roi
                self.lbl_hint.setText("Метка 1 задана. Теперь выделите метку 2.")
            elif self.img.roi2 is None:
                self.img.roi2 = roi
                self.lbl_hint.setText("Обе метки заданы. Новые выделения по очереди "
                                      "заменяют метку 1 и метку 2.")
            else:
                self._swap = not self._swap
                if self._swap:
                    self.img.roi1 = roi
                    self.lbl_hint.setText("Метка 1 заменена.")
                else:
                    self.img.roi2 = roi
                    self.lbl_hint.setText("Метка 2 заменена.")
        self.img.update()

    def _estimate_speckle(self):
        if self.frame_bgr is None:
            QMessageBox.information(self, "Оценка спекла", "Сначала выберите видео.")
            return
        gray = ve.to_gray(self.frame_bgr)
        zone = self.img.zone
        if zone:
            lines = ["Область: выделенная зона %dx%d px" % (zone[2], zone[3])]
        else:
            lines = ["Область: весь кадр (лучше выделить зону — фон и соседи исказят оценку)"]
        res = ve.estimate_speckle(gray, zone)
        if not res or not res.get("ok"):
            QMessageBox.warning(self, "Оценка спекла",
                                res.get("reason", "не удалось оценить") if res else "ошибка")
            return
        mmpp = 0.0
        try:
            mmpp = float(self.ed_mmpp.text().replace(",", "."))
        except ValueError:
            pass
        lines.append("Пятен найдено: %d (порог бинаризации %d)" % (res["n_dots"], res["threshold"]))
        lines.append("Диаметр пятна: медиана %.1f px (25–75 %%: %.1f–%.1f px)"
                     % (res["diam_med"], res["diam_p25"], res["diam_p75"]))
        if mmpp > 0:
            lines.append("В миллиметрах (масштаб %.4f мм/px): медиана %.2f мм"
                         % (mmpp, res["diam_med"] * mmpp))
        else:
            lines.append("(заполните «Масштаб, мм/px» — покажет размер пятен в мм)")
        lines.append("Покрытие тёмным: %.0f %% (цель 30–60 %%)" % (100 * res["coverage"]))
        lines.append("Контраст: фон %.0f / пятна %.0f (разница %.0f; цель ≥ 80)"
                     % (res["bg"], res["fg"], res["contrast"]))
        try:
            subset = int(self.ed_subset.text())
        except ValueError:
            subset = 40
        d = max(res["diam_med"], 1.0)
        npp = res["coverage"] * (subset * subset) / (3.14159 * (d / 2.0) ** 2)
        lines.append("Пятен в патче %d px: ~%.0f (нужно ≥ 10)" % (subset, npp))
        lines.append("")
        dmed = res["diam_med"]
        if dmed < 3:
            lines.append("ВЕРДИКТ: пятна мельче 3 px — укрупните пятна, приблизьте камеру "
                         "или уменьшите разрешение кадра.")
        elif dmed > 10:
            lines.append("ВЕРДИКТ: пятна крупнее 10 px — уменьшите пятна/отодвиньте камеру "
                         "или увеличьте «Патч, px» (сейчас %d)." % subset)
        else:
            lines.append("ВЕРДИКТ: размер пятен в норме (цель 3–10 px).")
        if res["contrast"] < 50:
            lines.append("Контраст слабый (< 50): блики, глянец или бледная печать — улучшить.")
        elif res["contrast"] < 80:
            lines.append("Контраст средний (50–80): желательно улучшить (матовость, свет).")
        else:
            lines.append("Контраст хороший.")
        if res["coverage"] < 0.2:
            lines.append("Покрытие < 20 %%: пятен мало — добавьте.")
        elif res["coverage"] > 0.7:
            lines.append("Покрытие > 70 %%: спекл инвертирован (светлые пятна на тёмном) — "
                         "работать будет, но проверьте контраст.")
        if npp < 10:
            lines.append("Пятен в патче мало: увеличьте «Патч, px» или укрупните пятна.")
        QMessageBox.information(self, "Оценка спекла", "\n".join(lines))

    def _show_help(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Справка по параметрам")
        v = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(HELP_TEXT)
        txt.setMinimumSize(700, 540)
        v.addWidget(txt)
        b = QPushButton("Закрыть")
        b.clicked.connect(dlg.accept)
        v.addWidget(b)
        dlg.exec()

    def _pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите видео", "",
            "Видео (*.mp4 *.avi *.mov *.mkv *.wmv *.mts);;Все файлы (*)")
        if not path:
            return
        cap = ve.open_capture(path)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            QMessageBox.critical(self, "Ошибка", "Не удалось прочитать видео:\n" + path)
            return
        self.video_path = path
        self.lbl_video.setText(path)
        self.lbl_video.setStyleSheet("color:#eee;")
        self.img.setFrame(frame)
        self._mode_changed()

    def _pick_force(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл силы", "",
            "Файл силы (*.csv *.txt *.xlsx *.xlsm);;CSV/TXT (*.csv *.txt);;"
            "Excel (*.xlsx *.xlsm);;Все файлы (*)")
        if not path:
            return
        self.force_path = path
        label = os.path.basename(path)
        self._specs = []
        self._last_spec_index = 0
        cb = self.cb_specimen
        cb.blockSignals(True)
        cb.clear()
        cb.setEnabled(False)
        self.lbl_spec_info.setText("—")
        cb.blockSignals(False)
        try:
            specs = ve.list_specimens(path)
        except SystemExit as e:
            self.lbl_force.setText(label + "  (%s)" % str(e).strip())
            self.lbl_force.setStyleSheet("color:#eee;")
            return
        except Exception as e:
            self.lbl_force.setText(label + "  (не удалось прочитать: %s)" % e)
            self.lbl_force.setStyleSheet("color:#eee;")
            return
        if len(specs) > 1:
            self._specs = specs
            cb.blockSignals(True)
            for it in specs:
                cb.addItem("%s — %d точек, пик %.4g Н (%.1f с)"
                           % (it["label"], it["n_points"], it["f_max"], it["t_peak"]))
            idx = min(self._last_spec_index, len(specs) - 1)
            cb.setCurrentIndex(idx)
            cb.blockSignals(False)
            cb.setEnabled(True)
            self._show_spec_info(idx)
            t, P = ve.read_force_csv(path, 30.0, specimen=idx)
            label += "  (%.1f с, %d точек)" % (t.max() - t.min(), len(t))
        else:
            try:
                t, P = ve.read_force_csv(path, 30.0)
                label += "  (%.1f с, %d точек)" % (t.max() - t.min(), len(t))
            except (SystemExit, Exception):
                pass
        self.lbl_force.setText(label)
        self.lbl_force.setStyleSheet("color:#eee;")

    def _show_spec_info(self, idx):
        if not (0 <= idx < len(self._specs)):
            self.lbl_spec_info.setText("—")
            return
        it = self._specs[idx]
        self.lbl_spec_info.setText(
            "точек: %d · время %.1f–%.1f с · сила %.3g–%.3g Н · пик при %.2f с"
            % (it["n_points"], it["t_min"], it["t_max"],
               it["f_min"], it["f_max"], it["t_peak"]))
        self._last_spec_index = idx

    def _pick_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Папка результатов",
                                             self.ed_outdir.text())
        if d:
            self.ed_outdir.setText(d)

    def _collect(self):
        mode = "speckle" if self.rb_speckle.isChecked() else "marks"
        if not self.video_path or not os.path.exists(self.video_path):
            raise ValueError("Выберите видео и дождитесь предпросмотра.")
        force = self.force_path
        area = 0.0
        if force:
            if not os.path.exists(force):
                raise ValueError("Файл силы не найден: " + force)
            try:
                area = float(self.ed_area.text().replace(",", "."))
            except ValueError:
                raise ValueError("Площадь сечения — число (мм²).")
            if area <= 0:
                raise ValueError("Площадь сечения должна быть > 0.")
        mmpp = 0.0
        if self.ed_mmpp.text().strip():
            try:
                mmpp = float(self.ed_mmpp.text().replace(",", "."))
            except ValueError:
                raise ValueError("Масштаб мм/px — число.")
            if mmpp <= 0:
                raise ValueError("Масштаб мм/px должен быть > 0.")
        if self.rb_win_stress.isChecked():
            try:
                fit_stress = ve.parse_frac_pair(self.ed_fit_stress.text())
            except Exception:
                raise ValueError("Окно по σmax: два числа через запятую, "
                                 "0 ≤ f1 < f2 ≤ 1 (например 0.1,0.5).")
            fit_min = fit_max = 0.0
        else:
            fit_stress = None
            try:
                fit_min = float(self.ed_fit_min.text().replace(",", "."))
                fit_max = float(self.ed_fit_max.text().replace(",", "."))
            except ValueError:
                raise ValueError("Окно по деформации — два числа (доли единицы).")
            if not (0 <= fit_min < fit_max <= 1):
                raise ValueError("Окно по деформации: нужно 0 ≤ min < max ≤ 1.")
        try:
            smooth = int(self.ed_smooth.text())
        except ValueError:
            raise ValueError("Сглаживание — целое число кадров (1 — выключено).")
        try:
            sync = float(self.ed_sync.text().replace(",", "."))
        except ValueError:
            raise ValueError("«Нагружение на видео начинается с» — число секунд (или 0).")
        if sync < 0:
            raise ValueError("Секунда начала нагружения не может быть отрицательной.")
        start_s = end_s = None
        if self.ed_start.text().strip():
            try:
                start_s = float(self.ed_start.text().replace(",", "."))
            except ValueError:
                raise ValueError("«Обрабатывать видео с» — число секунд.")
        if self.ed_end.text().strip():
            try:
                end_s = float(self.ed_end.text().replace(",", "."))
            except ValueError:
                raise ValueError("«Обрабатывать видео до» — число секунд.")
        if start_s is not None and end_s is not None and end_s <= start_s:
            raise ValueError("Конец диапазона должен быть больше начала.")
        try:
            map_int = float(self.ed_map.text().replace(",", "."))
            fsmooth = int(self.ed_fsmooth.text() or "0")
        except ValueError:
            raise ValueError("«Карта поля каждые, с» — число секунд (0 — выключено); "
                             "«Сглаживание карты» — целое число узлов (0 — выключено).")
        if map_int < 0 or fsmooth < 0:
            raise ValueError("«Карта поля каждые, с» и «Сглаживание карты» не могут быть отрицательными.")
        outdir = self.ed_outdir.text().strip()
        if not outdir:
            raise ValueError("Укажите папку результатов.")
        p = {"mode": mode, "video": self.video_path, "force": force, "map": map_int,
             "fsmooth": fsmooth,
             "area": area, "mmpp": mmpp, "fit_stress": fit_stress,
             "fit_min": fit_min, "fit_max": fit_max,
             "smooth": max(1, smooth), "outdir": outdir,
             "sync": sync, "start": start_s, "end": end_s}
        if force and self.cb_specimen.isEnabled() and self.cb_specimen.count() > 1:
            idx = self.cb_specimen.currentIndex()
            p["specimen"] = idx
            if 0 <= idx < len(self._specs):
                p["specimen_label"] = self._specs[idx]["label"]
        try:
            margin = int(self.ed_margin.text())
            thresh = float(self.ed_thresh.text().replace(",", "."))
            adapt = float(self.ed_adapt.text().replace(",", "."))
        except ValueError:
            raise ValueError("Патч/запас — целые; порог и адаптация — числа.")
        if mode == "speckle":
            zone = self.img.zone
            if not zone:
                raise ValueError("Выделите мышью зону со спеклом на предпросмотре.")
            try:
                nx, ny = [int(v) for v in self.ed_grid.text().split(",")]
                subset = int(self.ed_subset.text())
            except ValueError:
                raise ValueError("Сетка — два целых через запятую (nx,ny); патч — целое.")
            if nx < 2 or ny < 2:
                raise ValueError("Сетка минимум 2×2 патчей.")
            if min(zone[2], zone[3]) < subset:
                raise ValueError("Зона меньше патча (%d px) — выделите зону больше "
                                 "или уменьшите размер патча." % subset)
            p.update({"zone": zone, "nx": nx, "ny": ny, "subset": subset,
                      "margin": margin, "thresh": thresh, "adapt": adapt})
        else:
            if not self.img.roi1 or not self.img.roi2:
                raise ValueError("Выделите мышью две метки на предпросмотре.")
            p.update({"roi1": self.img.roi1, "roi2": self.img.roi2,
                      "margin": margin, "thresh": thresh, "adapt": adapt})
        return p

    def _start_run(self):
        try:
            params = self._collect()
        except ValueError as e:
            QMessageBox.warning(self, "Проверьте параметры", str(e))
            return
        self._launch("run", params)

    def _start_demo(self):
        self._launch("demo", {"dir": os.path.join(self.ed_outdir.text().strip() or ".",
                                                  "demo_check")})

    def _start_demo_speckle(self):
        self._launch("demo-speckle",
                     {"dir": os.path.join(self.ed_outdir.text().strip() or ".",
                                          "demo_speckle_check")})

    def _launch(self, kind, params):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Занято",
                                    "Дождитесь завершения текущей обработки.")
            return
        try:
            if kind == "run":
                os.makedirs(params["outdir"], exist_ok=True)
            else:
                os.makedirs(params["dir"], exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, "Папка результатов", str(e))
            return
        self._save_settings()
        self.log.clear()
        self.pbar.setValue(0)
        for b in (self.btn_run, self.btn_demo, self.btn_demo2,
                  self.btn_folder, self.btn_plots, self.btn_report):
            b.setEnabled(False)
        self.statusBar().showMessage("Обработка…" if kind == "run" else "Демо-проверка…")
        self.worker = Worker(kind, params)
        self.worker.progress.connect(self.pbar.setValue)
        self.worker.done.connect(self._on_done)
        self.worker.start()

    def _on_done(self, ok, text, plots):
        self.log.setPlainText(text.strip())
        for b in (self.btn_run, self.btn_demo, self.btn_demo2):
            b.setEnabled(True)
        if ok:
            self.pbar.setValue(100)
            self.plots = plots
            self.last_summary = getattr(self.worker, "result_prefix", "") + "_summary.json"
            self.btn_folder.setEnabled(True)
            self.btn_plots.setEnabled(bool(plots))
            self.btn_report.setEnabled(True)
            self.statusBar().showMessage("Готово")
            if self.cb_open.isChecked():
                outdir = self.ed_outdir.text().strip()
                if outdir:
                    try:
                        os.startfile(outdir)
                    except Exception:
                        pass
        else:
            self.statusBar().showMessage("Ошибка — см. журнал")
            QMessageBox.critical(self, "Ошибка обработки", text[-3000:])

    def _make_report(self):
        if not getattr(self, "last_summary", None) or not os.path.exists(self.last_summary):
            QMessageBox.information(self, "Отчёт", "Сначала выполните обработку.")
            return
        try:
            out = ve.make_report(self.last_summary,
                                 os.path.splitext(self.last_summary)[0] + "_протокол.docx",
                                 obj_name=self.ed_obj.text().strip(),
                                 area_mm2=(float(self.ed_area.text().replace(",", "."))
                                           if self.ed_area.text().strip() else None))
        except SystemExit as e:
            QMessageBox.warning(self, "Отчёт", str(e))
            return
        try:
            os.startfile(out)
        except Exception:
            pass

    def _open_folder(self):
        outdir = self.ed_outdir.text().strip()
        if outdir and os.path.isdir(outdir):
            os.startfile(outdir)

    def _open_plots(self):
        for p in self.plots:
            try:
                if os.path.exists(p):
                    os.startfile(p)
            except Exception:
                pass

    # ---------------------------- настройки --------------------------------
    def _save_settings(self):
        try:
            data = {
                "mode": "speckle" if self.rb_speckle.isChecked() else "marks",
                "area": self.ed_area.text(), "mmpp": self.ed_mmpp.text(),
                "fit_stress": self.ed_fit_stress.text(),
                "fit_min": self.ed_fit_min.text(), "fit_max": self.ed_fit_max.text(),
                "smooth": self.ed_smooth.text(), "grid": self.ed_grid.text(),
                "sync": self.ed_sync.text(), "start": self.ed_start.text(),
                "end": self.ed_end.text(), "obj": self.ed_obj.text(),
                "subset": self.ed_subset.text(), "margin": self.ed_margin.text(),
                "thresh": self.ed_thresh.text(), "adapt": self.ed_adapt.text(),
                "map": self.ed_map.text(), "fsmooth": self.ed_fsmooth.text(),
                "outdir": self.ed_outdir.text(), "auto_open": self.cb_open.isChecked(),
                "spec_index": self._last_spec_index,
            }
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load_settings(self):
        if not os.path.exists(SETTINGS_FILE):
            self._mode_changed()
            return
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            (self.rb_speckle if d.get("mode", "speckle") == "speckle"
             else self.rb_marks).setChecked(True)
            self.ed_area.setText(d.get("area", "900"))
            self.ed_mmpp.setText(d.get("mmpp", ""))
            self.ed_fit_stress.setText(d.get("fit_stress", "0.1,0.5"))
            self.ed_fit_min.setText(d.get("fit_min", "0.0002"))
            self.ed_fit_max.setText(d.get("fit_max", "0.002"))
            self.ed_smooth.setText(d.get("smooth", "5"))
            self.ed_sync.setText(d.get("sync", "0"))
            self.ed_start.setText(d.get("start", ""))
            self.ed_end.setText(d.get("end", ""))
            self.ed_obj.setText(d.get("obj", ""))
            self.ed_map.setText(d.get("map", "1"))
            self.ed_fsmooth.setText(d.get("fsmooth", "1"))
            self.ed_grid.setText(d.get("grid", "8,8"))
            self.ed_subset.setText(d.get("subset", "40"))
            self.ed_margin.setText(d.get("margin", "16"))
            self.ed_thresh.setText(d.get("thresh", "0.5"))
            self.ed_adapt.setText(d.get("adapt", "0.0"))
            self.ed_outdir.setText(d.get("outdir", self.ed_outdir.text()))
            self.cb_open.setChecked(bool(d.get("auto_open", True)))
            self._last_spec_index = int(d.get("spec_index", 0) or 0)
        except Exception:
            self._mode_changed()


def main():
    # В замороженной сборке (exe): если первый аргумент — подкоманда CLI,
    # запускаем консольную версию вместо GUI (GUI и так без консоли).
    cli_cmds = {"demo", "demo-speckle", "specimens", "setup", "run", "speckle"}
    if getattr(sys, "frozen", False) and len(sys.argv) > 1 and sys.argv[1] in cli_cmds:
        ve.main()
        return 0
    app = QApplication(sys.argv)
    app.setApplicationName("Видеоэкстензометр")
    win = MainWindow()
    if "--smoke" in sys.argv:
        print("SMOKE OK")
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
