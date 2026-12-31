"""D9 PySide6 workstation. Worker signals carry a generation ID to reject stale frames."""

from src.d0_core.runtime import root, sys
from src.d0_core.release4 import metrics_file
from src.d8_inference.engine4 import Worker, Rule, overlay, CLASSES, torch, cv2, np
from src.d9_desktop.store4 import Store
from pathlib import Path
import json, time
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QApplication,
    QPushButton,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QDoubleSpinBox,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QFileDialog,
    QDialog,
    QMessageBox,
    QComboBox,
    QSizePolicy,
)

BASE = root.parent


def button(row, text, fn, primary=False):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(fn)
    row.addWidget(b)
    return b


def table(cols):
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.verticalHeader().hide()
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    return t


def fill(t, rows):
    t.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            t.setItem(i, j, QTableWidgetItem(str(x)))


class Window(QWidget):
    request = Signal(int, object, float)

    def __init__(self, records=None):
        super().__init__()
        from PySide6.QtGui import QFontDatabase, QFont

        fonts = Path("C:/Windows/Fonts")
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            if (fonts / name).exists():
                QFontDatabase.addApplicationFont(str(fonts / name))
        self.resize(1130, 755)
        self.setWindowTitle("PrintGuard  /  FDM 打印质量监测")
        self.setStyleSheet("""
        QWidget{background:#101927;color:#e9f1fa;font:14px 'Microsoft YaHei UI'}
        QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{background:#22354e;border:1px solid #344962;border-radius:6px;padding:8px}
        QPushButton:hover{background:#365675} QPushButton#primary{background:#53dfbb;color:#08282a;font-weight:bold}
        QTabWidget::pane{border:0} QTabBar::tab{background:#101927;color:#9db2cc;padding:12px 25px}
        QTabBar::tab:selected{color:#60dfbf;border-bottom:2px solid #60dfbf}
        QHeaderView::section{background:#233651;color:#b8cce4;padding:10px;border:none}
        QTableWidget{background:#152236;gridline-color:#243952;border:0;selection-background-color:#2c5166}
        QLabel#card{background:#192941;padding:13px;border-radius:6px;font-size:16px}
        """)
        self.store = Store(records)
        self.rule = Rule()
        self.generation = 0
        self.running = False
        self.busy = False
        self.cap = self.frame = self.pic = None
        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.request.connect(self.worker.infer)
        self.worker.done.connect(self.receive)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.start()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.advance)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 18)
        head = QHBoxLayout()
        layout.addLayout(head)
        logo = QLabel("PrintGuard   /   打印质量监测")
        logo.setStyleSheet("color:#61e5c5;font-size:22px;font-weight:bold")
        head.addWidget(logo)
        head.addStretch()
        head.addWidget(
            QLabel(
                ("CUDA" if torch.cuda.is_available() else "CPU")
                + "    •    YOLOv8n    /    四类检测    /    模拟控制"
            )
        )
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        def page(name):
            w = QWidget()
            self.tabs.addTab(w, name)
            return QVBoxLayout(w)

        live = page("检测工作台")
        row = QHBoxLayout()
        live.addLayout(row)
        button(row, "打开图片或视频", self.choose)
        self.category = QComboBox()
        self.category.addItems(CLASSES)
        row.addWidget(self.category)
        button(row, "下一张样本", self.sample)
        button(row, "参考标注", self.truth)
        row.addStretch()
        button(row, "开始检测", self.start, True)
        button(row, "暂停", self.pause)
        self.view = QLabel("打开图片或视频开始检测")
        self.view.setMinimumSize(420, 260)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.view.setStyleSheet("background:#070f1c;border-radius:8px")
        live.addWidget(self.view, 1)
        cards = QHBoxLayout()
        live.addLayout(cards)
        self.cards = []
        for i, name in enumerate(CLASSES):
            lab = QLabel(f"{i + 1}   {name}    —")
            lab.setObjectName("card")
            cards.addWidget(lab, 1)
            self.cards.append(lab)
        controls = QHBoxLayout()
        live.addLayout(controls)
        controls.addWidget(QLabel("置信度"))
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        controls.addWidget(self.conf)
        controls.addWidget(QLabel("连续触发帧数"))
        self.frames = QSpinBox()
        self.frames.setRange(1, 60)
        self.frames.setValue(3)
        controls.addWidget(self.frames)
        for box in [self.conf, self.frames]:
            box.valueChanged.connect(self.reset_rule)
        controls.addStretch()
        self.speed = QLabel("视频按同类连续帧判定")
        controls.addWidget(self.speed)
        self.status = QLabel()
        self.status.setStyleSheet("color:#80dfca;padding:6px")
        live.addWidget(self.status)
        events = page("告警与复核")
        action = QHBoxLayout()
        events.addLayout(action)
        self.summary = QLabel()
        action.addWidget(self.summary)
        action.addStretch()
        button(action, "确认缺陷", lambda: self.mark("确认缺陷"), True)
        button(action, "标记误报", lambda: self.mark("误报"))
        button(action, "导出 CSV", self.export)
        self.history = table(["时间", "文件", "类别", "置信度", "动作", "复核"])
        events.addWidget(self.history)
        self.history.cellDoubleClicked.connect(self.review)
        events.addWidget(
            QLabel("双击记录查看告警截图。复核结果保存在本地，不会自动改写训练标签。")
        )
        self.refresh()
        report = page("模型评估")
        self.caption = QLabel("评估报告尚未生成")
        self.caption.setWordWrap(True)
        report.addWidget(self.caption)
        self.metrics = table(["类别", "参考框", "精确率", "召回率", "AP50", "AP50–95"])
        report.addWidget(self.metrics)
        report.addWidget(
            QLabel(
                "层间错位、拉丝和翘边使用关键帧与插值区域框。指标衡量与参考框的一致性，不能替代实机验证。"
            )
        )
        self.tabs.currentChanged.connect(self.on_tab)
        self.index = [-1] * 4
        self.sample()
        self.category.currentIndexChanged.connect(self.sample)

    def on_tab(self, i):
        self.pause()
        if i == 2:
            p = metrics_file()
            if p.exists():
                a = json.loads(p.read_text(encoding="utf8"))
                self.caption.setText(
                    f"{a['run']}  ·  测试集  /  {a['images']} 张图片     ·     YOLOv8n    {a.get('size', 384)} px     ·     P、R 取评估器最佳平均 F1 工作点，独立于工作台阈值"
                )
                fill(
                    self.metrics,
                    [
                        [name, r["n"], *[f"{v:.1%}" for v in r["metrics"]]]
                        for name, r in zip(CLASSES, a["classes"])
                    ],
                )

    def reset_rule(self):
        self.pause()

    def pause(self):
        if self.running:
            self.status.setText("已暂停，点击开始检测继续")
        self.running = False
        self.generation += 1
        self.timer.stop()
        self.rule.reset()

    def sample(self):
        i = self.category.currentIndex()
        files = sorted((root / "examples/images").glob(f"{i}_*.jpg"))
        if files:
            self.index[i] = (self.index[i] + 1) % len(files)
            self.load(files[self.index[i]])

    def choose(self):
        self.pause()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择媒体",
            "",
            "媒体 (*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv)",
        )
        if path:
            self.load(Path(path))

    def load(self, p):
        self.pause()
        if self.cap:
            self.cap.release()
        self.path = p
        self.cap = None
        if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
            self.cap = cv2.VideoCapture(str(p))
            _, self.frame = self.cap.read()
        else:
            self.frame = cv2.imdecode(np.fromfile(p, np.uint8), 1)
        for i, c in enumerate(self.cards):
            c.setText(f"{i + 1}   {CLASSES[i]}    —")
        self.speed.setText("等待检测")
        if self.frame is None:
            self.view.clear()
            self.status.setText("无法读取文件")
            return
        self.show_frame(self.frame)
        self.status.setText("原始画面    /    " + p.name[:65])

    def show_frame(self, img):
        h, w = img.shape[:2]
        self.pic = QPixmap.fromImage(
            QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
        )
        self.scale()

    def scale(self):
        if self.pic:
            self.view.setPixmap(
                self.pic.scaled(
                    self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "pic"):
            self.scale()

    def truth(self):
        self.pause()
        if self.frame is None:
            return
        f = self.path.parent.parent / "labels" / (self.path.stem + ".txt")
        if not f.exists():
            self.status.setText("没有配套标注")
            return
        h, w = self.frame.shape[:2]
        boxes = []
        for line in f.read_text().splitlines():
            c, x, y, a, b = map(float, line.split())
            boxes.append(
                (
                    (x - a / 2) * w,
                    (y - b / 2) * h,
                    (x + a / 2) * w,
                    (y + b / 2) * h,
                    1,
                    c,
                )
            )
        self.show_frame(overlay(self.frame, boxes, True))
        for i, c in enumerate(self.cards):
            n = sum(b[-1] == i for b in boxes)
            c.setText(f"{i + 1}   {CLASSES[i]}   参考 {n} 框")
        self.speed.setText("显示参考标注")
        self.status.setText(
            "参考标注，非模型预测    /    "
            + (
                "来源数据框"
                if self.path.name.startswith("0_")
                else "关键帧或插值区域框"
            )
        )

    def start(self):
        if self.frame is None or self.running:
            return
        if self.busy:
            self.status.setText("正在收尾，请稍候再启动")
            return
        self.running = True
        self.rule.reset()
        self.submit()

    def submit(self):
        self.busy = True
        self.t = time.perf_counter()
        self.status.setText("正在检测    /    " + self.path.name[:55])
        self.request.emit(self.generation, self.frame, self.conf.value())

    def advance(self):
        if not self.running:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.pause()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            _, self.frame = self.cap.read()
            self.status.setText("播放结束，可重新检测")
            return
        self.frame = frame
        self.submit()

    def receive(self, token, data):
        self.busy = False
        if token != self.generation:
            return
        if isinstance(data, str):
            self.pause()
            self.status.setText(data[:95])
            return
        boxes, ms = data
        best, hits = self.rule.apply(boxes, self.frames.value() if self.cap else 1)
        for i, c in enumerate(self.cards):
            value = f"{best[i]:.0%}  ·  {self.rule.streak[i]} 帧" if i in best else "—"
            c.setText(f"{i + 1}   {CLASSES[i]}    {value}")
        img = overlay(self.frame, boxes)
        self.show_frame(img)
        self.speed.setText(f"{ms:.1f} ms / 推理    ·    {len(boxes)} 个框")
        self.status.setText(
            ("检测中    /    " if self.cap else "图片结果    /    ")
            + ("、".join(CLASSES[i] for i in best) or "未检出缺陷")
        )
        if hits:
            action = "模拟暂停" if self.cap else "图片告警"
            self.pause()
            for i in hits:
                self.store.add(self.path.name, CLASSES[i], best[i], action, img)
            self.refresh()
            self.status.setText(
                action
                + "    /    "
                + "、".join(CLASSES[i] for i in hits)
                + "    /    已保存截图"
            )
        elif self.cap:
            self.timer.start(
                max(
                    1,
                    int(
                        1000 / (self.cap.get(cv2.CAP_PROP_FPS) or 25)
                        - 1000 * (time.perf_counter() - self.t)
                    ),
                )
            )
        else:
            self.running = False

    def refresh(self):
        self.rows = self.store.rows()
        self.summary.setText(
            f"共 {len(self.rows)} 条   ·   待复核 {sum(x[-1] == '待复核' for x in self.rows)} 条"
        )
        fill(
            self.history,
            [[t, f, c, f"{s:.1%}", a, v] for _, t, f, c, s, a, p, v in self.rows],
        )

    def mark(self, status):
        i = self.history.currentRow()
        if i >= 0:
            self.store.review(self.rows[i][0], status)
            self.refresh()

    def review(self, i, j):
        d = QDialog(self)
        lab = QLabel()
        lab.setPixmap(
            QPixmap(str(self.store.folder / self.rows[i][-2])).scaled(
                820, 520, Qt.KeepAspectRatio
            )
        )
        QVBoxLayout(d).addWidget(lab)
        d.exec()

    def export(self):
        file, _ = QFileDialog.getSaveFileName(self, "保存", "events.csv", "CSV (*.csv)")
        if file:
            self.store.export(file)

    def closeEvent(self, event):
        self.pause()
        self.thread.quit()
        self.thread.wait()
        if self.cap:
            self.cap.release()
        self.store.db.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    sys.exit(app.exec())
