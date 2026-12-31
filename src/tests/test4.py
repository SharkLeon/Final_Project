from src.d0_core.runtime import os, root

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from src.d9_desktop.desktop import *
import tempfile

app = QApplication([])


def wait(w):
    end = time.monotonic() + 90
    while (w.busy or w.running) and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert not w.busy and not w.running


with tempfile.TemporaryDirectory() as temp:
    w = Window(Path(temp))
    try:
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.show()
        app.processEvents()
        for i in range(4):
            w.category.setCurrentIndex(i)
            w.truth()
            assert "参考标注" in w.status.text()
            w.start()
            wait(w)
            assert "ms" in w.speed.text(), w.status.text()
            print(i, w.status.text(), w.speed.text(), flush=True)
            app.processEvents()
            w.grab().save(str(Path(temp) / f"ui{i}.jpg"))
            if i == 1:
                (BASE / "reports").mkdir(exist_ok=True)
                w.grab().save(str(BASE / "reports/preview.jpg"))
        rule = Rule()
        for c in [1, 2, 1, 1]:
            assert not rule.apply([[0, 0, 1, 1, 0.9, c]], 3)[1]
        assert rule.apply([[0, 0, 1, 1, 0.9, 1]], 3)[1] == [1]
        path = Path(temp) / "sim.avi"
        video = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (768, 512)
        )
        for _ in range(6):
            video.write(cv2.resize(w.frame, (768, 512)))
        video.release()
        w.conf.setValue(0.01)
        w.load(path)
        w.start()
        wait(w)
        print(w.status.text(), flush=True)
        assert "模拟暂停" in w.status.text()
        w.tabs.setCurrentIndex(1)
        w.history.selectRow(0)
        w.mark("误报")
        assert w.rows[0][-1] == "误报"
        w.store.export(Path(temp) / "export.csv")
        w.tabs.setCurrentIndex(2)
        if (BASE / "reports/test4.json").exists():
            assert w.metrics.rowCount() == 4
    finally:
        w.close()
