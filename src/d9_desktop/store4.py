"""Local event store and portable CSV export."""

from src.d0_core.runtime import root
import sqlite3, time, csv, cv2
from pathlib import Path


class Store:
    def __init__(self, folder=None):
        self.folder = Path(folder or root.parent / "records")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "events.db")
        self.db.execute(
            "create table if not exists event(time text,source text,defect text,score real,action text,picture text,review text)"
        )

    def add(self, source, defect, score, action, img):
        name = f"{time.time_ns()}.jpg"
        cv2.imencode(".jpg", img)[1].tofile(self.folder / name)
        with self.db:
            self.db.execute(
                "insert into event values(?,?,?,?,?,?,?)",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    source,
                    defect,
                    score,
                    action,
                    name,
                    "待复核",
                ),
            )

    def rows(self):
        return self.db.execute(
            "select rowid,* from event order by rowid desc"
        ).fetchall()

    def review(self, idx, status):
        with self.db:
            self.db.execute("update event set review=? where rowid=?", (status, idx))

    def export(self, file):
        with open(file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["编号", "时间", "来源", "缺陷", "置信度", "动作", "截图", "复核"]
            )
            for row in self.rows():
                writer.writerow(
                    [
                        "'" + x
                        if isinstance(x, str) and x.startswith(("=", "+", "-", "@"))
                        else x
                        for x in row
                    ]
                )
