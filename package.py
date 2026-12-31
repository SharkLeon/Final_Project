from pathlib import Path
import csv, zipfile

html = '<meta charset="utf-8"><title>训练记录</title><style>body{max-width:900px;margin:32px auto;font:16px system-ui;color:#183148}table{width:100%;text-align:center}td,th{padding:6px;border-bottom:1px solid #ddd}tr.best{background:#cdf5de}</style><h1>PrintGuard · 验证集训练记录</h1><p>蓝线为 mAP50，橙线为 mAP50–95。横轴为轮次，绿色行标出阶段内 mAP50–95 最高值。</p>'
for run, n, title in [
    ("fdm4", 18, "初训 · 384 px"),
    ("fdm4tune", 10, "微调 · 416 px"),
    ("fullframe", 4, "整图微调 · 416 px"),
]:
    rows = list(csv.DictReader(open(f"artifacts/runs/{run}/results.csv")))
    assert len(rows) == n
    keys = ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    best = max(rows, key=lambda r: float(r[keys[1]]))
    html += f'<h2>{title}</h2><svg viewBox="0 0 900 270">'
    for i in range(5):
        y = 230 - i * 50
        html += (
            f'<text x="0" y="{y}">{25 * i}%</text><path d="M60 {y}H870" stroke="#ddd"/>'
        )
    for k, c in zip(keys, ["#106ab0", "#d86612"]):
        pts = " ".join(
            f"{60 + i * 810 / (n - 1)},{230 - 200 * float(r[k])}"
            for i, r in enumerate(rows)
        )
        html += f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/>'
    for i in range(n):
        html += f'<text x="{60 + i * 810 / (n - 1)}" y="255">{i + 1}</text>'
    html += "</svg><table><tr><th>轮次<th>训练框损失<th>验证框损失<th>mAP50<th>mAP50–95"
    for r in rows:
        html += ('<tr class="best">' if r is best else "<tr>") + "".join(
            "<td>" + r[k] for k in ["epoch", "train/box_loss", "val/box_loss", *keys]
        )
    html += "</table>"
Path("reports/训练曲线.html").write_text(html, encoding="utf8")
out = Path("提交包")
out.mkdir(exist_ok=True)
for name, dirs in [
    ("PrintGuard源码与成果", ["src", "docs", "artifacts", "logs", "reports"]),
    ("四类训练数据", ["datasets"]),
]:
    f = out / (name + ".zip")
    files = [
        p
        for d in dirs
        for p in Path(d).rglob("*")
        if p.is_file() and p.suffix not in [".pyc", ".cache"]
    ]
    if dirs[0] == "src":
        files += list(Path(".").glob("*.cmd")) + [
            Path(p)
            for p in [
                ".gitignore",
                ".editorconfig",
                ".gitattributes",
                "README.md",
                "main.py",
                "package.py",
                "uv.lock",
                ".python-version",
                "pyproject.toml",
                "work/base.pt",
                "work/meta.json",
            ]
        ]
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:
            z.write(p)
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
    print(name, len(files), f.stat().st_size)
