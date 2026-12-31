from src.d0_core.runtime import *
import numpy as np, cv2, concurrent.futures

base = root.parent
ds = project / "raw" / "四类样本"
out = work / "thumb"
out.mkdir(exist_ok=True)


def one(pair):
    i, p = pair
    f = out / f"{i:04}.jpg"
    if not f.exists():
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        cv2.imencode(".jpg", im)[1].tofile(f)
    return f


paths = [
    p
    for d in [ds / k for k in ("Layer_shifting", "Stringing", "Warping")]
    for p in sorted(d.glob("*.jpg"))
]
if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(one, enumerate(paths)))
