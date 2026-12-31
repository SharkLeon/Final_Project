from src.d0_core.runtime import root
import csv, json


STAGES = (("fdm4", 384), ("fdm4tune", 416), ("fullframe", 416))


def rank(runs):
    """Rank completed runs by validation mAP only."""
    candidates = []
    for run, size in STAGES:
        if not (runs / run / "weights/best.pt").is_file():
            raise FileNotFoundError(run)
        with (runs / run / "results.csv").open() as f:
            best = max(csv.DictReader(f), key=lambda r: float(r["metrics/mAP50-95(B)"]))
        candidates.append(
            dict(
                run=run,
                size=size,
                epoch=int(best["epoch"]),
                val50=float(best["metrics/mAP50(B)"]),
                val5095=float(best["metrics/mAP50-95(B)"]),
            )
        )
    return sorted(candidates, key=lambda c: c["val5095"], reverse=True)


def select():
    candidates = rank(root / "runs")
    report = root.parent / "reports"
    report.mkdir(exist_ok=True)
    (report / "model.json").write_text(json.dumps(candidates[0], indent=2))
    (report / "validation.json").write_text(json.dumps(candidates, indent=2))
    print(candidates)


if __name__ == "__main__":
    select()
