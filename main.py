"""PrintGuard project entry point. Run with uv run --locked main.py."""

import argparse, os, subprocess, sys, json, datetime

from src.d1_workspace.workspace import project, new_workspace, recycle

steps = dict(
    desktop="d9_desktop.desktop",
    test="tests.test4",
    audit="d4_quality.audit4",
    convert="d2_conversion.thumb",
    split="d3_dataset.prepare4",
    initial="d5_training.train4",
    tune="d5_training.tune4",
    refine="d5_training.fullframe",
    select="d5_training.select4",
    evaluate="d6_evaluation.evaluate4",
    export="d7_export.export4",
)
flows = dict(
    check="audit test",
    rebuild="convert split audit",
    train="audit initial tune refine select evaluate export",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[*flows, "desktop", "test", "audit", "evaluate", "recycle", "restore"],
    )
    parser.add_argument("--experiment")
    parser.add_argument(
        "--candidate", action="store_true", help="Preview the full-frame candidate"
    )
    args = parser.parse_args()
    if args.candidate and args.action not in ("desktop", "test"):
        parser.error("--candidate supports desktop and test only")
    if args.action in ("recycle", "restore"):
        return recycle(args.experiment, args.action == "restore")
    folder = project
    if args.action in ("train", "rebuild"):
        if args.experiment:
            parser.error("new experiment created automatically")
        folder = new_workspace(args.action)
    elif args.experiment:
        folder = (project / "experiments" / args.experiment).resolve()
        if folder.parent != project / "experiments" or not folder.is_dir():
            parser.error("unknown experiment")
    env = dict(os.environ, PRINTGUARD_WORKSPACE=str(folder), PYTHONUTF8="1")
    env["PRINTGUARD_CANDIDATE"] = "1" if args.candidate else "0"
    if args.candidate and not (folder / "reports/stage3.json").is_file():
        parser.error("Candidate report missing")
    (folder / "logs").mkdir(exist_ok=True)
    for step in flows.get(args.action, args.action).split():
        if step == "test":
            env["QT_QPA_PLATFORM"] = "windows"
        print(folder, step, flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "src." + steps[step]], cwd=project, env=env
        )
        with (folder / "logs/history.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(
                    dict(
                        time=datetime.datetime.now().isoformat(),
                        step=step,
                        exit=result.returncode,
                    )
                ),
                file=f,
            )
        result.check_returncode()


if __name__ == "__main__":
    main()
