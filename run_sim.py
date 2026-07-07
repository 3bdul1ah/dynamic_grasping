"""Single entrypoint for the PyBullet simulation.

Run with no arguments for an interactive prompt, or pass --mode for scripts.
"""

from __future__ import annotations

import argparse

from sim_cell.config import ALL_SHAPES

VIEW_CELL = "view_cell"
ROBOTIQ_2F140_GRIPPER = "robotiq_2f140_gripper"
VGC10_GRIPPER = "vgc10_gripper"
MODES = (VIEW_CELL, ROBOTIQ_2F140_GRIPPER, VGC10_GRIPPER)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--headless", action="store_true",
                        help="picker mode only: run without the PyBullet GUI")
    parser.add_argument("-n", "--picks", type=int, default=None,
                        help="picker mode only: attempts to run, 0 = forever")
    parser.add_argument("--speed", type=float, default=None, help="belt speed, m/s")
    parser.add_argument("--seed", type=int, default=0, help="picker randomization seed")
    parser.add_argument("--shape", choices=ALL_SHAPES, default=None,
                        help="picker mode only: restrict object shape")
    parser.add_argument("--no-domain-randomization", action="store_true",
                        help="picker mode only: disable randomized object/belt values")
    parser.add_argument("--no-record", action="store_true",
                        help="picker mode only: do not save episode training data")
    parser.add_argument("--data-dir", default=None,
                        help="picker mode only: episode data folder")
    parser.add_argument("--move-demo", action="store_true",
                        help="view_cell mode only: move the arm through demo waypoints")
    parser.add_argument("--no-box", action="store_true",
                        help="view_cell mode only: start with an empty belt")
    args = parser.parse_args(argv)

    if args.mode is None:
        args = _ask_interactive(args)

    if args.mode == VIEW_CELL:
        from scripts.view_cell import main as run_viewer

        run_viewer(_viewer_argv(args))
    elif args.mode == ROBOTIQ_2F140_GRIPPER:
        from scripts.robotiq_2f140_gripper import main as run_picker

        run_picker(_picker_argv(args))
    else:
        from scripts.vgc10_gripper import main as run_picker

        run_picker(_picker_argv(args))


def _viewer_argv(args) -> list[str]:
    argv = []
    if args.speed is not None:
        argv.extend(["--speed", str(args.speed)])
    if args.move_demo:
        argv.append("--move-demo")
    if args.no_box:
        argv.append("--no-box")
    return argv


def _picker_argv(args) -> list[str]:
    argv = []
    if args.headless:
        argv.append("--headless")
    if args.picks is not None:
        argv.extend(["--picks", str(args.picks)])
    if args.speed is not None:
        argv.extend(["--speed", str(args.speed)])
    if args.seed:
        argv.extend(["--seed", str(args.seed)])
    if args.shape is not None:
        argv.extend(["--shape", args.shape])
    if args.no_domain_randomization:
        argv.append("--no-domain-randomization")
    if args.no_record:
        argv.append("--no-record")
    if args.data_dir is not None:
        argv.extend(["--data-dir", args.data_dir])
    return argv


def _ask_interactive(args):
    print("Simulation type")
    args.mode = _ask_choice(
        "Select type",
        [
            (VIEW_CELL, "view cell"),
            (ROBOTIQ_2F140_GRIPPER, "Robotiq 2F-140 gripper picker"),
            (VGC10_GRIPPER, "OnRobot VGC10 gripper picker"),
        ],
        default=VIEW_CELL,
    )

    if args.mode == VIEW_CELL:
        args.speed = None
        args.move_demo = False
        args.no_box = False
        return args

    args.picks = _ask_int("Number of picks (0 = forever)", 0)
    args.headless = False
    args.speed = None
    args.shape = None
    args.no_domain_randomization = False
    return args


def _ask_choice(prompt: str, options: list[tuple[str, str]], default: str) -> str:
    default_index = [value for value, _ in options].index(default) + 1
    for index, (_, label) in enumerate(options, start=1):
        print(f"  {index}) {label}")
    raw = _read_input(f"{prompt} [{default_index}]: ").strip()
    if not raw:
        return default
    try:
        index = int(raw)
    except ValueError:
        labels = {value: value for value, _ in options}
        return labels.get(raw, default)
    if 1 <= index <= len(options):
        return options[index - 1][0]
    return default


def _ask_int(prompt: str, default: int) -> int:
    raw = _read_input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


if __name__ == "__main__":
    main()
