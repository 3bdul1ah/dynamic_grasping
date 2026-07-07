"""Open the standalone simulation cell in the PyBullet GUI.

Robot at home, conveyor running, a randomized primitive object riding the belt.
No controllers, no episodes.

Usage:
    python run_sim.py                # view the cell
    python run_sim.py --move-demo    # also move the arm around smoothly
    python run_sim.py --speed 0.10   # belt speed, m/s
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_cell.env import SimEnv  # noqa: E402


def move_demo(env: SimEnv):
    """Show clean point-to-point arm motion over the running belt."""
    waypoints = [
        ([0.65, -0.30, 0.75], 1.5),
        ([0.65, 0.30, 0.60], 1.5),
        ([0.50, 0.00, 0.90], 1.5),
    ]
    for position, duration in waypoints:
        print(f"moving TCP to {position}")
        env.move_arm_to(position, duration=duration)
    print("returning home")
    env.move_home(1.5)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=None, help="belt speed, m/s")
    parser.add_argument("--move-demo", action="store_true",
                        help="move the arm through a few waypoints once")
    parser.add_argument("--no-box", action="store_true", help="empty belt")
    args = parser.parse_args(argv)

    env = SimEnv(gui=True)
    if args.speed is not None:
        env.conveyor.set_speed(args.speed)

    box = None
    if not args.no_box:
        box, _ = env.spawn_object(domain_randomization=True)

    if args.move_demo:
        move_demo(env)

    print("simulation running, Ctrl+C or close the window to exit")
    try:
        while env.world.connected():
            env.step()
            if box is not None:
                pos, _ = env.box_pose(box)
                if env.conveyor.past_end(pos):
                    env.remove_box(box)
                    box, _ = env.spawn_object(domain_randomization=True)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
