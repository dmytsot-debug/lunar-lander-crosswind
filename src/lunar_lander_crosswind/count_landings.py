"""Score the seed-0 severe flights and record each brain's 50th-from-bottom one.

Run from the repository root. Replaces the saved 06-* score tables and videos.
"""

import csv
import shutil
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W
from stable_baselines3 import PPO

from lunar_lander_crosswind.envs import make_lander
from lunar_lander_crosswind.evaluate import (
    BRAINS,
    FIRST_SEED,
    FLIGHTS,
    WEATHER,
    one_flight,
)

CONDITIONS = ("calm", "shaped")
WIND, POWER, TURBULENCE = WEATHER["severe"]
RESULTS = Path("results")
MEDIA = Path("media/milestones")


def severe_env(render_mode=None):
    return make_lander(
        enable_wind=WIND,
        wind_power=POWER,
        turbulence_power=TURBULENCE,
        render_mode=render_mode,
    )


def outcome(env) -> str:
    world = env.unwrapped
    half_width = VIEWPORT_W / SCALE / 2
    x = world.lander.position.x
    off_screen = abs((x - half_width) / half_width) >= 1.0
    if world.game_over:
        return "crashed"
    if off_screen:
        return "flew off screen"
    if not world.lander.awake:
        on_pad = world.helipad_x1 <= x <= world.helipad_x2
        return "landed on pad" if on_pad else "landed off pad"
    return "timed out"


def score_brain(pilot) -> list[tuple[int, float, str]]:
    rows = []
    for flight in range(FLIGHTS):
        env = severe_env()
        env.reset(seed=FIRST_SEED + flight)
        score = one_flight(pilot, env)
        rows.append((FIRST_SEED + flight, score, outcome(env)))
        env.close()
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    pilots, scored = {}, {}
    for condition in CONDITIONS:
        pilots[condition] = PPO.load(BRAINS / condition / "seed-0" / "pilot")
        rows = scored[condition] = score_brain(pilots[condition])
        with (RESULTS / f"06-{condition}-seed0-severe-scores.csv").open(
            "w", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(("flight_seed", "raw_score", "outcome"))
            writer.writerows((seed, repr(score), end) for seed, score, end in rows)
        mean = sum(score for _, score, _ in rows) / len(rows)
        counts = {end: sum(r[2] == end for r in rows) for end in {r[2] for r in rows}}
        print(f"{condition}: mean={mean:.1f}")
        print(f"{condition}: outcomes={counts}")

    for condition, rows in scored.items():
        seed, saved, saved_end = sorted(rows, key=lambda r: (r[1], r[0]))[49]
        with tempfile.TemporaryDirectory() as folder:
            env = severe_env(render_mode="rgb_array")
            env.reset(seed=seed)
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=folder,
                episode_trigger=lambda episode: episode == 0,
                name_prefix=condition,
            )
            score = one_flight(pilots[condition], env)
            end = outcome(env)
            env.close()
            print(f"{condition}: middle seed={seed} saved={saved!r} ({saved_end})")
            print(f"{condition}: recorded score={score!r} ({end})")
            if score != saved or end != saved_end:
                sys.exit("Recorded flight differs from the saved one. Video discarded.")
            video = MEDIA / f"06-{condition}-seed0-severe-median.mp4"
            shutil.move(Path(folder) / f"{condition}-episode-0.mp4", video)
        print(f"{condition}: {video}")


if __name__ == "__main__":
    main()
