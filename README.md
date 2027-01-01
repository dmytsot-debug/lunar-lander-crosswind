# Lunar Lander Training

<p align="center">
  <img src="media/hero.gif" width="100%" alt="Two flights side by side. Left: random engine choices in calm air crash with a score of -351.2. Right: a trained network in severe wind lands just off the pad with a score of 209.4.">
</p>

<p align="center"><sub>One flight each, on different ground. Right: one of the two middle scores out of 100 severe-wind flights.</sub></p>

## Summary

The Lunar Lander Training is a project idea I borrowed from the internet about training a simulated rocket piloted by a neural network to land properly in Gymnasium LunarLander-v3. Box2D is the physics engine. The project uses reinforcement learning to train a small neural network that starts with random weights and learns with PPO from the stable-baselines3 library to teach it how to land the rocket over thousands of iterations. The game score adds and subtracts points for height, speed, tilt, fuel, and landing or crashing the rocket.

I didn't just take the exact framework from the internet and copy it. The method of reinforcement learning is used by companies such as Tesla for their Optimus robots. Reward shaping means adding extra rewards or penalties during training to guide the learner. I used a small version of that idea here: a limited bonus or penalty during training. For the comparison, I used only the game's own raw score. I decided to put my own spin on it by introducing unpredictable weather in the form of different wind speeds to see how the rocket landing would differ between a neural network in calm weather, a neural network in wind and a neural network in wind plus a small training bonus. The hand-written pilot from the early videos is separate from those three and was not coded by me.

> **Main Question:** Can a trained pilot land in wind it can't see coming?

## Demo video



https://github.com/user-attachments/assets/dfab092b-efa6-4827-991a-9de7ec3ef618



_Voiced demo of the middle severe-wind flights._

A video only shows single flights. One flight is an example, not the evaluation.

## What was compared

There are three trained setups. Each got the same amount of training and was trained three separate times with a different **seed**, which is a number that fixes the random choices so a run can be repeated. That makes nine networks.

| Setup | What it trained in |
| :--- | :--- |
| **Calm** | No wind. |
| **Random wind** | A new wind strength for every flight, with about 1 flight in 5 left calm. Wind pushes the lander sideways and **turbulence** twists it around. |
| **Wind plus a small training bonus** (called "shaped") | The same random wind, plus a few extra points during training. |

Adding extra points to guide learning is called **reward shaping**. The bonus is for getting closer to the middle, drifting sideways less, tilting less, and spinning less. It is limited to between -1 and +1 per step, it is not given on the last step, and it never counts in the test scores.

The **hand-written pilot** from the early videos is a set of if-then rules that comes with Gymnasium. It has no neural network and does no training, and it was not part of the score test.

## Results

The scores below are **held-out raw scores**. "Held-out" means the test flights use their own fixed starting conditions, which were not used for training. "Raw" means the game's own score with no training bonus added.

Every network flew 100 flights in each of five weathers. Each number is the average for one setup across its three networks. **Shaped averages lead in every weather.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/milestones/05-weather-scores-dark.png">
  <img src="media/milestones/05-weather-scores.png" width="100%" alt="Line chart of average game score in five weathers. The shaped line is highest everywhere, then random wind, then calm. Small dots show each of the three networks.">
</picture>

| Weather  | Wind / turbulence strength |  Calm | Random wind |    Shaped |
| :------- | :------------------------: | ----: | ----------: | --------: |
| Calm     |           0 / 0            | 161.8 |       191.9 | **240.5** |
| Mild     |          5 / 0.5           | 152.3 |       181.0 | **229.5** |
| Moderate |          10 / 1.0          | 120.3 |       155.5 | **204.5** |
| Severe   |          15 / 1.5          |  63.2 |       112.5 | **150.8** |
| Unseen   |          20 / 2.0          | -40.5 |        28.0 |  **41.1** |

"Unseen" is stronger than any wind used in training. The dashed line on the chart is 200 points, which is the score Gymnasium counts as solving a flight.

I also counted landings for the seed 0 networks in severe wind. The calm one landed 59 of 100 times and the shaped one 58 of 100, counting landings both on and off the pad (the spot between the flags). On the pad, it was 33 for calm and 44 for shaped.

## How it works

One flight is a loop:

1. **Observation:** what the network gets to see. It is 8 numbers: sideways position, height, sideways speed, up and down speed, tilt, spin, and whether each of the two legs is touching the ground. The wind is not one of them, so the network only notices wind by what it does to the lander.
2. **Action:** what the network does next. There are 4 choices: do nothing, fire the left engine, fire the main engine, or fire the right engine. The way the network picks an action from an observation is called its **policy**.
3. **Reward:** the points for that moment.
4. **Repeat** until the flight ends: it comes to rest, crashes, flies off the screen, or runs out of time.

```mermaid
flowchart LR
    A["Observation<br/>(8 numbers)"] --> B["Neural network<br/>(the policy)"]
    B --> C["Action<br/>1 of 4 engine choices"]
    C --> D["Box2D moves<br/>the lander"]
    D --> E["Reward<br/>points"]
    E --> F{"Flight over?"}
    F -->|No| A
    F -->|Yes| G["Start a new flight"]
    G --> A
```

One trip around the loop is called a **step**. Each network trained for 1,000,000 steps. Every so often during training, PPO looks at the recent steps and rewards and adjusts the weights.

## What this is

<details>
<summary>New to this? What each tool and word means</summary>

- **Gymnasium** is a free Python library of practice worlds for training AI. A library is code someone else already wrote that you can reuse.
- **LunarLander-v3** is one of those worlds: a small 2D game where a lander tries to touch down between two flags. "v3" is the version.
- **Box2D** is the physics engine underneath. A physics engine is the part that works out how things fall, get pushed, and bump into each other.
- A **neural network** is a program made of layers of simple math with adjustable numbers called **weights**. Here it takes in numbers about the lander and picks what the engines do. Starting with random weights means it starts out knowing nothing.
- **Reinforcement learning** is learning by trial and error: try something, get points, and slowly do more of what earns points.
- **PPO** (Proximal Policy Optimization) is the reinforcement learning method I used. It changes the network in small, careful steps so one lucky or unlucky batch of flights doesn't change it too much.
- **Stable-Baselines3** is the Python library that already has PPO written.

</details>

## How to run it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/), a tool that installs the Python libraries a project needs. Run these from the project folder (written for Windows PowerShell):

```powershell
# Install everything
uv sync

# Check that the wind and bonus code work
uv run pytest

# Train all nine networks (takes a while and replaces any saved ones)
uv run python -m lunar_lander_crosswind.train_experiment

# Fly the test and save the scores as a CSV, which is a plain text table
uv run python -m lunar_lander_crosswind.evaluate | Out-File -Encoding utf8 results/scores.csv

# Draw the score chart
uv run python -m lunar_lander_crosswind.plot_scores

# Record one severe-wind flight each for a calm network and a shaped network
uv run python -m lunar_lander_crosswind.record_trained

# Count landings for the seed 0 networks in severe wind and record each one's middle flight
uv run python -m lunar_lander_crosswind.count_landings
```

The saved networks go in `runs/`, which Git does not store, so on a fresh copy you have to train before you can test or record.

<details>
<summary>Remake the early videos and chart</summary>

```powershell
# A lander with random engine choices and no neural network
uv run lunar-lander-crosswind

# The hand-written pilot in calm air and in a crosswind
uv run python -m lunar_lander_crosswind.demo_wind

# The chart of game score, bonus, and training score for one flight
uv run python -m lunar_lander_crosswind.plot_reward

# A short 20,000-step practice network in calm air, then one flight with it
uv run python -m lunar_lander_crosswind.train_pilot
uv run python -m lunar_lander_crosswind.fly_saved
```

</details>

## Folder map

```text
src/lunar_lander_crosswind/   The code
  envs.py                     Sets up the lander and the random wind
  rewards.py                  The small training bonus
  train_experiment.py         Trains the nine networks
  evaluate.py                 Tests them in five weathers
  count_landings.py           Counts landings in severe wind
  plot_scores.py              Draws the score chart
tests/                        Checks for the wind and the bonus
results/                      Score tables
media/hero.gif                The two flights at the top of this page
media/milestones/             Videos and charts from along the way
runs/                         Saved networks (made on your computer)
```

## Limitations

- The wind is simulated. It is a push and a twist inside the game, not real weather on a real rocket.
- Landing success was not the main comparison. The main numbers are game scores, and a higher score does not always mean more landings.
- One seed failed even in calm air: the third calm network averaged only 7.8 points there. With only three seeds, one bad run moves an average a lot. Without it, shaped would still lead in every weather (only barely in calm air), but calm would be slightly ahead of random wind in severe wind (117.2 against 112.5).
- There is no untrained neural network in the score test, so these results only compare trained networks with each other.

## What I learned

_Placeholder: Dima to write this in his own words._

## Credits

- [Gymnasium](https://gymnasium.farama.org/) for LunarLander-v3 and the hand-written pilot
- [Box2D](https://box2d.org/) for the physics
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for PPO
