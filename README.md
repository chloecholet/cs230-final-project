# Deep Q-Learning for Magnetic Milli-Robot Navigation in Patient Arteries

**Stanford CS230 (Deep Learning), Fall 2026, final project**

A Double DQN agent learns to steer a magnetic milli-robot from an entry point to a
chosen outlet of a real patient artery, while limiting contacts with the vessel wall.
Arteries come from the [Vascular Model Repository (VMR)](https://www.vascularmodel.com/).
Each 3D model is projected to a 2D map, and a branch graph keeps the true 3D
connectivity. This way, two vessels that only cross in the projection stay
disconnected.

<p align="center">
  <img src="figures/fig02_artery_maps.png" width="85%" alt="Projected artery maps with centerline graph, inlet and outlets">
</p>

## How to navigate this repository

The project was built in six steps. Each step maps to a folder of code, a folder of
results and a set of figures:

```
 1. DATA            VMR 3D artery models -> 2D maps + branch graph
    data/build_artery_maps.py   raw: data/raw/   output: data/processed/<id>/   fig02
          |
          v
 2. TOY PROOF       DQN on a Y-shaped toy vessel (milestone)
    toy/                                                              fig01
          |
          v
 3. SIMULATOR +     navigation env on real arteries, first DQN run on 3 aortas
    PILOT           src/simulator/, src/train_dqn.py
                    results/milestone_pilot/                           fig03, fig04
          |
          v
 4. ABLATION        E0-E6: memory, reward shaping, guidance, symmetry, curriculum
                    src/experiments.py (group "main")
                    results/ablation/                           fig05, fig06, fig09
          |
          v
 5. LONG ROUTES     E5-long: best config trained up to full routes,
                    compared with a hand-coded centerline controller
                    results/long_routes/, results/centerline_baseline/   fig07, fig08
          |
          v
 6. GENERALIZATION  unseen arteries (runs on AWS, src/scripts/aws_*.sh)
      |-- HO   leave one aorta out (train 2, test 1)    results/heldout/        fig10, fig12
      |-- L5   leave one artery out over all 5           results/generalization/ fig11, fig13
      |-- RZ   radius-normalized simulator               results/generalization/ fig14
      '-- zero-shot: E5-long tested on cerebral/pulmonary results/zeroshot/     fig15
```

Where to look first:

- **Results at a glance:** `figures/`. Numbered in the order above. Each `.png` has a `.pdf` twin.
- **Numbers behind the figures:** the `*_summary.txt` / `*_summary.csv` files in each `results/` subfolder.
- **The model and training loop:** `src/train_dqn.py`.
- **The environment (observation, actions, reward):** `src/simulator/vessel_env.py`.
- **The exact settings of every experiment:** `src/experiments.py`, plus `run_settings.json` in each run folder.

## Main results

All numbers are mean ± standard deviation over 3 training seeds, using the greedy
policy (no exploration) on fixed evaluation tasks.

| Experiment | What changes | Success rate |
|---|---|---|
| E0 | Baseline Double DQN, short starts (2–12 cm from the target) | 38.0 ± 12.6 % |
| E2 | + memory of the last displacement | 60.2 ± 8.9 % |
| E5 | + rescaled reward, oscillation penalty, centerline guidance | **98.1 ± 0.8 %** |
| E6 | E5 + D4 symmetry augmentation + curriculum | 88.9 ± 1.4 % |
| E5-long | E5 trained up to full routes (600k steps) | **92.8 ± 3.2 %** (full routes: 88.9 ± 8.7 %) |
| E5-long + anti-loop rule | hand-written rule, evaluation only | 100.0 ± 0.0 % |

- **Failure analysis.** The early agents rarely crashed. Instead, they got stuck
  in deterministic back-and-forth loops, which points to partial observability.
  Adding a memory feature and centerline guidance fixed most of these loops
  ([fig09](figures/fig09_failure_modes.png)).
- **Efficiency.** On the full routes that both agents solved, E5-long takes as
  many steps as a hand-coded centerline-following controller (median step ratio
  1.00, range 0.93–1.19).
- **Generalization.** On an unseen abdominal aorta (leave-one-artery-out), greedy
  success drops to 35–80 % depending on the aorta, or 72–99 % with the anti-loop
  rule ([fig10](figures/fig10_heldout_per_aorta.png),
  [fig12](figures/fig12_heldout_vs_distance.png)). Transfer to other anatomies
  without retraining (zero-shot, E5-long) is partial for the pulmonary tree
  (31 % greedy, 89 % with the anti-loop rule) and fails for the cerebral network
  (2 % greedy) ([fig15](figures/fig15_zero_shot.png)). Training on 4 of the 5
  arteries and testing on the 5th (L5) gives 10–58 % greedy success on the unseen
  artery, the cerebral network being the hardest
  ([fig11](figures/fig11_leave_one_out_seen_vs_unseen.png)).

The anti-loop rule is not learned. It is always reported separately from the greedy DQN.

| | |
|---|---|
| ![Ablation](figures/fig05_ablation_success.png) | ![Success vs distance](figures/fig07_success_vs_distance.png) |

## Repository structure

```
.
├── data/
│   ├── build_artery_maps.py      3D VMTK centerlines -> 2D map + branch graph
│   ├── raw/<id>/                 centerlines (.vtk/.vtp) and Slicer quantification table (.tsv)
│   └── processed/<id>/           artery_map.npz, artery_graph.json, preview, build report
├── src/
│   ├── simulator/                navigation environment (Gymnasium-style reset/step)
│   │   ├── vessel_env.py           VMRVesselEnv: observation, actions, reward
│   │   ├── geometry.py             per-branch masks, topology-aware collisions, geodesic distance
│   │   ├── centerline_controller.py  hand-coded reference controller (baseline)
│   │   ├── check_env.py            smoke test of the environment
│   │   └── validate_map.py         checks that every outlet is reachable along its centerline
│   ├── train_dqn.py              Double DQN: training, validation, final evaluation, held-out test
│   ├── experiments.py            definition of all experiments, parallel launcher, summary
│   ├── analysis/
│   │   ├── plot_ablation.py, plot_training_curves.py, plot_failure_modes.py   (step 4)
│   │   ├── analyze_long_routes.py, plot_long_routes.py                        (step 5)
│   │   └── summarize_heldout.py, eval_zero_shot.py, plot_generalization.py    (step 6)
│   └── scripts/                  AWS setup and launch scripts, background launcher
├── toy/                          Y-shaped toy vessel used for the milestone proof of concept
├── results/
│   ├── milestone_pilot/          first 3-artery run (milestone)
│   ├── ablation/E0..E6/seed*/    ablation study, 3 seeds each
│   ├── long_routes/              E5-long + its analysis (analysis/)
│   ├── centerline_baseline/      reference controller results
│   ├── heldout/HO-<id>/seed*/    leave one aorta out
│   ├── generalization/           L5-<id> (leave one of 5 arteries out) and RZ
│   └── zeroshot/                 E5-long checkpoints evaluated on 0050 and 0082
├── figures/                      figures used in the report and poster
└── requirements.txt
```

Each run folder holds `run_settings.json` (all options), `last.pt` (final weights),
`validation_history.csv`, `train_episodes.csv`, and `final_eval_tasks.csv` /
`final_eval_metrics.json`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.9 on CPU. The network is small and most of the
compute is spent in the simulator, so no GPU is needed.

## How to run

All commands below are run from `src/`.

```bash
# Check the simulator and the reference controller
python simulator/check_env.py ../data/processed/0028 ../data/processed/0029 ../data/processed/0030
python simulator/centerline_controller.py ../data/processed/0028 ../data/processed/0029 ../data/processed/0030

# Short training run (about 1 minute)
python train_dqn.py --train-models 0028 0029 --steps 3000 --out ../results/smoke_test

# Training on two arteries, testing on an unseen one
python train_dqn.py --train-models 0028 0029 --test-models 0030 --steps 300000 \
    --reward shaped --oscillation-penalty 0.1 --memory --guidance --antiloop --out ../results/my_run

# Ablation study E0-E6 (3 seeds each, resumable), then summary and figures
python experiments.py run --group main --workers 3
python experiments.py summarize
python analysis/plot_ablation.py
python analysis/plot_failure_modes.py

# Long-route experiment (E5-long) and its analysis
python experiments.py run --group long_routes --root ../results/long_routes --workers 3
python analysis/analyze_long_routes.py
python analysis/plot_long_routes.py

# Generalization (long: we ran these on AWS with src/scripts/aws_heldout.sh and aws_generalization.sh)
python experiments.py run --group heldout --root ../results/heldout
python experiments.py run --group generalization --root ../results/generalization
python analysis/summarize_heldout.py --root ../results/heldout
python analysis/summarize_heldout.py --root ../results/generalization
python analysis/eval_zero_shot.py run --out ../results/zeroshot --rz-root ../results/generalization
python analysis/eval_zero_shot.py summarize --out ../results/zeroshot --rz-root ../results/generalization
python analysis/plot_generalization.py
```

The data folder is found automatically, and `python experiments.py run --dry-run`
prints the exact training commands. To rebuild an artery map from the raw
centerlines (requires `vtk`), run from `data/`:

```bash
python build_artery_maps.py raw/0028/centerlines.vtk raw/0028/quantification.tsv --out processed/0028
```

The toy environment runs from `toy/`: `python random_agent.py` and `python toy_dqn.py`.

## Method

**Environment** (`src/simulator/`). The robot is a point that moves at constant
speed in the 2D projected map. A move is rejected, and counted as a wall contact,
if it leaves the current branch or jumps between two vessels that only cross in
the 2D projection. Branch changes are allowed only at real graph junctions.

- **Actions:** 8 discrete propulsion headings (N, NE, …, NW).
- **Observation:** 11 base features: the relative target position (dx, dy), the
  distance to the target, and 8 lidar-like distances to the wall. Two options
  can be added:
  - memory (+2): the last displacement;
  - centerline guidance (+4): the direction to a lookahead point on the planned
    path, the geodesic distance to the target, and the local vessel radius.
- **Reward:** progress along the geodesic (graph) distance to the target, a
  per-step time penalty, a wall-contact penalty, and a goal bonus. The `shaped`
  preset adds a best-progress bonus and rebalances the penalties.

**Agent** (`src/train_dqn.py`). The agent is a Double DQN. The network is an MLP
(n_features → 128 → 128 → 8) with ReLU activations and He initialization. It is
trained with the Huber loss and Adam, using experience replay (200k transitions),
a soft-updated target network (τ = 0.005) and linear ε-greedy decay. Episodes cut
by the time limit keep bootstrapping. Every ablation factor is a command-line
flag (see the module docstring).

**Evaluation protocol.** Validation runs on fixed tasks from the training
arteries and is used only to select `best.pt`. Experiments are compared on a
separate final evaluation of `last.pt`, with different start distances.
Generalization is measured with `--test-models` on arteries never used in
training.

## Data and units

Five VMR models are used: three abdominal aortas (0028, 0029 and 0030, used for
training), one cerebral network (0050) and one pulmonary tree (0082). The latter
two are used for the generalization tests (step 6).

**Units:** the VMR models are in centimetres. Variables, options and file keys
end in `_mm` for historical reasons, but every such length is in **cm**. For
example, the default step of 0.2 is 2 mm, and the map resolution is 1 mm per
pixel.

## Limitations

- The topology of artery 0030 was inferred from the centerline paths, because
  its quantification table only partly matched. It should be checked visually
  against the 3D model.
- The simulator is deliberately simple: 2D, constant speed, no blood flow, and
  no magnetic actuation dynamics.
- Only `last.pt` is kept for each run. `best.pt` files and training logs were left
  out to keep the repository small.
- With 3 seeds, differences smaller than about two standard deviations are not
  conclusive.

## Team

- **Mathilde Esteves:** built the VMR data pipeline (2D maps and branch graph),
  added the ablation options to the DQN, ran the ablation study and the
  generalization experiments on AWS.
- **Chloé Cholet:** built the simulator and the Double DQN, ran the toy proof of
  concept and the long-route experiments, and wrote the anti-loop analysis.
