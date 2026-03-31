# Conditioned RL summary

How goal-conditioned RL is wired in `src/submission/goal_conditioned_rl`, from `main.py` through the optimizer.

## 1. Entry point (`main.py`)

- You choose an **environment**: `bit_flip` (`BitFlipEnv`) or `sawyer_reach` (Meta-World reach wrapped by `SawyerActionDiscretize`).
- **`input_dim = 2 × observation size`**: the Q-network always sees **observation concatenated with the goal** (the same layout as in `run_episode.py`).
- **`action_dim`** is the number of discrete actions (one per bit for bit-flip, or four for Sawyer).
- **`env_reward_function`** is used for **HER relabeling** when using `FINAL` / `FUTURE` / `RANDOM`. It is not what `env.step` returns during rollouts; step rewards come from the environment.
- A TensorBoard `SummaryWriter` is created; `train()` receives it plus `HERType` from `--her_type`.

**Goal-conditioned** here means: a **fixed goal per episode**, stored in each transition, and **included in the network input vector**.

## 2. High-level loop (`trainer.py` → `train`)

Training is **epoch-based**. Each epoch:

1. **Collect data** — run **`num_episodes`** rollouts with the **current** Q-network (`model`).
2. **Fill the replay buffer** — transitions go through **`update_replay_buffer`** (optionally augmented with HER).
3. **Optimize** — run **`opt_steps`** gradient steps; each step samples a batch from the buffer and updates **`model`**.
4. **Sync target network** — copy **`model` → `target_model`** (full `load_state_dict`), then repeat.

So: rollouts follow the **current** greedy policy, while learning is **off-policy** from a replay buffer, with a **target network** refreshed once per epoch.

## 3. Rollouts (`run_episode.py`)

Until `steps_per_episode` steps or `done`:

- Form **`[state || goal_state]`**, run **`q_net`**, choose **argmax** over Q-values (greedy; no ε-greedy in this module).
- Call **`env.step(action)`** to get `next_state`, `reward`, `done`, `info`.
- Append **`(state, action, reward, next_state, goal_state)`** so the buffer and HER know which goal conditioned the transition.
- Accumulate **return** and set **`succeeded`** from **`info["successful_this_state"]`**.

`env.reset()` returns **`(state, goal)`**; the goal is **constant for that episode** in this setup.

## 4. Replay buffer encoding (`trainer.py` + `replay_buffer.py`)

Stored transitions use **concatenated** inputs, not separate state and goal tensors:

- State feature row: `np.append(state, goal)`
- Next-state feature row: `np.append(next_state, goal)`

So training sees the same **`input_dim`** as at rollout time: goal is part of the feature vector.

## 5. Hindsight Experience Replay (`update_replay_buffer`)

- **Always**: each real transition is added as above.
- **HER** (`FINAL`, `FUTURE`, `RANDOM`): relabel goals using **`env_reward_function`** and append **extra** transitions so trajectories that failed the original goal still provide useful signal for **other** goals. With **`no_hindsight`**, only the original transitions are added (HER branches are no-ops until implemented).

## 6. Learning update (DQN-style in `train`)

Each optimization step:

- Sample **`state, action, reward, next_state`** (states already include the goal).
- Compute **max over actions** of **`target_model(next_state)`** (detached).
- **Target**: `reward + γ * max_a' Q_target(next, a')`, **clipped** to **`[-1/(1-γ), 0]`** for this assignment’s reward structure.
- **Prediction**: **Q_model(state, a_taken)** using a one-hot mask on the stored discrete action.
- **Loss**: MSE; **Adam** updates **`model`**.

This is **DQN with a target network**; the target is **fully copied** from the policy net each epoch (not soft update).

## 7. Logging and plots

- On **`log_interval`**: print and TensorBoard scalars for **total reward** (sum over episodes in the epoch), **success rate**, and **mean TD loss**.
- After training: **`total_reward_success_rate.png`** is saved under the TensorBoard log directory.

## Summary

Each epoch: **goal-conditioned greedy rollouts** → (optional **HER**) **replay buffer** → **clipped DQN** steps vs a **target net** reset from the policy net each epoch, with TensorBoard metrics and a final reward/success plot.
