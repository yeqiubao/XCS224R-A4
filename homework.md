# XCS224R Assignment 4

## Part 1 — Goal-conditioned RL & HER

### 1(c) Analyzing HER for bit flipping — **3.5 pts (Written)**

TensorBoard screenshots must show **both** `eval/success_rate` and `eval/total_reward` on the same image. Run **no_hindsight** vs **final** for each row (from `src/` or as in A4):

```bash
# (i) 6 bits, 250 epochs
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=6 --num_epochs=250 --her_type no_hindsight
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=6 --num_epochs=250 --her_type final

# (ii) 15 bits, 500 epochs
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type no_hindsight
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type final

# (iii) 25 bits, 1000 epochs
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=25 --num_epochs=1000 --her_type no_hindsight
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=25 --num_epochs=1000 --her_type final
```

**Deliver:** Screenshots for (i)–(iii). **Explain** why you expect the methods to behave as observed when the number of bits changes.

Embedded plots (generated training curves: total reward and success rate per epoch; same metrics as TensorBoard `eval_metrics`). Paths: `src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/...`.

#### (i) 6 bits, 250 epochs

<table>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:6/HER_type:no_hindsight/seed:42/total_reward_success_rate.png" alt="6 bits — no_hindsight" width="100%"/>
<p align="center"><em>no_hindsight</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:6/HER_type:final/seed:42/total_reward_success_rate.png" alt="6 bits — HER final" width="100%"/>
<p align="center"><em>HER final</em></p>
</td>
</tr>
</table>

#### (ii) 15 bits, 500 epochs

<table>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:no_hindsight/seed:42/total_reward_success_rate.png" alt="15 bits — no_hindsight" width="100%"/>
<p align="center"><em>no_hindsight</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:final/seed:42/total_reward_success_rate.png" alt="15 bits — HER final" width="100%"/>
<p align="center"><em>HER final</em></p>
</td>
</tr>
</table>

#### (iii) 25 bits, 1000 epochs

<table>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:25/HER_type:no_hindsight/seed:42/total_reward_success_rate.png" alt="25 bits — no_hindsight" width="100%"/>
<p align="center"><em>no_hindsight</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:25/HER_type:final/seed:42/total_reward_success_rate.png" alt="25 bits — HER final" width="100%"/>
<p align="center"><em>HER final</em></p>
</td>
</tr>
</table>

#### **HER `final`** is better than **`no_hindsight`**

The bit-flip task has **sparse** rewards: you get **0** only when the state matches the commanded goal, and **−1** on every other step. With **`no_hindsight`**, the replay buffer is almost entirely transitions where the **true** episode goal was **not** achieved, so the critic sees little **positive** signal about how actions change the state toward **that** goal. Learning is slow and unstable until the policy happens to solve the task often enough.

**HER `final`** adds extra transitions where the goal is **relabelled** to the **final state actually reached** in the episode. Along that trajectory, the **last** step (and often earlier steps under the new goal) becomes **successful** under the relabelled objective, so the buffer contains many tuples where the Q-target reflects **“this action moved me closer to a goal I did reach.”** The network therefore trains on a **much denser** set of meaningful (state, goal) pairs—not only the original rare successes—and learns a more useful goal-conditioned value function. That improves **sample efficiency** and **success rate**, especially as **`n`** grows: the chance of randomly matching the **true** goal shrinks **exponentially** with more bits (order **2^n** possible goals), so **`no_hindsight`** can get almost no useful data for a long time, while **`final`** still harvests learning signal from **every** episode by pretending the achieved end state was the intended goal.

---

### 1(d) HER vs baseline — **1.5 pts (Written)**

**15 bits, 500 epochs:** compare **no_hindsight**, **final**, **random**, **future**.

```bash
# reuse 1(c)(ii) for no_hindsight + final, or run all four:
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type no_hindsight
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type final
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type random
python -m goal_conditioned_rl.main --env=bit_flip --num_bits=15 --num_epochs=500 --her_type future
```

**Deliver:** Your findings and **justification** for how the different relabeling strategies perform.

Embedded plots (`total_reward_success_rate.png`, **15 bits**, `seed:42`): `src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/...`

<table>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:no_hindsight/seed:42/total_reward_success_rate.png" alt="15 bits — no_hindsight" width="100%"/>
<p align="center"><em>no_hindsight</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:final/seed:42/total_reward_success_rate.png" alt="15 bits — HER final" width="100%"/>
<p align="center"><em>HER final</em></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:random/seed:42/total_reward_success_rate.png" alt="15 bits — HER random" width="100%"/>
<p align="center"><em>HER random</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/bit_flip/num_bits:15/HER_type:future/seed:42/total_reward_success_rate.png" alt="15 bits — HER future" width="100%"/>
<p align="center"><em>HER future</em></p>
</td>
</tr>
</table>


**`no_hindsight`** is the **slowest** and **worst**. And the other three are very close and **`future`** > **`final`** > **`random*`*. 

**`future`** is slightly better because **`future`** uses multiple random future goals per transition, increasing diversity while staying **on‑manifold**. And **random** is worse because the chosen state may be **earlier** or **off the forward direction** of the prefix, so some relabelled pairs are **noisier** or **less tightly coupled** to the action sequence than **`final`** / **`future`**

---

### 1(e) Sawyer reach — **3 pts (Written)**

```bash
python -m goal_conditioned_rl.main --env=sawyer_reach --num_epochs=1000 --her_type no_hindsight
python -m goal_conditioned_rl.main --env=sawyer_reach --num_epochs=1000 --her_type final
```

#### (i) — **1.5 pts (Written)** — eval metrics (both curves)

TensorBoard-style training plots below (**total reward** and **success rate** per epoch; same as `eval_metrics` in TensorBoard). Paths: `src/submission/goal_conditioned_rl/logs/gcrl/sawyer_reach/...`, `seed:42`.

<table>
<tr>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/sawyer_reach/HER_type:no_hindsight/seed:42/total_reward_success_rate.png" alt="Sawyer — no_hindsight" width="100%"/>
<p align="center"><em>no_hindsight</em></p>
</td>
<td width="50%" valign="top">
<img src="src/submission/goal_conditioned_rl/logs/gcrl/sawyer_reach/HER_type:final/seed:42/total_reward_success_rate.png" alt="Sawyer — HER final" width="100%"/>
<p align="center"><em>HER final</em></p>
</td>
</tr>
</table>

#### (ii) — **1.5 pts (Written)** — discussion

**`no_hindsight`** and **`HER final`** both **improve** over training, and the **delta** between them is **smaller** than on **15-bit** bit-flip because the environment already gives **smooth, informative feedback** every step (negative Euclidean distance betwen the robot ar and the goal state). The **dense** reward means the critic can learn useful values even when the arm has **not** reached the goal yet—each step is labeled “better or worse” toward the target.

In **bit-flip**, reward is **sparse** (−1 until exact match, then 0). Failed rollouts contribute **almost no** positive signal for the **true** goal, so **`no_hindsight`** starves. **HER** fixes that by **relabeling** failures into successes for **other** goals. In **Sawyer**, reward is **dense** (distance), so **every** transition under the original goal already carries **directional** information. Hindsight is **not** the only way to get learning signal.

**What HER `final` still adds on Sawyer.** Relabelled transitions train **\(Q(s,a,g)\)** for many **alternative** goals \(g\) along the **same** physical trajectories (e.g. “pretend we meant to reach where we ended up”). That **multi-task** data can **regularize** the representation, **increase** coverage of the \((\text{state}, \text{goal})\) space, and sometimes **speed up** convergence or **raise** sample efficiency versus **`no_hindsight`**, but the effect is often **incremental** rather than a **sharp** separation—because the baseline already learns from dense rewards.

---

## Part 2 — Meta-RL

### 2(a) Grid world with buses — **4 pts (Written)**

**(i)** What returns are achieved by only using move actions to reach the goal (no buses)?  
4 steps, so (-0.3) * 3 + 1 = 0.1

**(ii)** If bus destinations (problem ID μ) were known, what is the **optimal** exploitation return in one exploitation episode? Describe a policy that achieves it.  

2 steps, move to the target bus and then take the bus, (-0.3) + 1 = 0.7

**(iii)** Describe an **exploration** policy that discovers all bus destinations in the **fewest** timesteps.  

2 steps, all the way to the right to reach the **map icon**

**(iv)** Given (ii) and (iii), what is the **optimal exploitation return** achievable by a meta-RL agent?

directly go to one of the bus and take the bus

---

### 2(b) RL2 — **3 pts (Written)**

```bash
python -m meta_rl.scripts.rl2 rl2 -b environment=\"map\"
```

#### (i) — **1.5 pts** — `reward/test` (TensorBoard / episode axis)

`reward/test` is the **mean return over 100 meta-test episodes** at each eval (every 2000 meta-training trials). Plot from `tensorboard/episode` logs (`experiments/rl2/reward_test_plot.png`; regenerate with `plot_reward_test.py` if needed).

<img src="src/submission/meta_rl/experiments/rl2/reward_test_plot.png" alt="RL2 reward/test" width="85%"/>

**Average meta-testing exploitation return after training (1 decimal):** **0.4**  
*(Final logged eval in this run: mean test return ≈ 0.379 at meta-trial 46 000; re-run training to 50 000 trials if you need a longer curve.)*

#### (ii) — **1.5 pts** — videos (`experiments/rl2/visualize/36000/`)

**Exploration** In the GIFs, the **Instructions** line stays at the **sentinel** **`[0 0]`**. The agent usually moves toward the map and reveal the bus and goal relation. But there are some random steps like keeping moving to the right when the agent is still on the map tile.

**Exploitation** After the **reset**, the policy tends to **move toward a bus** and **ride** toward corners, trying to reach the **green** goal. Behavior is **not** always minimal: some rollouts **revisit the map**, take a **suboptimal** bus, or use **extra steps** before reaching any corner.

**Does RL2 hit the optimal exploitation return?** From **2(a)(ii)**, the **optimal** single exploitation return in this idealized accounting is **0.4** (two −0.3 steps plus **+1** at the goal). The **mean** `reward/test` at late training in this run is about **0.38** (e.g. **≈0.379** at trial 46 000 in the logged curve), i.e. **below 0.7**. So **on average RL2 does not match the optimum**; it still pays **too much** step penalty or **misses** the goal on some of the 100 test episodes. That matches the videos: **sometimes** near **optimal** paths, often **slightly longer** or **messier** trajectories.

---

### 2(e) DREAM — written parts only — **3 pts (Written)**

```bash
python -m meta_rl.scripts.dream dream -b environment=\"map\"
```

**(i)** Submit the **`reward/test`** plot from **`tensorboard/step`** (not `tensorboard/episode`), under `experiments/dream`. Regenerate with `plot_dream_rewards.py` if needed.

<img src="src/submission/meta_rl/experiments/dream/dream_rewards_plot.png" alt="DREAM reward/test vs steps" width="85%"/>

**Average meta-testing return after training (1 decimal):** **0.7**  

**(ii)** **Does DREAM reach optimal returns?** In this run, **mean `reward/test` achieve the best single-episode return** described in **2(a)(ii)** (**0.7** from one **−0.3** step plus **+1** when the bus drops you on the instructed corner in **two** environment steps).

**Do results match what you expect from DREAM?** **Yes.** DREAM **separates** roles: an **exploration** policy interacts with the task without instruction rewards, and an **exploitation** policy conditions on that trajectory (and learned reward labels) to follow the **given** goal. That matches the design goal: **discover** dynamics and bus structure on the first episode, then **reuse** that information on the instruction episode. Strong **`reward/test`** is therefore **plausible**—the learner is **not** forced to infer everything from a single recurrent hidden state the way RL² is, so it can more reliably execute **short** bus-and-goal paths when the exploration episode is informative.

---

### 2(f) DREAM behavior — **2 pts (Written)**

**Exploration.** it always(at least in all exploration gif under 28000/) moves to the **map** tile (which reveals the **env / bus routing id** in this **map** setting) and **touches bus stops**, so the recorded trajectory encodes **where buses are** and **how they connect** to corners. 

**Exploitation.** always(at least in all exploration gif under 28000/) **heads to a bus stop** and uses **`ride_bus`** to **teleport** toward a **corner**, then stops when the **instruction** corner is reached. 
