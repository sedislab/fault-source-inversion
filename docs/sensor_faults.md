# Sensor faults

Sensor faults were in the catalogue (`fsi/sim/faults.py`, seven `SENSOR_*` kinds) and had a pure-numpy realization
(`fsi/sim/inject.py::corrupt_signal`) from the beginning, but no real corpus contained one. `franka_v6` and
`anymal_v4` carry exactly four kinds (`torque_loss`, `friction`, `jammed`, `speed_limit`), all at actuator nodes.
This document is what changed and why the design is the way it is.

## The thing that makes a sensor fault hard to do honestly

A sensor fault is not a corruption of the recorded file. **The controller reads the same sensor the diagnosis
system reads.** A biased encoder makes the servo drive the joint to the wrong place, and that error propagates
through the body exactly as an actuator fault does.

Injecting it only into the recorded array produces a fault whose propagation operator column is the identity: all
the residual energy sits on the faulted node, nothing else moves, and every localizer scores ~1.0 by naming the
loudest node. That is not a benchmark, it is a lookup. It would also be scored as *easy* by `hard_top1` (which
restricts to episodes where the loudest candidate is not the source), so the number would look honest while
measuring nothing.

So the corpora carry **both** families the FDI literature separates, and report them separately:

| family | mechanism | propagates? | what it tests |
|---|---|---|---|
| **in-loop** (joint encoder) | the corrupted reading enters the control law | yes | can a method tell the *cause* (the encoder) from the *victim* (the actuator that reacted)? |
| **observation-layer** (IMU, foot contact) | the reading is corrupted, physics is untouched | no | can a method accept that the loudest node sometimes *is* the source, instead of always inverting? |

Pooling them into one accuracy gives a number that moves when the fault mix changes rather than when a method
improves, so `fsi/metrics/localization.py::per_family` splits every table by family and
`fsi/eval/runner.py` carries the split through to the CSV.

## How the in-loop fault is realized, per robot

The two robots need different mechanisms because their actuators are different objects.

**Franka: target shift, exact for a PD servo.** Franka's actuators are `ImplicitActuator`: PhysX computes
`tau = kp(q_des - q_true) + kd(qd_des - qd_true)` internally, so there is no `compute()` to hook. But a
measurement error enters that expression in the same place as a target shift. The servo believes
`q_meas = q_true + delta` and drives `q_meas -> q_des`, i.e. `q_true -> q_des - delta`. Commanding
`target' = target - delta` is therefore an *exact* realization, not an approximation.

`joint_pos_target = 0.5 * action + default_q` was measured on the running container rather than assumed
(`scripts/isaac/probes/probe_sensor.py`): scale 0.5 on all seven joints, standard deviation 0 across environments. The
generator re-measures it per task and refuses to run if the map is degenerate.

Probe result, 0.15 rad bias at J4, 32 envs, `Isaac-Reach-Franka-v0`:

```
mean dq per joint     [ 0.000 -0.012 -0.001 -0.077  0.001  0.000 -0.000]   source J4
mean |dtau| per joint [ 0.298  1.283  0.414  6.149  0.111  0.287  0.011]   every other joint responds
scale-free local effect ratio (source / median joint)   16.5x
FREEZE sev 0.5 -> mean |dq| 0.094 at the source; sev 1.0 -> 0.617      (severity is a real axis)
```

**ANYmal: the argument is the lie.** ANYmal-C's ANYdrive is an *explicit* `ActuatorNetLSTM` whose
`compute(control_action, joint_pos, joint_vel)` runs in Python with the measured joint state as arguments, so the
corrupted encoder goes straight in as an argument and the network computes a torque from it. This is the same
hook `gen_anymal_v2.py` already uses for torque faults, the one mechanism on that robot that was measured to
bind (60.6% torque change on 96.9% of episodes, versus 4.0%/43.8% for PhysX's effort limit).

Because the ANYdrive packages motor and encoder in **one physical unit**, the ANYmal encoder fault is labelled at
the joint's own node: a different *kind* at the same node, which is what the hardware looks like. Franka's
encoders are separable, so they get their own nodes.

## Graphs

`fsi/graph/embodiments.py::franka_sensor_graph`: 14 nodes, 3 channels:

```
0-6    J1..J7  ACTUATOR  (applied_torque, target - measured_pos, measured_vel * applied_torque)
7-13   E1..E7  SENSOR    (measured_pos, measured_vel, measured_acc)
```

The split is what makes a sensor fault localizable at all. Keeping `(pos, vel, torque)` on one node per joint, as
`franka_joint_graph` does, means a corrupted encoder and a weak actuator move the *same node's* channels; the
label would not be a function of the graph, and no method could be asked to tell them apart. Split, each carries
the evidence that identifies it: an actuator fault fails to track (the tracking error at `Jj` grows while the
commanded torque saturates); an encoder fault makes the servo track a lie (`Ej` jumps, and the controller's
response drives the joint the wrong way, so `Jj` becomes its **victim**).

`fsi/graph/embodiments.py::anymal_sensor_graph`: the same 18 nodes and the same order as `anymal_sim_graph`, so
ids and labels carry over, but with the channel assignment fixed and widened to 4:

```
0      base   BODY      (lin_vel_x, lin_vel_y, lin_vel_z, height)     state estimate
1      imu    SENSOR    (proj_grav_x, proj_grav_y, ang_vel_x, ang_vel_y)
2-13   joints ACTUATOR  (joint_pos, joint_vel, applied_torque, target - joint_pos)
14-17  feet   SENSOR    (|F|, contact, F_z, |F_xy|)
```

`anymal_sim_graph` gave the base node `(proj_grav_z, ang_vel_x, ang_vel_y)` and the imu node
`(proj_grav_x, proj_grav_y, ang_vel_z)`, an arbitrary split of **one physical IMU across two nodes**, which makes
an IMU fault unattributable: corrupting the imu node alone is physically incoherent (a biased gyro biases every
axis it measures) and corrupting both breaks the single-source label. Here the imu node owns the IMU and the base
node carries the state estimator's own output, which on a real quadruped is a distinct signal fused from leg
kinematics. The foot nodes gain their contact flag and force components, which were previously left as zeros, and a
contact-sensor fault is invisible in the force norm alone once the foot is off the ground.

Consequence for ANYmal: the candidate set goes from **12 of 18** to **17 of 18**, and the published chance level
from 1/12 = 0.083 to 1/17 = 0.059. `eval_embodiment.py` derives the candidate set from the training labels, so
this happens automatically and is not something a reader has to trust.

## Catalogue

| node | kinds | severity axis |
|---|---|---|
| Franka `Jj` | `torque_loss`, `friction`, `jammed`, `speed_limit` | retained fraction of measured demand, 0.30–0.90 |
| Franka `Ej` | `enc_bias`, `enc_drift`, `enc_freeze`, `enc_noise`, `enc_scale`, `enc_dropout` | multiples of the joint's own healthy position spread (bias/drift/noise) or a fraction (freeze/scale/dropout) |
| ANYmal joints | the four actuator kinds + `enc_bias`, `enc_freeze`, `enc_noise` | as above |
| ANYmal `imu` | `imu_bias`, `imu_drift`, `imu_noise`, `imu_freeze` | multiples of the IMU channels' healthy spread |
| ANYmal feet | `contact_dropout`, `contact_stuck`, `contact_bias` | miss probability / latch fraction / multiples of force spread |

Severities are in units the robot measures for itself, calibrated by a healthy rollout at generation time
(`SIGMA`, `QSIG`, `IMUSIG`, `FSIG`), not in absolute radians or newtons. Otherwise the same nominal severity is
a 12-sigma event at one joint and a 1-sigma event at another, which is exactly the failure the earlier corpora
were caught making.

`enc_drift` integrates the onset schedule over time rather than scaling with it, so an abrupt-onset drift is not
silently identical to a bias. The differentiated encoder reading is low-passed (alpha 0.3, applied identically on
healthy and faulted rollouts) because a step in the reading differentiates to `delta/dt`, a ~60x spike at the
env timestep that would otherwise make the fault trivially loud for the wrong reason.

## What the gate actually measured, and what it threw out

ANYmal, 128 envs, mid severity, source at `LH_HFE` / `imu` / `LH_FOOT`. `loudest!=source` is the cause-victim
gap per kind: **high is the point**, not a defect.

| kind | family | effect ratio | above median | source σ | loudest ≠ source |
|---|---|---|---|---|---|
| torque_loss | actuator | 1.84× | 0.941 | 0.71 | 0.617 |
| friction | actuator | 1.94× | 0.945 | 0.75 | 0.582 |
| jammed | actuator | 1.92× | 0.926 | 0.76 | 0.625 |
| speed_limit | actuator | 1.90× | 0.973 | 2.07 | 0.566 |
| **enc_bias** | encoder | 1.66× | 0.973 | 1.62 | **0.852** |
| enc_noise | encoder | 23.9× | 1.000 | 23.8 | 0.000 |
| imu_bias / drift / noise / freeze | imu | 6.2–51× | 0.99–1.00 | 0.9–7.3 | 0.00–0.27 |
| contact_dropout / stuck / bias | foot | 4.5–28× | 0.91–1.00 | 0.53–3.9 | 0.01–0.40 |

Franka, `Isaac-Reach-Franka-v0`, source at J4/E4: `torque_loss` 4.09×, `jammed` 4.07×, `speed_limit` 2.29×,
`enc_bias` 8.57× (gap 0.816), `enc_drift` 5.47× (0.879), `enc_freeze` 2.05× (0.789), `enc_noise` 64.5× (0.992),
`enc_scale` 5.29×, `enc_dropout` 9.34×.

Two kinds were **excluded** because the gate said their labels are not recoverable, and both exclusions are
reported rather than quietly dropped:

* **ANYmal `enc_freeze`.** Raising the severity floor from 0.35 to 0.75 moved it only from 1.33×/0.750 to
  1.43×/0.797, so the shortfall is structural rather than sub-MDF: a frozen ANYdrive encoder propagates so
  strongly (loudest ≠ source on 0.836 of episodes, the highest in the catalogue) that the source never stands out
  against the victims it creates. It stays in the Franka catalogue, where it gates at 2.05×.
* **Franka `friction`.** 1.14× with the source at 0.28 σ and the loudest node *never* the source (1.000), even
  after rescaling the injection from a fixed +8.0 coefficient to `0.9·w·demand_tau`, the formulation that binds
  on ANYmal. On the split graph the actuator node carries (torque, tracking error, power) while position lives on
  the encoder node, so a friction fault's evidence lands on a *different candidate node*. It stays in the
  actuator-only corpora, where the joint node carries position.

Excluding a structurally non-isolable fault and saying so is long-standing practice: Tennessee Eastman faults 3,
9 and 15 are routinely dropped and papers report 18 classes instead of 22.

## Sampling: the node is drawn first

Round-robin over *kinds* (the obvious way to write this loop, and how the first version was written)
puts the four IMU kinds all on the single IMU node. With 13 kinds that one node collects 4/13 ≈ **31%** of every
fault episode against a 1/17 = 5.9% chance level. Worse, node 1 is the lowest-indexed candidate, which is exactly
the node `zz_constant` names every time: the reference floor that makes a margin readable as a margin would have
read ≈ 0.31, above most real methods.

Both generators therefore draw the **node** uniformly over the candidates and *then* the kind from that node's
family. Verified on the shipped ANYmal corpus: per-node share 0.054–0.069 against a uniform 0.059, with the IMU
at 0.062. Mixing kinds within a batch is safe because every mechanism is already masked per environment.

## Known limitation

The Franka sensor corpus is generated on `Isaac-Reach-Franka-v0` only. A three-task run stalls indefinitely
during creation of the *second* environment (`FrankaCubeLiftEnvCfg`) inside the same process. This is the same
second-env-in-one-process hang that `scripts/isaac/probes/probe_sensor.py` hits when it builds Franka and then ANYmal.
The actuator-only corpora already carry the three-task, held-out-task result; reproducing it here needs one
process per task.

## The generation-time gate

Both generators refuse to write a corpus that would be unlearnable, using the same criterion `gen_anymal_v2.py`
introduced: the **realized local effect ratio**, scale-free, over all channels: does the source node deviate more
than a typical node? A signed torque "drop" is the wrong test (Coulomb friction makes torque *rise*, and a
velocity fault shows up in the velocity channel at all). The gate is `median ratio >= 1.5` and `>= 0.9` of
episodes above the median node, per kind, and it aborts before generating rather than after.

The gate also prints, per kind, the fraction of episodes where the loudest node is *not* the source, that is, the
cause-victim gap, per kind, before any model is trained. That number is what decides whether a family belongs in
the hard-episode metric or is honestly reported as easy.

## Operator

The unit-fault sweep now covers **every candidate node**, with the canonical kind for that node's family
(`torque_loss` at an actuator, `enc_bias` at a Franka encoder, `imu_bias` at the IMU, `contact_bias` at a foot),
each against a matched healthy twin started from the same post-reset state.

`scripts/build_embodiment.py` previously built columns only from episodes with
`fault_type == "torque_loss"`. Left alone, every sensor column would have stayed **zero**, and a zero column has
no fingerprint, so `fsi/models/rbc.py` marks the node dead and no method can ever name it. The filter is now on
the node, with an assertion that a node's sweep episodes all share one kind (one column cannot mean two things).
