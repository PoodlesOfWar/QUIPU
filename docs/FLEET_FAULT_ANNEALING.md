# Fleet fault annealing: robots and AGVs across Stockopoly, Supply Chain Brain and Perceptopoly

v0.73.0. QUIPU is the interchange between the fleet's external daemons (the apps
and the robots they drive) and its internal ones (the Entirety's loops). This
page is the contract the other repositories implement against.

```
 Stockopoly ──meta.robot (telemetry, slot, raw window)──┐
 Supply Chain Brain ──meta.robot (plan for the slot)────┼─► POST /observe ─► agv_association
 Perceptopoly / TheSeuScape ──meta.robot + meta.frame───┘                     (one row per interaction)
                                                                                    │
                                     qpsi.interaction_spectra (spectra, coherence)  │
                                                                                    ▼
 POST /faults/feedback (confirm / refute) ───────────────────────────────► fault_annealing
                                                  diagnose → self-anneal → test → record
                                                                                    │
 POST /relational stockopoly.slot_plan/1 ─────────────────────────────────► slot_twin (D-1)
 POST /relational stockopoly.slot_actual/1                    t-1 score · t0 health · t+1 forecast
                                                                                    │
                                                 held hub.body_directive (a human authorises)
                                                 GET /twin/history ─► TheSeuScape (Sveedly, World 3)
```

## 1. What each source sends

Every source keeps posting `POST /observe {source, text, meta}` as it does now,
and adds `meta.robot` when the interaction involves a robot or AGV. Unknown
fields are dropped, and so are numbers that are not finite. A malformed
`meta.robot` is ignored and the observation still lands.

| field | type | sent by | meaning |
|---|---|---|---|
| `robot_id` | id (required) | all three | `^[A-Za-z0-9:._-]{1,64}$` |
| `task_id`, `slot_id` | id | all three | posts sharing a `task_id` (else `slot_id`) join into one interaction |
| `robot_kind` | `agv` `amr` `arm` `humanoid` `other` | Stockopoly | |
| `cycle_s` | number | Stockopoly | the cycle the robot actually took |
| `slot_e`, `slot_n` | number (m, ENU) | Stockopoly | where the slot is |
| `pos_err_m` | number | Stockopoly | the robot's own position error, used when no frame arrives |
| `battery` | 0..1 | Stockopoly | |
| `motor_current_a`, `temp_c` | number | Stockopoly | |
| `samples` | `{channel, fs_hz, values[8..1024]}` | Stockopoly | a raw window; `channel` ∈ vibration, motor_current, acoustic, temperature, other |
| `planned_cycle_s`, `demand_rate` | number | Supply Chain Brain | the plan for that slot (demand in units/h) |
| `at` | epoch s | any | when it happened (up to 30 days back for backfill; otherwise now) |

Perceptopoly adds the robot's position the way it already posts frames:
`meta.frame.enu_e` / `enu_n` next to `meta.robot.robot_id`.

Example (Stockopoly):

```json
{"source": "stockopoly", "text": "agv-7 picked task t41 at slot A-12",
 "meta": {"robot": {"robot_id": "agv-7", "robot_kind": "agv", "task_id": "t41", "slot_id": "A-12",
                    "cycle_s": 43.1, "slot_e": 10.0, "slot_n": 4.0, "battery": 0.71,
                    "motor_current_a": 3.2, "temp_c": 38.5,
                    "samples": {"channel": "vibration", "fs_hz": 200, "values": [0.01, 0.12, ...]}}}}
```

An interaction row is written when all three sources have posted for the same
task, or when its 120 s window closes with whatever arrived. It carries
`cycle_delta_s` (actual minus planned) and `pos_mismatch_m` (the distance from
where Perceptopoly saw the robot to the slot, or Stockopoly's `pos_err_m`).

## 2. Three series, three spectrograms

| series | from | read as |
|---|---|---|
| (a) interaction | `cycle_delta_s`, `pos_mismatch_m` per row | throughput against plan, localisation drift, periodicity of the mismatch |
| (b) raw windows | `samples` | high-band vibration energy (wear), motor-current harmonics (drive), RMS against the robot's own baseline |
| (c) inventory residual | SCB's plan through `world_model.transition_step` at the planned and actual cycle | `evaluate_prediction`'s flux z-score: negative means the robot is moving less than SCB planned |

Cross terms corroborate a fault: (b) against (a) and (c) by correlation, and
(a)'s position mismatch against (c) by Welch coherence. (a)'s cycle mismatch is
not compared with (c), because both are functions of the cycle time. A
corroborated fault costs up to 25 % more health. The spectral maths is
`src/quipu/qpsi/interaction_spectra.py`. It runs on the standard library alone,
uses numpy's FFT when present, and the two are tested to agree.

## 3. Diagnose, self-anneal, test, record

- **Rules.** The rules (`fault_annealing.DEFAULT_RULES`, or an operator file
  `QUIPU_FAULT_RULES`) map readings to the fault classes wear, drive,
  localisation, throughput, battery, thermal and silence. Each class belongs to
  a Holonic Specialty (`SPECIALIST_FOR`). Every fired fault is tagged with the
  specialty that resonates with it now (`mesh_slm.select_resonant_specialist`).
- **Feedback.** `POST /faults/feedback {source, robot_id, fault, confirmed, at?, note?}`
  confirms or refutes a fault. `fault` is a class or a rule id. These labels
  are what every back-test scores against.
- **Self-annealing.** Each robot's thresholds move toward firing more where
  faults were missed and less where alarms were refuted:
  - at most 5 % × temperature per adoption;
  - never outside 0.5–2× the default;
  - adopted only when the back-test on the robot's recorded history (t-1) is
    strictly better;
  - at most once per robot per `QUIPU_FAULT_ANNEAL_MIN_GAP_S` (6 h).
  
  An adoption advances the owning specialty's generation
  (`holon:specialty:<name>:generation`, direction +1).
- **Kill switches.** `QUIPU_FAULT_ANNEAL=0` returns to the default thresholds;
  `QUIPU_FAULT_DIAGNOSIS=0` turns the module off.
- **MESH SLM and GNN.** Diagnoses are written into the mesh corpus feed (body
  axis), and so reach the generation the Julia GNN learns from, only when all of
  these hold:
  - `QUIPU_FAULT_MESH_FEED=1`;
  - the realisation grant `QUIPU_REALISE_GRANT_REF` is set;
  - an accepted attestation covers `fault:mesh_feed`.
  
  Feeding a measurement into what the predictor learns is a realisation.

## 4. The D-1 twin

Post tomorrow's plan on `POST /relational` from `supply-chain-brain` or `stockopoly`:

```json
{"source": "supply-chain-brain", "relational": {
  "schema": "stockopoly.slot_plan/1", "agent_id": "plan:2026-12-06", "date": "2026-12-06",
  "slots": [{"slot_id": "A-12", "robots": ["agv-7", "agv-8"], "demand_units": 240, "target_fill": 0.95,
             "inventory_units": 400, "capacity_units_per_h": 40, "hours": 8, "lead_time_h": 2}]}}
```

After the day, post what happened (`stockopoly.slot_actual/1`, `agent_id: "actual:<date>"`,
`slots: [{slot_id, fulfilled_units, demand_units}]`).

`slot_twin.d_minus_1()` does three things in one daily run:
- **t-1.** Scores yesterday's forecast. `robots_helped` says whether reading the
  robots' health beat assuming them healthy. The supply_chain_optimizer
  specialty advances only when the rolling error improves.
- **t0.** Reads today's robot health.
- **t+1.** Forecasts tomorrow. Each slot runs through the world model hour by
  hour, with capacity reduced by its robots' expected unavailability. Where the
  forecast fill is under target, it stages at most 3 held `hub.body_directive`s:
  - service the worst robot (owner **AGV**) when the robots are the cause;
  - re-slot or add capacity (owner **Planner**) when they are not.

Each directive is fingerprinted per slot and date, and a human authorises it
like every other.

`GET /twin/history?days=&generate=1` serves `quipu.historic_supply_chain/1`.
It lists the recorded days (forecast, actual, faults, score). With `generate=1`
it adds the days that have a plan but no record, modelled from the robots'
recorded health and marked `basis: "modelled"`. Perceptopoly's TheSeuScape is
the consumer: it builds the scenes in Sveedly and Svarog's World 3. That
rendering lives in Perceptopoly, not here.

## 5. Routes and switches

| route | |
|---|---|
| `GET /agv` (`?robot_id=`) | robots and their interaction series |
| `GET /faults` (`?robot_id=`) | diagnoses, thresholds, back-tests, specialty generations |
| `POST /faults/feedback` | a label (behind the edge, like every write) |
| `POST /faults/stage` | operator: held maintenance directives for the worst faults (signed operator source, as `/vnn/actions/stage`) |
| `GET /twin` (`?date=`) | the recorded forecast, else a preview that stages and records nothing |
| `GET /twin/history` | the historic supply chain |

| switch | default | |
|---|---|---|
| `QUIPU_FAULT_LOOP` / `QUIPU_FAULT_INTERVAL_S` | off / 900 | the faults daemon in `entirety_service` (stages nothing) |
| `QUIPU_SLOT_TWIN` / `QUIPU_SLOT_TWIN_INTERVAL_S` | off / 86400 | the D-1 daemon (stages held directives) |
| `QUIPU_FAULT_DIAGNOSIS`, `QUIPU_FAULT_ANNEAL` | on | kill switches |
| `QUIPU_FAULT_MESH_FEED` | off | plus grant and attestation |
| `QUIPU_FAULT_RULES` | – | operator rules file (validated at load; a bad file is an error) |
| `QUIPU_SPECTRA_NUMPY` | on | `0` forces the stdlib DFT |

## 6. Not done here

- **The client side.** Stockopoly, SCB and Perceptopoly must add `meta.robot`
  and the plan/actual records to their own repositories.
- **No real robot or AGV has been connected.** The end-to-end check used
  synthetic posts.
- **Rule thresholds.** The defaults are starting points, not calibrated to any
  plant. Calibrate them in a `QUIPU_FAULT_RULES` file, and let the confirmed
  and refuted labels anneal them.
- **No MCP tool.** None of this is exposed through the MCP yet. Adding a tool
  means the parity updates across `process_studio_mcp`, the Termux client and
  the integration SDKs.
