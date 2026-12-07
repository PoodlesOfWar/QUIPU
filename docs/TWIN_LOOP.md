# The closed loop — input, twin, virtual trial, a person's go-ahead, the physical act, measurement

```
external input ──► twin scene ──► virtual trial ──► held proposal ──► a person authorises ──► adapter acts
 (measurements,     (what is        (reach, payload,   robot.move_object     (always asks;        (registered
  goals)             believed)       collision, path)                          no rule can allow)   in code)
      ▲                                                                                              │
      └────────────── the next measurement closes the goal, or the error is learned ◄────────────────┘
```

`src/quipu/twin_loop.py`. Units are metres, kilograms, seconds; positions are `[x, y, z]`.

## The pieces

- **Input** — `POST /twin/observe` (a known source) with a `twin.observation/1`: `objects` (id, pos, size,
  `sigma_m`, mass), `agents` (id, kind, pos, reach, payload) and `goals` (`place` object at target within
  `tol_m`). It is rebuilt from a whitelist, bounded and finite. A goal is a request, nothing more.
- **Virtual trial** — `POST /twin/step` checks each open goal: is it already met by *measurement*? If not it
  picks the nearest agent that can carry and reach, checks the target is free, plans a lift-over path, and
  stages **one** held proposal per attempt. A step cannot move anything.
- **Go-ahead** — `robot.`, `agv.`, `print.`, `cnc.`, `actuator.` tools always ask a person
  (`docs/PERMISSION_RULES.md`); no standing rule can allow them.
- **Physical act** — on realise, the command goes to the adapter registered in code for that agent kind
  (`twin_loop.register_adapter("reachy", fn)`). It never goes to Activepieces. With no adapter the proposal
  is **held, not faked**. A command is refused as stale if the object has moved since it was planned.
- **Feedback** — a goal closes only on a measurement newer than the command, inside tolerance, with an
  uncertainty that can resolve that tolerance. A miss is learned as a per-agent placement bias (gain 0.7,
  capped at 0.5 m) and the next command is corrected. After 3 attempts, or an error too large to correct,
  the goal becomes `needs_person`.

`GET /twin` lists scenes and registered adapters; `GET /twin?scene=<id>` returns the scene with its log.

## Writing an adapter

```python
from src.quipu import twin_loop

def my_arm(cmd):            # cmd: object, agent, from, to, path, tol_m ...
    ok = drive_the_arm(cmd["path"])          # your code, your safety interlocks
    return {"ok": ok, "detail": "placed" if ok else "e-stop engaged"}

twin_loop.register_adapter("myarm", my_arm)  # at start-up, in code
```

Return `ok: False` to report a refusal; raise to report a fault (kept for retry). The adapter is the only
place hardware is touched, so its own interlocks (e-stop, speed limits, zones) belong there.

## Verified, and not

Verified by 22 tests against a stand-in world that lands things with an error: the full loop, the error
shrinking each pass and converging, giving up to a person, no physical act without authorisation, no fake
act without an adapter, stale and failed commands, bad input, and the HTTP routes.

Not done: **no real robot, AGV or printer adapter exists.** The planner is a simple lift-over path with
box collision at the target only, not a motion planner. Only `place` goals. No CAD or additive
manufacturing module yet. The twin viewer does not read this scene yet.
