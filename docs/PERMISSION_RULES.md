# Modes and standing rules — the owner's Gate 6 decision, given in advance

x_ProcessStudio uses the same ownership model Claude Code uses for its own tools: a **mode**, plus
**allow / ask / deny rules that only the owner writes**, with some actions that always ask.

| mode | effect |
|---|---|
| `ask` (default) | every proposal waits for a person; deny rules still apply |
| `rules` | a proposal matching an allow rule is authorised under that rule |
| `locked` | nothing is authorised, by rule or by hand, until the owner unlocks |

Precedence: **always-ask > deny > ask > allow > no rule (ask)**.

## Why this is still a human decision

- Only an operator writes rules or changes the mode: a signed operator source over HTTP
  (`POST /process_studio/rules`, the same gate as authorise) or the CLI in the container. The MCP has no
  rule tool. A synthetic identity (v-ADMIN, Perceptopoly, Opotenaiok, the agent source) is refused.
- An allow rule is the operator's own attestation, scoped and time-boxed: it needs a reason, expires
  (default 7 days, at most 30), has a use cap (default 50), and names a tool or tool family, never `*`.
- A rule never applies to proposals from the source that wrote it.
- **Always ask, in code, whatever the rules say:** critical severity, anything addressed to an AGV, a
  spoken note, and the physical tool families `robot.` `agv.` `print.` `cnc.` `actuator.`.
- An auto-authorised proposal goes through the same Gate 6 path, carries `grant_ref = RULE:<id>` and
  `decision.via = "rule"`, and is in the audit log. A person cannot use a `RULE:` grant reference.
- A rule authorises; it does not run anything. Realising is still a separate operator act.
- A fault in the rules never authorises: the proposal stays held.

## Use

```sh
python -m src.quipu.permission_rules allow hub.body_directive --operator <you> \
    --reason "routine floor checks are pre-approved" \
    --where '{"severity":{"in":["info","watch"]}}' --source stockopoly --days 7 --max-uses 50
python -m src.quipu.permission_rules deny hub.body_directive --operator <you> --source burgerphone
python -m src.quipu.permission_rules mode rules --operator <you> --reason "trial week"
python -m src.quipu.permission_rules test stockopoly hub.body_directive --args '{"severity":"info"}'
python -m src.quipu.permission_rules list | audit
python -m src.quipu.permission_rules mode locked --operator <you>      # stop everything
```

`where` conditions are `eq`, `in`, `max`, `min` on the proposal's arguments; a missing or non-numeric
value never passes a bound. `GET /process_studio/rules` shows the mode, live rules, recent audit and the
always-ask list.

## Not done

Automatic *realisation* is not part of this. HubCore's own roles are unchanged. The always-ask list is a
starting point: review it before any robot or printer adapter exists.
