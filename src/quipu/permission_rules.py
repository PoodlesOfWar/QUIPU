"""Standing permission rules for x_ProcessStudio: the human Admin's Gate 6 decision, given in advance.

The model is the one Claude Code uses for its own tools: a *mode*, plus *allow / ask / deny* rules that only
the owner can write, with some actions that always ask whatever the rules say.

    mode    ask     (default) every proposal waits for a human; deny rules still apply
            rules   a proposal matching an allow rule is authorised under that rule
            locked  nothing is authorised, by rule or by hand, until the owner unlocks

    precedence   always-ask  >  deny  >  ask  >  allow  >  (no rule: ask)

What keeps this a human decision (HubCore Part 0.3.10, QUIPU V10-SEC-010) rather than a way round one:

* Only an operator writes rules or changes the mode (signed operator source over HTTP, or the CLI in the
  container).  The MCP has no rule tool; a proposer cannot grant itself anything.
* A rule is the operator's own attestation, scoped and time-boxed: an allow rule needs a reason, an expiry
  (at most 30 days) and a use cap, and names a specific tool family -- never ``*``.
* A rule never applies to proposals from the source that wrote it, or to a synthetic persona's own rule.
* ALWAYS_ASK is in code: critical severity, anything addressed to an AGV, a spoken note, and the physical
  tool families (robot., agv., print., cnc., actuator.).  No rule can allow those; each needs a person, each time.
* Every decision is recorded with the rule's id, and the proposal carries ``grant_ref = RULE:<id>``, so
  an auto-authorised action traces to the person who wrote the rule and why.
* A rule authorises; it does not run anything.  Realising stays a separate operator act.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import sys
import time
import uuid
from typing import Any, Mapping, Optional

from . import brain_kv

log = logging.getLogger("quipu.permission_rules")

MODE_ASK, MODE_RULES, MODE_LOCKED = "ask", "rules", "locked"
MODES = (MODE_ASK, MODE_RULES, MODE_LOCKED)
ALLOW, ASK, DENY = "allow", "ask", "deny"
EFFECTS = (ALLOW, ASK, DENY)

MAX_TTL_S = 30 * 24 * 3600
DEFAULT_TTL_S = 7 * 24 * 3600
MAX_USES = 1000
DEFAULT_USES = 50
MAX_RULES = 200
_AUDIT_MAX = 500

_RULES_KEY = "process_studio:rules"
_MODE_KEY = "process_studio:rules:mode"
_AUDIT_KEY = "process_studio:rules:audit"

# In code, not data: no rule can allow these.
ALWAYS_ASK_TOOL_PREFIXES = ("robot.", "agv.", "print.", "cnc.", "actuator.")
ALWAYS_ASK_SEVERITIES = ("critical",)
ALWAYS_ASK_OWNER_ROLES = ("AGV",)
# Names that are never a human: they cannot write a rule.
SYNTHETIC = ("v-admin", "vadmin", "perceptopoly", "quipu", "opotenaiok", "vscode-agent", "system",
             "the_beautiful_one", "rule")
_OPS = ("eq", "in", "max", "min")


class RuleError(ValueError):
    pass


def _now() -> float:
    return time.time()


def get_mode() -> str:
    m = brain_kv.kv_get_json(_MODE_KEY, None)
    return m.get("mode") if isinstance(m, dict) and m.get("mode") in MODES else MODE_ASK


def _human(name: str) -> str:
    n = (name or "").strip()
    if not n:
        raise RuleError("an operator name is required")
    low = n.lower()
    if any(low == s or low.startswith(s + ":") or low.startswith(s + "-") for s in SYNTHETIC):
        raise RuleError(f"{n!r} is a synthetic identity and cannot write rules or change the mode")
    return n[:80]


def set_mode(mode: str, operator: str, reason: str = "") -> dict[str, Any]:
    if mode not in MODES:
        raise RuleError("mode must be one of " + ", ".join(MODES))
    op = _human(operator)
    brain_kv.kv_set_json(_MODE_KEY, {"mode": mode, "by": op, "at": _now(), "reason": str(reason)[:200]})
    _audit("mode", {"mode": mode, "by": op, "reason": str(reason)[:200]})
    return {"mode": mode, "by": op}


def _rules() -> list[dict[str, Any]]:
    r = brain_kv.kv_get_json(_RULES_KEY, [])
    return [x for x in r if isinstance(x, dict)] if isinstance(r, list) else []


def list_rules(include_expired: bool = False) -> list[dict[str, Any]]:
    now = _now()
    return [r for r in _rules() if include_expired or _live(r, now)]


def _live(r: Mapping[str, Any], now: float) -> bool:
    if r.get("expires_at") and now >= float(r["expires_at"]):
        return False
    if r.get("effect") == ALLOW and int(r.get("uses", 0)) >= int(r.get("max_uses", 0)):
        return False
    return True


def always_ask(tool: str, arguments: Mapping[str, Any] | None, meta: Mapping[str, Any] | None = None) -> str:
    """Why this action always needs a person, or '' when a rule may cover it."""
    if (meta or {}).get("spoken"):
        return "a spoken note (a transcript is untrusted text)"
    t = (tool or "").strip().lower()
    for p in ALWAYS_ASK_TOOL_PREFIXES:
        if t.startswith(p):
            return f"{p}* moves or makes something physical"
    a = arguments or {}
    if str(a.get("severity", "")).lower() in ALWAYS_ASK_SEVERITIES:
        return "critical severity"
    if str(a.get("owner_role", "")) in ALWAYS_ASK_OWNER_ROLES:
        return "addressed to an AGV"
    return ""


def _check_where(where: Any) -> dict[str, dict[str, Any]]:
    if where in (None, {}):
        return {}
    if not isinstance(where, dict) or len(where) > 12:
        raise RuleError("where must be an object of at most 12 argument conditions")
    out: dict[str, dict[str, Any]] = {}
    for k, cond in where.items():
        if not isinstance(k, str) or not isinstance(cond, dict) or len(cond) != 1:
            raise RuleError(f"where.{k}: one condition, one of " + ", ".join(_OPS))
        (op, val), = cond.items()
        if op not in _OPS:
            raise RuleError(f"where.{k}: unknown condition {op!r}")
        if op == "in" and (not isinstance(val, list) or not val or len(val) > 50):
            raise RuleError(f"where.{k}.in needs a non-empty list")
        if op in ("max", "min") and (isinstance(val, bool) or not isinstance(val, (int, float))):
            raise RuleError(f"where.{k}.{op} needs a number")
        if op == "eq" and isinstance(val, (dict, list)):
            raise RuleError(f"where.{k}.eq needs a plain value")
        out[k] = {op: val}
    return out


def add_rule(effect: str, tool: str, operator: str, reason: str, *, sources: Any = None, where: Any = None,
             ttl_s: Optional[float] = None, max_uses: Optional[int] = None) -> dict[str, Any]:
    if effect not in EFFECTS:
        raise RuleError("effect must be allow, ask or deny")
    op = _human(operator)
    pat = (tool or "").strip()
    if not pat or len(pat) > 120 or any(c.isspace() for c in pat):
        raise RuleError("a tool name or pattern is required")
    why = " ".join(str(reason or "").split())
    if effect == ALLOW:
        literal = pat.split("*")[0].split("?")[0].split("[")[0]
        if len(literal) < 3:
            raise RuleError("an allow rule must name a tool or a tool family (e.g. hub.body_directive), not a wildcard")
        if always_ask(literal, {}) or any(p.startswith(literal.lower()) for p in ALWAYS_ASK_TOOL_PREFIXES):
            raise RuleError("that tool family always asks a person; it cannot be allowed by rule")
        if len(why) < 8:
            raise RuleError("an allow rule needs a reason (who decided this and why)")
    cond = _check_where(where)
    if effect == ALLOW:
        sev = cond.get("severity", {})
        vals = [sev.get("eq")] if "eq" in sev else list(sev.get("in", []))
        if any(str(v).lower() in ALWAYS_ASK_SEVERITIES for v in vals):
            raise RuleError("critical severity always asks a person")
        role = cond.get("owner_role", {})
        rvals = [role.get("eq")] if "eq" in role else list(role.get("in", []))
        if any(str(v) in ALWAYS_ASK_OWNER_ROLES for v in rvals):
            raise RuleError("actions addressed to an AGV always ask a person")
    srcs = sources or []
    if not isinstance(srcs, list) or any(not isinstance(s, str) or not s.strip() for s in srcs) or len(srcs) > 20:
        raise RuleError("sources must be a list of source names")
    now = _now()
    ttl = DEFAULT_TTL_S if ttl_s is None else float(ttl_s)
    if effect == ALLOW and not (60 <= ttl <= MAX_TTL_S):
        raise RuleError(f"an allow rule expires: ttl between 60 s and {MAX_TTL_S // 86400} days")
    uses = DEFAULT_USES if max_uses is None else int(max_uses)
    if effect == ALLOW and not (1 <= uses <= MAX_USES):
        raise RuleError(f"max_uses between 1 and {MAX_USES}")
    rules = [r for r in _rules() if _live(r, now)]                       # expired rules drop out here
    if len(rules) >= MAX_RULES:
        raise RuleError(f"at most {MAX_RULES} live rules")
    rule = {"id": f"rule_{uuid.uuid4().hex[:10]}", "effect": effect, "tool": pat,
            "sources": [s.strip() for s in srcs], "where": cond, "created_by": op, "reason": why[:300],
            "created_at": now, "expires_at": (now + ttl) if (effect == ALLOW or ttl_s is not None) else None,
            "max_uses": uses if effect == ALLOW else None, "uses": 0}
    rules.append(rule)
    brain_kv.kv_set_json(_RULES_KEY, rules)
    _audit("rule_added", {"rule": rule["id"], "effect": effect, "tool": pat, "by": op})
    return rule


def remove_rule(rule_id: str, operator: str) -> bool:
    op = _human(operator)
    rules = _rules()
    keep = [r for r in rules if r.get("id") != rule_id]
    if len(keep) == len(rules):
        return False
    brain_kv.kv_set_json(_RULES_KEY, keep)
    _audit("rule_removed", {"rule": rule_id, "by": op})
    return True


def _matches(rule: Mapping[str, Any], source: str, tool: str, args: Mapping[str, Any]) -> bool:
    if not fnmatch.fnmatchcase(tool, str(rule.get("tool", ""))):
        return False
    srcs = rule.get("sources") or []
    if srcs and source not in srcs:
        return False
    for k, cond in (rule.get("where") or {}).items():
        (op, val), = cond.items()
        have = args.get(k)
        if op == "eq" and have != val:
            return False
        if op == "in" and have not in val:
            return False
        if op in ("max", "min"):
            if isinstance(have, bool) or not isinstance(have, (int, float)):
                return False                                  # a missing or non-numeric value never passes a bound
            if (op == "max" and have > val) or (op == "min" and have < val):
                return False
    return True


def evaluate(source: str, tool: str, arguments: Mapping[str, Any] | None,
             meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What the rules say about this proposal.  Pure: changes nothing."""
    args = dict(arguments or {})
    mode = get_mode()
    now = _now()
    live = [r for r in _rules() if _live(r, now)]
    hit = {e: next((r for r in live if r.get("effect") == e and _matches(r, source, tool, args)), None)
           for e in EFFECTS}
    if hit[DENY]:
        return {"decision": DENY, "rule": hit[DENY]["id"], "why": hit[DENY].get("reason") or "denied by rule", "mode": mode}
    if mode == MODE_LOCKED:
        return {"decision": ASK, "rule": None, "why": "locked: nothing is authorised until the owner unlocks", "mode": mode}
    must = always_ask(tool, args, meta)
    if must:
        return {"decision": ASK, "rule": None, "why": f"always asks a person: {must}", "mode": mode}
    if hit[ASK]:
        return {"decision": ASK, "rule": hit[ASK]["id"], "why": hit[ASK].get("reason") or "ask rule", "mode": mode}
    if mode != MODE_RULES:
        return {"decision": ASK, "rule": None, "why": "mode is ask: every proposal waits for a person", "mode": mode}
    a = hit[ALLOW]
    if a is None:
        return {"decision": ASK, "rule": None, "why": "no rule covers this", "mode": mode}
    if a.get("created_by") == source:
        return {"decision": ASK, "rule": a["id"], "why": "a rule never applies to its own author's proposals", "mode": mode}
    return {"decision": ALLOW, "rule": a["id"], "why": a.get("reason", ""), "mode": mode, "by": a.get("created_by")}


def _bump(rule_id: str) -> None:
    rules = _rules()
    for r in rules:
        if r.get("id") == rule_id:
            r["uses"] = int(r.get("uses", 0)) + 1
    brain_kv.kv_set_json(_RULES_KEY, rules)


def _audit(kind: str, rec: Mapping[str, Any]) -> None:
    log_ = brain_kv.kv_get_json(_AUDIT_KEY, [])
    log_ = log_ if isinstance(log_, list) else []
    log_.append({"at": _now(), "kind": kind, **dict(rec)})
    brain_kv.kv_set_json(_AUDIT_KEY, log_[-_AUDIT_MAX:])


def audit(limit: int = 50) -> list[dict[str, Any]]:
    log_ = brain_kv.kv_get_json(_AUDIT_KEY, [])
    return list(reversed((log_ if isinstance(log_, list) else [])[-max(1, min(int(limit), _AUDIT_MAX)):]))


def apply(proposal_id: str) -> dict[str, Any]:
    """Run the rules over one PROPOSED proposal.  Allow -> authorised under RULE:<id> (through the same
    Gate 6 path a person uses); deny -> rejected; otherwise it stays held for a person."""
    from . import x_process_studio as ps
    p = ps.get_proposal(proposal_id)
    if p is None or p.status != ps.PROPOSED:
        return {"decision": "skip", "why": "not a waiting proposal"}
    v = evaluate(p.source, p.tool, p.arguments, p.meta)
    if v["decision"] == DENY:
        ps.authorise(p.proposal_id, f"rule:{v['rule']}", "", approve=False, why=f"denied by rule {v['rule']}: {v['why']}",
                     _by_rule=True)
        _audit("denied", {"proposal": p.proposal_id, "rule": v["rule"], "tool": p.tool, "source": p.source})
    elif v["decision"] == ALLOW:
        out = ps.authorise(p.proposal_id, str(v["by"]), f"RULE:{v['rule']}", _by_rule=True)
        if out.get("status") == "authorised":
            _bump(v["rule"])
            _audit("allowed", {"proposal": p.proposal_id, "rule": v["rule"], "tool": p.tool, "source": p.source,
                               "by": v["by"]})
        else:
            v = {**v, "decision": ASK, "why": f"rule matched but Gate 6 held it: {out.get('why') or out.get('error')}"}
    return v


def _main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="permission_rules", description="x_ProcessStudio modes and standing rules")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("audit")
    md = sub.add_parser("mode")
    md.add_argument("mode", nargs="?", choices=MODES)
    md.add_argument("--operator")
    md.add_argument("--reason", default="")
    for eff in EFFECTS:
        a = sub.add_parser(eff)
        a.add_argument("tool")
        a.add_argument("--operator", required=True)
        a.add_argument("--reason", default="")
        a.add_argument("--source", action="append", default=[])
        a.add_argument("--where", default="{}", help='JSON, e.g. {"severity":{"in":["info","watch"]}}')
        a.add_argument("--days", type=float, default=None)
        a.add_argument("--max-uses", type=int, default=None)
    rm = sub.add_parser("remove")
    rm.add_argument("rule_id")
    rm.add_argument("--operator", required=True)
    tr = sub.add_parser("test", help="what would the rules say? changes nothing")
    tr.add_argument("source")
    tr.add_argument("tool")
    tr.add_argument("--args", default="{}")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "list":
            out: Any = {"mode": get_mode(), "rules": list_rules()}
        elif a.cmd == "audit":
            out = audit()
        elif a.cmd == "mode":
            out = {"mode": get_mode()} if not a.mode else set_mode(a.mode, a.operator or "", a.reason)
        elif a.cmd in EFFECTS:
            out = add_rule(a.cmd, a.tool, a.operator, a.reason, sources=a.source, where=json.loads(a.where),
                           ttl_s=None if a.days is None else a.days * 86400, max_uses=a.max_uses)
        elif a.cmd == "remove":
            out = {"removed": remove_rule(a.rule_id, a.operator)}
        else:
            out = evaluate(a.source, a.tool, json.loads(a.args))
    except (RuleError, ValueError) as exc:
        print(f"permission_rules: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":          # pragma: no cover
    sys.exit(_main())
