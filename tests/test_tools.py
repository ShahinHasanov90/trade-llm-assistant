"""Tool stub tests."""

from __future__ import annotations

from trade_assistant.tools.duty_lookup import duty_rate_lookup
from trade_assistant.tools.hs_lookup import hs_lookup
from trade_assistant.tools.registry import default_registry
from trade_assistant.tools.sanctions_check import sanctions_check


def test_hs_lookup_exact_and_partial() -> None:
    exact = hs_lookup("640391")
    assert exact["status"] == "exact"
    assert exact["match"]["chapter"] == "64"

    partial = hs_lookup("6403")
    assert partial["status"] in ("partial", "prefix")

    missing = hs_lookup("999999")
    assert missing["status"] == "not_found"


def test_duty_rate_lookup_applies_fta() -> None:
    res = duty_rate_lookup("640391", origin="VN", destination="EU")
    assert res["status"] == "ok"
    assert res["mfn_rate_pct"] == 8.0
    assert res["fta_rate_pct"] == 0.0
    assert res["applicable_rate_pct"] == 0.0
    assert "EVFTA" in (res["fta_name"] or "")


def test_duty_rate_lookup_falls_back_to_mfn_without_fta() -> None:
    res = duty_rate_lookup("640391", origin="CN", destination="EU")
    assert res["status"] == "ok"
    assert res["mfn_rate_pct"] == 8.0
    assert res["applicable_rate_pct"] == 8.0
    assert res["fta_rate_pct"] is None

    unknown = duty_rate_lookup("999999", origin="XX", destination="YY")
    assert unknown["status"] == "not_found"


def test_sanctions_check_finds_and_clears() -> None:
    hit = sanctions_check("Blackcrown Energy Holdings")
    assert hit["status"] == "match"
    assert hit["hits"][0]["id"] == "SANC-002"

    fuzzy = sanctions_check("Blackcrown Energy")
    assert fuzzy["status"] in ("match", "possible_match")
    assert fuzzy["hits"][0]["id"] == "SANC-002"

    clear = sanctions_check("Totally Unrelated Widgets GmbH")
    assert clear["status"] == "clear"


def test_registry_wires_tools_and_handles_unknown() -> None:
    reg = default_registry()
    assert set(reg.names()) == {"hs_lookup", "duty_rate_lookup", "sanctions_check"}

    direct = reg.call("hs_lookup", {"code": "640391"})
    assert direct["status"] == "exact"

    unknown = reg.call("does_not_exist", {"foo": "bar"})
    assert unknown["status"] == "unknown_tool"

    bad = reg.call("hs_lookup", {"wrong_arg": "x"})
    assert bad["status"] == "bad_arguments"

    specs = reg.specs()
    assert {s.name for s in specs} == {"hs_lookup", "duty_rate_lookup", "sanctions_check"}
