"""Monitor's owner-only "Hosting diagnostics" expander (offline): the
X-Forwarded-For chain's shape (never a full address), the visitor key
position TRUSTED_PROXY_HOPS picks, the data sync state and the embedder."""

from __future__ import annotations

import pytest

from qa_agent.console._pages import monitor


# --- pure helpers ---------------------------------------------------------------------


@pytest.mark.parametrize("raw, network, kind", [
    ("151.101.1.7", "151.101.0.0/16", "public"),
    ("203.0.113.7", "203.0.0.0/16", "private"),  # documentation range: not routable
    ("8.8.8.8", "8.8.0.0/16", "public"),
    ("10.12.3.4", "10.12.0.0/16", "private"),
    ("172.20.1.1", "172.20.0.0/16", "private"),
    ("192.168.1.9", "192.168.0.0/16", "private"),
    ("100.64.2.3", "100.64.0.0/16", "private"),  # carrier-grade NAT, not routable
    ("127.0.0.1", "127.0.0.0/16", "loopback"),
    ("8.8.8.8:5555", "8.8.0.0/16", "public"),
    ("[2001:4860::8888]:443", "2001::/16", "public"),
    ("2001:4860::8888", "2001::/16", "public"),
    ("fd00::1", "fd00::/16", "private"),
    ("unknown", "not an IP", "not an IP"),
    ("", "not an IP", "not an IP"),
])
def test_mask_and_kind(raw, network, kind):
    assert monitor.mask_ip(raw) == network
    assert monitor.ip_kind(raw) == kind


def test_forwarded_shape_masks_every_address_and_marks_the_visitor_key():
    xff = "81.2.69.23, 34.120.5.9, 10.1.2.3"
    shape = monitor.forwarded_shape(xff, client_ip="10.1.2.3", hops=2)
    assert shape["count"] == 3 and shape["trusted_proxy_hops"] == 2
    assert shape["visitor_position"] == 2  # second from the left = second from the right
    rows = shape["rows"]
    assert [r["from_right"] for r in rows] == [3, 2, 1]
    assert [r["kind"] for r in rows] == ["public", "public", "private"]
    assert [r["visitor_key"] for r in rows] == [False, True, False]
    assert [r["matches_ip_address"] for r in rows] == [False, False, True]
    text = repr(shape)
    for full in ("81.2.69.23", "34.120.5.9", "10.1.2.3"):
        assert full not in text


def test_forwarded_shape_follows_the_quota_rule_when_hops_exceed_the_chain():
    shape = monitor.forwarded_shape("81.2.69.23", client_ip=None, hops=3)
    assert shape["visitor_position"] == 1  # the left-most, as quota.visitor_key does
    assert shape["rows"][0]["visitor_key"] is True


def test_forwarded_shape_without_a_header_is_one_shared_visitor():
    shape = monitor.forwarded_shape("", client_ip="1.2.3.4", hops=1)
    assert shape["count"] == 0 and shape["visitor_position"] is None and shape["rows"] == []


def test_visitor_position_matches_quota_visitor_key(monkeypatch):
    from qa_agent.console import quota

    xff = "81.2.69.23, 34.120.5.9, 10.1.2.3"
    monkeypatch.setenv(quota.TRUSTED_PROXY_HOPS_ENV, "2")
    position = monitor.forwarded_shape(xff, None, quota._proxy_hops())["visitor_position"]
    entries = [e.strip() for e in xff.split(",")]
    expected = quota.visitor_key({"X-Forwarded-For": xff})
    assert quota.visitor_key({"X-Forwarded-For": entries[position - 1]}) == expected


def test_forwarding_header_names_only():
    names = monitor.forwarding_headers({"X-Forwarded-For": "1.2.3.4", "x-real-ip": "1.2.3.4",
                                        "Cookie": "secret", "X-Forwarded-Proto": "https"})
    assert names == ["X-Forwarded-For", "X-Forwarded-Proto", "X-Real-Ip"]


# --- the page -----------------------------------------------------------------------------


def _labels(at) -> list[str]:
    return [e.label for e in at.expander]


def test_owner_sees_hosting_diagnostics(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    at = page_script("monitor").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Hosting diagnostics" in _labels(at)
    text = "\n".join(str(m.value) for m in at.markdown) + "\n".join(str(c.value) for c in at.caption)
    assert "onnxruntime" in text
    assert "TRUSTED_PROXY_HOPS" in text
    assert "not hosted" in text.lower()


def test_visitors_never_see_hosting_diagnostics(recorded_run, page_script, monkeypatch):
    from qa_agent.console import access

    monkeypatch.setattr(access, "is_owner", lambda *a, **k: False)
    at = page_script("monitor").run()
    assert "Hosting diagnostics" not in _labels(at)


def test_diagnostics_mark_the_entry_the_quota_key_uses_for_repeated_lines(monkeypatch):
    from streamlit.runtime.context import StreamlitHeaders

    from qa_agent.console import quota

    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    headers = StreamlitHeaders([("X-Forwarded-For", "6.6.6.1"), ("X-Forwarded-For", "203.0.113.7")])

    class _Ctx:
        ip_address = None

    _Ctx.headers = headers
    monkeypatch.setattr(monitor.st, "context", _Ctx())
    _, xff, _ = monitor._request_context()
    shape = monitor.forwarded_shape(xff, None, quota._proxy_hops())
    entries = [e.strip() for e in xff.split(",")]
    marked = entries[shape["visitor_position"] - 1]
    assert quota.visitor_key({"X-Forwarded-For": marked}) == quota.visitor_key(headers)
