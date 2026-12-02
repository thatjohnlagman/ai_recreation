import attacker_sim


def test_dashboard_control_allows_local_targets(monkeypatch):
    for target in (
        "http://localhost:8000/api/server/data",
        "http://127.0.0.1:8000/api/server/data",
        "http://[::1]:8000/api/server/data",
    ):
        monkeypatch.setattr(attacker_sim, "get_server_url", lambda target=target: target)
        assert attacker_sim._dashboard_target_is_local()


def test_dashboard_control_rejects_non_local_targets(monkeypatch):
    monkeypatch.setattr(
        attacker_sim,
        "get_server_url",
        lambda: "https://example.com/api/server/data",
    )
    assert not attacker_sim._dashboard_target_is_local()


def test_dashboard_control_rejects_unknown_actions():
    result = attacker_sim._control_dashboard_stream("restart")
    assert result["status"] == "error"
