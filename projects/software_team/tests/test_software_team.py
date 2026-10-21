import pytest

from agentkit import MockLLM
from software_team.team import SoftwareTeam, Workspace, mock_policy, security_scan


@pytest.mark.parametrize("req,pkg", [
    ("Build a trading account system with deposit, withdraw, buy and sell", "accounts"),
    ("A todo list with priorities and due dates", "todo"),
])
def test_build_test_debug_loop(tmp_path, req, pkg):
    r = SoftwareTeam(MockLLM(mock_policy)).build(req, tmp_path, log=lambda m: None)
    assert r.design.package == pkg
    assert r.passed and r.iterations == 1  # first draft had a bug; the debugger fixed it
    assert any("first run FAILED" in s for s in r.log)
    assert r.review.decision == "approve" and r.security_findings == []
    assert (tmp_path / "README.md").exists() and (tmp_path / "build_report.json").exists()


def test_workspace_sandbox(tmp_path):
    ws = Workspace(tmp_path)
    with pytest.raises(PermissionError):
        ws.write("../escape.py", "x")
    ws.write("pkg/bad.py", "import subprocess\nimport os\nos.system('rm -rf /')\neval('1')\n")
    findings = security_scan(ws)
    assert any("subprocess" in f for f in findings) and any("os.system" in f for f in findings) and any("eval" in f for f in findings)


def test_failing_build_is_reported(tmp_path):
    team = SoftwareTeam(MockLLM(mock_policy), max_fix_iterations=0)
    r = team.build("todo list", tmp_path, log=lambda m: None)
    assert not r.passed and r.review.decision == "request_changes"
