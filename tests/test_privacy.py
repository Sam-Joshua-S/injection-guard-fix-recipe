import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("BASE_MODEL"), reason="runtime identifiers not set; the scanner derives its terms from them")
def test_repository_has_no_identifying_strings():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "privacy_check.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
