from pathlib import Path

import pytest
from pydantic import ValidationError

from core.profile import Profile, load_profile

ROOT = Path(__file__).resolve().parent.parent


def test_default_profile_loads():
    p = load_profile(ROOT / "profiles" / "default.yaml")
    assert p.launch.resolution == (1718, 678, 240)
    assert p.host_index in p.instances


def test_misplaced_key_is_rejected():
    with pytest.raises(ValidationError):
        Profile.model_validate({"layout": {"resolution": [1600, 900, 240]}})


def test_host_must_be_an_instance():
    with pytest.raises(ValidationError):
        Profile.model_validate({"instances": [1, 2], "host_index": 0})
