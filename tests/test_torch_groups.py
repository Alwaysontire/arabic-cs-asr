"""Проверка выбора сборки PyTorch в uv.lock без скачивания колёс и без GPU."""

import shutil
import subprocess

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize("group, cuda", [("5090", "cu128"), ("a100", "cu126"), (None, None)])
def test_torch_wheel_selection(group, cuda):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv unavailable")
    command = [uv, "export", "--offline", "--frozen", "--no-hashes", "--no-annotate"]
    if group:
        command.extend(["--group", group])
    lines = subprocess.check_output(command, encoding="utf-8").splitlines()
    wheels = [Requirement(line) for line in lines if line.startswith("torch==")]
    for platform in ("win32", "linux", "darwin"):
        selected = [
            req for req in wheels if not req.marker or req.marker.evaluate({"sys_platform": platform})
        ]
        assert len(selected) == 1
        version = next(iter(selected[0].specifier)).version
        expected = cuda if platform != "darwin" else None
        assert version.partition("+")[2] == (expected or "")
