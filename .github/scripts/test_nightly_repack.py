import hashlib
from importlib.metadata import distributions
import subprocess
import sys

from wheel.wheelfile import WheelFile

from repack_nightly_wheel import repack


def test_pip_upgrades_to_newest_nightly_without_changing_native_bytes(tmp_path):
    old = "fbtriton-3.9.0+git12345678"
    source = tmp_path / f"{old}-py3-none-any.whl"
    native = b"unchanged CI library bytes"
    with WheelFile(source, "w") as wheel:
        wheel.writestr(f"{old}.dist-info/METADATA",
                       "Metadata-Version: 2.1\nName: fbtriton\nVersion: 3.9.0+git12345678\n")
        wheel.writestr(f"{old}.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr(f"{old}.data/data/ci-payload", b"data file")
        wheel.writestr("triton/__init__.py", '__version__ = "3.9.0+fb"\n')
        wheel.writestr("triton/_C/libtriton.so", native)
    ci_digest = hashlib.sha256(source.read_bytes()).digest()

    commit = "12345678" + "a" * 32
    versions = ("3.9.0.dev20261210", "3.9.0.dev20261211")
    index = tmp_path / "index"
    installed = tmp_path / "installed"
    pip = [
        sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install", "--no-index", "--no-deps",
        "--target",
        str(installed)
    ]
    for version in versions:
        target = repack(source, index, version, commit)
        assert target.name == f"fbtriton-{version}-py3-none-any.whl"
        with WheelFile(target) as nightly:
            assert nightly.read("triton/_C/libtriton.so") == native
            assert nightly.read(f"fbtriton-{version}.data/data/ci-payload") == b"data file"
            assert all(not name.startswith(old) for name in nightly.namelist())
        subprocess.run(pip + ["--pre", "--upgrade", "--find-links", str(index), "fbtriton"], check=True)
        assert max(dist.version for dist in distributions(path=[installed]) if dist.name == "fbtriton") == version
        assert (installed / "triton/_C/libtriton.so").read_bytes() == native
        assert f'{version}+fb.git12345678' in (installed / "triton/__init__.py").read_text()
    assert hashlib.sha256(source.read_bytes()).digest() == ci_digest
