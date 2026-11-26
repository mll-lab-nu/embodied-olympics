"""core 0.5.41: the library robots' joint PD step in native code (core/native/pdstep.c, _ro_pd) equals the numpy path
bit for bit (bodies/tests/test_native_pd.py), run here so that the CI's core job runs it in the native sim image
(EO_NATIVES_REQUIRED=1: the module must load).
    python3 core/tests/test_native_pd_kernel.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bodies.tests import test_native_pd as T  # noqa: E402


def test_native_pd_bits():
    T.test_native_pd()


def test_instance_override_after_first_call():
    T.test_instance_override_after_first_call()


if __name__ == "__main__":
    test_native_pd_bits()
    test_instance_override_after_first_call()
    print("ok")
