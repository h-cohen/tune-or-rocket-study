"""Picklable isolated-runner fakes used by pilot failure-path tests."""
import os
import time


def sleep_cfg(cfg, device, gpu_index=None, progress=None):
    time.sleep(2)


def ok_cfg(cfg, device, gpu_index=None, progress=None):
    raise AssertionError("a no-idle-GPU child must not run the cell")


def crash_cfg(cfg, device, gpu_index=None, progress=None):
    raise RuntimeError("intentional isolated child crash")


if os.environ.get("TOR_PILOT_FAKE_NO_GPU") == "1":
    import tor.probes.memtime as memtime
    from tor.gpu import NoGpuAvailable

    def _no_gpu():
        raise NoGpuAvailable("test lease unavailable")

    memtime.acquire_gpu = _no_gpu
