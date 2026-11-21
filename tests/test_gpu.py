import os
import subprocess
import sys

import pytest

from tor import gpu
from tor.gpu import GpuState, NoGpuAvailable, acquire_gpu, is_idle


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("TOR_CACHE", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _fake(busy=()):
    return lambda: [
        GpuState(i, 20000 if i in busy else 5, 90 if i in busy else 0, [123] if i in busy else [],
                 f"GPU-u{i}")
        for i in range(8)
    ]


def test_is_idle_thresholds():
    assert is_idle(GpuState(0, 1023, 0, []))
    assert not is_idle(GpuState(0, 1024, 0, []))
    assert not is_idle(GpuState(0, 10, 1, []))


def test_acquire_picks_idle_unlocked_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", _fake(busy={0, 1, 2, 3}))
    with acquire_gpu(timeout_s=1, poll_s=0.05) as lease:
        assert lease.index == 4
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-u4"
        assert os.environ["TOR_GPU_INDEX"] == "4"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ and "TOR_GPU_INDEX" not in os.environ


def test_restores_previous_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("TOR_GPU_INDEX", "7")
    monkeypatch.setattr(gpu, "query_gpus", _fake())
    with acquire_gpu(timeout_s=1, poll_s=0.05):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-u0"
        assert os.environ["TOR_GPU_INDEX"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7" and os.environ["TOR_GPU_INDEX"] == "7"


def test_lease_falls_back_to_index_without_uuid(monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [GpuState(3, 5, 0, [])])
    with acquire_gpu(timeout_s=1, poll_s=0.05):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3" and os.environ["TOR_GPU_INDEX"] == "3"


def test_query_gpus_fills_uuid(monkeypatch):
    monkeypatch.setattr(gpu.subprocess, "run", _fake_run([]))
    assert [g.uuid for g in gpu.query_gpus()] == ["GPU-aaa", "GPU-bbb", "GPU-ccc"]


def test_cap_of_two_leases(monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", _fake())
    with acquire_gpu(timeout_s=1, poll_s=0.05) as a, acquire_gpu(timeout_s=1, poll_s=0.05) as b:
        assert {a.index, b.index} == {0, 1}
        with pytest.raises(NoGpuAvailable):
            acquire_gpu(timeout_s=0.1, poll_s=0.05).__enter__()
    with acquire_gpu(timeout_s=1, poll_s=0.05) as c:
        assert c.index == 0


def test_lock_released_when_holder_process_dies(monkeypatch, tmp_path):
    code = (
        "import os\n"
        "from tor import gpu\n"
        "gpu.query_gpus = lambda: [gpu.GpuState(i, 5 if i == 4 else 20000, 0 if i == 4 else 90, []) for i in range(8)]\n"
        "l = gpu.acquire_gpu(timeout_s=1, poll_s=0.05).__enter__()\n"
        "assert l.index == 4\n"
        "os._exit(0)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    monkeypatch.setattr(gpu, "query_gpus", _fake(busy={0, 1, 2, 3, 5, 6, 7}))
    with acquire_gpu(timeout_s=1, poll_s=0.05) as lease:
        assert lease.index == 4


_BROKEN_L = (
    "GPU 0: NVIDIA GeForce RTX 2080 Ti (UUID: GPU-aaa)\n"
    "GPU 1: NVIDIA GeForce RTX 2080 Ti (UUID: GPU-bbb)\n"
    "Unable to determine the device handle for gpu 0000:61:00.0: Unknown Error\n"
    "GPU 4: NVIDIA GeForce RTX 2080 Ti (UUID: GPU-ccc)\n"
)


def _fake_run(calls):
    """nvidia-smi stand-in for a node with one broken GPU: any query without -i fails (255)."""
    def run(cmd, capture_output, text, check=False):
        calls.append(cmd)
        args = cmd[1:]
        if args == ["-L"]:
            out, rc = _BROKEN_L, 255
        elif "-i" not in args:
            out, rc = "Unable to determine the device handle for GPU0000:61:00.0: Unknown Error\n", 255
        elif "--query-gpu=index,uuid" in args:
            out, rc = "0, GPU-aaa\n1, GPU-bbb\n4, GPU-ccc\n", 0
        elif "--query-compute-apps=gpu_uuid,pid" in args:
            out, rc = "GPU-ccc, 999\n", 0
        else:
            out, rc = "0, 1, 0\n1, 3000, 50\n4, 1, 0\n", 0
        if check and rc:
            raise subprocess.CalledProcessError(rc, cmd, out)
        return subprocess.CompletedProcess(cmd, rc, out, "")
    return run


def test_query_gpus_skips_broken_gpu(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu.subprocess, "run", _fake_run(calls))
    states = gpu.query_gpus()
    assert [g.index for g in states] == [0, 1, 4]
    assert states[1].mem_used_mib == 3000 and states[1].util_pct == 50
    assert states[2].other_pids == [999]
    assert any(c[1:3] == ["-i", "0,1,4"] for c in calls)


def test_query_gpus_raises_when_no_gpu_listed(monkeypatch):
    def run(cmd, capture_output, text, check=False):
        if check:
            raise subprocess.CalledProcessError(9, cmd, "")
        return subprocess.CompletedProcess(cmd, 9, "", "")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        gpu.query_gpus()


def test_acquire_cap_comes_from_settings(monkeypatch):
    monkeypatch.setenv("TOR_MAX_GPUS", "3")
    monkeypatch.setattr(gpu, "query_gpus", _fake())
    with acquire_gpu(timeout_s=1, poll_s=0.05) as a, acquire_gpu(timeout_s=1, poll_s=0.05) as b, \
            acquire_gpu(timeout_s=1, poll_s=0.05) as c:
        assert {a.index, b.index, c.index} == {0, 1, 2}
        with pytest.raises(NoGpuAvailable):
            acquire_gpu(timeout_s=0.2, poll_s=0.05)


def test_node_gpu_model(monkeypatch):
    def run(cmd, capture_output, text, check=False):
        if "-i" not in cmd[1:] and cmd[1:] != ["-L"]:
            raise subprocess.CalledProcessError(255, cmd, "")
        out = _BROKEN_L if cmd[1:] == ["-L"] else "RTX 2080 Ti\nRTX 2080 Ti\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    assert gpu.node_gpu_model() == "RTX 2080 Ti"

    def boom(cmd, capture_output, text, check=False):
        raise subprocess.CalledProcessError(9, cmd, "")
    monkeypatch.setattr(gpu.subprocess, "run", boom)
    assert gpu.node_gpu_model() is None
