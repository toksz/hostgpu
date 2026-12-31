import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, "/srv/openai-image-bridge")
import bridge


def fresh_cfg():
    d = Path(tempfile.mkdtemp())
    cfg = dict(bridge.CFG or {})
    cfg["metrics_file"] = d / "job_metrics.json"
    bridge.CFG = cfg
    return d


def read(pid):
    return json.loads((bridge.CFG["metrics_file"].parent / "jobs" / f"{pid}.json").read_text())


def test_state_machine():
    fresh_cfg()
    pid = "aaaaaaaa-1111-2222-3333-444444444444"
    bridge._job_state_update(pid, "fill", state="QUEUED", submitted=1.0, node=None, step=None)
    bridge._job_state_update(pid, "fill", state="RUNNING", gpu_wait=True)
    s = read(pid)
    assert s["state"] == "RUNNING" and s["gpu_wait"] is True
    bridge._job_state_update(pid, "fill", state="INITIALIZING", node="7", node_type="InpaintModelConditioning", gpu_wait=False)
    bridge._job_state_update(pid, "fill", state="SAMPLING", node="9", step=3, max_step=24)
    s = read(pid)
    assert s["state"] == "SAMPLING" and s["step"] == 3 and s["max_step"] == 24 and s["node"] == "9" and s["gpu_wait"] is False
    # REST fallback must NOT downgrade SAMPLING nor wipe node/step
    bridge._job_state_update(pid, "fill", state="RUNNING", gpu_wait=True)
    s = read(pid)
    assert s["state"] == "SAMPLING", s
    assert s["step"] == 3 and s["node"] == "9", s
    bridge._job_state_update(pid, "fill", state="QUEUED")
    assert read(pid)["state"] == "SAMPLING"
    bridge._job_state_update(pid, "fill", state="DECODING", node="10", node_type="VAEDecode")
    assert read(pid)["state"] == "DECODING"
    bridge._job_state_update(pid, "fill", state="COMPLETED", done=9.0)
    s = read(pid)
    assert s["state"] == "COMPLETED" and s["done"] == 9.0
    # terminal states are immutable (FAILED/other cannot overwrite COMPLETED)
    bridge._job_state_update(pid, "fill", state="FAILED")
    bridge._job_state_update(pid, "fill", state="RUNNING")
    assert read(pid)["state"] == "COMPLETED"
    # file is named with the FULL prompt id
    assert (bridge.CFG["metrics_file"].parent / "jobs" / f"{pid}.json").is_file()


def test_failed_terminal_immutable():
    fresh_cfg()
    pid = "bbbbbbbb-1111-2222-3333-444444444444"
    bridge._job_state_update(pid, "fill", state="QUEUED", submitted=1.0)
    bridge._job_state_update(pid, "fill", state="FAILED", done=2.0)
    bridge._job_state_update(pid, "fill", state="COMPLETED")
    assert read(pid)["state"] == "FAILED"


def test_concurrent_updates():
    fresh_cfg()
    pid = "cccccccc-1111-2222-3333-444444444444"
    bridge._job_state_update(pid, "fill", state="QUEUED", submitted=1.0)

    def spam(i):
        for k in range(50):
            if i % 2 == 0:
                bridge._job_state_update(pid, "fill", state="RUNNING", gpu_wait=True)
            else:
                bridge._job_state_update(pid, "fill", state="SAMPLING", step=k, max_step=24, node="9")

    ths = [threading.Thread(target=spam, args=(i,)) for i in range(6)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    s = read(pid)
    assert s["state"] == "SAMPLING", s          # never downgraded
    assert isinstance(s.get("step"), int)


if __name__ == "__main__":
    test_state_machine()
    test_failed_terminal_immutable()
    test_concurrent_updates()
    print("monitoring unit tests: all passed")
