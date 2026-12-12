from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ipi.pes.dp_tools.parallel import ParallelDPA4C


def test_microbatch_order_partial_and_repeated_results():
    impl = ParallelDPA4C.__new__(ParallelDPA4C)
    impl.sample_heat = False
    impl.microbatch = 2
    impl._processes = []
    impl._connections = []
    impl._contexts = [object(), object(), object()]
    impl._streams = []
    impl._shm = None
    impl._shared = [None]
    impl._closed = False
    impl._executors = [ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    calls = []

    def lane(index, coords, cells):
        calls.append((index, len(coords)))
        value = coords[:, 0, 0].copy()
        return value, coords.copy(), cells.copy()

    impl._lane = lane
    coords = np.arange(15, dtype=float).reshape(5, 1, 3)
    cells = np.arange(45, dtype=float).reshape(5, 3, 3)
    try:
        first = impl.eval(coords, cells)
        contexts = list(impl._contexts)
        second = impl.eval(coords + 10, cells + 10)
        assert all(a is b for a, b in zip(contexts, impl._contexts))
        np.testing.assert_array_equal(first[0], coords[:, 0, 0])
        np.testing.assert_array_equal(first[1], coords)
        np.testing.assert_array_equal(first[2], cells)
        np.testing.assert_array_equal(second[1], coords + 10)
        for bad_coords, bad_cells in (
            (coords[:0], cells[:0]),
            (coords[:, :, :2], cells),
            (coords, cells[:1]),
            (coords * np.nan, cells),
        ):
            with pytest.raises(ValueError):
                impl.eval(bad_coords, bad_cells)
        assert sorted(calls) == [(0, 2), (0, 2), (1, 2), (1, 2), (2, 1), (2, 1)]
        with pytest.raises(ValueError, match="Heat current"):
            impl.enable_heat_current()
    finally:
        impl.close()


def test_shared_memory_reused_and_released_on_failure():
    from multiprocessing import shared_memory

    class Process:
        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    class Connection:
        fail = False

        def send(self, message):
            if message is None:
                return
            if self.fail:
                raise RuntimeError("worker failure")
            name, batch, atoms, start, stop = message
            shm = shared_memory.SharedMemory(name=name)
            try:
                data = np.ndarray(
                    (batch, atoms * 6 + 19), dtype=np.float64, buffer=shm.buf
                )
                data[start:stop, atoms * 3 + 9 :] = 1
            finally:
                shm.close()

        def close(self):
            pass

    impl = ParallelDPA4C.__new__(ParallelDPA4C)
    impl.sample_heat = False
    impl.microbatch = 0
    impl._processes = [Process()]
    impl._connections = [Connection()]
    impl._executors = []
    impl._contexts = []
    impl._streams = []
    impl._shm = None
    impl._shared = [None]
    impl._shape = None
    impl._closed = False
    impl._receive = lambda _: None
    coords, cells = np.zeros((2, 1, 3)), np.zeros((2, 3, 3))
    impl.eval(coords, cells)
    first = impl._shm.name
    impl.eval(coords, cells)
    assert impl._shm.name == first
    impl.eval(coords[:1], cells[:1])
    second = impl._shm.name
    assert second != first
    impl._connections[0].fail = True
    with pytest.raises(RuntimeError, match="worker failure"):
        impl.eval(coords[:1], cells[:1])
    assert impl._closed and impl._shm is None
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=second)


def test_forcefield_stop_closes_parallel_context():
    import threading
    from types import SimpleNamespace

    from ipi.engine.forcefields import FFDirect

    impl = ParallelDPA4C.__new__(ParallelDPA4C)
    impl._closed = False
    impl._processes = []
    impl._connections = []
    impl._executors = []
    impl._contexts = []
    impl._streams = []
    impl._shm = None
    impl._shared = [None]
    ff = FFDirect.__new__(FFDirect)
    ff._doloop = [True]
    ff.requests = []
    ff._threadlock = threading.Lock()
    ff.pes = "deepmd"
    ff.driver = SimpleNamespace(backend="dpa4c", impl=impl)
    ff.stop()
    assert impl._closed
    ff.stop()


def test_loader_receives_selected_device():
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from ipi.pes.dp_tools.canonical import _load_package

    seen = {}

    def loader(path, run_single_threaded=False, device_index=-1):
        seen.update(path=path, single=run_single_threaded, device=device_index)
        return "runner"

    runner, graph = _load_package(loader, "model.pt2", SimpleNamespace(index=2))
    assert (runner, graph) == ("runner", True)
    assert seen == {"path": "model.pt2", "single": True, "device": 2}


def test_microbatch_keeps_original_device_when_current_device_changes(monkeypatch):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    state = {"current": 1, "loads": []}

    @contextmanager
    def device(index):
        original = state["current"]
        state["current"] = index
        try:
            yield
        finally:
            state["current"] = original

    class Model:
        def __init__(self, model, symbols, library, **options):
            state["loads"].append(state["current"])

    cuda = SimpleNamespace(
        current_device=lambda: state["current"],
        device=device,
        Stream=lambda device: device,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(
        sys.modules, "ipi.pes.dp_tools.canonical", SimpleNamespace(DPA4C=Model)
    )
    impl = ParallelDPA4C("model", ["H"], None, microbatch=1)
    impl._lane = lambda shard, coords, cells: (
        coords[:, 0, 0].copy(),
        coords.copy(),
        cells.copy(),
    )
    try:
        state["current"] = 0
        impl.eval(np.zeros((3, 1, 3)), np.zeros((3, 3, 3)))
        assert impl._streams == [1, 1]
        assert state["loads"] == [1, 1, 1]
        assert state["current"] == 0
    finally:
        impl.close()


def test_energy_force_only_skips_virial_pack():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from ipi.pes.dp_tools.canonical import DPA4C

    model = DPA4C.__new__(DPA4C)
    model.atype = torch.zeros(2, dtype=torch.int64)
    model.count = torch.tensor([2])
    model.keys = []
    model.source_csr = False
    model.runner = lambda *args: {
        "energy": torch.tensor([3.0]),
        "force": torch.arange(6, dtype=torch.float32),
    }
    graph = (torch.zeros(1, dtype=torch.int32), None, None, None, None)
    energy, force = model._pack(graph, 1, 2, energy_force_only=True)
    np.testing.assert_array_equal(energy.numpy(), [3.0])
    np.testing.assert_array_equal(force.numpy(), np.arange(6).reshape(1, 2, 3))
    assert energy.dtype == force.dtype == torch.float64
    with pytest.raises(ValueError, match="total virial"):
        model._pack(graph, 1, 2)
