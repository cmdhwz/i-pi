"""Independent DPA4C contexts for optional bead parallelism."""

import multiprocessing as mp
import re
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import pairwise
from multiprocessing import shared_memory

import numpy as np


def parse_microbatch(value):
    if value is None:
        return 0
    if isinstance(value, (bool, np.bool_)) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError("microbatch must be a nonnegative integer")
    number = int(value)
    if number <= 0:
        raise ValueError("microbatch must be a positive integer")
    return number


def _cleanup(connections, processes, executors, contexts, streams, shared):
    for conn in connections:
        try:
            conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
    for process in processes:
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()
            process.join()
    for conn in connections:
        conn.close()
    for executor in executors:
        executor.shutdown(wait=True, cancel_futures=True)
    if shared[0] is not None:
        shared[0].close()
        shared[0].unlink()
        shared[0] = None
    connections.clear()
    processes.clear()
    executors.clear()
    contexts.clear()
    streams.clear()


def _worker(conn, device, model, symbols, library, options):
    shm = None
    attached_name = None
    try:
        import torch

        from .canonical import DPA4C

        torch.cuda.set_device(device)
        impl = DPA4C(model, symbols, library, **options)
        conn.send(None)
        while True:
            message = conn.recv()
            if message is None:
                break
            name, batch, atoms, start, stop = message
            if name != attached_name:
                if shm is not None:
                    shm.close()
                shm = shared_memory.SharedMemory(name=name)
                attached_name = name
            data = np.ndarray((batch, atoms * 6 + 19), dtype=np.float64, buffer=shm.buf)
            coords = data[start:stop, : atoms * 3].reshape(-1, atoms, 3).copy()
            cells = data[start:stop, atoms * 3 : atoms * 3 + 9].reshape(-1, 3, 3).copy()
            energy, force, virial = impl.eval(coords, cells)
            data[start:stop, atoms * 3 + 9 :] = np.concatenate(
                (
                    energy.reshape(-1, 1),
                    force.reshape(stop - start, -1),
                    virial.reshape(-1, 9),
                ),
                axis=1,
            )
            conn.send(None)
    except EOFError:
        pass
    except BaseException:
        try:
            conn.send(traceback.format_exc())
        except (BrokenPipeError, EOFError, OSError):
            pass
        raise
    finally:
        if shm is not None:
            shm.close()
        conn.close()


class ParallelDPA4C:
    """A separate model and neighbor cache per device or microbatch lane."""

    def __init__(
        self, model, symbols, library, *, devices=None, microbatch=None, **options
    ):
        self.sample_heat = False
        self._processes = []
        self._connections = []
        self._executors = []
        self._contexts = []
        self._streams = []
        self._shm = None
        self._shared = [None]
        self._shape = None
        self._closed = False
        self._model_args = (model, symbols, library, options)
        self.microbatch = parse_microbatch(microbatch)
        if devices is not None and not devices:
            raise ValueError("devices must not be empty")
        if devices is None and not self.microbatch:
            raise ValueError("devices or microbatch is required")
        if devices and self.microbatch:
            raise ValueError("devices and microbatch cannot be combined")
        try:
            if devices:
                context = mp.get_context("spawn")
                for device in devices:
                    parent, child = context.Pipe()
                    process = context.Process(
                        target=_worker,
                        args=(child, device, model, symbols, library, options),
                    )
                    process.start()
                    child.close()
                    self._processes.append(process)
                    self._connections.append(parent)
                for i in range(len(self._processes)):
                    self._receive(i)
            else:
                import torch

                self._device = torch.cuda.current_device()
                for _ in range(2):
                    self._streams.append(torch.cuda.Stream(device=self._device))
                    self._executors.append(ThreadPoolExecutor(max_workers=1))
        except BaseException:
            self.close()
            raise
        self._finalizer = weakref.finalize(
            self,
            _cleanup,
            self._connections,
            self._processes,
            self._executors,
            self._contexts,
            self._streams,
            self._shared,
        )

    def _receive(self, i):
        conn, process = self._connections[i], self._processes[i]
        while not conn.poll(0.1):
            if not process.is_alive():
                raise RuntimeError("DPA4C worker exited unexpectedly")
        try:
            error = conn.recv()
        except EOFError as exc:
            raise RuntimeError("DPA4C worker exited unexpectedly") from exc
        if error is not None:
            raise RuntimeError("DPA4C worker failed:\n" + error)

    def enable_heat_current(self):
        raise ValueError("Heat current is unavailable in parallel DPA4C mode")

    def _lane(self, shard, coords, cells):
        import torch

        impl = self._contexts[shard]
        stream = self._streams[shard % 2]
        with torch.cuda.device(impl.device), torch.cuda.stream(stream):
            result = impl.eval(coords, cells)
            stream.synchronize()
            return tuple(np.array(x, copy=True) for x in result)

    def eval(self, coords, cells):
        if self._closed:
            raise RuntimeError("Parallel DPA4C is closed")
        if self.sample_heat:
            raise ValueError("Heat current is unavailable in parallel DPA4C mode")
        coords = np.asarray(coords, dtype=np.float64)
        cells = np.asarray(cells, dtype=np.float64)
        if coords.ndim != 3 or coords.shape[2] != 3 or not all(coords.shape[:2]):
            raise ValueError("coords must have shape [frames, atoms, 3]")
        batch, atoms = coords.shape[:2]
        model_args = getattr(self, "_model_args", None)
        if model_args is not None and atoms != len(model_args[1]):
            raise ValueError("coords atom count must match the template")
        if cells.shape != (batch, 3, 3):
            raise ValueError("cells must have shape [frames, 3, 3]")
        if not np.isfinite(coords).all() or not np.isfinite(cells).all():
            raise ValueError("Non-finite cell or positions")
        if self._processes:
            try:
                if self._shape != (batch, atoms):
                    if self._shm is not None:
                        self._shm.close()
                        self._shm.unlink()
                    self._shm = None
                    self._shared[0] = None
                    self._shm = shared_memory.SharedMemory(
                        create=True, size=batch * (atoms * 6 + 19) * 8
                    )
                    self._shared[0] = self._shm
                    self._shape = (batch, atoms)
                data = np.ndarray(
                    (batch, atoms * 6 + 19), dtype=np.float64, buffer=self._shm.buf
                )
                data[:, : atoms * 3] = coords.reshape(batch, -1)
                data[:, atoms * 3 : atoms * 3 + 9] = cells.reshape(batch, 9)
                edges = np.linspace(
                    0, batch, min(batch, len(self._processes)) + 1, dtype=int
                )
                for i, (start, stop) in enumerate(pairwise(edges)):
                    self._connections[i].send(
                        (self._shm.name, batch, atoms, int(start), int(stop))
                    )
                for i in range(len(edges) - 1):
                    self._receive(i)
                packed = data[:, atoms * 3 + 9 :].copy()
            except BaseException:
                self.close()
                raise
            return (
                packed[:, 0],
                packed[:, 1 : 1 + 3 * atoms].reshape(batch, atoms, 3),
                packed[:, 1 + 3 * atoms :].reshape(batch, 3, 3),
            )
        futures = []
        shards = (batch + self.microbatch - 1) // self.microbatch
        if len(self._contexts) < shards:
            from .canonical import DPA4C

            model, symbols, library, options = self._model_args
            try:
                import torch

                with torch.cuda.device(self._device):
                    self._contexts.extend(
                        DPA4C(model, symbols, library, **options)
                        for _ in range(shards - len(self._contexts))
                    )
            except BaseException:
                self.close()
                raise
        del self._contexts[shards:]
        for i, start in enumerate(range(0, batch, self.microbatch)):
            stop = min(start + self.microbatch, batch)
            lane = i % 2
            futures.append(
                self._executors[lane].submit(
                    self._lane, i, coords[start:stop], cells[start:stop]
                )
            )
        try:
            results = [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            self.close()
            raise
        return tuple(np.concatenate(parts, axis=0) for parts in zip(*results))

    def close(self):
        if self._closed:
            return
        self._closed = True
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        _cleanup(
            self._connections,
            self._processes,
            self._executors,
            self._contexts,
            self._streams,
            self._shared,
        )
        self._shm = None

    def __del__(self):
        self.close()
