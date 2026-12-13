"""Bounded parallel task runner shared by the streaming readers and the mosaic geocoder.

* ``executor=None``: a local ``ProcessPoolExecutor(max_workers)`` (all cores but one by default).
* ``executor=<any concurrent.futures.Executor>``: used as given, e.g.
  ``dask.distributed.Client(...).get_executor()`` or ``mpi4py.futures.MPIPoolExecutor()`` to spread
  the tasks over the nodes of a cluster. Task functions are module-level and take only picklable
  arguments, so they run on any worker that can import polsartools and read the files.

At most ``inflight`` tasks are submitted at a time (default 3 per worker), so memory stays bounded
however many tasks there are; results are handed to ``consume`` in completion order in the calling
process (which does all the writing: GDAL files are never written from two processes).
"""
from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait


def default_workers(max_workers=None):
    if max_workers:
        return int(max_workers)
    return max(1, (os.cpu_count() or 2) - 1)


def run_tasks(fn, tasks, consume, max_workers=None, executor=None, inflight=None, desc="tasks",
              verbose=True, progress_callback=None):
    """Run ``fn(*task)`` for every task tuple and call ``consume(result)`` as results arrive."""
    tasks = list(tasks)
    n = len(tasks)
    pbar = None
    if verbose and progress_callback is None and n:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=n, desc=desc, unit="task")
        except ImportError:
            pbar = None
    done = 0

    def tick():
        nonlocal done
        done += 1
        if progress_callback:
            progress_callback(done / n)
        elif pbar:
            pbar.update(1)

    nw = default_workers(max_workers)
    try:
        if executor is None and (nw <= 1 or n <= 1):
            for t in tasks:
                consume(fn(*t))
                tick()
            return
        own = executor is None
        ex = ProcessPoolExecutor(max_workers=min(nw, n)) if own else executor
        limit = inflight or 3 * nw
        try:
            it = iter(tasks)
            pending = set()
            while True:
                while len(pending) < limit:
                    try:
                        t = next(it)
                    except StopIteration:
                        break
                    pending.add(ex.submit(fn, *t))
                if not pending:
                    break
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in fin:
                    consume(f.result())
                    tick()
        finally:
            if own:
                ex.shutdown()
    finally:
        if pbar:
            pbar.close()
