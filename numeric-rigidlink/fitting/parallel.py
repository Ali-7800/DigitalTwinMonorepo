"""Persistent candidate workers, each bound to one Warp device."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from multiprocessing import get_context


def _initialize(score, device, initialize_device):
    global _score
    if initialize_device is not None:
        initialize_device(device)
    _score = score


def _evaluate(parameters, label):
    return _score(parameters, label)


@contextmanager
def candidate_evaluator(devices, workers, score, initialize_device=None):
    with ExitStack() as stack:
        pools = []
        for index, device in enumerate(devices):
            count = workers // len(devices) + int(index < workers % len(devices))
            if count:
                pools.append(
                    stack.enter_context(
                        ProcessPoolExecutor(
                            max_workers=count,
                            mp_context=get_context("spawn"),
                            initializer=_initialize,
                            initargs=(score, device, initialize_device),
                        )
                    )
                )

        def evaluate(population, generation):
            futures = []
            for i, parameters in enumerate(population):
                index = i % len(pools)
                label = f"{generation} | candidate {i + 1}/{len(population)} | {devices[index]}"
                futures.append(pools[index].submit(_evaluate, parameters, label))
            return [future.result() for future in futures]

        yield evaluate
