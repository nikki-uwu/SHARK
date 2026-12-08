"""Flat-load cooperative background pacer shared across SHARK background workers."""
from __future__ import annotations

import time
from typing import Any, Optional


class CooperativePacer:
    DEFAULT_BUDGET_NS, DEFAULT_PARK_NS, DEFAULT_CHECK_STRIDE = 350_000, 12_000_000, 64
    __slots__ = (
        "enabled", "budgetNs", "parkNs", "checkStride", "_hooks", "_expectedEpoch",
        "_sliceStartNs", "_checkCounter", "_passActive", "_abortRequested",
        "slices", "totalWorkNs", "maxSliceNs", "totalParkNs", "yieldCount",
    )

    def __init__(
        self,
        budgetNs: int = DEFAULT_BUDGET_NS,
        parkNs: int = DEFAULT_PARK_NS,
        checkStride: int = DEFAULT_CHECK_STRIDE,
        hooks: Any = None,
        *,
        enabled: bool = True,
    ) -> None:
        if int(budgetNs) < 0 or int(checkStride) <= 0:
            raise ValueError(f"Invalid pacer config: {budgetNs}, {checkStride}")
        self.enabled, self.budgetNs, self.parkNs, self.checkStride, self._hooks = (
            bool(enabled), int(budgetNs), int(parkNs), int(checkStride), hooks
        )
        self.reset()

    _nano_time = lambda self: int(self._hooks.nanoTime()) if self._hooks is not None else time.perf_counter_ns()
    _read_epoch = staticmethod(lambda arg, default: default if arg is None else (int(arg.get()) if hasattr(arg, "get") else int(arg)))

    def reset(self) -> None:
        self._expectedEpoch = self._sliceStartNs = self._checkCounter = self.slices = self.totalWorkNs = self.maxSliceNs = self.totalParkNs = self.yieldCount = 0
        self._passActive = self._abortRequested = False

    requestAbort, clearAbort = (lambda self: setattr(self, "_abortRequested", True)), (lambda self: setattr(self, "_abortRequested", False))

    def beginPass(self, epoch: int = 0) -> None:
        self.reset()
        self._expectedEpoch, self._sliceStartNs, self._passActive = int(epoch), self._nano_time(), True

    def beginSlice(self, epoch: Optional[int] = None) -> None:
        if epoch is not None:
            self._expectedEpoch = int(epoch)
        self._checkCounter, self._sliceStartNs, self._passActive = 0, self._nano_time(), True

    def shouldAbort(self, arg1: Any = None, arg2: Any = None) -> bool:
        return True if self._abortRequested else (
            False if (arg1 is None and arg2 is None) else (
                self._read_epoch(arg2, self._expectedEpoch) != self._read_epoch(arg1, self._expectedEpoch)
                if arg2 is not None
                else self._read_epoch(arg1, self._expectedEpoch) != self._expectedEpoch
            )
        )

    def _maybe(self, currentEpoch: Any, stride: bool, force: bool = False) -> bool:
        if self.shouldAbort(currentEpoch):
            return True
        if not self.enabled or self.parkNs <= 0 or (not force and self.budgetNs <= 0):
            return False
        if not force:
            if not self._passActive:
                self._sliceStartNs, self._passActive, self._checkCounter = self._nano_time(), True, 0
                return False
            if stride:
                self._checkCounter += 1
                if self._checkCounter < self.checkStride:
                    return False
        self._checkCounter = 0
        now_ns = self._nano_time()
        el = (now_ns - self._sliceStartNs) if (not force or self._passActive) else 0
        if (not force) and el < self.budgetNs:
            return False
        w = max(0, el)
        self.slices += 1
        self.totalWorkNs += w
        self.maxSliceNs = max(self.maxSliceNs, w)
        if self.shouldAbort(currentEpoch):
            self._passActive = False
            return True
        if self._hooks is not None:
            self._hooks.parkNanos(int(self.parkNs))
        else:
            time.sleep(float(self.parkNs) * 1e-9)
        after_ns = self._nano_time()
        self.totalParkNs += max(0, after_ns - now_ns)
        self.yieldCount += 1
        self._sliceStartNs, self._checkCounter = after_ns, 0
        self._passActive = not self.shouldAbort(currentEpoch)
        return not self._passActive

    maybeYield = lambda self, currentEpoch=None: self._maybe(currentEpoch, True)
    maybeYieldNow = lambda self, currentEpoch=None: self._maybe(currentEpoch, False)
    yieldNow = lambda self, currentEpoch=None: self._maybe(currentEpoch, False, True)

    def endPass(self) -> None:
        if not self._passActive:
            return
        w = max(0, self._nano_time() - self._sliceStartNs)
        self.slices += 1
        self.totalWorkNs += w
        self.maxSliceNs = max(self.maxSliceNs, w)
        self._passActive = False
        self._checkCounter = 0

    def dutyCycle(self) -> float:
        tot = self.totalWorkNs + self.totalParkNs
        return (float(self.totalWorkNs) / float(tot)) if tot > 0 else 0.0

    getDutyCycle = dutyCycle
    getSlices = lambda s: s.slices
    getTotalWorkNs = lambda s: s.totalWorkNs
    getMaxSliceNs = lambda s: s.maxSliceNs
    getTotalParkNs = lambda s: s.totalParkNs
    getYieldCount = lambda s: s.yieldCount
    isAbortRequested = lambda s: s._abortRequested
    isPassActive = lambda s: s._passActive


__all__ = ["CooperativePacer"]
