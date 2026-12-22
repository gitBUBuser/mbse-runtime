# SPDX-License-Identifier: Apache-2.0
"""Ties the child processes a runtime starts to the runtime's own life.

On Windows a job object with "kill on close" holds every guarded child: when the runtime exits for any reason, even
when it is killed, the operating system closes the job's handle and ends the children. Only the standard library
(`ctypes`) is used. Other hosts have no such guarantee here: children are stopped by the runtime's orderly teardown
and an `atexit` hook, so a runtime that is killed outright can leave them running.
"""

from __future__ import annotations

import ctypes
import logging
import sys

log = logging.getLogger("mbse_runtime.procguard")

SUPPORTED = sys.platform == "win32"
"""Whether this host ends a guarded child when the runtime is killed. False: only an orderly teardown stops it."""

if sys.platform == "win32":
    from ctypes import wintypes

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001

    class _BasicLimits(ctypes.Structure):
        _fields_ = (
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        )

    class _IoCounters(ctypes.Structure):
        _fields_ = tuple((name, ctypes.c_uint64) for name in ("a", "b", "c", "d", "e", "f"))

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    def _kernel() -> ctypes.WinDLL:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        return kernel


class ProcessGuard:
    """One guard per runtime: `assign` a child right after it starts, `close` at teardown (or never: the OS closes it)."""

    def __init__(self) -> None:
        self._job: int | None = None
        self._failed = False

    def assign(self, pid: int) -> bool:
        """Puts the process into the guard's job. False (and one warning) when that is not possible; never raises."""
        if sys.platform != "win32":
            return False
        return self._assign_windows(pid)

    def close(self) -> None:
        """Releases the job: every child still in it ends now."""
        if sys.platform != "win32" or self._job is None:
            return
        _kernel().CloseHandle(self._job)
        self._job = None

    def _assign_windows(self, pid: int) -> bool:
        if self._failed:
            return False
        kernel = _kernel()
        if self._job is None:
            job = kernel.CreateJobObjectW(None, None)
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            if not job or not kernel.SetInformationJobObject(job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)):
                self._failed = True
                log.warning("cannot create a job object (error %s): a child may outlive this process", ctypes.get_last_error())
                return False
            self._job = int(job)
        process = kernel.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not process:
            log.warning("cannot open process %s for the job object (error %s)", pid, ctypes.get_last_error())
            return False
        try:
            assigned = bool(kernel.AssignProcessToJobObject(self._job, process))
        finally:
            kernel.CloseHandle(process)
        if not assigned:
            log.warning("cannot add process %s to the job object (error %s)", pid, ctypes.get_last_error())
        return assigned
