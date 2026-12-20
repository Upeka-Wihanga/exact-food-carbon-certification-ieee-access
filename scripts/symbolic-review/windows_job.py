"""Bound benchmark process trees and read their Windows peak commit charge."""

from ctypes import Structure, WinDLL, byref, c_longlong, c_size_t, get_last_error, sizeof, WinError
from ctypes.wintypes import BOOL, DWORD, HANDLE, LPVOID


class BasicLimits(Structure):
    _fields_ = [
        ("ProcessUserTimeLimit", c_longlong), ("JobUserTimeLimit", c_longlong), ("LimitFlags", DWORD),
        ("MinimumWorkingSetSize", c_size_t), ("MaximumWorkingSetSize", c_size_t), ("ActiveProcessLimit", DWORD),
        ("Affinity", c_size_t), ("PriorityClass", DWORD), ("SchedulingClass", DWORD),
    ]


class IoCounters(Structure):
    _fields_ = [(name, c_longlong) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                               "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class ExtendedLimits(Structure):
    _fields_ = [("basic", BasicLimits), ("io", IoCounters), ("process_memory", c_size_t), ("job_memory", c_size_t),
                ("peak_process_memory", c_size_t), ("peak_job_memory", c_size_t)]


kernel = WinDLL("kernel32", use_last_error=True)
kernel.CreateJobObjectW.argtypes = (LPVOID, LPVOID)
kernel.CreateJobObjectW.restype = HANDLE
kernel.SetInformationJobObject.argtypes = (HANDLE, DWORD, LPVOID, DWORD)
kernel.SetInformationJobObject.restype = BOOL
kernel.QueryInformationJobObject.argtypes = (HANDLE, DWORD, LPVOID, DWORD, LPVOID)
kernel.QueryInformationJobObject.restype = BOOL
kernel.AssignProcessToJobObject.argtypes = (HANDLE, HANDLE)
kernel.AssignProcessToJobObject.restype = BOOL
kernel.TerminateJobObject.argtypes = (HANDLE, DWORD)
kernel.TerminateJobObject.restype = BOOL
kernel.OpenProcess.argtypes = (DWORD, BOOL, DWORD)
kernel.OpenProcess.restype = HANDLE
kernel.CloseHandle.argtypes = (HANDLE,)
kernel.CloseHandle.restype = BOOL


def checked(result):
    if not result:
        raise WinError(get_last_error())
    return result


class ProcessTree:
    def __init__(self, memory_bytes):
        self.memory_bytes = memory_bytes

    def __enter__(self):
        self.handle = checked(kernel.CreateJobObjectW(None, None))
        limits = ExtendedLimits()
        # Impose a job-wide commit ceiling and terminate descendants when its handle closes.
        limits.basic.LimitFlags = 0x0200 | 0x2000
        limits.job_memory = self.memory_bytes
        try:
            checked(kernel.SetInformationJobObject(self.handle, 9, byref(limits), sizeof(limits)))
        except OSError:
            kernel.CloseHandle(self.handle)
            raise
        return self

    def attach(self, pid):
        process = checked(kernel.OpenProcess(0x0100 | 0x0001, False, pid))
        try:
            checked(kernel.AssignProcessToJobObject(self.handle, process))
        finally:
            kernel.CloseHandle(process)

    def terminate(self):
        checked(kernel.TerminateJobObject(self.handle, 1))

    def peak_bytes(self):
        limits = ExtendedLimits()
        checked(kernel.QueryInformationJobObject(self.handle, 9, byref(limits), sizeof(limits), None))
        return limits.peak_job_memory

    def __exit__(self, *_):
        kernel.CloseHandle(self.handle)
