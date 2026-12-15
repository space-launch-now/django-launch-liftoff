"""Test helper: is a process still running?"""

import os
import sys


def pid_alive(pid):
    if sys.platform == "win32":
        # ``tasklist`` still lists a terminated process while any handle to it stays open, so ask
        # for its exit code: a process that has ended has one, a live one reports STILL_ACTIVE.
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # ERROR_INVALID_PARAMETER (87) means no such process. Any other error (access denied)
            # says nothing about the process, so it counts as alive.
            return ctypes.get_last_error() != 87
        try:
            code = ctypes.c_ulong()
            return (
                bool(kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)))
                and code.value == 259
            )
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
