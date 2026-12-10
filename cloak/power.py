import ctypes
import logging
import sys

log = logging.getLogger(__name__)

# From processthreadsapi.h.
PROCESS_POWER_THROTTLING = 4  # the PROCESS_INFORMATION_CLASS value
THROTTLING_VERSION = 1
THROTTLE_EXECUTION_SPEED = 0x1


class _ThrottlingState(ctypes.Structure):
    _fields_ = (
        ("version", ctypes.c_ulong),
        ("control_mask", ctypes.c_ulong),
        ("state_mask", ctypes.c_ulong),
    )


def disable_power_throttling() -> None:
    """Ask Windows to run this process at full speed, for as long as it lives.

    Windows may slow a process down to save power even on mains. Here that took the tracker from
    about 50 ms a frame to between 110 and 250 ms.
    """
    if sys.platform != "win32":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    )
    # The control bit selects the setting; leaving its state bit clear turns throttling off.
    state = _ThrottlingState(THROTTLING_VERSION, THROTTLE_EXECUTION_SPEED, 0)
    if not kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(),
        PROCESS_POWER_THROTTLING,
        ctypes.byref(state),
        ctypes.sizeof(state),
    ):
        log.debug("could not disable power throttling: error %d", ctypes.get_last_error())
