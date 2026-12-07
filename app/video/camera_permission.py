"""
app/video/camera_permission.py
─────────────────────────────────────────────────────────────────────────────
macOS AVFoundation Camera Authorization Handler for MindBloom P6.

Handles macOS camera authorization (TCC / AVFoundation) safely for both
the main thread and secondary worker threads (such as FastAPI / Uvicorn threads).

Key Responsibilities:
1. Query AVAuthorizationStatus for AVMediaTypeVideo using native ctypes
   calls into AVFoundation on macOS (Darwin).
2. Distinguish the 4 states:
   - 0: Not Determined (AVAuthorizationStatusNotDetermined)
   - 1: Restricted (AVAuthorizationStatusRestricted)
   - 2: Denied (AVAuthorizationStatusDenied)
   - 3: Authorized (AVAuthorizationStatusAuthorized)
3. Ensure authorization is actually verified and granted BEFORE enabling
   OPENCV_AVFOUNDATION_SKIP_AUTH=1 (preventing secondary thread runloop errors
   in OpenCV without bypassing security checks).
4. Provide actionable error reporting and recovery guidance if permissions
   are not granted.
5. Provide safe no-ops on Linux and Windows platforms.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# AVAuthorizationStatus constants from AVFoundation/AVCaptureDevice.h
AV_AUTH_STATUS_NOT_DETERMINED = 0
AV_AUTH_STATUS_RESTRICTED = 1
AV_AUTH_STATUS_DENIED = 2
AV_AUTH_STATUS_AUTHORIZED = 3

AUTH_STATUS_NAMES = {
    AV_AUTH_STATUS_NOT_DETERMINED: "not_determined",
    AV_AUTH_STATUS_RESTRICTED: "restricted",
    AV_AUTH_STATUS_DENIED: "denied",
    AV_AUTH_STATUS_AUTHORIZED: "authorized",
}


def get_macos_camera_authorization_status() -> int:
    """
    Query the AVFoundation video authorization status for the current process.

    Returns:
        Integer status code (0: Not Determined, 1: Restricted, 2: Denied, 3: Authorized).
        On non-macOS platforms, returns AV_AUTH_STATUS_AUTHORIZED (3).
    """
    if sys.platform != "darwin":
        return AV_AUTH_STATUS_AUTHORIZED

    try:
        import ctypes
        import ctypes.util

        objc_path = ctypes.util.find_library("objc")
        av_path = ctypes.util.find_library("AVFoundation")
        if not objc_path or not av_path:
            logger.warning("Could not find system objc or AVFoundation libraries.")
            return AV_AUTH_STATUS_AUTHORIZED

        objc = ctypes.cdll.LoadLibrary(objc_path)
        av = ctypes.cdll.LoadLibrary(av_path)

        objc_getClass = objc.objc_getClass
        objc_getClass.restype = ctypes.c_void_p
        objc_getClass.argtypes = [ctypes.c_char_p]

        sel_registerName = objc.sel_registerName
        sel_registerName.restype = ctypes.c_void_p
        sel_registerName.argtypes = [ctypes.c_char_p]

        cls_AVCaptureDevice = objc_getClass(b"AVCaptureDevice")
        sel_auth = sel_registerName(b"authorizationStatusForMediaType:")
        sym_video = ctypes.c_void_p.in_dll(av, "AVMediaTypeVideo")

        MsgSendFunc = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        msg_send = MsgSendFunc(ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)

        status = int(msg_send(cls_AVCaptureDevice, sel_auth, sym_video.value))
        return status
    except Exception as exc:
        logger.warning("Failed to determine macOS camera authorization status via ctypes: %s", exc)
        return -1


def is_camera_authorized() -> bool:
    """
    Returns True if camera access has been determined and authorized.
    On non-macOS platforms, returns True.
    """
    if sys.platform != "darwin":
        return True
    return get_macos_camera_authorization_status() == AV_AUTH_STATUS_AUTHORIZED


def ensure_camera_authorization(probe_on_main: bool = True) -> Tuple[bool, str, Optional[str]]:
    """
    Verifies that camera access is authorized for the application process.

    Returns:
        (authorized: bool, status_description: str, recovery_guidance: Optional[str])
    """
    if sys.platform != "darwin":
        return True, "Platform does not require AVFoundation authorization.", None

    status = get_macos_camera_authorization_status()

    # If status is not determined and we are running on the main thread,
    # attempt a brief main-thread probe to trigger the OS authorization flow.
    if status == AV_AUTH_STATUS_NOT_DETERMINED:
        is_main_thread = threading.current_thread() is threading.main_thread()
        if probe_on_main and is_main_thread:
            logger.info("macOS camera authorization is not determined; probing from main thread...")
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    cap.release()
                status = get_macos_camera_authorization_status()
            except Exception as probe_err:
                logger.debug("Main thread camera probe error: %s", probe_err)

    if status == AV_AUTH_STATUS_AUTHORIZED:
        # Camera authorization is verified for this process!
        # Now, and ONLY now, we configure OPENCV_AVFOUNDATION_SKIP_AUTH=1 to prevent OpenCV
        # from trying to spin the NSRunLoop on secondary threads during requests.
        os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
        return True, "macOS camera access authorized.", None

    if status == AV_AUTH_STATUS_DENIED:
        return (
            False,
            "macOS camera access has been explicitly denied.",
            "Camera permission is denied. Please enable Camera permissions for your terminal or application in System Settings > Privacy & Security > Camera.",
        )

    if status == AV_AUTH_STATUS_RESTRICTED:
        return (
            False,
            "macOS camera access is restricted by system policy.",
            "Camera access is restricted (e.g. MDM or parental controls). Please contact your administrator.",
        )

    if status == AV_AUTH_STATUS_NOT_DETERMINED:
        return (
            False,
            "macOS camera authorization has not been granted (status: not determined).",
            "Camera authorization has not been granted. Please open Terminal or your application and grant camera permission when prompted, or configure System Settings > Privacy & Security > Camera.",
        )

    return (
        False,
        f"macOS camera authorization status is unknown ({status}).",
        "Please verify camera permissions in System Settings > Privacy & Security > Camera.",
    )


def initialize_camera_authorization() -> None:
    """
    Idempotent startup initializer. Called on main thread during application startup.
    """
    if sys.platform != "darwin":
        return

    try:
        authorized, desc, guidance = ensure_camera_authorization(probe_on_main=True)
        if authorized:
            logger.info("macOS camera authorization verified: %s (OPENCV_AVFOUNDATION_SKIP_AUTH enabled safely)", desc)
        else:
            logger.warning("macOS camera authorization check: %s Guidance: %s", desc, guidance)
    except Exception as exc:
        logger.warning("Unexpected error during camera authorization initialization: %s", exc)
