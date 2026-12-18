"""Standalone ArUco marker generator and overhead camera pose/jitter verification tool."""

import argparse
import math
import os
import time
from collections import deque
import cv2
import numpy as np

import config
from geometry import wrap_pi


def generate_marker_png(
    marker_id: int = config.ARUCO_MARKER_ID,
    filename: str = os.path.join("assets", "aruco_id0_8cm.png"),
    marker_cm: float = config.ARUCO_MARKER_SIZE_M * 100.0,
    dpi: int = 300,
) -> None:
    """Generate a 300 DPI printable DICT_4X4_50 ArUco marker with a 1.5 cm white quiet zone."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side_px = int(round((marker_cm / 2.54) * dpi))

    if hasattr(cv2.aruco, "generateImageMarker"):
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_px)
    else:
        marker_img = cv2.aruco.drawMarker(aruco_dict, marker_id, side_px)

    border_px = int(round((1.5 / 2.54) * dpi))
    canvas = cv2.copyMakeBorder(
        marker_img,
        border_px,
        border_px,
        border_px,
        border_px,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cv2.imwrite(filename, canvas)
    print(f"[OK] Saved '{filename}' (target black square: {marker_cm:.1f} x {marker_cm:.1f} cm at {dpi} DPI).")
    print("     Print at 100% scale on matte paper and verify the black square side length with a ruler.")


def run_camera_test(
    cam_index: int,
    marker_id: int,
    marker_size_m: float,
    cam_height_m: float,
    room_cx: float,
    room_cy: float,
    fx_val: float,
) -> None:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {cam_index}. Try --cam 1 or --cam 2.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win_name = "ArUco Overhead Pose Test (Q / ESC to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    half = marker_size_m / 2.0
    obj_pts = np.array([
        [-half,  half, 0.0],
        [ half,  half, 0.0],
        [ half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

    hits_window: deque = deque(maxlen=60)
    poses_window: deque = deque(maxlen=30)
    t_prev = time.perf_counter()

    print(f"[INFO] Camera {cam_index} active. Press 'Q' or 'ESC' to exit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            now = time.perf_counter()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now

            h_img, w_img = frame.shape[:2]
            K = np.array(
                [[fx_val, 0.0, w_img / 2.0], [0.0, fx_val, h_img / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)

            corners, ids, _ = detector.detectMarkers(frame)
            detected = False

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for corner, mid in zip(corners, ids.flatten()):
                    if int(mid) != marker_id:
                        continue
                    ok_pnp, rvec, tvec = cv2.solvePnP(
                        obj_pts,
                        corner.reshape(4, 2).astype(np.float32),
                        K,
                        dist_coeffs,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE,
                    )
                    if ok_pnp:
                        detected = True
                        cv2.drawFrameAxes(frame, K, dist_coeffs, rvec, tvec, marker_size_m * 0.6)
                        R, _ = cv2.Rodrigues(rvec)
                        yaw = wrap_pi(math.atan2(R[1, 0], R[0, 0]))

                        # Camera-to-room transform matching TelloArucoHAL
                        x_room = room_cx + float(tvec[0, 0])
                        y_room = room_cy - float(tvec[1, 0])
                        z_cam = float(tvec[2, 0])
                        z_room = max(0.0, cam_height_m - z_cam)

                        poses_window.append([x_room, y_room, z_room])
                        cv2.putText(
                            frame,
                            f"Room: X={x_room:.2f}m  Y={y_room:.2f}m  Z={z_room:.2f}m  Yaw={math.degrees(yaw):+.1f}deg",
                            (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2,
                        )
                        cv2.putText(
                            frame,
                            f"Cam->Marker dist (tvec_z): {z_cam:.2f}m",
                            (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2,
                        )
                    break

            hits_window.append(1 if detected else 0)
            det_rate = 100.0 * sum(hits_window) / max(len(hits_window), 1)

            if not detected:
                cv2.putText(
                    frame,
                    f"Marker ID {marker_id} NOT DETECTED",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            jitter_str = "--"
            if len(poses_window) >= 10:
                std_xyz = np.std(np.array(poses_window), axis=0) * 100.0
                jitter_str = f"std=({std_xyz[0]:.1f}, {std_xyz[1]:.1f}, {std_xyz[2]:.1f}) cm"

            color_rate = (0, 255, 0) if det_rate >= 85.0 else (0, 165, 255)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Detect Rate: {det_rate:.0f}% | {jitter_str}",
                (12, h_img - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color_rate, 2,
            )

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ArUco marker generator and overhead camera pose verification")
    parser.add_argument("--generate", action="store_true", help="Generate printable ArUco marker PNG")
    parser.add_argument("--out", default=os.path.join("assets", "aruco_id0_8cm.png"), help="Output PNG path")
    parser.add_argument("--cam", type=int, default=config.ARUCO_CAMERA_INDEX, help="OpenCV camera index")
    parser.add_argument("--id", type=int, default=config.ARUCO_MARKER_ID, help="ArUco marker ID")
    parser.add_argument("--size", type=float, default=config.ARUCO_MARKER_SIZE_M, help="Black square side length (m)")
    parser.add_argument("--height", type=float, default=config.CAMERA_HEIGHT_M, help="Camera height above floor (m)")
    parser.add_argument("--fx", type=float, default=config.ARUCO_FX, help="Camera focal length (px)")
    args = parser.parse_args()

    if args.generate:
        generate_marker_png(marker_id=args.id, filename=args.out, marker_cm=args.size * 100.0)
    else:
        run_camera_test(
            cam_index=args.cam,
            marker_id=args.id,
            marker_size_m=args.size,
            cam_height_m=args.height,
            room_cx=config.ROOM_CENTER_XY[0],
            room_cy=config.ROOM_CENTER_XY[1],
            fx_val=args.fx,
        )
