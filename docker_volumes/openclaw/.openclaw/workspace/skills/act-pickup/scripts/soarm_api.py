#!/usr/bin/env python3

from __future__ import annotations

import atexit
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from flask import Flask, jsonify, request

try:
    import pinocchio as pin
except ImportError:  # pinocchio only powers the optional XYZ end-effector readout
    pin = None

from physicalai.capture import CameraType, ColorMode, SharedCamera
from physicalai.capture.errors import CaptureError

SCRIPT_DIR = Path(__file__).resolve().parent

# lerobot_arm_controller / model_utils live alongside this file in scripts/.
sys.path.insert(0, str(SCRIPT_DIR))
from lerobot_arm_controller import LeRobotArmController
from model_utils import load_inference_model


SKILL_DIR = SCRIPT_DIR.parent
REFERENCES_DIR = SKILL_DIR / "references"
URDF_PATH = REFERENCES_DIR / "so101_new_calib.urdf"
CONFIG_PATH = Path(os.getenv("SOARM_CONFIG", str(REFERENCES_DIR / "config.yaml")))
CALIBRATION_PATH = Path(
    os.getenv("SOARM_CALIBRATION", str(REFERENCES_DIR / "robot_calibration.json"))
)

EE_FRAME = "gripper_frame_link"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]
DEFAULT_SPEED = 0.2
STEP_DELAY_S = 0.05

# ACT pick pipeline config (mirrors ~/workspace/finetune/pipeline/main.py).
# Model settings, camera list, and loop tuning live in config.yaml.
def _load_config() -> dict:
    with open(CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh) or {}
    model = dict(cfg.get("model") or {})
    model_path = Path(model.get("model_path", "references/openvino"))
    if not model_path.is_absolute():
        model_path = SKILL_DIR / model_path
    model["model_path"] = str(model_path)
    model.setdefault("policy_name", "act")
    model.setdefault("backend", "openvino")
    model.setdefault("device", "GPU")
    cfg["model"] = model
    cfg["cameras"] = cfg.get("cameras") or {}
    cfg["pick"] = cfg.get("pick") or {}
    return cfg


CONFIG = _load_config()
MODEL_CONFIG = CONFIG["model"]
# name -> SharedCamera spec (driver + fingerprint/serial_number + payload);
# names must match the model's image inputs (images.<name> in manifest.json).
CAMERA_CONFIGS = CONFIG["cameras"]
CONTROL_FREQUENCY = int(CONFIG["pick"].get("control_frequency", 30))  # Hz
ACTION_QUEUE_THRESHOLD = int(CONFIG["pick"].get("action_queue_threshold", 1))
PICK_MAX_STEPS = int(CONFIG["pick"].get("max_steps", 30 * CONTROL_FREQUENCY))  # ~30 s cap

_DRIVER_TO_CAMERA_TYPE = {
    "usb_camera": CameraType.UVC,
    "realsense": CameraType.REALSENSE,
    "basler": CameraType.BASLER,
}


def _build_shared_camera(config: dict[str, Any]) -> SharedCamera:
    """Build a SharedCamera subscriber from one `cameras:` entry in config.yaml."""
    driver = config["driver"]
    try:
        camera_type = _DRIVER_TO_CAMERA_TYPE[driver]
    except KeyError:
        raise ValueError(f"unsupported camera driver {driver!r}") from None

    payload = config.get("payload") or {}
    camera_kwargs = {k: v for k, v in payload.items() if v is not None}
    if camera_type == CameraType.UVC:
        camera_kwargs["device"] = config["fingerprint"]
    else:
        camera_kwargs["serial_number"] = config["serial_number"]

    return SharedCamera(
        camera_type,
        color_mode=ColorMode.RGB,
        validate_on_connect=True,
        overwrite_settings=True,
        idle_timeout=5.0,
        **camera_kwargs,
    )


class PickTaskManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.last_result: dict | None = None
        self._stop = threading.Event()

    def status(self) -> dict:
        with self.lock:
            return {"running": self.running, "last_result": self.last_result}

    def stop(self) -> bool:
        with self.lock:
            if not self.running:
                return False
            self._stop.set()
            return True

    def start(self, worker) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.last_result = None
            self._stop.clear()
            stop_event = self._stop

        def runner() -> None:
            try:
                result = worker(stop_event)
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": str(exc)}
            with self.lock:
                self.running = False
                self.last_result = result

        threading.Thread(target=runner, daemon=True).start()
        return True


class ActPickEngine:
    """Runs the ACT inference pick loop, mirroring the reference pipeline."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        # keyed by the policy input name, e.g. "images.top"
        self.cameras: dict[str, SharedCamera] = {}
        self.model: Any | None = None
        self.ready = False
        self.error: str | None = None
        self.result_queue: queue.Queue | None = None

    def ensure_ready(self) -> None:
        with self.lock:
            if self.ready:
                return
            try:
                for name, cam_cfg in CAMERA_CONFIGS.items():
                    cam = _build_shared_camera(cam_cfg)
                    self.cameras[f"images.{name}"] = cam
                    cam.connect()
                    time.sleep(1.0)  # camera warmup
                    print(f"✓ Camera '{name}' connected")
                self.model = load_inference_model(MODEL_CONFIG)
                self.ready = True
                self.error = None
                self.result_queue = queue.Queue()
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                self.close()
                raise

    def close(self) -> None:
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001, S110
                pass
        self.cameras = {}
        self.model = None
        self.ready = False


    def _read_inputs(self, controller: SoArmController) -> dict[str, np.ndarray]:
        with controller.lock:
            state = controller.read_state_normalized()
        inputs: dict[str, Any] = {"state": state[np.newaxis]}  # [6] -> [1, 6]
        for key, cam in self.cameras.items():
            frame = cam.read_latest()
            inputs[key] = np.ascontiguousarray(
                frame.data.transpose(2, 0, 1).astype(np.float32)[np.newaxis] / 255
            )
        return inputs

    def run(self, controller: SoArmController, stop_event: threading.Event) -> dict:
        self.ensure_ready()

        print("ok ensure ready")
        current_inputs: dict[str, np.ndarray] = {}
        inference_busy = [False]
        infer_stop = threading.Event()

        def run_inference() -> None:
            if self.result_queue.qsize() < ACTION_QUEUE_THRESHOLD and not inference_busy[0] and current_inputs:
                inference_busy[0] = True
                try:
                    actions = self.model.predict_action_chunk(dict(current_inputs))
                    for action in actions:
                        self.result_queue.put(action)
                finally:
                    inference_busy[0] = False

        def infer_loop() -> None:
            while not infer_stop.is_set():
                try:
                    run_inference()
                except Exception as exc:  # noqa: BLE001
                    print(f"Inference error: {exc}")
                time.sleep(0.01)

        infer_thread = threading.Thread(target=infer_loop, daemon=True)
        infer_thread.start()

        step = 0
        try:
            while not stop_event.is_set(): # and step < PICK_MAX_STEPS:
                loop_start = time.time()

                if self.result_queue.qsize() < ACTION_QUEUE_THRESHOLD and not inference_busy[0]:
                    current_inputs = self._read_inputs(controller)
                elif self.result_queue.qsize() > 90 and current_inputs:
                    current_inputs = {}

                try:
                    action = self.result_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                with controller.lock:
                    controller.send_action_normalized(np.asarray(action, dtype=np.float32))
                step += 1
                elapsed = time.time() - loop_start
                time.sleep(max(0.0, (1.0 / CONTROL_FREQUENCY) - elapsed))
        finally:
            infer_stop.set()
            infer_thread.join(timeout=1.0)

        return {
            "ok": True,
            "message": "抓取任务完成",
            "steps": step,
            "stopped": stop_event.is_set(),
        }

class SoArmController:
    def __init__(self, port: str, calibration_path: Path):
        self.lock = threading.Lock()
        self.has_fk = pin is not None
        if self.has_fk:
            self.model = pin.buildModelFromUrdf(str(URDF_PATH))
            self.data = self.model.createData()
            self.frame_id = self.model.getFrameId(EE_FRAME)
        self.robot = LeRobotArmController(port=port, calibration_path=str(calibration_path))
        self.robot.connect()

    def close(self) -> None:
        if self.robot.is_connected():
            self.robot.disconnect()

    def is_connected(self) -> bool:
        return self.robot.is_connected()

    def read_state_normalized(self) -> np.ndarray | None:
        # LeRobotArmController returns the 6 joints in normalized units
        # (body [-100, 100], gripper [0, 100]) or None on a read timeout.
        return self.robot.read_joint_positions()

    def send_action_normalized(self, action: np.ndarray) -> None:
        self.robot.send_joint_positions(np.asarray(action, dtype=np.float32))

    def _fk_position(self, q: np.ndarray) -> np.ndarray:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.frame_id].translation.copy()

    def _gripper_pct_to_rad(self, gripper_pct: float) -> float:
        lower = self.model.lowerPositionLimit[5]
        upper = self.model.upperPositionLimit[5]
        return lower + (gripper_pct / 100.0) * (upper - lower)

    def _gripper_rad_to_pct(self, gripper_rad: float) -> float:
        lower = self.model.lowerPositionLimit[5]
        upper = self.model.upperPositionLimit[5]
        rng = upper - lower
        if rng == 0:
            return 0.0
        return float(np.clip((gripper_rad - lower) / rng * 100.0, 0.0, 100.0))

    # --- Unit conversions. Internally everything is radians; radians are tied to
    #     the URDF joint limits. The robot bus is normalized (use_degrees=False),
    #     so send/receive convert normalized <-> radians at the boundary. ---
    def _state_to_q(self, state: np.ndarray) -> np.ndarray:
        # Robot observations are normalized: body joints span [-100, 100] and the
        # gripper [0, 100]. Map each linearly onto the URDF joint limits (radians).
        q = np.zeros(self.model.nq)
        for i in range(len(ARM_JOINTS)):
            lower = self.model.lowerPositionLimit[i]
            upper = self.model.upperPositionLimit[i]
            norm = float(state[i])
            q[i] = lower + (norm + 100.0) / 200.0 * (upper - lower)
        q[5] = self._gripper_pct_to_rad(float(state[5]))
        return np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

    def _degrees_to_q(self, angles: list[float]) -> np.ndarray:
        # move_joints inputs: body joints in degrees, gripper in [0, 100].
        q = np.zeros(self.model.nq)
        for i in range(len(ARM_JOINTS)):
            q[i] = np.deg2rad(angles[i])
        q[5] = self._gripper_pct_to_rad(angles[5])
        return np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

    def _q_to_normalized(self, q: np.ndarray) -> np.ndarray:
        # Inverse of _state_to_q: radians -> the normalized 6-vector send_action wants.
        action = np.zeros(len(JOINTS), dtype=np.float32)
        for i in range(len(ARM_JOINTS)):
            lower = self.model.lowerPositionLimit[i]
            upper = self.model.upperPositionLimit[i]
            rng = upper - lower
            norm = 0.0 if rng == 0 else (float(q[i]) - lower) / rng * 200.0 - 100.0
            action[i] = float(np.clip(norm, -100.0, 100.0))
        action[5] = self._gripper_rad_to_pct(float(q[5]))
        return action

    def _q_to_degrees(self, q: np.ndarray) -> dict[str, float]:
        # Radians -> the move_joints/status reporting units (degrees, gripper [0, 100]).
        report: dict[str, float] = {
            f"{joint}.pos": float(np.rad2deg(q[i])) for i, joint in enumerate(ARM_JOINTS)
        }
        report["gripper.pos"] = self._gripper_rad_to_pct(float(q[5]))
        return report

    def _read_state(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        # Returns joint positions in radians (None when the URDF model is
        # unavailable) plus the end-effector XYZ.
        state = self.robot.read_joint_positions()  # normalized units
        if state is None:
            raise RuntimeError("Failed to read joint positions from the arm.")
        if not self.has_fk:
            return None, None
        q = self._state_to_q(state)
        xyz = self._fk_position(q)
        return q, xyz

    @staticmethod
    def _xyz_list(xyz: np.ndarray | None) -> list | None:
        return xyz.tolist() if xyz is not None else None

    def status(self) -> dict:
        with self.lock:
            state = self.robot.read_joint_positions()
            if state is None:
                raise RuntimeError("Failed to read joint positions from the arm.")
            if self.has_fk:
                q = self._state_to_q(state)
                joints = self._q_to_degrees(q)
                xyz = self._fk_position(q)
            else:
                # No URDF model: fall back to the raw normalized observation.
                joints = {f"{name}.pos": float(state[i]) for i, name in enumerate(JOINTS)}
                xyz = None
            return {
                "connected": self.robot.is_connected(),
                "joints": joints,
                "xyz": self._xyz_list(xyz),
            }

    def _send_smooth_action(self, start: np.ndarray, target: np.ndarray, speed: float) -> int:
        # start/target are joint vectors in radians. Interpolate in radians and
        # convert each step to normalized units for the (normalized) robot bus.
        if speed <= 0:
            raise ValueError("speed must be > 0.")

        arm_delta = float(np.max(np.abs(target[:5] - start[:5])))
        gripper_delta = abs(float(target[5] - start[5]))
        arm_step = float(np.deg2rad(8.0 * speed))
        gripper_full = abs(float(self.model.upperPositionLimit[5] - self.model.lowerPositionLimit[5]))
        gripper_step = gripper_full * (10.0 * speed) / 100.0
        steps = max(
            1,
            int(np.ceil(arm_delta / arm_step)) if arm_step > 0 else 1,
            int(np.ceil(gripper_delta / gripper_step)) if gripper_step > 0 else 1,
        )

        for i in range(1, steps + 1):
            alpha = i / steps
            q = start + alpha * (target - start)
            self.robot.send_joint_positions(self._q_to_normalized(q))
            if i < steps:
                time.sleep(STEP_DELAY_S)
        return steps

    def move_joints(self, angles: list[float], sleep_s: float, speed: float) -> dict:
        # Inputs (see SKILL.md): the five body joints in degrees, gripper in [0, 100].
        # Converted to radians internally; _send_smooth_action feeds the normalized bus.
        if len(angles) != 6:
            raise ValueError("angles must contain 6 values.")
        if not 0.0 <= angles[5] <= 100.0:
            raise ValueError("gripper must be in [0, 100].")
        if not self.has_fk:
            raise RuntimeError(
                "move_joints requires pinocchio (URDF model) for the degree/normalized conversion."
            )

        target = self._degrees_to_q([float(v) for v in angles])
        with self.lock:
            before_q, before_xyz = self._read_state()
            steps = self._send_smooth_action(before_q, target, speed)
            if sleep_s > 0:
                time.sleep(sleep_s)
            after_q, after_xyz = self._read_state()
            return {
                "before": self._q_to_degrees(before_q),
                "before_xyz": self._xyz_list(before_xyz),
                "sent": self._q_to_degrees(target),
                "speed": speed,
                "steps": steps,
                "after": self._q_to_degrees(after_q),
                "after_xyz": self._xyz_list(after_xyz),
            }


def create_app() -> Flask:
    port = os.getenv("SOARM_PORT", "/dev/ttyACM0")
    # Calibration JSON (LeRobot format) fed to LeRobotArmController / SO101.
    controller = SoArmController(port=port, calibration_path=CALIBRATION_PATH)
    atexit.register(controller.close)

    pick_engine = ActPickEngine()
    atexit.register(pick_engine.close)
    pick_manager = PickTaskManager()

    app = Flask(__name__)
    app.config["controller"] = controller

    @app.get("/healthz")
    def healthz():
        return jsonify(
            {
                "ok": True,
                "connected": controller.is_connected(),
                "pick_ready": pick_engine.ready,
                "pick_error": pick_engine.error,
            }
        )

    @app.post("/pick")
    def pick():
        started = pick_manager.start(lambda stop_event: pick_engine.run(controller, stop_event))
        if not started:
            return jsonify({"ok": False, "message": "任务正在运行中"}), 409
        return jsonify({"ok": True, "message": "抓取任务已启动"})

    @app.post("/pick/stop")
    def pick_stop():
        stopped = pick_manager.stop()
        return jsonify({"ok": True, "stopping": stopped})

    @app.get("/joints")
    def joints():
        return jsonify(controller.status())

    @app.get("/status")
    def pick_status():
        return jsonify(pick_manager.status())

    @app.post("/move/joints")
    def move_joints():
        payload = request.get_json(force=True, silent=False) or {}
        angles = payload.get("angles")
        sleep_s = float(payload.get("sleep", 2.0))
        speed = float(payload.get("speed", DEFAULT_SPEED))
        return jsonify(controller.move_joints(angles, sleep_s, speed))

    @app.post("/disconnect")
    def disconnect():
        controller.close()
        return jsonify({"ok": True, "connected": False})

    @app.errorhandler(Exception)
    def handle_error(exc: Exception):
        return jsonify({"ok": False, "error": str(exc)}), 400

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("SOARM_API_HOST", "0.0.0.0")
    port = int(os.getenv("SOARM_API_PORT", "8000"))
    app.run(host=host, port=port, threaded=True, use_reloader=False)
