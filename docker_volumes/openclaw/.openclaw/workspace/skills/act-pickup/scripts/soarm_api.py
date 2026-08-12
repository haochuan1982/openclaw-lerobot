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

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

SCRIPT_DIR = Path(__file__).resolve().parent

# CameraManager / ACTModelInference live alongside this file in scripts/.
sys.path.insert(0, str(SCRIPT_DIR))
from CameraManager import CameraManager
from ActModel import ACTModelInference


SKILL_DIR = SCRIPT_DIR.parent
REFERENCES_DIR = SKILL_DIR / "references"
URDF_PATH = REFERENCES_DIR / "so101_new_calib.urdf"
CONFIG_PATH = Path(os.getenv("SOARM_CONFIG", str(REFERENCES_DIR / "config.yaml")))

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
    model.setdefault("device", "GPU")
    cfg["model"] = model
    cfg["cameras"] = cfg.get("cameras") or {}
    cfg["pick"] = cfg.get("pick") or {}
    return cfg


CONFIG = _load_config()
MODEL_CONFIG = CONFIG["model"]
# name -> OpenCV device id (/dev/videoN); names must match the model's image inputs.
CAMERA_MAPPING = CONFIG["cameras"]
CONTROL_FREQUENCY = int(CONFIG["pick"].get("control_frequency", 30))  # Hz
ACTION_QUEUE_THRESHOLD = int(CONFIG["pick"].get("action_queue_threshold", 1))
PICK_MAX_STEPS = int(CONFIG["pick"].get("max_steps", 30 * CONTROL_FREQUENCY))  # ~30 s cap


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
        self.cameras: CameraManager | None = None
        self.model: ACTModelInference | None = None
        self.ready = False
        self.error: str | None = None

    def ensure_ready(self) -> None:
        with self.lock:
            if self.ready:
                return
            try:
                self.cameras = CameraManager(CAMERA_MAPPING)
                time.sleep(1.0)  # let camera reader threads warm up
                self.model = ACTModelInference(
                    MODEL_CONFIG["model_path"],
                    device=MODEL_CONFIG["device"],
                )
                self.ready = True
                self.error = None
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                self.close()
                raise

    def close(self) -> None:
        if self.cameras is not None:
            try:
                self.cameras.close()
            except Exception:  # noqa: BLE001, S110
                pass
        self.cameras = None
        self.model = None
        self.ready = False

    def _read_inputs(self, controller: SoArmController) -> dict[str, Any] | None:
        # ACTModelInference does its own preprocessing, so it wants the normalized
        # joint state (as the policy was trained) and raw BGR camera frames.
        frames = self.cameras.read_frames(max_age=0.1)
        if frames is None:
            return None
        state = controller.read_state_normalized()
        return {"state": state, "images": frames}

    def run(self, controller: SoArmController, stop_event: threading.Event) -> dict:
        self.ensure_ready()

        result_queue: queue.Queue = queue.Queue()
        current_inputs: dict[str, Any] = {}
        inference_busy = [False]
        infer_stop = threading.Event()

        def run_inference() -> None:
            if result_queue.qsize() < ACTION_QUEUE_THRESHOLD and not inference_busy[0] and current_inputs:
                inference_busy[0] = True
                try:
                    actions = self.model.infer(current_inputs["state"], current_inputs["images"])
                    for action in actions:
                        result_queue.put(action)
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
        with controller.lock:
            try:
                while not stop_event.is_set(): # and step < PICK_MAX_STEPS:
                    loop_start = time.time()
                    inputs = self._read_inputs(controller)
                    if inputs is None:
                        time.sleep(0.01)
                        continue
                    current_inputs = inputs
                    try:
                        action = result_queue.get(timeout=1.0)
                    except queue.Empty:
                        continue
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
    def __init__(self, port: str, robot_id: str, skip_calibration: bool):
        self.lock = threading.Lock()
        self.has_fk = pin is not None
        if self.has_fk:
            self.model = pin.buildModelFromUrdf(str(URDF_PATH))
            self.data = self.model.createData()
            self.frame_id = self.model.getFrameId(EE_FRAME)
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                calibration_dir=REFERENCES_DIR,
                disable_torque_on_disconnect=True,
                use_degrees=False,
            )
        )
        self.robot.connect(calibrate=not skip_calibration)

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()

    def read_state_normalized(self) -> np.ndarray:
        observation = self.robot.get_observation()
        return np.array([observation[f"{name}.pos"] for name in JOINTS], dtype=np.float32)

    def send_action_normalized(self, action: np.ndarray) -> None:
        action_dict = {f"{name}.pos": float(action[i]) for i, name in enumerate(JOINTS)}
        self.robot.send_action(action_dict)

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
    def _observation_to_q(self, observation: dict[str, float]) -> np.ndarray:
        # Robot observations are normalized: body joints span [-100, 100] and the
        # gripper [0, 100]. Map each linearly onto the URDF joint limits (radians).
        q = np.zeros(self.model.nq)
        for i, joint in enumerate(ARM_JOINTS):
            lower = self.model.lowerPositionLimit[i]
            upper = self.model.upperPositionLimit[i]
            norm = float(observation[f"{joint}.pos"])
            q[i] = lower + (norm + 100.0) / 200.0 * (upper - lower)
        q[5] = self._gripper_pct_to_rad(observation["gripper.pos"])
        return np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

    def _degrees_to_q(self, angles: list[float]) -> np.ndarray:
        # move_joints inputs: body joints in degrees, gripper in [0, 100].
        q = np.zeros(self.model.nq)
        for i in range(len(ARM_JOINTS)):
            q[i] = np.deg2rad(angles[i])
        q[5] = self._gripper_pct_to_rad(angles[5])
        return np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

    def _q_to_normalized(self, q: np.ndarray) -> dict[str, float]:
        # Inverse of _observation_to_q: radians -> normalized units for send_action.
        action: dict[str, float] = {}
        for i, joint in enumerate(ARM_JOINTS):
            lower = self.model.lowerPositionLimit[i]
            upper = self.model.upperPositionLimit[i]
            rng = upper - lower
            norm = 0.0 if rng == 0 else (float(q[i]) - lower) / rng * 200.0 - 100.0
            action[f"{joint}.pos"] = float(np.clip(norm, -100.0, 100.0))
        action["gripper.pos"] = self._gripper_rad_to_pct(float(q[5]))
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
        observation = self.robot.get_observation()  # normalized units
        if not self.has_fk:
            return None, None
        q = self._observation_to_q(observation)
        xyz = self._fk_position(q)
        return q, xyz

    @staticmethod
    def _xyz_list(xyz: np.ndarray | None) -> list | None:
        return xyz.tolist() if xyz is not None else None

    def status(self) -> dict:
        with self.lock:
            q, xyz = self._read_state()
            if q is not None:
                joints = self._q_to_degrees(q)
            else:
                # No URDF model: fall back to the raw normalized observation.
                joints = self.robot.get_observation()
            return {
                "connected": self.robot.is_connected,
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
            self.robot.send_action(self._q_to_normalized(q))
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
    # Selects references/<SOARM_ID>.json as the calibration file (see SoArmController).
    robot_id = os.getenv("SOARM_ID", "robot_calibration")
    skip_calibration = os.getenv("SOARM_SKIP_CALIBRATION", "1") != "0"
    controller = SoArmController(port=port, robot_id=robot_id, skip_calibration=skip_calibration)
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
                "connected": controller.robot.is_connected,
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
