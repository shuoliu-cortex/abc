"""openpi policy-server client, as an abc InferencePolicy.

Runs an openpi checkpoint served by ``openpi/scripts/serve_policy.py`` on abc's
sim tasks. Built for ``pi05_yam_abc`` (``LeRobotYamAbcDataConfig``), whose
policy speaks in end-effector poses rather than joints:

  state   [20] = per arm [x, y, z, rot6d (first two columns of R), gripper],
          left then right -- the pose of the i2rt flange (joint6 output, no
          tool offset) in that arm's own i2rt base frame, from ``yam_fk``.
  actions [H, 20] absolute poses in the same layout. The server's output
          transforms (``AbsoluteEefActions``) already undo the chunk-relative
          training targets, so nothing relative reaches this side.

abc's rollout loop is joint-space (14-D: per arm 6 joints + gripper), so this
client does the conversion both ways: FK on the sim joints with ``yam_fk`` --
the same FK the abc130k-eef labels were made with, and abc_sim's arm is the same
kinematic chain (its base sits 9.5 mm higher, which the per-arm base frame
absorbs) -- and damped-least-squares IK on that FK for every returned pose,
warm-started from the previous step. The gripper is the same 0 (closed) .. 1
(open) aperture on both sides and passes straight through.

The wire format is openpi's msgpack-numpy, which ``deploy.client`` already
speaks. Like the other remote policies the server has no prefix conditioning
and draws its own noise, so rollouts are unprefixed and ``--policy-seed`` does
not make them reproducible.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any

import numpy as np
import torch

from abc_minimal.config import OpenPIClientConfig
from abc_minimal.policy import InferencePolicy

__all__ = ["OpenPIClientPolicy", "YamEefKinematics"]

YAM_FK_INSTALL_HINT = (
    "the openpi EEF policy needs `yam_fk` (the FK the abc130k-eef labels were "
    "made with): `uv pip install 'yam-fk @ "
    "git+ssh://git@github.com/shuoliu-cortex/yam_fk.git@v0.1.0'`"
)
#: abc_sim task -> the prompt abc130k's real episodes of that task carry. The sim
#: specs phrase several tasks without articles ("turn mug right side up"); the
#: dataset prompts are the ones the checkpoint conditions on. Tasks absent here
#: either match already or have no abc130k counterpart.
ABC130K_PROMPTS = {
    "put_plastic_bottles_in_bin": "put the plastic bottles in the bin",
    "throw_plastic_bottles_in_bin": "throw the plastic bottles in the bin",
    "turn_mug_right_side_up": "turn the mug right side up",
    "sweep_away_paper_scraps_from_table": "sweep away the paper scraps from the table",
    "load_plates_into_dish_rack": "load the plates into the dish rack",
    "set_up_chess_pieces_on_board": "set up the chess pieces on the board",
    "build_wood_block_tower": "build the wood block tower",
}
ARM_DOF = 6
ARM_STATE_DIM = ARM_DOF + 1  # 6 joints + gripper, per arm in abc's joint state
ARM_EEF_DIM = 10  # xyz + rot6d + gripper, per arm in the openpi EEF state
NUM_ARMS = 2


def to_hwc_uint8(image: Any) -> np.ndarray:
    """One abc camera frame (CHW uint8, numpy or tensor) -> (H, W, 3) uint8."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"camera frame must be 3-dimensional, got shape {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


class YamEefKinematics:
    """Flange FK and IK for one YAM arm, on ``yam_fk``'s chain.

    Everything is batched over leading dims, so both arms of every world are
    solved together.
    """

    def __init__(self, config: OpenPIClientConfig):
        try:
            import yam_fk
        except ImportError as exc:
            raise RuntimeError(f"{YAM_FK_INSTALL_HINT} (import failed: {exc})") from exc
        self._yam_fk = yam_fk
        self.fk = yam_fk.YamFK(tool=yam_fk.FLANGE)
        self.axes = np.array(self.fk.model.axes, dtype=np.float64)  # (6, 3)
        self.ranges = np.array(self.fk.model.ranges, dtype=np.float64)  # (6, 2)
        self.iterations = int(config.ik_iterations)
        self.damping = float(config.ik_damping)
        self.rot_weight = float(config.ik_rotation_weight)
        self.tolerance = float(config.ik_tolerance)
        self.max_iteration_step = float(config.ik_max_iteration_step)
        self.joint_step_limit = (
            np.asarray(config.joint_step_limit, dtype=np.float64)
            if config.joint_step_limit
            else None
        )
        self.wrist_r_soft = float(config.wrist_r_soft)
        self.wrist_weight = float(config.wrist_barrier_weight)

    def pose_vec9(self, q: np.ndarray) -> np.ndarray:
        """(..., 6) joints -> (..., 9) flange pose [xyz, rot6d]."""
        return self._yam_fk.pose_to_vec9(self.fk(q))

    def _error_and_jacobian(
        self, q: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        frames = self.fk.link_poses(q)  # (N, 8, 4, 4): base, link1..5, flange, tool
        ee = frames[:, -1]
        rot_err = self._yam_fk.so3_log(
            target[:, :3, :3] @ np.swapaxes(ee[:, :3, :3], -1, -2)
        )
        err = np.concatenate(
            [target[:, :3, 3] - ee[:, :3, 3], self.rot_weight * rot_err], axis=-1
        )
        # Joint i rotates frames[:, i + 1] about its own (fixed) axis at its
        # origin, so in the base frame its column is [w x (p_ee - p_i); w].
        joint_frames = frames[:, 1 : ARM_DOF + 1]
        w = np.einsum("nijk,ik->nij", joint_frames[..., :3, :3], self.axes)
        lever = ee[:, None, :3, 3] - joint_frames[..., :3, 3]
        jac = np.concatenate([np.cross(w, lever), self.rot_weight * w], axis=-1)
        jac = np.swapaxes(jac, -1, -2)  # (N, 6, 6)
        if self.wrist_weight > 0:
            err_b, jac_b = self._wrist_barrier(frames, w)
            err = np.concatenate([err, err_b], axis=-1)
            jac = np.concatenate([jac, jac_b], axis=-2)
        return err, jac  # (N, 6[+1]), (N, 6[+1], 6)

    def _wrist_barrier(
        self, frames: np.ndarray, axes_world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One-sided residual keeping the wrist centre off joint1's axis.

        The wrist centre is link4's origin, which only joints 1-3 move. joint1's
        axis is the base z axis through the origin, so its radial distance is
        the xy norm. Above wrist_r_soft the row is zero; below it the residual
        is weight * (r_soft - r) with Jacobian weight * dr/dq.
        """
        wrist = frames[:, 4, :3, 3]
        r = np.maximum(np.hypot(wrist[:, 0], wrist[:, 1]), 1e-6)
        active = r < self.wrist_r_soft
        # dp_wrist/dq_i = w_i x (p_wrist - p_i) for joints 1-3; joints 4-6 do not move it.
        joint_pos = frames[:, 1 : ARM_DOF + 1, :3, 3]
        dp = np.cross(axes_world, wrist[:, None, :] - joint_pos)  # (N, 6, 3)
        dp[:, 3:] = 0.0
        dr = (dp[..., 0] * wrist[:, None, 0] + dp[..., 1] * wrist[:, None, 1]) / r[:, None]
        scale = np.where(active, self.wrist_weight, 0.0)
        err = (scale * (self.wrist_r_soft - r))[:, None]
        return err, (scale[:, None] * dr)[:, None, :]

    def solve(self, target_vec9: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        """(N, 9) flange poses + (N, 6) seeds -> (N, 6) joints, clipped to limits."""
        target = self._yam_fk.vec9_to_pose(np.asarray(target_vec9, dtype=np.float64))
        q = np.clip(np.asarray(q_init, dtype=np.float64), self.ranges[:, 0], self.ranges[:, 1])
        for _ in range(self.iterations):
            err, jac = self._error_and_jacobian(q, target)
            if np.abs(err).max() < self.tolerance:
                break
            # Damped least squares over every row (pose, plus the wrist barrier
            # when enabled): the barrier and the pose trade off by their weights.
            jjt = jac @ np.swapaxes(jac, -1, -2) + self.damping * np.eye(err.shape[-1])
            dq = np.einsum("nji,nj->ni", jac, np.linalg.solve(jjt, err[..., None])[..., 0])
            biggest = np.abs(dq).max(axis=-1, keepdims=True)
            dq *= np.minimum(1.0, self.max_iteration_step / np.maximum(biggest, 1e-12))
            q = np.clip(q + dq, self.ranges[:, 0], self.ranges[:, 1])
        return q

    def joints_to_eef(self, state: np.ndarray) -> np.ndarray:
        """(B, 14) abc joint state -> (B, 20) openpi EEF state."""
        arms = state.reshape(-1, NUM_ARMS, ARM_STATE_DIM)
        pose = self.pose_vec9(arms[..., :ARM_DOF])  # (B, 2, 9)
        eef = np.concatenate([pose, arms[..., ARM_DOF:]], axis=-1)
        return eef.reshape(-1, NUM_ARMS * ARM_EEF_DIM).astype(np.float32)

    def eef_chunk_to_joints(self, eef: np.ndarray, state: np.ndarray) -> np.ndarray:
        """(B, H, 20) absolute EEF poses + (B, 14) current joints -> (B, H, 14)."""
        batch, horizon = eef.shape[:2]
        poses = eef.reshape(batch, horizon, NUM_ARMS, ARM_EEF_DIM)
        q = state.reshape(batch, NUM_ARMS, ARM_STATE_DIM)[..., :ARM_DOF].reshape(-1, ARM_DOF)
        out = np.empty((batch, horizon, NUM_ARMS, ARM_STATE_DIM), dtype=np.float32)
        for k in range(horizon):
            q_ik = self.solve(poses[:, k, :, :9].reshape(-1, 9), q)
            if self.joint_step_limit is not None:
                # Rate-limit the command; the clipped q also seeds the next step.
                q_ik = q + np.clip(q_ik - q, -self.joint_step_limit, self.joint_step_limit)
            q = q_ik
            out[:, k, :, :ARM_DOF] = q.reshape(batch, NUM_ARMS, ARM_DOF)
        out[..., ARM_DOF] = np.clip(poses[..., 9], 0.0, 1.0)
        return out.reshape(batch, horizon, NUM_ARMS * ARM_STATE_DIM)


class OpenPIClientPolicy(InferencePolicy):
    """An openpi EEF policy server, behind abc's 14-D joint inference contract.

    One observation (state ``(14,)``, images ``(3, H, W)``) or a batch of worlds
    (state ``(B, 14)``, images ``(B, 3, H, W)``) in, one joint chunk per world
    out. A batch costs one round trip per world. The ``(checkpoint, config,
    device)`` signature matches the local policies; checkpoint and device are
    unused, since the server holds the weights.
    """

    prefix = "openpi"

    def __init__(
        self,
        checkpoint: Any = None,
        config: Any = None,
        device: str = "cpu",
        model_config: OpenPIClientConfig | None = None,
    ):
        from deploy.client.websocket_client_policy import WebsocketClientPolicy

        self.config = config
        self.model_config = model_config if model_config is not None else config.openpi
        m = self.model_config
        # Nothing runs locally; the shared InferencePolicy helpers read it.
        self.device = torch.device("cpu")
        self.camera_keys = tuple(m.camera_keys)
        self.camera_fields = m.camera_fields()
        self.state_dim = int(m.state_dim)
        self.action_dim = int(m.action_dim)
        self.chunk_length = int(m.chunk_length)
        self.trained_max_prefix = 0  # no prefix conditioning
        self.norm_stats = None  # the server unnormalizes
        self._prompt = str(getattr(config, "prompt", "") or "")
        self._fast_inference_enabled = False
        self._warned: set[str] = set()
        # RTC infers on a worker thread; one send/recv must not interleave.
        self._exchange_lock = threading.Lock()

        self.kinematics = YamEefKinematics(m)
        # Per-world, per-arm grasp latch for gripper_mode="hysteresis"; None
        # until the first chunk of an episode (see reset_episode).
        self._grip_latched: np.ndarray | None = None
        # The latch carried into the next chunk is the one after the last
        # action the rollout loop actually executes from this chunk.
        self._executed_per_chunk = int(getattr(config, "execute_chunk_dim", self.chunk_length))
        print(f"[{self.prefix}] waiting for the policy server at {m.host}:{m.port}", flush=True)
        self.client = WebsocketClientPolicy(host=m.host, port=m.port, api_key=m.api_key)
        print(
            f"[{self.prefix}] connected; server metadata: {self.client.get_server_metadata()}",
            flush=True,
        )

    def close(self) -> None:
        self.client.close()

    def _warn_once(self, key: str, message: str) -> None:
        if key in self._warned:
            return
        self._warned.add(key)
        warnings.warn(f"[{self.prefix}] {message}", RuntimeWarning, stacklevel=3)

    def set_prompt(self, prompt: str) -> None:
        self._prompt = str(prompt)

    def reset_episode(self) -> None:
        """Forget per-episode state (the grasp latch). Called after each env reset."""
        self._grip_latched = None

    def _latch_grippers(self, actions: np.ndarray) -> np.ndarray:
        """Apply gripper hysteresis to (B, H, 14) joint actions, in place.

        Closed-latched steps command 0 (full squeeze); unlatched steps keep the
        policy's aperture. The latch persists across chunks.
        """
        m = self.model_config
        grip = actions[..., ARM_DOF :: ARM_STATE_DIM]  # (B, H, 2) view
        batch, horizon = grip.shape[:2]
        latched = (
            np.zeros((batch, NUM_ARMS), dtype=bool)
            if self._grip_latched is None or self._grip_latched.shape[0] != batch
            else self._grip_latched.copy()
        )
        carried = latched.copy()
        for k in range(horizon):
            cmd = grip[:, k].copy()
            latched = np.where(latched, cmd <= m.gripper_open_above, cmd < m.gripper_close_below)
            grip[:, k] = np.where(latched, 0.0, cmd)
            if k == min(self._executed_per_chunk, horizon) - 1:
                carried = latched.copy()
        self._grip_latched = carried
        return actions

    def enable_fast_inference(self, *args: Any, **kwargs: Any) -> None:
        """No-op: compilation belongs to the process holding the weights."""
        self._warn_once("fast_inference", "--fast-inference is a no-op for a remote policy")

    def warmup_rtc(self, *args: Any, **kwargs: Any) -> None:
        """No-op: there is no prefix-conditioned sampler to warm."""

    def _remote_infer(
        self, eef_state: np.ndarray, images: dict[str, np.ndarray], prompt: str
    ) -> np.ndarray:
        request = {
            "state": eef_state,
            "images": {self.camera_fields[cam]: images[cam] for cam in self.camera_keys},
            "prompt": prompt,
        }
        with self._exchange_lock:
            response = self.client.infer(request)
        actions = np.asarray(response["actions"], dtype=np.float32)
        expected = NUM_ARMS * ARM_EEF_DIM
        if actions.ndim != 2 or actions.shape[1] != expected:
            raise ValueError(
                f"openpi server returned actions of shape {actions.shape}; expected "
                f"(horizon, {expected}) absolute EEF poses -- is it serving a "
                "LeRobotYamAbcDataConfig checkpoint (e.g. pi05_yam_abc)?"
            )
        if actions.shape[0] < self.chunk_length:
            raise ValueError(
                f"openpi server returns {actions.shape[0]}-step chunks; pass "
                f"--openpi.chunk-length {actions.shape[0]}"
            )
        return actions[: self.chunk_length]

    def infer(
        self,
        obs: dict[str, Any],
        noise: np.ndarray | None = None,
        action_prefix: np.ndarray | None = None,
        prefix_length: int | None = 0,
    ) -> np.ndarray:
        if action_prefix is not None and prefix_length:
            self._warn_once(
                "prefix",
                f"ignoring the {prefix_length}-step action prefix: the openpi "
                "server has no prefix conditioning",
            )
        if noise is not None and np.any(noise):
            self._warn_once(
                "noise",
                "the server draws its own noise; --policy-seed does not make "
                "these rollouts reproducible",
            )

        state = np.asarray(obs["state"], dtype=np.float32)
        batched = state.ndim == 2
        states = state.reshape(-1, state.shape[-1])
        if states.shape[-1] != self.state_dim:
            raise ValueError(f"state has {states.shape[-1]} dims, expected {self.state_dim}")
        prompt = obs.get("prompt", self._prompt)
        prompts = [prompt] * len(states) if isinstance(prompt, str) else [str(p) for p in prompt]
        images = obs["images"]
        missing = [cam for cam in self.camera_keys if cam not in images]
        if missing:
            raise KeyError(f"observation is missing camera(s) {missing}")

        eef_states = self.kinematics.joints_to_eef(states)
        eef_chunks = np.stack(
            [
                self._remote_infer(
                    eef_states[i],
                    {
                        cam: to_hwc_uint8(images[cam][i] if batched else images[cam])
                        for cam in self.camera_keys
                    },
                    prompts[i],
                )
                for i in range(len(states))
            ]
        )
        actions = self.kinematics.eef_chunk_to_joints(eef_chunks, states)
        if self.model_config.gripper_mode == "hysteresis":
            actions = self._latch_grippers(actions)
        return actions if batched else actions[0]
