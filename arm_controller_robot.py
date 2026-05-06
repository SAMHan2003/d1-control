#!/usr/bin/env python3
"""
D1 Arm Controller - runs on the robot (Go2 dog) via SSH.

Receives joystick commands from a local PC over ROS2 topics,
computes IK with Pinocchio, and sends joint angles to the real
D1 arm via CycloneDDS.

Topics subscribed:
  /arm/cmd_vel   (geometry_msgs/TwistStamped)  -- EE linear+angular velocity
  /arm/gripper   (std_msgs/Float32)            -- 0.0 = open, 1.0 = closed

Run on robot:
  python3 arm_controller_robot.py --interface eth0
"""

import sys
import time
import json
import os
import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from numpy.linalg import solve

# Pinocchio for inverse kinematics
import pinocchio as pin

# ── ROS 2 ─────────────────────────────────────────────────────────────────────
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float32

# ── CycloneDDS for real D1 arm ─────────────────────────────────────────────────
HAS_CYCLONEDDS = False
try:
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.topic import Topic
    from cyclonedds.pub import Publisher, DataWriter
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import keylist

    @dataclass
    @keylist([])
    class ArmString_(IdlStruct, typename="unitree_arm::msg::dds_::ArmString_"):
        """ArmString_ message matching C++ unitree_arm::msg::dds_::ArmString_"""
        data_: str = ""

    HAS_CYCLONEDDS = True
    print("CycloneDDS loaded successfully.")
except ImportError as e:
    print(f"Warning: CycloneDDS not found ({e}). Real arm control disabled.")


# ══════════════════════════════════════════════════════════════════════════════
# Pinocchio IK solver  (same logic as original, no Isaac Gym dependency)
# ══════════════════════════════════════════════════════════════════════════════

class PinocchioIKSolver:
    """Closed-loop IK solver using Pinocchio (no Isaac Gym)."""

    def __init__(self, urdf_path: str, ee_frame_name: str):
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data  = self.model.createData()

        print(f"\n=== Pinocchio Model: nq={self.model.nq}, nv={self.model.nv} ===")

        if not self.model.existFrame(ee_frame_name):
            available = [self.model.frames[i].name for i in range(self.model.nframes)]
            raise ValueError(f"Frame '{ee_frame_name}' not found. Available: {available}")

        self.ee_frame_id = self.model.getFrameId(ee_frame_name)
        print(f"  EE frame '{ee_frame_name}' id={self.ee_frame_id}")

        # IK hyper-parameters
        self.eps   = 1e-4
        self.IT_MAX = 100
        self.DT    = 0.1
        self.damp  = 1e-6

        self.q_min = self.model.lowerPositionLimit
        self.q_max = self.model.upperPositionLimit
        print("=== Pinocchio IK ready ===\n")

    # ------------------------------------------------------------------
    def solve_ik_step(self, q_current: np.ndarray,
                      target_pos: np.ndarray,
                      target_rot: np.ndarray):
        """One damped pseudo-inverse IK step; returns (dq, err)."""
        q_current   = np.asarray(q_current,  dtype=np.float64)
        target_pos  = np.asarray(target_pos,  dtype=np.float64)
        target_rot  = np.asarray(target_rot,  dtype=np.float64)

        oMdes = pin.SE3(target_rot, target_pos)
        pin.forwardKinematics(self.model, self.data, q_current)
        pin.updateFramePlacements(self.model, self.data)
        current_pose = self.data.oMf[self.ee_frame_id]

        iMd = current_pose.actInv(oMdes)
        err = pin.log(iMd).vector                                   # 6-D LOCAL error

        pin.computeJointJacobians(self.model, self.data, q_current)
        pin.updateFramePlacements(self.model, self.data)
        J   = pin.getFrameJacobian(self.model, self.data,
                                   self.ee_frame_id, pin.LOCAL)

        JJt = J @ J.T + self.damp * np.eye(6)
        v   = J.T @ solve(JJt, err)
        return v, err

    # ------------------------------------------------------------------
    def forward_kinematics(self, q: np.ndarray) -> pin.SE3:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_frame_id]

    # ------------------------------------------------------------------
    @staticmethod
    def quat_to_rotation_matrix(quat_xyzw):
        x, y, z, w = (float(v) for v in quat_xyzw)
        return pin.Quaternion(w, x, y, z).toRotationMatrix()


# ══════════════════════════════════════════════════════════════════════════════
# ROS 2 node
# ══════════════════════════════════════════════════════════════════════════════

class ArmControllerNode(Node):
    """
    Runs on the robot (SSH session).
    Subscribes to /arm/cmd_vel and /arm/gripper, runs IK, drives real D1.
    """

    # Arm geometry (D1 default: 6 revolute + 2 gripper)
    NUM_ARM_JOINTS     = 6
    NUM_GRIPPER_JOINTS = 2
    ARM_CONTROL_FREQ   = 50.0   # Hz – matches original
    EE_POS_STEP        = 0.01   # m  per command (scaled by linear.x/y/z)
    EE_ORN_STEP        = 0.05   # rad per command (scaled by angular.x/y/z)

    # Gripper limits (metres, matches original)
    GRIPPER_OPEN_POS   = np.array([0.0,   0.0  ])
    GRIPPER_CLOSED_POS = np.array([0.033, 0.033])

    def __init__(self, urdf_path: str, network_interface: str = "eth0"):
        super().__init__("arm_controller")
        self.get_logger().info("Initialising ArmControllerNode …")

        # ── IK solver ──────────────────────────────────────────────────────
        self.ik = PinocchioIKSolver(urdf_path, ee_frame_name="ee_gripper_link")

        # Joint mapping: arm joints in Pinocchio velocity vector
        arm_joint_names = ["Joint1", "Joint2", "Joint3",
                           "Joint4", "Joint5", "Joint6"]
        self.pin_arm_v_indices = []
        for name in arm_joint_names:
            if self.ik.model.existJointName(name):
                idx   = self.ik.model.getJointId(name)
                v_idx = self.ik.model.joints[idx].idx_v
                nv    = self.ik.model.joints[idx].nv
                self.pin_arm_v_indices.extend(range(v_idx, v_idx + nv))
        self.get_logger().info(f"Arm v-indices: {self.pin_arm_v_indices}")

        # ── Arm state ──────────────────────────────────────────────────────
        # Start at zero configuration; forward-kin gives us the initial EE pose
        self.q_current = np.zeros(self.ik.model.nq, dtype=np.float64)
        fk = self.ik.forward_kinematics(self.q_current)
        self.ee_goal_pos = fk.translation.copy()
        self.ee_goal_rot = fk.rotation.copy()       # 3×3 rotation matrix
        self.gripper_state = 0.0                    # 0=open, 1=closed

        self.get_logger().info(f"Initial EE pos: {self.ee_goal_pos}")

        # ── Real arm (CycloneDDS) ──────────────────────────────────────────
        self.real_arm_writer = None
        self.real_arm_seq    = 0
        self.last_send_time  = 0.0
        if HAS_CYCLONEDDS:
            self._init_real_arm(network_interface)
        else:
            self.get_logger().warn("CycloneDDS unavailable – running in dry-run mode.")

        # ── ROS subscriptions ──────────────────────────────────────────────
        self.create_subscription(
            TwistStamped, "/arm/cmd_vel", self._cb_cmd_vel, 10)
        self.create_subscription(
            Float32, "/arm/gripper", self._cb_gripper, 10)

        # ── Control timer ─────────────────────────────────────────────────
        period = 1.0 / self.ARM_CONTROL_FREQ
        self.create_timer(period, self._control_loop)

        self.get_logger().info("ArmControllerNode ready.")

    # ── Callbacks ──────────────────────────────────────────────────────────

    def _cb_cmd_vel(self, msg: TwistStamped):
        """Update EE goal from incoming Twist."""
        lx = msg.twist.linear.x
        ly = msg.twist.linear.y
        lz = msg.twist.linear.z
        ax = msg.twist.angular.x
        ay = msg.twist.angular.y
        az = msg.twist.angular.z

        # Translate EE goal
        self.ee_goal_pos[0] += lx * self.EE_POS_STEP
        self.ee_goal_pos[1] += ly * self.EE_POS_STEP
        self.ee_goal_pos[2] += lz * self.EE_POS_STEP

        # Rotate EE goal (small-angle incremental rotation)
        drpy = np.array([ax * self.EE_ORN_STEP,
                         ay * self.EE_ORN_STEP,
                         az * self.EE_ORN_STEP])
        # Build incremental rotation matrix from RPY
        dR = pin.rpy.rpyToMatrix(drpy[0], drpy[1], drpy[2])
        self.ee_goal_rot = dR @ self.ee_goal_rot

    def _cb_gripper(self, msg: Float32):
        """Update gripper state (0.0–1.0)."""
        self.gripper_state = float(np.clip(msg.data, 0.0, 1.0))

    # ── Control loop (timer) ───────────────────────────────────────────────

    def _control_loop(self):
        # One IK step
        v, err = self.ik.solve_ik_step(
            self.q_current, self.ee_goal_pos, self.ee_goal_rot)

        # Integrate arm joints
        arm_delta = self._extract_arm_delta(v)
        arm_start = -(self.NUM_ARM_JOINTS + self.NUM_GRIPPER_JOINTS)
        arm_end   = -self.NUM_GRIPPER_JOINTS

        new_q = self.q_current.copy()
        new_q[arm_start:arm_end] += arm_delta

        # Clamp to joint limits
        new_q = np.clip(new_q, self.ik.q_min, self.ik.q_max)
        self.q_current = new_q

        # Send to real arm
        self._send_to_real_arm()

    def _extract_arm_delta(self, v_pin: np.ndarray) -> np.ndarray:
        delta = np.zeros(self.NUM_ARM_JOINTS, dtype=np.float64)
        if len(self.pin_arm_v_indices) == self.NUM_ARM_JOINTS:
            for i, vi in enumerate(self.pin_arm_v_indices):
                if vi < len(v_pin):
                    delta[i] = v_pin[vi]
        else:
            delta = v_pin[12:18].copy()
        return delta

    # ── CycloneDDS helpers ─────────────────────────────────────────────────

    def _init_real_arm(self, interface: str):
        self.get_logger().info(f"Initialising real D1 arm on interface '{interface}' …")
        try:
            os.environ["CYCLONEDDS_URI"] = f"""<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain id="any">
    <General>
      <Interfaces>
        <NetworkInterface name="{interface}" priority="default" multicast="default" />
      </Interfaces>
    </General>
    <Discovery>
      <Peers><Peer address="192.168.0.68"/></Peers>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>50</MaxAutoParticipantIndex>
    </Discovery>
  </Domain>
</CycloneDDS>"""

            participant = DomainParticipant(domain_id=0)
            topic       = Topic(participant, "rt/arm_Command", ArmString_)
            publisher   = Publisher(participant)
            self.real_arm_writer = DataWriter(publisher, topic)

            time.sleep(0.3)
            self._send_arm_command({"address": 1, "funcode": 4, "data": {}})   # enable
            self.get_logger().info("Joints enabled.")
            time.sleep(0.3)
            self._send_arm_command({"address": 1, "funcode": 7, "data": {}})   # zero
            self.get_logger().info("Sent zero-position command. Waiting 2 s …")
            time.sleep(2.0)
            self.get_logger().info("Real D1 arm ready.")
        except Exception as e:
            self.get_logger().error(f"Failed to init real arm: {e}")
            self.real_arm_writer = None

    def _send_arm_command(self, cmd: dict):
        if self.real_arm_writer is None:
            return
        self.real_arm_seq += 1
        cmd["seq"] = self.real_arm_seq
        self.real_arm_writer.write(ArmString_(data_=json.dumps(cmd)))

    def _send_to_real_arm(self):
        now = time.time()
        if now - self.last_send_time < (1.0 / self.ARM_CONTROL_FREQ):
            return
        self.last_send_time = now

        arm_start = -(self.NUM_ARM_JOINTS + self.NUM_GRIPPER_JOINTS)
        arm_end   = -self.NUM_GRIPPER_JOINTS
        arm_angles_rad = self.q_current[arm_start:arm_end]
        arm_angles_deg = np.degrees(arm_angles_rad)

        gripper_pos = ((1 - self.gripper_state) * self.GRIPPER_OPEN_POS
                       + self.gripper_state * self.GRIPPER_CLOSED_POS)
        gripper_deg = float(np.degrees(gripper_pos.mean()))

        cmd = {
            "address": 1,
            "funcode": 2,
            "data": {
                "mode": 1,
                "angle0": float(arm_angles_deg[0]),
                "angle1": float(arm_angles_deg[1]),
                "angle2": float(arm_angles_deg[2]),
                "angle3": float(arm_angles_deg[3]),
                "angle4": float(arm_angles_deg[4]),
                "angle5": float(arm_angles_deg[5]),
                "angle6": gripper_deg,
            },
        }
        self._send_arm_command(cmd)

        if self.real_arm_writer is None:
            # dry-run: just print
            print(f"[DRY-RUN] angles={arm_angles_deg.round(2)}, gripper={gripper_deg:.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(description="D1 Arm controller (robot-side)")
    parser.add_argument(
        "--urdf", type=str,
        default=str(Path(__file__).parent / "urdf" / "go2d1_tactile_array" / "urdf" / "go2d1.urdf"),
        help="Path to the robot URDF")
    parser.add_argument(
        "--interface", type=str, default="eth0",
        help="Network interface for CycloneDDS (e.g. eth0, enp2s0)")
    args = parser.parse_args()

    rclpy.init()
    node = ArmControllerNode(urdf_path=args.urdf, network_interface=args.interface)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down …")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
