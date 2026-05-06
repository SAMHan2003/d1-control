#!/usr/bin/env python3
# Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the MIT License [see LICENSE for details].

"""
Standalone Go2+D1 with IK Control for Arm Only

Directly using Isaac Gym API following official examples.
Supports joystick control of arm end-effector via IK.
Quadruped legs maintain default pose.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# CRITICAL: Isaac Gym must be imported before PyTorch!
from isaacgym import gymapi, gymtorch, gymutil
from isaacgym.torch_utils import *
from joystick_device import JoystickTeleopDevice

import pathlib
import numpy as np
import torch
import cv2
import math
from omegaconf import OmegaConf

# Pinocchio for inverse kinematics
import pinocchio as pin
from numpy.linalg import norm, solve

# Real D1 arm control via CycloneDDS
import json
import time
import os
from dataclasses import dataclass

# Try to import CycloneDDS for D1 arm control
HAS_CYCLONEDDS = False
try:
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.topic import Topic
    from cyclonedds.pub import Publisher, DataWriter
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import keylist
    
    # Define ArmString_ with correct typename to match C++ SDK
    @dataclass
    @keylist([])
    class ArmString_(IdlStruct, typename="unitree_arm::msg::dds_::ArmString_"):
        """ArmString_ message matching C++ unitree_arm::msg::dds_::ArmString_"""
        data_: str = ""
    
    HAS_CYCLONEDDS = True
    print("CycloneDDS loaded successfully for D1 arm control.")
except ImportError as e:
    print(f"Warning: CycloneDDS not found ({e}). Real arm control disabled.")


class PinocchioIKSolver:
    """
    Pinocchio-based Inverse Kinematics solver.
    
    Uses closed-loop inverse kinematics (CLIK) algorithm with damped pseudo-inverse.
    """
    
    def __init__(self, urdf_path, ee_frame_name, device="cuda:0"):
        """
        Initialize Pinocchio IK solver.
        
        Args:
            urdf_path: Path to the URDF file
            ee_frame_name: Name of the end-effector frame
            device: Device for torch tensors
        """
        self.device = device
        
        # Load URDF model with Pinocchio
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        
        # Print model information for debugging
        print(f"\n=== Pinocchio Model Info ===")
        print(f"  Model name: {self.model.name}")
        print(f"  nq (config dim): {self.model.nq}")
        print(f"  nv (velocity dim): {self.model.nv}")
        print(f"  njoints: {self.model.njoints}")
        print(f"  nframes: {self.model.nframes}")
        
        # Print all joints - get names from JOINT type frames
        print(f"\n  Joints ({self.model.njoints}):")
        for i in range(self.model.njoints):
            joint = self.model.joints[i]
            # Find joint name from frames
            joint_name = f"joint_{i}"
            for j in range(self.model.nframes):
                frame = self.model.frames[j]
                if frame.parentJoint == i and frame.type == pin.FrameType.JOINT:
                    joint_name = frame.name
                    break
            print(f"    [{i}] {joint_name}: idx_q={joint.idx_q}, nq={joint.nq}, idx_v={joint.idx_v}, nv={joint.nv}")
        
        # Print all frames
        print(f"\n  Frames ({self.model.nframes}):")
        for i in range(self.model.nframes):
            frame = self.model.frames[i]
            print(f"    [{i}] {frame.name}: parent_joint={frame.parentJoint}, type={frame.type}")
        
        # Find end-effector frame ID
        self.ee_frame_name = ee_frame_name
        if self.model.existFrame(ee_frame_name):
            self.ee_frame_id = self.model.getFrameId(ee_frame_name)
            ee_frame = self.model.frames[self.ee_frame_id]
            # Get parent joint name from frames
            parent_joint_name = f"joint_{ee_frame.parentJoint}"
            for j in range(self.model.nframes):
                frame = self.model.frames[j]
                if frame.parentJoint == ee_frame.parentJoint and frame.type == pin.FrameType.JOINT:
                    parent_joint_name = frame.name
                    break
            print(f"\n  End-effector frame found:")
            print(f"    Name: {ee_frame_name}")
            print(f"    Frame ID: {self.ee_frame_id}")
            print(f"    Parent Joint ID: {ee_frame.parentJoint}")
            print(f"    Parent Joint Name: {parent_joint_name}")
        else:
            # Try to find the closest matching frame
            available_frames = [self.model.frames[i].name for i in range(self.model.nframes)]
            raise ValueError(f"Frame '{ee_frame_name}' not found. Available frames: {available_frames}")
        
        # IK parameters
        self.eps = 1e-4  # Convergence threshold
        self.IT_MAX = 100  # Maximum iterations for single-step IK
        self.DT = 0.02  # Time step for integration (smaller = less sensitive joystick)
        self.damp = 1e-6  # Damping factor for pseudo-inverse
        
        # Store joint limits
        self.q_min = self.model.lowerPositionLimit
        self.q_max = self.model.upperPositionLimit
        
        print(f"\n=== Pinocchio IK Solver Ready ===\n")
    
    def forward_kinematics(self, q):
        """
        Compute forward kinematics.
        
        Args:
            q: Joint configuration (numpy array)
            
        Returns:
            SE3 pose of end-effector
        """
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_frame_id]
    
    def compute_frame_jacobian(self, q):
        """
        Compute the frame Jacobian for the end-effector.
        
        Args:
            q: Joint configuration (numpy array)
            
        Returns:
            6 x nv Jacobian matrix
        """
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        # Get Jacobian in LOCAL frame for consistency with error computation
        J = pin.getFrameJacobian(self.model, self.data, self.ee_frame_id, pin.LOCAL)
        return J
    
    def solve_ik_step(self, q_current, target_pos, target_rot_matrix):
        """
        Perform one step of IK solving.
        
        Args:
            q_current: Current joint configuration (numpy array, shape (nq,))
            target_pos: Target position (numpy array, shape (3,))
            target_rot_matrix: Target rotation matrix (numpy array, shape (3,3))
            
        Returns:
            dq: Joint velocity/delta (numpy array)
            err: Current error (numpy array, shape (6,))
        """
        # Ensure all inputs are float64 for Pinocchio
        q_current = np.asarray(q_current, dtype=np.float64)
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot_matrix = np.asarray(target_rot_matrix, dtype=np.float64)
        
        # Create target SE3
        oMdes = pin.SE3(target_rot_matrix, target_pos)
        
        # Compute current FK
        pin.forwardKinematics(self.model, self.data, q_current)
        pin.updateFramePlacements(self.model, self.data)
        current_pose = self.data.oMf[self.ee_frame_id]
        
        # Compute error: difference between desired and current pose
        # dMi = oMdes^{-1} * current_pose (error in desired frame)
        # We want error in current frame for LOCAL Jacobian
        # iMd = current_pose^{-1} * oMdes (transformation from current to desired, in current frame)
        iMd = current_pose.actInv(oMdes)
        err = pin.log(iMd).vector  # 6D error in current (local) frame: [angular(3), linear(3)]
        
        # Compute Jacobian in LOCAL frame
        J = self.compute_frame_jacobian(q_current)
        
        # Damped pseudo-inverse: v = J^T (J J^T + λI)^{-1} err
        # Note: positive sign because err is "current to desired"
        JJt = J @ J.T + self.damp * np.eye(6)
        v = J.T @ solve(JJt, err)
        
        return v, err
    
    def solve_ik_iterative(self, q_init, target_pos, target_rot_matrix, max_iter=None):
        """
        Iteratively solve IK until convergence.
        
        Args:
            q_init: Initial joint configuration
            target_pos: Target position (3,)
            target_rot_matrix: Target rotation matrix (3,3)
            max_iter: Maximum iterations (default: self.IT_MAX)
            
        Returns:
            q_result: Resulting joint configuration
            success: Whether IK converged
            err: Final error
        """
        if max_iter is None:
            max_iter = self.IT_MAX
        
        # Ensure all inputs are float64 for Pinocchio
        q = np.asarray(q_init, dtype=np.float64).copy()
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot_matrix = np.asarray(target_rot_matrix, dtype=np.float64)
        
        oMdes = pin.SE3(target_rot_matrix, target_pos)
        
        for i in range(max_iter):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            current_pose = self.data.oMf[self.ee_frame_id]
            
            # Error in local frame (current to desired)
            iMd = current_pose.actInv(oMdes)
            err = pin.log(iMd).vector
            
            if norm(err) < self.eps:
                return q, True, err
            
            J = self.compute_frame_jacobian(q)
            JJt = J @ J.T + self.damp * np.eye(6)
            v = J.T @ solve(JJt, err)  # positive sign
            
            # Integrate
            q = pin.integrate(self.model, q, v * self.DT)
            
            # Clamp to joint limits
            q = np.clip(q, self.q_min, self.q_max)
        
        return q, False, err
    
    def quat_to_rotation_matrix(self, quat_xyzw):
        """
        Convert quaternion (x, y, z, w) to rotation matrix.
        
        Args:
            quat_xyzw: Quaternion in (x, y, z, w) format
            
        Returns:
            3x3 rotation matrix
        """
        # Convert to float64 (double) as required by Pinocchio
        x, y, z, w = float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])
        # Pinocchio Quaternion constructor takes (w, x, y, z)
        quat = pin.Quaternion(w, x, y, z)
        return quat.toRotationMatrix()


class Go2D1IK:
    """Go2+D1 simulation with IK control for arm only."""

    # IK control parameters (for arm only)
    IK_DAMPING = 0.05
    EE_POS_STEP = 0.01  # 1cm per key press
    EE_ORN_STEP = 0.05  # ~2.8 degrees per key press
    GRIPPER_STEP = 0.001  # For gripper control
    JOYSTICK_ARM_SCALE = 0.4  # Scale arm IK delta (1.0=original sensitivity, lower=less sensitive)
    
    # Gripper PD control parameters
    GRIPPER_STIFFNESS = 5000.0
    GRIPPER_DAMPING = 400.0

    def __init__(self, num_envs=1, device="cuda:0", headless=False, use_joystick=False, 
                 camera_config=None, viewer_width=1920, viewer_height=1080,
                 leg_default_pos=None, arm_default_pos=None, gripper_default_pos=None,
                 real_arm=False, network_interface="enp2s0"):
        """Initialize Go2+D1 simulation with IK control.
        
        Args:
            num_envs: Number of environments
            device: Device (cuda:0, cpu, etc.)
            headless: Run without viewer
            use_joystick: Use joystick for control
            camera_config: Optional dict to override camera configurations
            viewer_width: Viewer window width in pixels
            viewer_height: Viewer window height in pixels
            leg_default_pos: Default positions for 12 leg joints (if None, uses safe default)
            arm_default_pos: Default positions for 6 arm joints (if None, uses safe default)
            gripper_default_pos: Default positions for 2 gripper joints (if None, uses open position)
            real_arm: Enable real D1 arm control
            network_interface: Network interface for real arm (e.g., "enp2s0")
        """
        self.num_envs = num_envs
        self.device = device
        self.headless = headless
        self.use_joystick = use_joystick
        self.camera_config_override = camera_config
        self.viewer_width = viewer_width
        self.viewer_height = viewer_height
        
        # Real arm control using CycloneDDS
        self.real_arm = real_arm and HAS_CYCLONEDDS
        self.real_arm_writer = None
        self.real_arm_seq = 0
        self.real_arm_last_send_time = 0
        self.real_arm_control_freq = 50.0  # Hz
        
        if real_arm and not HAS_CYCLONEDDS:
            print("Warning: real_arm=True but CycloneDDS not available!")
            print("Please install: pip install cyclonedds")
        
        if self.real_arm:
            self._init_real_arm(network_interface)

        # Parse device
        if "cuda" in device:
            self.device_type = "cuda"
            self.device_id = int(device.split(":")[1]) if ":" in device else 0
        else:
            self.device_type = "cpu"
            self.device_id = 0

        # Get asset paths
        self.asset_dir = pathlib.Path(__file__).parent / "assets"

        # Default joint positions
        # Leg joints: FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf,
        #             RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf
        if leg_default_pos is None:
            # Safe standing pose for Go2
            self.leg_default_pos = np.array([
                0.0, 0.8, -1.5,  # FL (front-left)
                0.0, 0.8, -1.5,  # FR (front-right)
                0.0, 1.0, -1.5,  # RL (rear-left)
                0.0, 1.0, -1.5,  # RR (rear-right)
            ], dtype=np.float32)
        else:
            self.leg_default_pos = np.array(leg_default_pos, dtype=np.float32)
        
        # Arm joints: Joint1, Joint2, Joint3, Joint4, Joint5, Joint6
        if arm_default_pos is None:
            # Safe home pose for D1 arm
            self.arm_default_pos = np.array([
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ], dtype=np.float32)
        else:
            self.arm_default_pos = np.array(arm_default_pos, dtype=np.float32)
        
        # Gripper joints: Joint_L, Joint_R
        if gripper_default_pos is None:
            # Open position
            self.gripper_default_pos = np.array([0.0, 0.0], dtype=np.float32)
        else:
            self.gripper_default_pos = np.array(gripper_default_pos, dtype=np.float32)
        
        # Combine all default positions (12 legs + 6 arm + 2 gripper = 20 DoFs)
        self.default_dof_pos = np.concatenate([
            self.leg_default_pos,
            self.arm_default_pos,
            self.gripper_default_pos
        ])

        # Create gym
        self.gym = gymapi.acquire_gym()

        # Configure and create sim
        self._create_sim()

        # Load assets and create environments
        self._load_assets()
        self._create_environments()

        # Prepare simulation
        print("Preparing simulation...")
        self.gym.prepare_sim(self.sim)

        # Acquire tensors
        self._acquire_tensors()

        # Initialize state
        self._initialize_state()

        # Setup IK (for arm only)
        self._setup_ik()

        # Create cameras (must be after prepare_sim)
        self._create_cameras()

        # Create viewer if needed
        if not headless:
            self._create_viewer()

    def _create_sim(self):
        """Create simulation."""
        print("Creating Isaac Gym simulator...")

        # Sim params
        sim_params = gymapi.SimParams()
        sim_params.dt = 0.01
        sim_params.substeps = 2
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.use_gpu_pipeline = True

        # PhysX
        sim_params.physx.use_gpu = (self.device_type == "cuda")
        sim_params.physx.num_threads = 4
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 8
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.contact_offset = 0.002
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.bounce_threshold_velocity = 0.2
        sim_params.physx.max_depenetration_velocity = 1000.0
        sim_params.physx.default_buffer_size_multiplier = 5.0
        sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024

        # Create sim
        graphics_device = 0 if not self.headless else -1
        self.sim = self.gym.create_sim(
            self.device_id, graphics_device, gymapi.SIM_PHYSX, sim_params
        )

        if self.sim is None:
            raise RuntimeError("Failed to create sim")

        # Add ground
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.distance = 0.0
        self.gym.add_ground(self.sim, plane_params)

    def _load_assets(self):
        """Load URDF assets."""
        print("Loading assets...")
        
        # Asset options for Go2+D1 robot (with flip)
        asset_options = gymapi.AssetOptions()
        asset_options.use_mesh_materials = True
        asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        asset_options.fix_base_link = True  # Fix the base
        asset_options.disable_gravity = False
        asset_options.flip_visual_attachments = True  # Flip for Go2+D1
        
        # Load Go2+D1 robot
        # go2d1_urdf = self.asset_dir / "urdf" / "go2d1_tactile_array" / "urdf" / "go2d1.urdf"
        # go2d1_root, go2d1_file = str(go2d1_urdf.parent), go2d1_urdf.name
        # self.go2d1_asset = selef.gym.load_asset(self.sim, go2d1_root, go2d1_file, asset_options)
        # Load Go2+D1 robot (absolute path)
        go2d1_urdf = pathlib.Path(__file__).parent / "urdf" / "go2d1_tactile_array" / "urdf" / "go2d1.urdf"
        go2d1_root, go2d1_file = str(go2d1_urdf.parent), go2d1_urdf.name
        self.go2d1_asset = self.gym.load_asset(
            self.sim, go2d1_root, go2d1_file, asset_options
        )


        # Get link dict for finding end-effector
        self.go2d1_link_dict = self.gym.get_asset_rigid_body_dict(self.go2d1_asset)
        self.ee_link_name = "ee_gripper_link"
        if self.ee_link_name in self.go2d1_link_dict:
            self.ee_index = self.go2d1_link_dict[self.ee_link_name]
        else:
            print(f"Warning: {self.ee_link_name} not found, IK may not work")
            self.ee_index = None

        # Configure DoF properties
        go2d1_dof_props = self.gym.get_asset_dof_properties(self.go2d1_asset)
        num_dofs = len(go2d1_dof_props)
        
        # Detect if base is floating (has 6 extra DoFs at the beginning)
        # Fixed base: 20 DoFs (12 legs + 6 arm + 2 gripper)
        # Floating base: 26 DoFs (6 base + 12 legs + 6 arm + 2 gripper)
        self.has_floating_base = (num_dofs > 20)
        self.base_dof_offset = 6 if self.has_floating_base else 0
        
        print(f"Total DoFs: {num_dofs}, Floating base: {self.has_floating_base}")
        
        go2d1_dof_props["driveMode"].fill(gymapi.DOF_MODE_POS)
        
        # Calculate DoF indices based on whether base is floating
        leg_start = self.base_dof_offset
        leg_end = leg_start + 12
        arm_start = leg_end
        arm_end = arm_start + 6
        gripper_start = arm_end
        gripper_end = gripper_start + 2
        
        # PD gains for different parts
        # Legs: Higher stiffness to maintain standing pose
        go2d1_dof_props["stiffness"][leg_start:leg_end] = 25000.0
        go2d1_dof_props["damping"][leg_start:leg_end] = 1000.0
        
        # Arm: Medium stiffness for IK control
        go2d1_dof_props["stiffness"][arm_start:arm_end] = 12800.0
        go2d1_dof_props["damping"][arm_start:arm_end] = 800.0
        
        # Gripper: High stiffness for rigid grasp
        go2d1_dof_props["stiffness"][gripper_start:gripper_end] = self.GRIPPER_STIFFNESS
        go2d1_dof_props["damping"][gripper_start:gripper_end] = self.GRIPPER_DAMPING
        
        go2d1_dof_props["effort"].fill(800.0)
        self.go2d1_dof_props = go2d1_dof_props
        
        # Store DoF indices for later use (forward indexing)
        self.leg_dof_indices = (leg_start, leg_end)
        self.arm_dof_indices = (arm_start, arm_end)
        self.gripper_dof_indices = (gripper_start, gripper_end)
        
        # Also store negative indices (from end) - these are more robust!
        # Arm and gripper are always at the end, regardless of floating base
        self.num_gripper_joints = 2
        self.num_arm_joints = 6
        # Negative indices: arm = [-(6+2):−2], gripper = [-2:]
        
        # Update default_dof_pos to include floating base DoFs if needed
        if self.has_floating_base:
            # Floating base: [base_pos(3), base_quat(3), legs, arm, gripper]
            # Initialize base at origin with zero rotation
            base_default_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            self.default_dof_pos = np.concatenate([
                base_default_pos,
                self.leg_default_pos,
                self.arm_default_pos,
                self.gripper_default_pos
            ])
            print(f"Floating base detected: Added 6 base DoFs to default positions")
        
        print(f"Default DoF positions shape: {self.default_dof_pos.shape}")

    def _create_environments(self):
        """Create environments."""
        print("Creating environments...")

        num_per_row = int(math.sqrt(self.num_envs))
        spacing = 2.0
        env_lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        env_upper = gymapi.Vec3(spacing, spacing, spacing)

        self.envs = []
        self.go2d1_handles = []
        self.ee_idxs = []

        for i in range(self.num_envs):
            # Create env
            env = self.gym.create_env(self.sim, env_lower, env_upper, num_per_row)
            self.envs.append(env)

            # Create Go2+D1 robot
            go2d1_pose = gymapi.Transform()
            go2d1_pose.p = gymapi.Vec3(0.0, 0.0, 0.5)  # Elevated to avoid ground collision
            go2d1_pose.r = gymapi.Quat(0, 0, 0, 1)
            go2d1_handle = self.gym.create_actor(env, self.go2d1_asset, go2d1_pose, "go2d1", i, 0)

            # Set DoF properties
            self.gym.set_actor_dof_properties(env, go2d1_handle, self.go2d1_dof_props)

            # Set initial position targets
            self.gym.set_actor_dof_position_targets(env, go2d1_handle, self.default_dof_pos)

            self.go2d1_handles.append(go2d1_handle)
            
            # Get EE global index for IK
            if self.ee_index is not None:
                ee_idx = self.gym.find_actor_rigid_body_index(
                    env, go2d1_handle, self.ee_link_name, gymapi.DOMAIN_SIM
                )
                self.ee_idxs.append(ee_idx)

    def _acquire_tensors(self):
        """Acquire state tensors."""
        print("Acquiring tensors...")

        # Rigid body states
        _rb_states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rb_states = gymtorch.wrap_tensor(_rb_states)
        num_bodies = self.rb_states.shape[0]

        # DoF states
        _dof_states = self.gym.acquire_dof_state_tensor(self.sim)
        dof_states = gymtorch.wrap_tensor(_dof_states)
        
        # Reshape: (num_envs * num_dofs, 2) -> (num_envs, num_dofs, 2)
        # num_dofs: 20 (fixed base) or 26 (floating base)
        num_dofs = len(self.go2d1_dof_props)
        self.num_dofs = num_dofs
        self.dof_states = dof_states.view(self.num_envs, num_dofs, 2)
        self.dof_pos = self.dof_states[..., 0]
        self.dof_vel = self.dof_states[..., 1]

        # Position targets
        self.dof_pos_targets = torch.zeros_like(self.dof_pos)
        
        print(f"DoF states shape: {self.dof_states.shape} (num_dofs={num_dofs})")

    def _initialize_state(self):
        """Initialize DoF states."""
        print("Initializing state...")

        # Set initial positions
        default_pos = to_torch(self.default_dof_pos, device=self.device)
        self.dof_pos[:] = default_pos
        self.dof_pos_targets[:] = default_pos

        # Apply to sim
        self.gym.set_dof_state_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_states))
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_pos_targets))

    def reset_environment(self):
        """Reset the environment to initial state."""
        print("Resetting environment...")
        
        # Reset robot DoF states
        default_pos = to_torch(self.default_dof_pos, device=self.device)
        self.dof_pos[:] = default_pos
        self.dof_pos_targets[:] = default_pos
        self.dof_vel[:] = 0.0
        
        # Apply to sim
        self.gym.set_dof_state_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_states))
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_pos_targets))
        
        # Simulate a few steps to let everything settle
        for _ in range(10):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.gym.refresh_jacobian_tensors(self.sim)
        
        # Final refresh
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        
        # Reset IK goals
        ee_pos = self.rb_states[self.ee_idxs, :3].clone()
        ee_rot = self.rb_states[self.ee_idxs, 3:7].clone()
        self.ee_goal_pos = ee_pos.clone()
        self.ee_goal_rot = ee_rot.clone()
        self.ee_goal_orn_delta_rpy = torch.zeros((self.num_envs, 3), device=self.device)
        
        # Reset joystick state if using joystick
        if self.use_joystick and self.joystick_device and self.joystick_device.has_joystick:
            self.joystick_device.position = ee_pos[0].clone()
            self.joystick_device.euler_angles = self._quat_to_euler_torch(ee_rot[0])
            self.joystick_device.vel_pos = torch.zeros(3, device=self.device)
            self.joystick_device.vel_rot = torch.zeros(3, device=self.device)
            self.joystick_device.gripper_state = 0.0
        
        # Set counter to skip IK for a few frames
        self.skip_ik_counter = 20
        
        print("Environment reset complete")

    def _setup_ik(self):
        """Setup IK control for arm using Pinocchio."""
        print("Setting up IK control for arm (Pinocchio)...")

        if self.ee_index is None or len(self.ee_idxs) == 0:
            raise RuntimeError("Cannot setup IK: end-effector link not found")

        # Initialize Pinocchio IK solver
        # Use the same URDF path as loaded for Isaac Gym
        go2d1_urdf = pathlib.Path(__file__).parent / "urdf" / "go2d1_tactile_array" / "urdf" / "go2d1.urdf"
        self.pinocchio_ik = PinocchioIKSolver(
            urdf_path=go2d1_urdf,
            ee_frame_name=self.ee_link_name,
            device=self.device
        )
        
        # Store arm joint indices for Pinocchio model
        # Note: Pinocchio model may have different joint ordering
        # We need to map between Isaac Gym and Pinocchio joint indices
        self._setup_joint_mapping()

        # Initialize EE goal tracking
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        ee_pos = self.rb_states[self.ee_idxs, :3].clone()
        ee_rot = self.rb_states[self.ee_idxs, 3:7].clone()
        
        self.ee_goal_pos = ee_pos.clone()
        self.ee_goal_rot = ee_rot.clone()
        
        # Delta for keyboard control
        self.ee_goal_orn_delta_rpy = torch.zeros((self.num_envs, 3), device=self.device)

        # Setup visualization
        self._setup_goal_visualization()

        # Reset counter
        self.skip_ik_counter = 0
        
        # Cache base body index to avoid expensive per-frame lookup (fixes stuttering)
        self._base_body_idx = self.gym.find_actor_rigid_body_index(
            self.envs[0], self.go2d1_handles[0], "base", gymapi.DOMAIN_SIM
        )
        
        # Initialize joystick if requested
        self.joystick_device = None
        if self.use_joystick:
            try:
                self.joystick_device = JoystickTeleopDevice(self.num_envs, self.device)
                if self.joystick_device.has_joystick:
                    self.joystick_device.position = ee_pos[0].clone()
                    self.joystick_device.euler_angles = self._quat_to_euler_torch(ee_rot[0])
                    self.joystick_device.vel_pos = torch.zeros(3, device=self.device)
                    self.joystick_device.vel_rot = torch.zeros(3, device=self.device)
                    print("✅ Joystick control initialized from current EE pose")
            except Exception as e:
                print(f"⚠️ Failed to initialize joystick: {e}")
                self.joystick_device = None

        print(f"IK enabled for arm (Pinocchio)")
        print(f"Initial EE pos: {ee_pos[0]}")
    
    def _setup_joint_mapping(self):
        """
        Setup mapping between Isaac Gym joint indices and Pinocchio joint indices.
        
        Isaac Gym joint order (for Go2+D1):
        - Legs: 0-11 (FL_hip, FL_thigh, FL_calf, FR_..., RL_..., RR_...)
        - Arm: 12-17 (Joint1, Joint2, Joint3, Joint4, Joint5, Joint6)
        - Gripper: 18-19 (Joint_L, Joint_R)
        
        Pinocchio loads joints in the order they appear in the URDF.
        """
        print("\n=== Setting up Joint Mapping ===")
        
        # Get joint names from Pinocchio model (safe access)
        try:
            pin_joint_names = list(self.pinocchio_ik.model.names)
        except:
            pin_joint_names = [f"joint_{i}" for i in range(self.pinocchio_ik.model.njoints)]
        print(f"Pinocchio joint names: {pin_joint_names}")
        
        # Arm joint names (D1 arm)
        arm_joint_names = ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5', 'Joint6']
        
        # Find arm joint indices in Pinocchio model
        self.pin_arm_joint_indices = []
        self.pin_arm_q_indices = []
        self.pin_arm_v_indices = []  # velocity indices
        
        for name in arm_joint_names:
            if self.pinocchio_ik.model.existJointName(name):
                idx = self.pinocchio_ik.model.getJointId(name)
                if idx < self.pinocchio_ik.model.njoints:
                    self.pin_arm_joint_indices.append(idx)
                    
                    # Get q (configuration) indices
                    q_idx = self.pinocchio_ik.model.joints[idx].idx_q
                    nq = self.pinocchio_ik.model.joints[idx].nq
                    self.pin_arm_q_indices.extend(range(q_idx, q_idx + nq))
                    
                    # Get v (velocity) indices
                    v_idx = self.pinocchio_ik.model.joints[idx].idx_v
                    nv = self.pinocchio_ik.model.joints[idx].nv
                    self.pin_arm_v_indices.extend(range(v_idx, v_idx + nv))
                    
                    print(f"  Found joint '{name}': joint_idx={idx}, q_idx={q_idx}, nq={nq}, v_idx={v_idx}, nv={nv}")
            else:
                print(f"  Warning: Joint '{name}' not found in Pinocchio model")
        
        print(f"\nArm joint mapping summary:")
        print(f"  Pinocchio arm joint indices: {self.pin_arm_joint_indices}")
        print(f"  Pinocchio arm q indices: {self.pin_arm_q_indices}")
        print(f"  Pinocchio arm v indices: {self.pin_arm_v_indices}")
        print(f"=================================\n")

    def _quat_to_euler_torch(self, quat):
        """Convert quaternion (x,y,z,w) to euler angles (roll, pitch, yaw)."""
        x, y, z, w = quat[0], quat[1], quat[2], quat[3]
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = torch.atan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        sinp = torch.clamp(sinp, -1.0, 1.0)
        pitch = torch.asin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = torch.atan2(siny_cosp, cosy_cosp)
        
        return torch.tensor([roll, pitch, yaw], device=self.device)

    def _setup_goal_visualization(self):
        """Setup visualization for target pose."""
        self.axis_length = 0.1

        self.axis_colors = [
            np.array([1.0, 0.0, 0.0], dtype=np.float32),  # X - Red
            np.array([0.0, 1.0, 0.0], dtype=np.float32),  # Y - Green
            np.array([0.0, 0.0, 1.0], dtype=np.float32),  # Z - Blue
        ]

    def _get_camera_specs(self):
        """Get camera specifications."""
        wrist_link_name = "Link6"  # D1 arm's wrist link
        
        camera_specs = {
            'wrist': OmegaConf.create({
                'name': 'wrist',
                'is_body_camera': True,
                'actor_name': 'go2d1',
                'attach_link_name': wrist_link_name,
                'image_size': [256, 256],
                'image_type': 'rgb',
                'horizontal_fov': 75.0,
                'camera_pose': [[0.03, 0, 0.06], [0.0, 0.173648, 0.0, 0.984807]]
            }),
            'front': OmegaConf.create({
                'name': 'front',
                'is_body_camera': False,
                'actor_name': None,
                'attach_link_name': None,
                'image_size': [256, 256],
                'image_type': 'rgb',
                'horizontal_fov': 75.0,
                'camera_pose': [[0.5, 0.0, 0.4], [0.0, 0.258819, 0.0, 0.965926]]
            }),
        }
        return camera_specs

    def _setup_env_cameras(self, env_ptr, camera_spec_dict):
        """Set up cameras for one environment."""
        camera_handles = {}
        for name, camera_spec in camera_spec_dict.items():
            camera_properties = gymapi.CameraProperties()
            camera_properties.height = camera_spec.image_size[0]
            camera_properties.width = camera_spec.image_size[1]
            camera_properties.enable_tensors = True
            camera_properties.horizontal_fov = camera_spec.horizontal_fov
            
            camera_handle = self.gym.create_camera_sensor(env_ptr, camera_properties)
            camera_handles[name] = camera_handle
            
            if camera_spec.is_body_camera:
                go2d1_handle = None
                for i, env in enumerate(self.envs):
                    if env == env_ptr:
                        go2d1_handle = self.go2d1_handles[i]
                        break
                
                if go2d1_handle is None:
                    raise RuntimeError(f"Could not find go2d1 handle for environment")
                
                robot_body_handle = self.gym.find_actor_rigid_body_handle(
                    env_ptr, go2d1_handle, camera_spec.attach_link_name)
                
                self.gym.attach_camera_to_body(
                    camera_handle,
                    env_ptr,
                    robot_body_handle,
                    gymapi.Transform(
                        gymapi.Vec3(*camera_spec.camera_pose[0]),
                        gymapi.Quat(*camera_spec.camera_pose[1])
                    ),
                    gymapi.FOLLOW_TRANSFORM,
                )
            else:
                transform = gymapi.Transform(
                    gymapi.Vec3(*camera_spec.camera_pose[0]),
                    gymapi.Quat(*camera_spec.camera_pose[1])
                )
                self.gym.set_camera_transform(camera_handle, env_ptr, transform)
        
        return camera_handles

    def _create_tensors_for_env_cameras(self, env_ptr, env_camera_handles, camera_spec_dict):
        """Create tensors for cameras in one environment."""
        env_camera_tensors = {}
        for name in env_camera_handles:
            camera_handle = env_camera_handles[name]
            camera_spec = camera_spec_dict[name]
            
            if camera_spec.image_type == 'rgb':
                camera_tensor = self.gym.get_camera_image_gpu_tensor(
                    self.sim, env_ptr, camera_handle, gymapi.IMAGE_COLOR)
            elif camera_spec.image_type == 'depth':
                camera_tensor = self.gym.get_camera_image_gpu_tensor(
                    self.sim, env_ptr, camera_handle, gymapi.IMAGE_DEPTH)
            else:
                raise NotImplementedError(f'Camera type {camera_spec.image_type} not supported')
            
            torch_camera_tensor = gymtorch.wrap_tensor(camera_tensor)
            env_camera_tensors[name] = torch_camera_tensor
        
        return env_camera_tensors

    def _create_cameras(self):
        """Create camera sensors for observation."""
        print("Creating cameras...")
        
        camera_spec_dict = self._get_camera_specs()
        
        self.camera_handles_list = []
        self.camera_tensors_list = []
        
        for i in range(self.num_envs):
            env_ptr = self.envs[i]
            env_camera_handles = self._setup_env_cameras(env_ptr, camera_spec_dict)
            self.camera_handles_list.append(env_camera_handles)
            
            env_camera_tensors = self._create_tensors_for_env_cameras(
                env_ptr, env_camera_handles, camera_spec_dict)
            self.camera_tensors_list.append(env_camera_tensors)
        
        self.camera_spec_dict = camera_spec_dict
        print(f"Created {len(camera_spec_dict)} cameras per environment")

    def get_camera_images(self, skip_graphics=False):
        """Get camera images for all environments."""
        try:
            if not skip_graphics:
                if self.device != 'cpu':
                    self.gym.fetch_results(self.sim, True)
                self.gym.step_graphics(self.sim)
            
            try:
                self.gym.render_all_camera_sensors(self.sim)
            except Exception as e:
                return None
            
            self.gym.start_access_image_tensors(self.sim)
            
            camera_images_dict = {}
            
            for name in self.camera_spec_dict:
                camera_spec = self.camera_spec_dict[name]
                if camera_spec.image_type == 'rgb':
                    num_channels = 3
                    camera_images = torch.zeros(
                        (self.num_envs, camera_spec.image_size[0], camera_spec.image_size[1], num_channels),
                        device=self.device, dtype=torch.uint8)
                    for env_id in range(self.num_envs):
                        raw_image = self.camera_tensors_list[env_id][name]
                        if raw_image.shape[2] == 4:
                            camera_images[env_id] = raw_image[:, :, :3].clone()
                        elif raw_image.shape[2] == 3:
                            camera_images[env_id] = raw_image.clone()
                        else:
                            raise ValueError(f"Unexpected image channels: {raw_image.shape[2]}")
                elif camera_spec.image_type == 'depth':
                    camera_images = torch.zeros(
                        (self.num_envs, camera_spec.image_size[0], camera_spec.image_size[1]),
                        device=self.device, dtype=torch.float32)
                    for env_id in range(self.num_envs):
                        camera_images[env_id] = self.camera_tensors_list[env_id][name][:, :].clone() * -1.0
                        camera_images[env_id][camera_images[env_id] == np.inf] = 0.0
                else:
                    raise NotImplementedError(f'Image type {camera_spec.image_type} not supported')
                
                camera_images_dict[name] = camera_images
            
            self.gym.end_access_image_tensors(self.sim)
            
            return camera_images_dict
        except Exception as e:
            return None

    def _create_viewer(self):
        """Create viewer."""
        print("Creating viewer...")
        
        camera_props = gymapi.CameraProperties()
        camera_props.width = self.viewer_width
        camera_props.height = self.viewer_height
        
        self.viewer = self.gym.create_viewer(self.sim, camera_props)
        if self.viewer is None:
            raise RuntimeError("Failed to create viewer")

        print(f"Viewer window size: {self.viewer_width}x{self.viewer_height}")

        # Camera position
        cam_pos = gymapi.Vec3(1.0, 0.5, 0.8)
        cam_target = gymapi.Vec3(0.0, 0.0, 0.4)
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

        # Subscribe to keyboard events
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_ESCAPE, "quit")
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_R, "reset")
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_O, "open_gripper")

    def _handle_joystick_events(self):
        """Handle joystick events for IK control."""
        if not self.use_joystick or self.joystick_device is None:
            return
        if not self.joystick_device.has_joystick:
            return

        target_pos, target_rot, target_fing = self.joystick_device.get_teleop_data()

        self.ee_goal_pos = target_pos
        self.ee_goal_rot = target_rot
        self.ee_goal_orn_delta_rpy = torch.zeros((self.num_envs, 3), device=self.device)

        # Update gripper targets - use negative indexing
        gripper_open_pos = torch.tensor([0.0, 0.0], device=self.device)
        gripper_closed_pos = torch.tensor([0.033, 0.033], device=self.device)
        
        gripper_target = (1 - target_fing) * gripper_open_pos + target_fing * gripper_closed_pos
        self.dof_pos_targets[:, -self.num_gripper_joints:] = gripper_target.unsqueeze(0).repeat(self.num_envs, 1)

    def _update_ik(self):
        """Update robot using Pinocchio IK control for arm only."""
        # Skip IK updates for a few frames after reset
        if self.skip_ik_counter > 0:
            self.skip_ik_counter -= 1
            return

        # Get current EE state from Isaac Gym
        ee_pos = self.rb_states[self.ee_idxs, :3]
        ee_rot = self.rb_states[self.ee_idxs, 3:7]

        # Compute goal orientation from RPY delta
        rpy = self.ee_goal_orn_delta_rpy
        quat_delta = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        goal_rot = quat_mul(quat_delta, self.ee_goal_rot)

        # Use cached base body index (avoids expensive per-frame string lookup)
        base_body_idx = self._base_body_idx

        # Process each environment
        for env_idx in range(self.num_envs):
            # Get current joint positions for this environment
            current_dof_pos = self.dof_pos[env_idx].cpu().numpy()
            
            # Build Pinocchio configuration from Isaac Gym state
            q_pin = self._build_pinocchio_config(current_dof_pos)
            
            # Get base pose in world frame
            base_pos_world = self.rb_states[base_body_idx, :3].cpu().numpy()
            base_quat_world = self.rb_states[base_body_idx, 3:7].cpu().numpy()  # (x, y, z, w)
            
            # Get target pose in world frame
            target_pos_world = self.ee_goal_pos[env_idx].cpu().numpy()
            target_quat_world = goal_rot[env_idx].cpu().numpy()  # (x, y, z, w)
            
            # Transform target position from world frame to base frame
            # Since base is fixed in Pinocchio (at origin with identity rotation),
            # we need to express the target relative to the actual base position
            # target_pos_base = R_base^T * (target_pos_world - base_pos_world)
            base_rot_matrix = self.pinocchio_ik.quat_to_rotation_matrix(base_quat_world)
            target_pos_base = base_rot_matrix.T @ (target_pos_world - base_pos_world)
            
            # Transform target orientation from world frame to base frame
            # target_rot_base = R_base^T * R_target_world
            target_rot_world = self.pinocchio_ik.quat_to_rotation_matrix(target_quat_world)
            target_rot_base = base_rot_matrix.T @ target_rot_world
            
            # Solve IK using Pinocchio (single step for real-time control)
            v, err = self.pinocchio_ik.solve_ik_step(q_pin, target_pos_base, target_rot_base)
            
            # Extract arm joint velocities and integrate
            arm_dof_delta = self._extract_arm_dof_delta(v)
            arm_dof_delta_torch = torch.tensor(arm_dof_delta, device=self.device, dtype=torch.float32)
            
            # Update joint targets (only arm) - use negative indexing
            arm_dof_start = -(self.num_arm_joints + self.num_gripper_joints)
            arm_dof_end = -self.num_gripper_joints
            self.dof_pos_targets[env_idx, arm_dof_start:arm_dof_end] = (
                self.dof_pos[env_idx, arm_dof_start:arm_dof_end] + arm_dof_delta_torch
            )
        
        # Keep leg joints at default position
        leg_start, leg_end = self.leg_dof_indices
        leg_default = to_torch(self.leg_default_pos, device=self.device)
        self.dof_pos_targets[:, leg_start:leg_end] = leg_default
        
        # Send to real arm if enabled
        if self.real_arm:
            self._send_to_real_arm()
    
    def _init_real_arm(self, network_interface):
        """Initialize real D1 arm using CycloneDDS."""
        print(f"\n=== Initializing Real D1 Arm ===")
        print(f"  Network interface: {network_interface}")
        
        try:
            # Set CycloneDDS network configuration
            os.environ["CYCLONEDDS_URI"] = f"""<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS xmlns="https://cdds.io/config">
    <Domain id="any">
        <General>
            <Interfaces>
                <NetworkInterface name="{network_interface}" priority="default" multicast="default" />
            </Interfaces>
        </General>
    </Domain>
</CycloneDDS>"""
            
            # Create DDS entities
            self.real_arm_participant = DomainParticipant(domain_id=0)
            self.real_arm_topic = Topic(self.real_arm_participant, "rt/arm_Command", ArmString_)
            self.real_arm_publisher = Publisher(self.real_arm_participant)
            self.real_arm_writer = DataWriter(self.real_arm_publisher, self.real_arm_topic)
            
            print("  DDS publisher initialized!")
            
            # Enable joints
            time.sleep(0.3)
            self._send_arm_command({"address": 1, "funcode": 4, "data": {}})
            print("  Joints enabled")
            
            # Go to zero position
            time.sleep(0.3)
            self._send_arm_command({"address": 1, "funcode": 7, "data": {}})
            print("  Sent zero position command")
            time.sleep(2.0)
            
            print("=== Real D1 Arm Ready ===\n")
        except Exception as e:
            print(f"  Error initializing real arm: {e}")
            self.real_arm = False
            self.real_arm_writer = None
    
    def _send_arm_command(self, command_dict):
        """Send a command to the real arm via DDS."""
        if self.real_arm_writer is None:
            return
        
        self.real_arm_seq += 1
        command_dict["seq"] = self.real_arm_seq
        
        msg = ArmString_(data_=json.dumps(command_dict))
        self.real_arm_writer.write(msg)
    
    def _send_to_real_arm(self):
        """Send current arm joint angles to real D1 arm."""
        if not self.real_arm or self.real_arm_writer is None:
            return
        
        # Rate limiting
        current_time = time.time()
        if current_time - self.real_arm_last_send_time < (1.0 / self.real_arm_control_freq):
            return
        self.real_arm_last_send_time = current_time
        
        # Get arm joint angles (indices for 6 arm joints)
        arm_dof_start = -(self.num_arm_joints + self.num_gripper_joints)
        arm_dof_end = -self.num_gripper_joints
        arm_angles_rad = self.dof_pos_targets[0, arm_dof_start:arm_dof_end].cpu().numpy()
        
        # Convert arm radians -> degrees
        arm_angles_deg = np.degrees(arm_angles_rad)
        
        # Get gripper (average of left/right), range: 0.0 (open) ~ 0.033 (closed)
        gripper_raw = float(self.dof_pos_targets[0, -self.num_gripper_joints:].mean().cpu())
        
        # Map simulation range [0.0, 0.033] -> gripper angle [open_deg, close_deg]
        # Adjust GRIPPER_OPEN_DEG / GRIPPER_CLOSE_DEG to match your real hardware
        GRIPPER_OPEN_DEG  =  60.0   # degrees when fully open
        GRIPPER_CLOSE_DEG = -60.0   # degrees when fully closed
        gripper_normalized = float(np.clip(gripper_raw / 0.033, 0.0, 1.0))
        gripper_deg = GRIPPER_OPEN_DEG + gripper_normalized * (GRIPPER_CLOSE_DEG - GRIPPER_OPEN_DEG)
        
        # Build and send command
        command = {
            "address": 1,
            "funcode": 2,  # Multi-joint control
            "data": {
                "mode": 1,
                "angle0": float(arm_angles_deg[0]),
                "angle1": float(arm_angles_deg[1]),
                "angle2": float(arm_angles_deg[2]),
                "angle3": float(arm_angles_deg[3]),
                "angle4": float(arm_angles_deg[4]),
                "angle5": float(arm_angles_deg[5]),
                "angle6": float(gripper_deg)
            }
        }
        self._send_arm_command(command)

    def _build_pinocchio_config(self, isaac_dof_pos):
        """
        Build Pinocchio configuration from Isaac Gym DoF positions.
        
        Args:
            isaac_dof_pos: Isaac Gym DoF positions (numpy array, shape (num_dofs,))
            
        Returns:
            Pinocchio configuration vector (float64)
        """
        # Isaac Gym and Pinocchio have the same joint order for this robot:
        # [legs(12), arm(6), gripper(2)] = 20 DoFs
        # Just copy the entire configuration and convert to float64
        q_pin = np.asarray(isaac_dof_pos, dtype=np.float64).copy()
        
        return q_pin
    
    def _extract_arm_dof_delta(self, v_pin):
        """
        Extract arm joint velocity delta from Pinocchio velocity vector.
        
        Args:
            v_pin: Pinocchio velocity vector (nv=20 dimensional)
            
        Returns:
            Arm DoF delta (numpy array of shape (6,))
        """
        # Arm joints are at indices 12-17 in both Isaac Gym and Pinocchio
        # pin_arm_v_indices = [12, 13, 14, 15, 16, 17]
        arm_dof_delta = np.zeros(self.num_arm_joints, dtype=np.float64)
        
        if hasattr(self, 'pin_arm_v_indices') and len(self.pin_arm_v_indices) == self.num_arm_joints:
            for i, v_idx in enumerate(self.pin_arm_v_indices):
                if v_idx < len(v_pin):
                    arm_dof_delta[i] = v_pin[v_idx]
        else:
            # Direct mapping: arm is at indices 12-17
            arm_dof_delta = v_pin[12:18].copy()
        
        # Scale down to reduce joystick sensitivity (tune JOYSTICK_ARM_SCALE as needed)
        arm_dof_delta *= self.JOYSTICK_ARM_SCALE
        
        return arm_dof_delta

    def _visualize_target_pose(self):
        """Visualize target pose with coordinate axes."""
        if not hasattr(self, 'viewer') or self.viewer is None:
            return

        try:
            self.gym.clear_lines(self.viewer)
        except:
            return

        for env_idx in range(min(1, self.num_envs)):
            try:
                pos = self.ee_goal_pos[env_idx].cpu().numpy()
                
                rpy = self.ee_goal_orn_delta_rpy[env_idx]
                quat_delta = quat_from_euler_xyz(rpy[0], rpy[1], rpy[2])
                goal_rot = quat_mul(quat_delta.unsqueeze(0), self.ee_goal_rot[env_idx].unsqueeze(0))
                rot = goal_rot[0].cpu().numpy()

                axes = [
                    np.array([1, 0, 0]),
                    np.array([0, 1, 0]),
                    np.array([0, 0, 1]),
                ]

                for axis_idx, axis in enumerate(axes):
                    axis_tensor = torch.tensor(axis, dtype=torch.float32, device=self.device)
                    rot_tensor = torch.tensor(rot, dtype=torch.float32, device=self.device)
                    rotated_axis = quat_apply(rot_tensor, axis_tensor).cpu().numpy()
                    
                    end_point = pos + rotated_axis * self.axis_length

                    vertices = np.array([
                        [pos[0], pos[1], pos[2]],
                        [end_point[0], end_point[1], end_point[2]]
                    ], dtype=np.float32)

                    colors = np.array([self.axis_colors[axis_idx]] * 2, dtype=np.float32)

                    try:
                        self.gym.add_lines(
                            self.viewer,
                            self.envs[env_idx],
                            1,
                            vertices,
                            colors
                        )
                    except:
                        continue
            except:
                continue
    
    def apply_action(self, action, gripper_action=None):
        """
        Apply external action to control the robot via IK.
        
        Args:
            action: numpy array or torch tensor of shape (6,) containing
                   [dx, dy, dz, droll, dpitch, dyaw] - relative changes to EE pose
            gripper_action: Optional scalar or array for gripper control (0=open, 1=close)
        """
        if isinstance(action, np.ndarray):
            action = to_torch(action, device=self.device)
        
        if action.dim() == 1:
            action = action.unsqueeze(0).repeat(self.num_envs, 1)
        
        d_pos = action[:, :3]
        d_rpy = action[:, 3:6]
        
        self.ee_goal_pos += d_pos
        self.ee_goal_orn_delta_rpy += d_rpy
        
        if gripper_action is not None:
            if isinstance(gripper_action, (int, float)):
                gripper_action = torch.tensor([gripper_action], device=self.device)
            elif isinstance(gripper_action, np.ndarray):
                gripper_action = to_torch(gripper_action, device=self.device)
            
            if gripper_action.dim() == 0:
                gripper_action = gripper_action.unsqueeze(0).repeat(self.num_envs)
            
            gripper_open_pos = torch.tensor([0.0, 0.0], device=self.device)
            gripper_closed_pos = torch.tensor([0.033, 0.033], device=self.device)
            
            for env_idx in range(self.num_envs):
                gripper_target = ((1 - gripper_action[env_idx]) * gripper_open_pos + 
                                 gripper_action[env_idx] * gripper_closed_pos)
                self.dof_pos_targets[env_idx, -self.num_gripper_joints:] = gripper_target

    def get_joint_states(self):
        """Get current joint states."""
        return {
            'pos': self.dof_pos[0].cpu().numpy(),
            'vel': self.dof_vel[0].cpu().numpy()
        }
    
    def get_gripper_states(self):
        """Get current gripper joint states."""
        # Get gripper joint positions
        gripper_pos = self.dof_pos[0, -2:].cpu().numpy()
        
        return {
            'gripper_joints': gripper_pos,  # [Joint_L, Joint_R]
        }

    def visualize_camera_images(self, camera_names=None, skip_graphics=True):
        """Visualize camera images."""
        if not hasattr(self, 'camera_spec_dict'):
            return
        
        if hasattr(self, 'viewer') and self.viewer is not None:
            try:
                if self.gym.query_viewer_has_closed(self.viewer):
                    return
            except:
                return
        
        camera_images = self.get_camera_images(skip_graphics=skip_graphics)
        
        if camera_images is None:
            return
        
        if camera_names is None:
            camera_names = list(self.camera_spec_dict.keys())
        
        for name in camera_names:
            if name not in camera_images:
                continue
            
            try:
                img = camera_images[name][0].cpu().numpy()
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imshow(f'Camera: {name}', img_bgr)
            except Exception as e:
                continue
        
        cv2.waitKey(1)

    def step(self):
        """Step simulation."""
        # Handle input devices
        if self.use_joystick:
            self._handle_joystick_events()
        else:
            raise ValueError("No input device selected. Use --use_joystick")

        # Update IK (for arm only)
        self._update_ik()

        # Apply control
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_pos_targets))

        # Step physics
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)

        # Refresh tensors
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)

        # Handle viewer
        if hasattr(self, 'viewer') and self.viewer is not None:
            try:
                if self.gym.query_viewer_has_closed(self.viewer):
                    return False

                for evt in self.gym.query_viewer_action_events(self.viewer):
                    if evt.action == "quit" and evt.value > 0:
                        return False
                    elif evt.action == "reset" and evt.value > 0:
                        self.reset_environment()
                    elif evt.action == "open_gripper" and evt.value > 0:
                        # Open gripper (set to open position)
                        gripper_open_pos = torch.tensor([0.0, 0.0], device=self.device)
                        self.dof_pos_targets[:, -self.num_gripper_joints:] = gripper_open_pos.unsqueeze(0).repeat(self.num_envs, 1)
                        
                        # Apply immediately to override joystick control
                        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_pos_targets))
                        
                        # Reset joystick gripper state if applicable
                        if self.use_joystick and self.joystick_device and self.joystick_device.has_joystick:
                            self.joystick_device.gripper_state = 0.0  # 0 = fully open
                        
                        print("Gripper opened (O key pressed)")

                self._visualize_target_pose()

                try:
                    self.gym.step_graphics(self.sim)
                    self.gym.draw_viewer(self.viewer, self.sim, False)
                    self.gym.sync_frame_time(self.sim)
                except Exception as e:
                    pass
            except Exception as e:
                pass

        return True

    def run(self, num_steps=None, print_joint_info=False):
        """Run simulation loop."""
        print("\n=== Starting simulation ===")
        print("Controls: ESC to quit | R to reset | O to open gripper")
        if self.use_joystick and self.joystick_device and self.joystick_device.has_joystick:
            print("IK Control: Using joystick/gamepad to move arm end-effector")
        else:
            print("IK Control: Use joystick to move arm end-effector (--use_joystick)")
        print()

        step = 0
        try:
            while True:
                if not self.step():
                    print("\nViewer closed")
                    break

                step += 1
                if step % 100 == 0:
                    if print_joint_info:
                        states = self.get_joint_states()
                        ee_pos = self.rb_states[self.ee_idxs[0], :3].cpu().numpy()
                        gripper_states = self.get_gripper_states()
                        
                        info_str = f"Step: {step} | Joint range: [{states['pos'].min():.3f}, {states['pos'].max():.3f}]"
                        info_str += f" | EE pos: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]"
                        print(info_str)
                        
                        # Print gripper info
                        print(f"  Gripper joints: L={gripper_states['gripper_joints'][0]:.4f}, R={gripper_states['gripper_joints'][1]:.4f}")

                if num_steps is not None and step >= num_steps:
                    print(f"\nReached step limit: {num_steps}")
                    break

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cv2.destroyAllWindows()
            self.close()

    def close(self):
        """Clean up."""
        if hasattr(self, 'viewer') and self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
        if hasattr(self, 'sim') and self.sim is not None:
            self.gym.destroy_sim(self.sim)


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description="Go2+D1 with IK control")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--headless", action="store_true", help="Run without viewer")
    parser.add_argument("--steps", type=int, default=None, help="Number of steps")
    parser.add_argument("--print_joints", action="store_true", help="Print joint info")
    parser.add_argument("--use_joystick", action="store_true", help="Use joystick/gamepad for control")
    parser.add_argument("--viewer_width", type=int, default=1920, help="Viewer window width")
    parser.add_argument("--viewer_height", type=int, default=1080, help="Viewer window height")
    # Real arm arguments
    parser.add_argument("--real_arm", action="store_true", help="Enable real D1 arm control")
    parser.add_argument("--interface", type=str, default="eth0", help="Network interface for real arm")

    args = parser.parse_args()

    go2d1 = Go2D1IK(
        num_envs=args.num_envs,
        device=args.device,
        headless=args.headless,
        use_joystick=args.use_joystick,
        viewer_width=args.viewer_width,
        viewer_height=args.viewer_height,
        real_arm=args.real_arm,
        network_interface=args.interface,
    )

    go2d1.run(num_steps=args.steps, print_joint_info=args.print_joints)


if __name__ == "__main__":
    main()