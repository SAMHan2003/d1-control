#!/usr/bin/env python3
# Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the MIT License [see LICENSE for details].

"""
Joystick Teleoperation Device for Robot Control

Supports PS4/Xbox controllers with automatic axis mapping detection.
Supports both PyTorch and NumPy backends.
"""

import numpy as np
import pygame
from typing import Tuple, Optional

# Try to import PyTorch for GPU support
try:
    import torch
    from isaacgym.torch_utils import quat_from_euler_xyz
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def euler_to_quat_numpy(euler_angles):
    """
    Convert euler angles (roll, pitch, yaw) to quaternion (x, y, z, w).
    Pure NumPy implementation.
    """
    roll, pitch, yaw = euler_angles[0], euler_angles[1], euler_angles[2]
    
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    
    return np.array([x, y, z, w], dtype=np.float32)


def euler_to_quat_torch(euler_angles, device="cuda:0"):
    """
    Convert euler angles to quaternion using PyTorch.
    """
    if euler_angles.dim() == 1:
        euler_angles = euler_angles.unsqueeze(0)
    roll, pitch, yaw = euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2]
    return quat_from_euler_xyz(roll, pitch, yaw)


class JoystickTeleopDevice:
    """
    PS4 / Xbox 都可用。默认按 PS4 (DualShock 4) 的典型 SDL 映射写的：
    - 左摇杆:  axis 0,1 -> 平移 X/Y
    - 右摇杆:  axis 2,5 -> 旋转 roll/pitch
    - L2/R2:   axis 4,5 或 3,4 -> 平移 Z
    - L1/R1:   button 4,5 -> Yaw 左/右
    - Cross/Circle: button 0,1 -> 抓取/释放
    """
    
    def __init__(self, num_envs=1, device=None):
        """
        Initialize joystick device.
        
        Args:
            num_envs: Number of environments
            device: PyTorch device (e.g., "cuda:0"). If None, uses NumPy backend.
        """
        self.num_envs = num_envs
        self.device = device
        self.use_torch = (device is not None) and HAS_TORCH
        
        # Initialize position and orientation
        if self.use_torch:
            self.position = torch.tensor([0., 0., 0.5], device=device)
            self.euler_angles = torch.tensor([1.57, 0., 1.57], device=device)
            self.vel_pos = torch.zeros(3, device=device)
            self.vel_rot = torch.zeros(3, device=device)
        else:
            self.position = np.array([0., 0., 0.5], dtype=np.float32)
            self.euler_angles = np.array([1.57, 0., 1.57], dtype=np.float32)
            self.vel_pos = np.zeros(3, dtype=np.float32)
            self.vel_rot = np.zeros(3, dtype=np.float32)

        # 步长
        self.position_step = 0.01
        self.rotation_step = 0.12

        # 输入整形参数
        self.deadzone = 0.15
        self.exp = 1.5
        self.alpha_pos = 0.5
        self.alpha_rot = 0.5

        self.gripper_state = 0.0
        self.gripper_speed = 0.002

        # 初始化 pygame/手柄
        pygame.init()
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        if count == 0:
            print("⚠️ 没检测到手柄（/dev/input/js*），确认 USB/蓝牙已配对。")
            self.has_joystick = False
            return
            
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        self.name = self.joystick.get_name()
        print(f"🎮 Joystick connected: {self.name} | axes={self.joystick.get_numaxes()} buttons={self.joystick.get_numbuttons()}")
        self.has_joystick = True

        # 轴映射
        self.axis_map = {
            "lx": 0, "ly": 1,
            "rx": 2, "ry": 5,
            "l2": 4, "r2": 3,
        }
        n_axes = self.joystick.get_numaxes()
        
        if n_axes == 6:
            self.axis_map["lx"] = 0
            self.axis_map["ly"] = 1
            self.axis_map["rx"] = 2
            self.axis_map["ry"] = 5
            self.axis_map["l2"] = 3
            self.axis_map["r2"] = 4
        elif n_axes <= 5:
            self.axis_map["rx"] = 2
            self.axis_map["ry"] = 3
            self.axis_map["l2"] = 4
            self.axis_map["r2"] = 5 if n_axes > 5 else 4
        
        # 自动检测轴类型
        stick_axes = []
        trigger_axes = []
        
        for i in range(n_axes):
            val = self.joystick.get_axis(i)
            if abs(val) < 0.5:
                stick_axes.append(i)
            else:
                trigger_axes.append(i)
        
        if len(stick_axes) >= 4:
            self.axis_map["lx"] = stick_axes[0]
            self.axis_map["ly"] = stick_axes[1]
            self.axis_map["rx"] = stick_axes[2]
            self.axis_map["ry"] = stick_axes[3]
        
        if len(trigger_axes) >= 2:
            self.axis_map["l2"] = trigger_axes[0]
            self.axis_map["r2"] = trigger_axes[1]

        # 按钮映射
        self.btn = {
            "cross": 0, "circle": 1, "square": 2, "triangle": 3,
            "l1": 4, "r1": 5, "share": 8, "options": 9, "ps": 10
        }

    def _shape_axis(self, v: float) -> float:
        if abs(v) < self.deadzone:
            return 0.0
        s = np.sign(v)
        v = (abs(v) - self.deadzone) / (1.0 - self.deadzone)
        return float(s * (v ** self.exp))

    def _read_axis_safe(self, idx: int, default: float = 0.0) -> float:
        try:
            return self.joystick.get_axis(idx)
        except Exception:
            return default

    def get_teleop_data(self):
        """
        获取遥控数据
        
        Returns:
            target_pos: 目标位置 (num_envs, 3)
            target_quat: 目标四元数 (num_envs, 4) - (x, y, z, w)
            gripper_state: 夹爪状态 0~1
        """
        if not self.has_joystick:
            return self._get_static_output()

        pygame.event.pump()

        # 读取摇杆
        lx = self._shape_axis(self._read_axis_safe(self.axis_map["lx"]))
        ly = self._shape_axis(self._read_axis_safe(self.axis_map["ly"]))
        rx = self._shape_axis(self._read_axis_safe(self.axis_map["rx"]))
        ry = self._shape_axis(self._read_axis_safe(self.axis_map["ry"]))

        # 扳机
        l2_raw = self._read_axis_safe(self.axis_map["l2"])
        r2_raw = self._read_axis_safe(self.axis_map["r2"])
        l2_normalized = (l2_raw + 1.0) / 2.0
        r2_normalized = (r2_raw + 1.0) / 2.0
        l2_shaped = 0.0 if l2_normalized < self.deadzone else l2_normalized
        r2_shaped = 0.0 if r2_normalized < self.deadzone else r2_normalized
        z_cmd = (r2_shaped - l2_shaped)

        # Yaw
        yaw_left = self.joystick.get_button(self.btn["l1"])
        yaw_right = self.joystick.get_button(self.btn["r1"])
        yaw_cmd = (yaw_right - yaw_left) * 0.3

        # 计算速度
        if self.use_torch:
            target_vel_pos = torch.tensor([-lx, ly, z_cmd], device=self.device) * self.position_step
            target_vel_rot = torch.tensor([-rx, yaw_cmd, ry], device=self.device) * self.rotation_step
            
            self.vel_pos = (1 - self.alpha_pos) * self.vel_pos + self.alpha_pos * target_vel_pos
            self.vel_rot = (1 - self.alpha_rot) * self.vel_rot + self.alpha_rot * target_vel_rot
            
            # 阈值过滤
            self.vel_pos[torch.abs(self.vel_pos) < 0.0005] = 0.0
            self.vel_rot[torch.abs(self.vel_rot) < 0.002] = 0.0
            
            # 积分
            self.position = self.position + self.vel_pos
            self.euler_angles = self.euler_angles + self.vel_rot
            
            # 角度归一化
            self.euler_angles = torch.remainder(self.euler_angles + np.pi, 2 * np.pi) - np.pi
        else:
            target_vel_pos = np.array([-lx, ly, z_cmd], dtype=np.float32) * self.position_step
            target_vel_rot = np.array([-rx, yaw_cmd, ry], dtype=np.float32) * self.rotation_step
            
            self.vel_pos = (1 - self.alpha_pos) * self.vel_pos + self.alpha_pos * target_vel_pos
            self.vel_rot = (1 - self.alpha_rot) * self.vel_rot + self.alpha_rot * target_vel_rot
            
            self.vel_pos[np.abs(self.vel_pos) < 0.0005] = 0.0
            self.vel_rot[np.abs(self.vel_rot) < 0.002] = 0.0
            
            self.position += self.vel_pos
            self.euler_angles += self.vel_rot
            
            self.euler_angles = np.mod(self.euler_angles + np.pi, 2 * np.pi) - np.pi

        # 夹爪
        if self.joystick.get_button(self.btn["cross"]):
            self.gripper_state = min(1.0, self.gripper_state + self.gripper_speed)
        elif self.joystick.get_button(self.btn["circle"]):
            self.gripper_state = max(0.0, self.gripper_state - self.gripper_speed)

        return self._get_output()

    def _get_static_output(self):
        """返回静态输出（无手柄时）"""
        if self.use_torch:
            target_quat = euler_to_quat_torch(self.euler_angles.unsqueeze(0), self.device)
            return (self.position.repeat(self.num_envs, 1),
                    target_quat.repeat(self.num_envs, 1),
                    self.gripper_state)
        else:
            target_quat = euler_to_quat_numpy(self.euler_angles)
            return (np.tile(self.position, (self.num_envs, 1)),
                    np.tile(target_quat, (self.num_envs, 1)),
                    self.gripper_state)

    def _get_output(self):
        """返回当前输出"""
        if self.use_torch:
            target_quat = euler_to_quat_torch(self.euler_angles.unsqueeze(0), self.device)
            return (self.position.repeat(self.num_envs, 1),
                    target_quat.repeat(self.num_envs, 1),
                    self.gripper_state)
        else:
            target_quat = euler_to_quat_numpy(self.euler_angles)
            return (np.tile(self.position, (self.num_envs, 1)),
                    np.tile(target_quat, (self.num_envs, 1)),
                    self.gripper_state)
