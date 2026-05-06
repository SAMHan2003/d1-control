#!/usr/bin/env python3
"""
Joystick Publisher - runs on your LOCAL PC.

Reads a gamepad/joystick with pygame and publishes ROS 2 messages over
the same network to the robot running arm_controller_robot.py.

Topics published:
  /arm/cmd_vel   (geometry_msgs/TwistStamped)
  /arm/gripper   (std_msgs/Float32)

Gamepad mapping (Xbox / PS layout):
  Left  stick  X/Y  → EE X / Y translation
  Right stick  Y    → EE Z translation
  Right stick  X    → EE yaw
  L2 / R2 triggers  → EE roll / pitch
  RB button         → gripper toggle (open ↔ closed)
  Start button      → print current EE command (debug)

Run on local PC (same ROS_DOMAIN_ID as the robot, same LAN):
  export ROS_DOMAIN_ID=0          # must match robot
  python3 joystick_publisher.py
"""
import zmq
import sys
import math
import time

import pygame

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float32


# ══════════════════════════════════════════════════════════════════════════════
# Constants – tweak to taste
# ══════════════════════════════════════════════════════════════════════════════

PUBLISH_HZ      = 50          # Hz
DEAD_ZONE       = 0.10        # Ignore stick deflections < this value
AXIS_SCALE_POS  = 1.0         # Multiplier for linear axes  (robot scales by EE_POS_STEP)
AXIS_SCALE_ROT  = 1.0         # Multiplier for angular axes (robot scales by EE_ORN_STEP)

# Button / axis indices (Xbox One USB – change if your controller differs)
AXIS_LEFT_X   = 0    # EE Y
AXIS_LEFT_Y   = 1    # EE X  (inverted: push forward = positive)
AXIS_RIGHT_X  = 2    # EE yaw
AXIS_RIGHT_Y  = 3    # EE Z  (inverted)
AXIS_L2       = 4    # EE roll   (analogue trigger, -1 released → +1 pressed)
AXIS_R2       = 5    # EE pitch  (analogue trigger)

BTN_RB        = 5    # Gripper toggle
BTN_START     = 7    # Debug print


def dead_zone(value: float, threshold: float = DEAD_ZONE) -> float:
    if abs(value) < threshold:
        return 0.0
    # Re-scale so output starts at 0 right outside dead zone
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - threshold) / (1.0 - threshold)


# ══════════════════════════════════════════════════════════════════════════════
# ROS 2 node
# ══════════════════════════════════════════════════════════════════════════════

class JoystickPublisher(Node):

    def __init__(self):
        super().__init__("joystick_publisher")

        self.pub_cmd_vel = self.create_publisher(TwistStamped, "/arm/cmd_vel", 10)
        self.pub_gripper = self.create_publisher(Float32, "/arm/gripper", 10)

        self.gripper_closed = False
        self.rb_prev        = False     # previous RB state (edge detection)

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            self.get_logger().error("No joystick detected! Plug in a gamepad and retry.")
            sys.exit(1)

        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        self.get_logger().info(f"Joystick: '{self.joy.get_name()}' "
                               f"({self.joy.get_numaxes()} axes, "
                               f"{self.joy.get_numbuttons()} buttons)")

        period = 1.0 / PUBLISH_HZ
        self.create_timer(period, self._publish)

    # ── Timer callback ─────────────────────────────────────────────────────

    def _publish(self):
        pygame.event.pump()     # process OS events so pygame stays responsive

        # ── Read axes ──────────────────────────────────────────────────────
        def axis(idx):
            try:
                return dead_zone(self.joy.get_axis(idx))
            except Exception:
                return 0.0

        def trigger(idx):
            """Analogue trigger: raw [-1, +1] → [0, 1]."""
            try:
                raw = self.joy.get_axis(idx)
                return (raw + 1.0) / 2.0   # 0 = released, 1 = fully pressed
            except Exception:
                return 0.0

        lx   =  axis(AXIS_LEFT_X)    # EE Y  (strafe)
        ly   = -axis(AXIS_LEFT_Y)    # EE X  (forward/back, inverted)
        rz   = -axis(AXIS_RIGHT_Y)   # EE Z  (up/down, inverted)
        yaw  =  axis(AXIS_RIGHT_X)   # EE yaw

        roll  = trigger(AXIS_L2)     # L2 → positive roll
        pitch = trigger(AXIS_R2)     # R2 → positive pitch

        # ── Gripper toggle on RB rising edge ───────────────────────────────
        try:
            rb_now = bool(self.joy.get_button(BTN_RB))
        except Exception:
            rb_now = False

        if rb_now and not self.rb_prev:
            self.gripper_closed = not self.gripper_closed
            state_str = "CLOSED" if self.gripper_closed else "OPEN"
            self.get_logger().info(f"Gripper → {state_str}")
        self.rb_prev = rb_now

        # ── Debug button ───────────────────────────────────────────────────
        try:
            if self.joy.get_button(BTN_START):
                self.get_logger().info(
                    f"cmd_vel: lx={lx:.2f} ly={ly:.2f} rz={rz:.2f} "
                    f"yaw={yaw:.2f} roll={roll:.2f} pitch={pitch:.2f} "
                    f"gripper={'closed' if self.gripper_closed else 'open'}")
        except Exception:
            pass

        # ── Publish TwistStamped ───────────────────────────────────────────
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "joystick"

        msg.twist.linear.x  = ly   * AXIS_SCALE_POS
        msg.twist.linear.y  = lx   * AXIS_SCALE_POS
        msg.twist.linear.z  = rz   * AXIS_SCALE_POS
        msg.twist.angular.x = (roll - pitch) * AXIS_SCALE_ROT   # combined roll
        msg.twist.angular.y = pitch * AXIS_SCALE_ROT
        msg.twist.angular.z = yaw   * AXIS_SCALE_ROT

        self.pub_cmd_vel.publish(msg)

        # ── Publish gripper ────────────────────────────────────────────────
        g_msg       = Float32()
        g_msg.data  = 1.0 if self.gripper_closed else 0.0
        self.pub_gripper.publish(g_msg)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=== Joystick Publisher ===")
    print(f"Publishing at {PUBLISH_HZ} Hz on /arm/cmd_vel and /arm/gripper")
    print("Make sure ROS_DOMAIN_ID matches the robot!\n")

    rclpy.init()
    node = JoystickPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down …")
    finally:
        pygame.quit()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
