#!/usr/bin/env python3
"""
Test D1 Arm Control with correct DDS message type.

This script tests sending commands to the D1 arm using the correct
ArmString_ message type that matches the C++ SDK.

Usage:
    python test_d1_arm.py --interface enp2s0
"""

import json
import time
import argparse
from dataclasses import dataclass

# CycloneDDS imports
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


class D1ArmController:
    """Controller for Unitree D1 arm using DDS."""
    
    TOPIC_NAME = "rt/arm_Command"
    
    def __init__(self, interface: str = "enp2s0"):
        """Initialize DDS domain and publisher."""
        print(f"=== Initializing D1 Arm Controller ===")
        print(f"  Network interface: {interface}")
        
        # Create DDS domain participant with network interface
        self.participant = DomainParticipant(
            domain_id=0,
            # Use environment variable for network interface
        )
        
        # Create topic with correct message type
        self.topic = Topic(self.participant, self.TOPIC_NAME, ArmString_)
        
        # Create publisher and writer
        self.publisher = Publisher(self.participant)
        self.writer = DataWriter(self.publisher, self.topic)
        
        self.seq = 0
        print(f"  Topic: {self.TOPIC_NAME}")
        print(f"  Message type: {ArmString_.__idl_typename__}")
        print(f"=== D1 Arm Controller Ready ===\n")
    
    def send_command(self, command_dict: dict):
        """Send a command to the arm."""
        self.seq += 1
        command_dict["seq"] = self.seq
        
        json_str = json.dumps(command_dict)
        msg = ArmString_(data_=json_str)
        
        print(f"  Sending: {json_str[:80]}...")
        self.writer.write(msg)
    
    def enable_joints(self):
        """Enable all arm joints."""
        print("Enabling joints...")
        command = {
            "seq": 0,
            "address": 1,
            "funcode": 4,  # Enable joints
            "data": {}
        }
        self.send_command(command)
        time.sleep(0.5)
    
    def zero_position(self):
        """Move arm to zero position."""
        print("Moving to zero position...")
        command = {
            "seq": 0,
            "address": 1,
            "funcode": 7,  # Zero position
            "data": {}
        }
        self.send_command(command)
        time.sleep(2.0)
    
    def set_joint_angles(self, angles: list, gripper: float = 0.0):
        """
        Set joint angles in degrees.
        
        Args:
            angles: List of 6 joint angles [j1, j2, j3, j4, j5, j6] in degrees
            gripper: Gripper angle in degrees
        """
        command = {
            "seq": 0,
            "address": 1,
            "funcode": 2,  # Multi-joint control
            "data": {
                "mode": 1,
                "angle0": float(angles[0]),
                "angle1": float(angles[1]),
                "angle2": float(angles[2]),
                "angle3": float(angles[3]),
                "angle4": float(angles[4]),
                "angle5": float(angles[5]),
                "angle6": float(gripper)
            }
        }
        self.send_command(command)


def main():
    parser = argparse.ArgumentParser(description="Test D1 Arm Control")
    parser.add_argument("--interface", type=str, default="enp2s0",
                        help="Network interface name")
    parser.add_argument("--test_motion", action="store_true",
                        help="Test arm motion")
    args = parser.parse_args()
    
    # Set network interface via environment variable
    import os
    os.environ["CYCLONEDDS_URI"] = f"""<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS xmlns="https://cdds.io/config">
    <Domain id="any">
        <General>
            <Interfaces>
                <NetworkInterface name="{args.interface}" priority="default" multicast="default" />
            </Interfaces>
        </General>
    </Domain>
</CycloneDDS>"""
    
    # Create controller
    controller = D1ArmController(args.interface)
    
    # Enable and zero
    controller.enable_joints()
    controller.zero_position()
    
    if args.test_motion:
        print("\n=== Testing arm motion ===")
        
        # Test position 1: Move joint 2
        print("\nPosition 1: Joint2 = -30 degrees")
        controller.set_joint_angles([0, -30, 30, 0, 15, 0])
        time.sleep(2.0)
        
        # Test position 2: Move joint 2 more
        print("\nPosition 2: Joint2 = -60 degrees")
        controller.set_joint_angles([0, -60, 60, 0, 30, 0])
        time.sleep(2.0)
        
        # Return to zero
        print("\nReturning to zero...")
        controller.zero_position()
    
    print("\n=== Test Complete ===")


if __name__ == "__main__":
    main()
