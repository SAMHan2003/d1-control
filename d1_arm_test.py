#!/usr/bin/env python3
"""
Unitree D1 Arm SDK Test Script

用于测试 D1 机械臂关节控制 (Joint1~Joint6)

使用前请确保:
1. 安装 unitree_sdk2_python: pip3 install -e /path/to/unitree_sdk2_python
2. Go2 机器狗已开机并连接到同一网络
3. D1 机械臂已正确安装在 Go2 上

参考文档: https://support.unitree.com/home/zh/developer/D1Arm_services
"""

import time
import sys
import math
import numpy as np

try:
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import ArmSdkCmd_, ArmSdkFeedback_
    from unitree_sdk2py.utils.crc import CRC
except ImportError as e:
    print(f"错误: 无法导入 unitree_sdk2py")
    print(f"请先安装: pip3 install -e /path/to/unitree_sdk2_python")
    print(f"详细错误: {e}")
    sys.exit(1)


class D1ArmController:
    """D1 机械臂控制器"""
    
    # D1 机械臂关节限位 (弧度)
    # 参考: https://support.unitree.com/home/zh/developer/D1Arm_services
    JOINT_LIMITS = {
        'Joint1': (-2.6, 2.6),      # ±149°
        'Joint2': (-1.57, 1.57),    # ±90°
        'Joint3': (-2.53, 2.53),    # ±145°
        'Joint4': (-1.57, 1.57),    # ±90°
        'Joint5': (-2.53, 2.53),    # ±145°
        'Joint6': (-2.09, 2.09),    # ±120°
    }
    
    # 默认安全位置 (零位)
    ZERO_POSITION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    # 默认 PD 增益
    DEFAULT_KP = [30.0, 30.0, 30.0, 15.0, 15.0, 15.0]
    DEFAULT_KD = [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    
    def __init__(self, network_interface: str = "eth0"):
        """
        初始化 D1 机械臂控制器
        
        Args:
            network_interface: 网络接口名称 (例如 eth0, enp2s0, wlan0)
        """
        self.network_interface = network_interface
        self.crc = CRC()
        
        # 当前状态
        self.current_joint_pos = [0.0] * 6
        self.current_joint_vel = [0.0] * 6
        self.feedback_received = False
        
        # 初始化 DDS
        print(f"正在初始化 DDS (网络接口: {network_interface})...")
        ChannelFactoryInitialize(0, network_interface)
        
        # 创建发布者和订阅者
        self._setup_publishers()
        self._setup_subscribers()
        
        print("D1 机械臂控制器初始化完成")
    
    def _setup_publishers(self):
        """设置 DDS 发布者"""
        # 机械臂命令发布者
        self.arm_cmd_publisher = ChannelPublisher("rt/arm_sdk", ArmSdkCmd_)
        self.arm_cmd_publisher.Init()
        print("  已创建机械臂命令发布者 (rt/arm_sdk)")
    
    def _setup_subscribers(self):
        """设置 DDS 订阅者"""
        # 机械臂反馈订阅者
        self.arm_feedback_subscriber = ChannelSubscriber("rt/armFeedback", ArmSdkFeedback_)
        self.arm_feedback_subscriber.Init(self._arm_feedback_callback, 10)
        print("  已创建机械臂反馈订阅者 (rt/armFeedback)")
    
    def _arm_feedback_callback(self, msg):
        """机械臂反馈回调函数"""
        try:
            # 解析关节位置和速度
            for i in range(6):
                self.current_joint_pos[i] = msg.q[i]
                self.current_joint_vel[i] = msg.dq[i]
            self.feedback_received = True
        except Exception as e:
            print(f"解析反馈消息出错: {e}")
    
    def wait_for_feedback(self, timeout: float = 5.0) -> bool:
        """
        等待接收机械臂反馈
        
        Args:
            timeout: 超时时间 (秒)
            
        Returns:
            是否成功接收到反馈
        """
        print(f"等待机械臂反馈 (超时: {timeout}s)...")
        start_time = time.time()
        while not self.feedback_received:
            if time.time() - start_time > timeout:
                print("错误: 等待反馈超时!")
                return False
            time.sleep(0.1)
        print("成功接收到机械臂反馈")
        return True
    
    def get_joint_positions(self) -> list:
        """获取当前关节位置 (弧度)"""
        return self.current_joint_pos.copy()
    
    def get_joint_positions_deg(self) -> list:
        """获取当前关节位置 (角度)"""
        return [math.degrees(q) for q in self.current_joint_pos]
    
    def print_joint_status(self):
        """打印当前关节状态"""
        print("\n=== 当前关节状态 ===")
        print(f"{'关节':<10} {'位置(rad)':<12} {'位置(deg)':<12} {'速度(rad/s)':<12}")
        print("-" * 48)
        for i in range(6):
            name = f"Joint{i+1}"
            pos_rad = self.current_joint_pos[i]
            pos_deg = math.degrees(pos_rad)
            vel = self.current_joint_vel[i]
            print(f"{name:<10} {pos_rad:>10.4f}   {pos_deg:>10.2f}   {vel:>10.4f}")
        print("=" * 48)
    
    def send_joint_command(self, target_pos: list, kp: list = None, kd: list = None):
        """
        发送关节位置命令
        
        Args:
            target_pos: 目标关节位置 [Joint1, ..., Joint6] (弧度)
            kp: PD 控制的 P 增益 (可选)
            kd: PD 控制的 D 增益 (可选)
        """
        if kp is None:
            kp = self.DEFAULT_KP
        if kd is None:
            kd = self.DEFAULT_KD
        
        # 检查关节限位
        for i, (q, limits) in enumerate(zip(target_pos, self.JOINT_LIMITS.values())):
            if not (limits[0] <= q <= limits[1]):
                print(f"警告: Joint{i+1} 目标位置 {q:.4f} 超出限位 [{limits[0]:.4f}, {limits[1]:.4f}]")
                target_pos[i] = max(limits[0], min(q, limits[1]))
        
        # 构建命令消息
        cmd = ArmSdkCmd_()
        
        # 设置控制模式 (位置控制)
        cmd.mode = 1
        
        # 设置目标位置
        for i in range(6):
            cmd.q[i] = target_pos[i]
            cmd.dq[i] = 0.0  # 目标速度
            cmd.tau[i] = 0.0  # 前馈力矩
            cmd.kp[i] = kp[i]
            cmd.kd[i] = kd[i]
        
        # 计算 CRC
        cmd.crc = self.crc.Crc(cmd)
        
        # 发布命令
        self.arm_cmd_publisher.Write(cmd)
    
    def move_to_position(self, target_pos: list, duration: float = 3.0, 
                         kp: list = None, kd: list = None):
        """
        平滑移动到目标位置
        
        Args:
            target_pos: 目标关节位置 [Joint1, ..., Joint6] (弧度)
            duration: 移动时间 (秒)
            kp: PD 控制的 P 增益 (可选)
            kd: PD 控制的 D 增益 (可选)
        """
        if not self.feedback_received:
            print("错误: 未接收到反馈，无法执行移动")
            return
        
        start_pos = self.get_joint_positions()
        start_time = time.time()
        dt = 0.01  # 控制周期 10ms
        
        print(f"\n开始移动到目标位置 (时长: {duration}s)...")
        print(f"起始位置: {[f'{q:.3f}' for q in start_pos]}")
        print(f"目标位置: {[f'{q:.3f}' for q in target_pos]}")
        
        while True:
            elapsed = time.time() - start_time
            if elapsed >= duration:
                break
            
            # 计算插值比例 (使用 S 曲线平滑)
            t = elapsed / duration
            # 使用 smoothstep 函数使运动更平滑
            s = t * t * (3 - 2 * t)
            
            # 计算当前目标
            current_target = [
                start_pos[i] + s * (target_pos[i] - start_pos[i])
                for i in range(6)
            ]
            
            # 发送命令
            self.send_joint_command(current_target, kp, kd)
            
            time.sleep(dt)
        
        # 发送最终位置
        self.send_joint_command(target_pos, kp, kd)
        print("移动完成!")
    
    def move_to_zero(self, duration: float = 3.0):
        """移动到零位"""
        print("\n移动到零位...")
        self.move_to_position(self.ZERO_POSITION, duration)
    
    def test_single_joint(self, joint_index: int, angle_deg: float = 30.0, duration: float = 2.0):
        """
        测试单个关节
        
        Args:
            joint_index: 关节索引 (1-6)
            angle_deg: 移动角度 (度)
            duration: 移动时间 (秒)
        """
        if not 1 <= joint_index <= 6:
            print(f"错误: 关节索引必须在 1-6 之间")
            return
        
        print(f"\n=== 测试 Joint{joint_index} ===")
        
        # 先移动到零位
        self.move_to_zero(duration=1.5)
        time.sleep(0.5)
        
        # 构建目标位置
        target = self.ZERO_POSITION.copy()
        target[joint_index - 1] = math.radians(angle_deg)
        
        # 移动到目标
        print(f"移动 Joint{joint_index} 到 {angle_deg}°...")
        self.move_to_position(target, duration)
        time.sleep(1.0)
        
        # 返回零位
        print(f"Joint{joint_index} 返回零位...")
        self.move_to_zero(duration)
        
        print(f"Joint{joint_index} 测试完成!")
    
    def test_all_joints(self, angle_deg: float = 20.0, duration: float = 1.5):
        """
        依次测试所有关节
        
        Args:
            angle_deg: 每个关节的测试角度 (度)
            duration: 每次移动的时间 (秒)
        """
        print("\n" + "=" * 50)
        print("开始测试所有关节 (Joint1 ~ Joint6)")
        print("=" * 50)
        
        for i in range(1, 7):
            self.test_single_joint(i, angle_deg, duration)
            time.sleep(0.5)
        
        print("\n所有关节测试完成!")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Unitree D1 机械臂 SDK 测试")
    parser.add_argument("--interface", "-i", type=str, default="eth0",
                       help="网络接口名称 (默认: eth0)")
    parser.add_argument("--test", "-t", type=str, default="status",
                       choices=["status", "zero", "all", "single"],
                       help="测试类型: status(状态), zero(零位), all(所有关节), single(单关节)")
    parser.add_argument("--joint", "-j", type=int, default=1,
                       help="单关节测试时的关节编号 (1-6)")
    parser.add_argument("--angle", "-a", type=float, default=30.0,
                       help="测试角度 (度)")
    parser.add_argument("--duration", "-d", type=float, default=2.0,
                       help="移动时间 (秒)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Unitree D1 机械臂 SDK 测试程序")
    print("=" * 60)
    print(f"网络接口: {args.interface}")
    print(f"测试类型: {args.test}")
    print()
    
    # 提示如何找到网络接口
    print("提示: 使用 'ip addr' 或 'ifconfig' 命令查看可用的网络接口")
    print()
    
    try:
        # 创建控制器
        controller = D1ArmController(args.interface)
        
        # 等待反馈
        if not controller.wait_for_feedback():
            print("无法连接到机械臂，请检查:")
            print("1. Go2 机器狗是否已开机")
            print("2. 网络连接是否正常")
            print("3. 网络接口名称是否正确")
            return
        
        # 打印当前状态
        controller.print_joint_status()
        
        # 执行测试
        if args.test == "status":
            print("\n状态查询完成")
            
        elif args.test == "zero":
            controller.move_to_zero(args.duration)
            
        elif args.test == "all":
            controller.test_all_joints(args.angle, args.duration)
            
        elif args.test == "single":
            controller.test_single_joint(args.joint, args.angle, args.duration)
        
        # 最终状态
        time.sleep(0.5)
        controller.print_joint_status()
        
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
