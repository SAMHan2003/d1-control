#!/usr/bin/env python3
"""
ZMQ 连通性测试脚本 - 在本机运行
发送固定角度给机械狗C++程序，验证网络通路和控制是否正常

用法：
    python3 zmq_test_sender.py --ip 192.168.123.161
    python3 zmq_test_sender.py --ip 192.168.0.68      # 按实际IP改
"""

import zmq
import time
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.123.161", help="机械狗IP地址")
    parser.add_argument("--port", type=int, default=5556, help="C++端SUB监听端口")
    args = parser.parse_args()

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    endpoint = f"tcp://{args.ip}:{args.port}"
    pub.connect(endpoint)
    print(f"[✓] Connected to {endpoint}")
    
    # ZMQ PUB-SUB 有 slow joiner 问题，必须等连接建立
    print("等待连接建立 (1s)...")
    time.sleep(1.0)

    # 测试1：发全零角度（回到零位）
    angles_zero = [0.0] * 7
    msg = ",".join(f"{v:.6f}" for v in angles_zero)
    pub.send_string(msg)
    print(f"[发送] 零位指令: {msg}")
    time.sleep(2.0)

    # 测试2：Joint0 转10度
    angles_test = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    msg = ",".join(f"{v:.6f}" for v in angles_test)
    pub.send_string(msg)
    print(f"[发送] Joint0=10°: {msg}")
    time.sleep(2.0)

    # 测试3：回零
    angles_zero = [0.0] * 7
    msg = ",".join(f"{v:.6f}" for v in angles_zero)
    pub.send_string(msg)
    print(f"[发送] 回零: {msg}")
    time.sleep(1.0)

    print("\n测试完成。如果机械臂有动作，说明ZMQ通路正常。")
    print("如果没动，检查：")
    print("  1. IP是否正确（当前:", args.ip, "）")
    print("  2. 防火墙是否放行 5556 端口")
    print("  3. 本机和机械狗是否在同一网段")
    
    pub.close()
    ctx.term()

if __name__ == "__main__":
    main()