#!/usr/bin/env python3
"""
机械臂路径播放器 - 通过 ZeroMQ 发送关节角度路径
向 C++ 程序（tcp://*:5555）发送逗号分隔的7个关节角度（弧度）

使用方法：
    python arm_path_sender.py                     # 播放默认路径
    python arm_path_sender.py --host 192.168.1.x  # 指定机械狗IP
    python arm_path_sender.py --dry-run           # 不实际发送，仅打印
"""

import zmq
import time
import math
import numpy as np
import argparse

# ============================================================
#  在这里定义你的路径点（单位：度）
#  每一行是一个路径点，包含7个关节角度
#  格式：[joint0, joint1, joint2, joint3, joint4, joint5, joint6]
# ============================================================
WAYPOINTS_DEG = [
    # [  J0,    J1,    J2,    J3,    J4,    J5,    J6  ]
    [   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0 ],  # 起始/初始位置
    [  30.0,  10.0,  -5.0,  20.0,   0.0,  15.0,   0.0 ],  # 路径点1
    [  60.0,  20.0, -10.0,  40.0,  10.0,  30.0,   5.0 ],  # 路径点2
    [  30.0,  10.0,  -5.0,  20.0,   0.0,  15.0,   0.0 ],  # 路径点3（返回）
    [   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0 ],  # 回到初始位置
]

# 每段路径点之间的插值步数（越大越平滑，运动越慢）
STEPS_BETWEEN_WAYPOINTS = 50

# 每帧发送间隔（秒）
FRAME_INTERVAL = 0.02  # 20ms → 50Hz，与 C++ 的 50ms sleep 匹配

# ============================================================


def deg2rad(deg_list):
    """角度数组转弧度"""
    return [d * math.pi / 180.0 for d in deg_list]


def interpolate_waypoints(waypoints_deg, steps):
    """
    在相邻路径点之间做线性插值，生成完整的帧序列。
    
    Args:
        waypoints_deg: List of waypoints in degrees
        steps: Number of interpolation steps between each pair of waypoints
    
    Returns:
        List of frames, each frame is a list of 7 angles in radians
    """
    frames = []
    wp = np.array(waypoints_deg, dtype=float)

    for i in range(len(wp) - 1):
        start = wp[i]
        end = wp[i + 1]
        for s in range(steps):
            alpha = s / steps
            interp = start + alpha * (end - start)
            frames.append(deg2rad(interp.tolist()))

    # 添加最后一个路径点
    frames.append(deg2rad(wp[-1].tolist()))
    return frames


def format_frame(angles_rad):
    """将7个弧度角度格式化为逗号分隔字符串"""
    return ",".join(f"{a:.6f}" for a in angles_rad)


def send_path(host, port, waypoints_deg, steps, interval, dry_run=False, loop=False):
    """
    发送路径到 ZeroMQ 端点。

    Args:
        host:         目标主机 IP
        port:         ZMQ 端口
        waypoints_deg: 路径点列表（度）
        steps:        相邻路径点之间的插值步数
        interval:     每帧间隔（秒）
        dry_run:      若为 True，只打印不发送
        loop:         是否循环播放
    """
    frames = interpolate_waypoints(waypoints_deg, steps)
    total_frames = len(frames)
    total_time = total_frames * interval

    print(f"[路径信息]")
    print(f"  路径点数:   {len(waypoints_deg)}")
    print(f"  总帧数:     {total_frames}")
    print(f"  帧间隔:     {interval*1000:.0f} ms")
    print(f"  预计时长:   {total_time:.1f} s")
    print(f"  目标地址:   tcp://{host}:{port}")
    print(f"  模式:       {'dry-run（仅打印）' if dry_run else '实际发送'}")
    print(f"  循环:       {'是' if loop else '否'}")
    print()

    ctx = None
    pub = None

    if not dry_run:
        ctx = zmq.Context()
        pub = zmq.Socket(ctx, zmq.PUB)
        endpoint = f"tcp://{host}:{port}"
        pub.connect(endpoint)
        print(f"[✓] 已连接到 {endpoint}")
        # ZMQ PUB 需要短暂预热，让订阅者有时间接收
        print("[*] 预热 ZMQ 连接（1秒）...")
        time.sleep(1.0)

    try:
        run = 0
        while True:
            run += 1
            if loop:
                print(f"\n[▶] 开始第 {run} 次播放...")
            else:
                print(f"[▶] 开始播放路径...")

            for i, angles_rad in enumerate(frames):
                msg = format_frame(angles_rad)

                if dry_run:
                    print(f"  帧 {i+1:4d}/{total_frames}  {msg}")
                else:
                    zmq_msg = zmq.Frame(msg.encode())
                    pub.send(zmq_msg)

                    # 每10帧打印一次进度
                    if i % 10 == 0 or i == total_frames - 1:
                        deg_now = [a * 180.0 / math.pi for a in angles_rad]
                        print(f"  帧 {i+1:4d}/{total_frames}  "
                              f"J0={deg_now[0]:6.1f}°  J1={deg_now[1]:6.1f}°  "
                              f"J2={deg_now[2]:6.1f}°  J3={deg_now[3]:6.1f}°")

                time.sleep(interval)

            print(f"[✓] 路径播放完成")

            if not loop:
                break

    except KeyboardInterrupt:
        print("\n[!] 用户中断")
    finally:
        if pub:
            pub.close()
        if ctx:
            ctx.term()
        print("[*] ZMQ 已关闭")


def main():
    parser = argparse.ArgumentParser(
        description="向机械狗上的 ZMQ 端点发送机械臂关节角度路径"
    )
    parser.add_argument(
        "--host", type=str, default="localhost",
        help="机械狗的 IP 地址（默认 localhost，本机测试用）"
    )
    parser.add_argument(
        "--port", type=int, default=5555,
        help="ZMQ 端口（默认 5555）"
    )
    parser.add_argument(
        "--steps", type=int, default=STEPS_BETWEEN_WAYPOINTS,
        help=f"相邻路径点之间的插值步数（默认 {STEPS_BETWEEN_WAYPOINTS}）"
    )
    parser.add_argument(
        "--interval", type=float, default=FRAME_INTERVAL,
        help=f"每帧发送间隔秒数（默认 {FRAME_INTERVAL}）"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="不实际发送，仅打印路径帧"
    )
    parser.add_argument(
        "--loop", action="store_true",
        help="循环播放路径"
    )
    args = parser.parse_args()

    send_path(
        host=args.host,
        port=args.port,
        waypoints_deg=WAYPOINTS_DEG,
        steps=args.steps,
        interval=args.interval,
        dry_run=args.dry_run,
        loop=args.loop,
    )


if __name__ == "__main__":
    main()