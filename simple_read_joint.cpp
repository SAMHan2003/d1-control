#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/channel/channel_factory.hpp>

#include <iostream>
#include <iomanip>
#include <string>
#include <mutex>
#include <thread>
#include <chrono>

#include "msg/ArmString_.hpp"

#define TOPIC_FEEDBACK "rt/arm_Feedback"

using namespace unitree::robot;

// 全局变量存储关节角度
static double current_angles[7] = {0};
static bool angles_initialized = false;
static std::mutex angles_mutex;

// 从 JSON 字符串中提取角度值
double extractAngle(const std::string& data, const std::string& key)
{
    std::string search_key = "\"" + key + "\":";
    size_t pos = data.find(search_key);
    if (pos == std::string::npos) {
        return 0.0;
    }

    pos += search_key.length();
    // 跳过空格
    while (pos < data.length() && (data[pos] == ' ' || data[pos] == '\t')) {
        pos++;
    }

    size_t end = pos;
    while (end < data.length() &&
           (data[end] == '-' || data[end] == '.' ||
            (data[end] >= '0' && data[end] <= '9'))) {
        end++;
    }

    if (end <= pos) {
        return 0.0;
    }

    try {
        return std::stod(data.substr(pos, end - pos));
    } catch (...) {
        return 0.0;
    }
}

// 反馈回调函数：更新 current_angles
void FeedbackHandler(const void* msg)
{
    const unitree_arm::msg::dds_::ArmString_* pm =
        (const unitree_arm::msg::dds_::ArmString_*)msg;
    std::string data = pm->data_();

    // 只处理 funcode=1 且包含 angle0 的消息
    if (data.find("\"funcode\":1") != std::string::npos &&
        data.find("\"angle0\"") != std::string::npos)
    {
        std::lock_guard<std::mutex> lock(angles_mutex);

        current_angles[0] = extractAngle(data, "angle0");
        current_angles[1] = extractAngle(data, "angle1");
        current_angles[2] = extractAngle(data, "angle2");
        current_angles[3] = extractAngle(data, "angle3");
        current_angles[4] = extractAngle(data, "angle4");
        current_angles[5] = extractAngle(data, "angle5");
        current_angles[6] = extractAngle(data, "angle6");

        if (!angles_initialized) {
            angles_initialized = true;
            std::cout << "\n[✓] First feedback received.\n";
        }
    }
}

int main()
{
    std::cout << "========================================\n";
    std::cout << "D1 Arm - Simple Joint Angle Reader\n";
    std::cout << "========================================\n\n";

    // 1) 初始化 DDS（网卡名按你之前的）
    // ChannelFactory::Instance()->Init(0, "enx00e04d76c762");
    ChannelFactory::Instance()->Init(0, "enxa0cec8b33066");

    // 2) 订阅反馈
    ChannelSubscriber<unitree_arm::msg::dds_::ArmString_> feedback_sub(TOPIC_FEEDBACK);
    feedback_sub.InitChannel(FeedbackHandler);

    std::cout << "[1] Subscribed to feedback topic: " << TOPIC_FEEDBACK << "\n";
    std::cout << "[2] Waiting for first feedback...\n";

    // 3) 等第一帧数据（最多等 10 秒）
    int wait_sec = 0;
    while (!angles_initialized && wait_sec < 10) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        wait_sec++;
        std::cout << "    waiting... (" << wait_sec << " s)\n";
    }

    if (!angles_initialized) {
        std::cerr << "\n[✗] Error: No joint feedback received. Please check connection.\n";
        return 1;
    }

    std::cout << "\n[3] Start printing joint angles (Ctrl + C to exit)\n\n";

    // 4) 循环打印当前关节角度（10 Hz）
    while (true) {
        {
            std::lock_guard<std::mutex> lock(angles_mutex);
            std::cout << "\r[Current] "
                      << std::fixed << std::setprecision(2)
                      << "a0:" << current_angles[0] << "  "
                      << "a1:" << current_angles[1] << "  "
                      << "a2:" << current_angles[2] << "  "
                      << "a3:" << current_angles[3] << "  "
                      << "a4:" << current_angles[4] << "  "
                      << "a5:" << current_angles[5] << "  "
                      << "a6:" << current_angles[6] << "      "
                      << std::flush;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    return 0;
}
