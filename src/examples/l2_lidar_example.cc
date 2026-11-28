/**********************************************************************
 Copyright (c) 2020-2024, Unitree Robotics.Co.Ltd. All rights reserved.
***********************************************************************/

#include <iostream>
#include <string>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "unitree_lidar_sdk.h"

ABSL_FLAG(std::string, lidar_ip, "192.168.199.110", "LiDAR IPv4 address");
ABSL_FLAG(std::string, local_ip, "192.168.199.135", "Host IPv4 bind address");

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  const std::string lidar_ip = absl::GetFlag(FLAGS_lidar_ip);
  const std::string local_ip = absl::GetFlag(FLAGS_local_ip);
  constexpr unsigned short kLidarPort = 6101;
  constexpr unsigned short kLocalPort = 6201;

  using namespace unilidar_sdk2;
  UnitreeLidarReader* reader = createUnitreeLidarReader();
  if (reader->initializeUDP(kLidarPort, lidar_ip, kLocalPort, local_ip)) {
    std::cerr << "Failed to initialize LiDAR UDP on " << local_ip << ':'
              << kLocalPort << '\n';
    return 1;
  }

  LidarImuData imu;
  PointCloudUnitree cloud;
  double vx = 0, vy = 0;
  double prev_timestamp = 0;
  while (true) {
    switch (const int status = reader->runParse()) {
      case LIDAR_IMU_DATA_PACKET_TYPE:
        if (reader->getImuData(imu)) {
          std::cout << "IMU seq=" << imu.info.seq << " acceleration=("
                    << imu.linear_acceleration[0] << ", "
                    << imu.linear_acceleration[1] << ", "
                    << imu.linear_acceleration[2] << ')' << '\n';
          if (prev_timestamp != 0) {
            double curr_timestamp =
                imu.info.stamp.sec + imu.info.stamp.nsec * 1e-9;
            double duration = curr_timestamp - prev_timestamp;
            vx += duration * imu.linear_acceleration[0];
            vy += duration * imu.linear_acceleration[1];
            std::cout << "vx: " << vx << " vy: " << vy
                      << " duration: " << duration << "\n";
          }
          prev_timestamp = imu.info.stamp.sec + imu.info.stamp.nsec * 1e-9;
        }
        break;
      case LIDAR_POINT_DATA_PACKET_TYPE:
        if (reader->getPointCloud(cloud) && !cloud.points.empty()) {
          const auto& point = cloud.points.front();
          std::cout << "Cloud id=" << cloud.id
                    << " points=" << cloud.points.size() << " first xyz=("
                    << point.x << ", " << point.y << ", " << point.z << ')'
                    << '\n';
        }
        break;
      default:
        std::cout << "Break: " << status << "\n";
        break;
    }
  }
}
