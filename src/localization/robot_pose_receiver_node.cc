#include "localization/robot_pose_receiver_node.h"

#include <memory>

namespace localization {

RobotPoseReceiverNode::RobotPoseReceiverNode(nt::NetworkTableInstance instance,
                                             std::string_view pose_topic,
                                             std::string_view output_channel,
                                             std::chrono::milliseconds period)
    : publications_{{output_channel, typeid(RobotPoseMessage)}},
      pose_(instance.GetStructTopic<frc::Pose2d>(pose_topic)
                .Subscribe(
                    frc::Pose2d{},
                    {.periodic = std::chrono::duration<double>(period).count(),
                     .keepDuplicates = true})) {}

auto RobotPoseReceiverNode::CreateCallback()
    -> std::function<void(const control_loop::Context&)> {
  return [this](const control_loop::Context& context) -> void {
    {
      std::scoped_lock lock(mutex_);
      const auto& channel = publications_.front().GetChannel();
      if (context->Exists(channel))
        return;
      const auto pose = pose_.GetAtomic();
      // A cached sample is unavailable after its topic is unpublished.
      context->SetMessage(
          channel, std::make_shared<RobotPoseMessage>(
                       pose.value, pose.time, pose.serverTime,
                       pose.time != 0 && pose_.GetTopic().Exists()));
    }
    for (const auto& callback : callbacks_)
      callback(context);
  };
}

auto RobotPoseReceiverNode::GetDependencies() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  static const std::vector<control_loop::MessageDescriptor> dependencies;
  return dependencies;
}

auto RobotPoseReceiverNode::GetPublications() const
    -> const std::vector<control_loop::MessageDescriptor>& {
  return publications_;
}

void RobotPoseReceiverNode::RegisterCallback(
    const std::function<void(const control_loop::Context&)>& callback) {
  callbacks_.push_back(callback);
}

}  // namespace localization
