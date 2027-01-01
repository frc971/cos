# Common issues
## Cameras
Main file to look at: uvc_camera_node.cc
Camera fails to start up with error code -4: the camera is not physically connected or somehow we lack sudo user permissions (shouldn't happen on an orin because we run everything as root)
Camera fails with error code -99: this is the catch-all error code, but it has only appeared for USB bandwidth issues so far. This can occur when the USB bandwidth is set too high such that the bus is overallocated, or too low [TODO confirm] where every incoming frame exceeds the allocated buffer. The associated value is dwMaxPayloadSize
Camera feeds are getting noisy or having artefacts: the usb bus is overburdened [TODO confirm again, happened at comp]
Camera feeds are blurred: If it looks like smudges, clean with a wipe, but if the feed is uniformly blurred, the lens is not screwed in to the right level. Screw the lens back and forth until you reach the right level of focus, and then clean with a wipe (both steps can be done while the camera is still in the printed mount)
## Localization
Inaccurate pose: Could be extrinsics, check the 3D pose in AdvantageScope. If the extrinsics are wrong or the tag pose is wrong, both proposed position estimates are going to be in the floor or floating
Two cameras disagree: Also could be extrinsics, or one of them is uncalibrated

