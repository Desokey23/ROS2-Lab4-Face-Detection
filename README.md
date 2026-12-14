# ROS 2 Lab 4: Face Detection with Image Topics & Custom Messages

A real-time ROS 2 Humble computer vision pipeline that captures frames from a webcam or video file, detects human faces using OpenCV DNN SSD face detector, estimates 3D camera-frame coordinates (geometry_msgs/Pose), and publishes custom bounding box messages.

## Package Structure
- CMakeLists.txt
- package.xml
- README.md
- models/ (deploy.prototxt & res10_300x300_ssd_iter_140000.caffemodel)
- msg/ (BBox.msg & BBoxArray.msg)
- screenshots/result.png
- scripts/ (image_publisher.py & detection_node.py)

## Topics & Custom Interfaces
| Topic | Message Type | Purpose |
| :--- | :--- | :--- |
| /image_raw | sensor_msgs/msg/Image | Input video frames from webcam or video file |
| /image_with_detection | sensor_msgs/msg/Image | Annotated image with bounding boxes, confidence, and depth |
| /raw_detection | face_detection_lab4/msg/BBoxArray | Real-time list of detected bounding boxes and 3D poses |

### Custom Message (msg/BBox.msg)
- float64 x
- float64 y
- float64 w
- float64 h
- geometry_msgs/Pose pose

## Build Instructions
    mkdir -p ~/ros2_lab4_ws/src
    cd ~/ros2_lab4_ws/src
    git clone [https://github.com/Desokey23/ROS2-Lab4-Face-Detection.git](https://github.com/Desokey23/ROS2-Lab4-Face-Detection.git)
    cd ~/ros2_lab4_ws
    colcon build --packages-select face_detection_lab4
    source install/setup.bash

## Running the Nodes
1. Start the Image Publisher Node (defaults to webcam 0, or pass a video file path):
    source ~/ros2_lab4_ws/install/setup.bash
    ros2 run face_detection_lab4 image_publisher.py
    # Or with video file:
    ros2 run face_detection_lab4 image_publisher.py --ros-args -p source:=/path/to/face.mp4

2. Start the Face Detection Node (in a new terminal):
    source ~/ros2_lab4_ws/install/setup.bash
    ros2 run face_detection_lab4 detection_node.py

3. Visualize & Verify Detections:
    ros2 run rqt_image_view rqt_image_view /image_with_detection
    ros2 topic echo /raw_detection

## Sample Output
![Detection Result](screenshots/result.png)
