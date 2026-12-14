#!/usr/bin/env python3
import threading
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class ImagePublisherNode(Node):
    def __init__(self):
        super().__init__('image_publisher_node')
        self.declare_parameter('source', '0')
        self.declare_parameter('fps', 20.0)

        source_param = self.get_parameter('source').get_parameter_value().string_value
        fps = self.get_parameter('fps').get_parameter_value().double_value

        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.publisher_ = self.create_publisher(Image, '/image_raw', image_qos)
        self.bridge = CvBridge()

        self.is_file = not source_param.isdigit()
        video_source = source_param if self.is_file else int(source_param)

        if self.is_file:
            self.cap = cv2.VideoCapture(video_source)
        else:
            self.cap = cv2.VideoCapture(video_source, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            self.get_logger().error(f'Failed to open video source: {source_param}')
            raise RuntimeError(f'Cannot open video source: {source_param}')

        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.running = True

        self.paused = False
        self.current_frame = None
        self.updating_ui = False
        self.total_frames = 0

        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
        else:
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cv2.namedWindow('Video Controls', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Video Controls', 550, 90)
            cv2.createTrackbar('Pause (0=Play, 1=Pause)', 'Video Controls', 0, 1, self._on_pause_bar)
            if self.total_frames > 0:
                cv2.createTrackbar(
                    'Frame',
                    'Video Controls',
                    0,
                    max(self.total_frames - 1, 1),
                    self._on_frame_bar
                )
            self.get_logger().info(
                'Video Controls ready: Drag [Frame] to jump & pause, set [Pause]=0 or press [Space] to resume.'
            )

        timer_period = 1.0 / fps
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info(f'Publishing frames from [{source_param}] to /image_raw')

    def _set_paused_state(self, state: bool):
        self.paused = state
        if self.is_file:
            self.updating_ui = True
            cv2.setTrackbarPos('Pause (0=Play, 1=Pause)', 'Video Controls', 1 if state else 0)
            self.updating_ui = False

    def _on_pause_bar(self, val):
        if self.updating_ui or not self.is_file:
            return
        self.paused = (val == 1)

    def _on_frame_bar(self, val):
        if self.updating_ui or not self.is_file:
            return
        # Automatically pause at the selected frame so it does not keep running
        self._set_paused_state(True)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, val)
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = self._resize_if_needed(frame, max_w=960)
            self._publish_frame(self.current_frame)

    def _step_frames(self, delta):
        if not self.is_file or self.total_frames <= 0:
            return
        cur_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        new_pos = max(0, min(self.total_frames - 1, cur_pos + delta))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = self._resize_if_needed(frame, max_w=960)
            self._publish_frame(self.current_frame)
            self.updating_ui = True
            cv2.setTrackbarPos('Frame', 'Video Controls', new_pos)
            self.updating_ui = False

    def _resize_if_needed(self, frame, max_w=640):
        h, w = frame.shape[:2]
        if w > max_w:
            scale = float(max_w) / w
            frame = cv2.resize(frame, (max_w, int(h * scale)))
        return frame

    def _publish_frame(self, frame):
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_frame'
        self.publisher_.publish(msg)

    def _capture_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.frame_lock:
                    self.latest_frame = frame

    def timer_callback(self):
        if self.is_file:
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                self._set_paused_state(not self.paused)
            elif key in (ord('d'), ord('D')):
                self._step_frames(15)
            elif key in (ord('a'), ord('A')):
                self._step_frames(-15)

            if self.paused:
                if self.current_frame is not None:
                    self._publish_frame(self.current_frame)
                return

            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            if not ret:
                return

            self.current_frame = self._resize_if_needed(frame, max_w=960)
            self._publish_frame(self.current_frame)

            if self.total_frames > 0:
                cur_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                self.updating_ui = True
                cv2.setTrackbarPos('Frame', 'Video Controls', min(cur_pos, self.total_frames - 1))
                self.updating_ui = False
        else:
            with self.frame_lock:
                if self.latest_frame is None:
                    return
                frame = self.latest_frame.copy()

            frame = self._resize_if_needed(frame, max_w=640)
            self._publish_frame(frame)

    def destroy_node(self):
        self.running = False
        if self.is_file:
            cv2.destroyAllWindows()
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ImagePublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
