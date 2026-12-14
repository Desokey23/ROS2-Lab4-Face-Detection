#!/usr/bin/env python3
import os
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge
import cv2

from face_detection_lab4.msg import BBox, BBoxArray


class DetectionNode(Node):
    def __init__(self):
        super().__init__('detection_node')

        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.subscription = self.create_subscription(
            Image,
            '/image_raw',
            self.image_callback,
            image_qos
        )
        self.image_pub = self.create_publisher(Image, '/image_with_detection', image_qos)
        self.bbox_pub = self.create_publisher(BBoxArray, '/raw_detection', 10)
        self.bridge = CvBridge()

        share_dir = get_package_share_directory('face_detection_lab4')
        prototxt_path = os.path.join(share_dir, 'models', 'deploy.prototxt')
        model_path = os.path.join(share_dir, 'models', 'res10_300x300_ssd_iter_140000.caffemodel')

        if os.path.exists(prototxt_path) and os.path.exists(model_path) and os.path.getsize(model_path) > 0:
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
            self.use_dnn = True
            self.get_logger().info('Detection Node started (Deduplicated Multi-Scale DNN).')
        else:
            self.use_dnn = False
            cascade_dir = cv2.data.haarcascades if hasattr(cv2, 'data') else '/usr/share/opencv4/haarcascades/'
            self.face_cascade = cv2.CascadeClassifier(
                os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')
            )
            self.get_logger().warn('DNN model files missing; falling back to Haar Cascade.')

        self.confidence_threshold = 0.55
        self.fx = 650.0
        self.fy = 650.0
        self.real_face_width_m = 0.16

    def _run_ssd_on_crop(self, crop, ox1, oy1, ox2, oy2, img_w, img_h, is_tile=False):
        ch, cw = crop.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(crop, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        boxes = []
        confidences = []
        margin = 10

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence >= self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([cw, ch, cw, ch])
                x1, y1, x2, y2 = box.astype('int')
                x1 = max(0, x1 + ox1)
                y1 = max(0, y1 + oy1)
                x2 = min(img_w - 1, x2 + ox1)
                y2 = min(img_h - 1, y2 + oy1)

                # Reject partial faces sliced by internal tile split lines
                if is_tile:
                    if (ox1 > 0 and x1 <= ox1 + margin) or \
                       (oy1 > 0 and y1 <= oy1 + margin) or \
                       (ox2 < img_w and x2 >= ox2 - margin) or \
                       (oy2 < img_h and y2 >= oy2 - margin):
                        continue

                w = x2 - x1
                h = y2 - y1
                if 20 < w < img_w * 0.85 and 20 < h < img_h * 0.9:
                    boxes.append([int(x1), int(y1), int(w), int(h)])
                    confidences.append(confidence)

        return boxes, confidences

    def _filter_duplicate_boxes(self, boxes, confidences):
        if not boxes:
            return []

        # Sort by confidence descending so full/strong detections take priority
        order = sorted(range(len(boxes)), key=lambda i: confidences[i], reverse=True)
        kept = []

        for idx in order:
            x, y, w, h = boxes[idx]
            x2, y2 = x + w, y + h
            area = w * h
            is_duplicate = False

            for (kx, ky, kw, kh, _) in kept:
                kx2, ky2 = kx + kw, ky + kh
                karea = kw * kh

                ix1 = max(x, kx)
                iy1 = max(y, ky)
                ix2 = min(x2, kx2)
                iy2 = min(y2, ky2)

                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = area + karea - inter
                    min_area = min(area, karea)

                    # Suppress both standard overlap (IoU) and inner sub-boxes (IoMin)
                    if (inter / float(union)) > 0.30 or (inter / float(min_area)) > 0.40:
                        is_duplicate = True
                        break

            if not is_duplicate:
                kept.append((x, y, w, h, confidences[idx]))

        return kept

    def _detect_faces_multiscale(self, frame):
        img_h, img_w = frame.shape[:2]
        all_boxes = []
        all_confidences = []

        # Pass 1: Full frame
        b, c = self._run_ssd_on_crop(frame, 0, 0, img_w, img_h, img_w, img_h, is_tile=False)
        all_boxes.extend(b)
        all_confidences.extend(c)

        # Pass 2: 2x2 overlapping tiles for small/distant faces
        mid_x = img_w // 2
        mid_y = img_h // 2
        pad_x = int(img_w * 0.10)
        pad_y = int(img_h * 0.10)

        tiles = [
            (0, 0, min(img_w, mid_x + pad_x), min(img_h, mid_y + pad_y)),
            (max(0, mid_x - pad_x), 0, img_w, min(img_h, mid_y + pad_y)),
            (0, max(0, mid_y - pad_y), min(img_w, mid_x + pad_x), img_h),
            (max(0, mid_x - pad_x), max(0, mid_y - pad_y), img_w, img_h),
        ]

        for (tx1, ty1, tx2, ty2) in tiles:
            crop = frame[ty1:ty2, tx1:tx2]
            b, c = self._run_ssd_on_crop(crop, tx1, ty1, tx2, ty2, img_w, img_h, is_tile=True)
            all_boxes.extend(b)
            all_confidences.extend(c)

        return self._filter_duplicate_boxes(all_boxes, all_confidences)

    def estimate_pose(self, x, y, w, h, img_w, img_h):
        pose = Pose()
        cx = img_w / 2.0
        cy = img_h / 2.0
        u = x + (w / 2.0)
        v = y + (h / 2.0)

        z = (self.fx * self.real_face_width_m) / float(max(w, 1))
        pose.position.x = ((u - cx) * z) / self.fx
        pose.position.y = ((v - cy) * z) / self.fy
        pose.position.z = z

        pose.orientation.x = 0.0
        pose.orientation.y = 0.0
        pose.orientation.z = 0.0
        pose.orientation.w = 1.0
        return pose

    def image_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        img_h, img_w = frame.shape[:2]

        if self.use_dnn:
            detected_faces = self._detect_faces_multiscale(frame)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self.face_cascade.detectMultiScale(gray, 1.15, 6, minSize=(40, 40))
            detected_faces = [(x, y, w, h, 1.0) for (x, y, w, h) in rects]

        bbox_array_msg = BBoxArray()

        for (x, y, w, h, conf) in detected_faces:
            bbox_msg = BBox()
            bbox_msg.x = float(x)
            bbox_msg.y = float(y)
            bbox_msg.w = float(w)
            bbox_msg.h = float(h)
            bbox_msg.pose = self.estimate_pose(x, y, w, h, img_w, img_h)
            bbox_array_msg.boxes.append(bbox_msg)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f'Face ({conf*100:.0f}%) Z:{bbox_msg.pose.position.z:.2f}m'
            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        self.bbox_pub.publish(bbox_array_msg)

        annotated_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        annotated_msg.header = msg.header
        self.image_pub.publish(annotated_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
