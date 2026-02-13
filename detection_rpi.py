#!/home/cic/hailo-apps-infra/venv_hailo_apps/bin/python

import cv2
import time
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from ultralytics import YOLO


# ============================
class CPURosDetector(Node):

    def __init__(self):

        super().__init__("cpu_ros2_detector")

        self.pub = self.create_publisher(
            Float32MultiArray,
            "/detector/bboxes",
            10
        )

        # -------------------------
        # Load model (PyTorch)
        # -------------------------

        self.get_logger().info("Loading YOLOv8 (CPU, PyTorch)...")

        self.model = YOLO("yolov8n.pt")

        self.model.to("cpu")


        # -------------------------
        # Camera
        # -------------------------

        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)


        if not self.cap.isOpened():
            self.get_logger().error("Camera not opened")
            exit(1)

        # -------------------------
        # Stats
        # -------------------------

        self.last = time.time()
        self.count = 0

        self.timer = self.create_timer(0.03, self.loop)


    # ============================
    def loop(self):

        ret, frame = self.cap.read()

        if not ret:
            return

        # -------------------------
        # Inference
        # -------------------------

        t0 = time.time()

        results = self.model(
            frame,
            device="cpu",
            imgsz=640,
            conf=0.5,
            verbose=False
        )

        infer_ms = (time.time() - t0) * 1000


        # -------------------------
        # Postprocess
        # -------------------------

        boxes = []

        for r in results:

            if r.boxes is None:
                continue

            for box in r.boxes:

                cls = int(box.cls[0])

                # Person = 0
                if cls != 0:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                boxes.append([
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ])


        # -------------------------
        # ROS publish
        # -------------------------

        msg = Float32MultiArray()

        for b in boxes:
            msg.data.extend(b)

        if msg.data:
            self.pub.publish(msg)


        # -------------------------
        # FPS
        # -------------------------

        self.count += 1

        if self.count % 10 == 0:

            fps = 10 / (time.time() - self.last)
            self.last = time.time()

            self.get_logger().info(
                f"CPU PyTorch FPS: {fps:.2f} | Infer: {infer_ms:.1f} ms"
            )


        # -------------------------
        # Display (optional)
        # -------------------------

        for b in boxes:
            cv2.rectangle(
                frame,
                (int(b[0]), int(b[1])),
                (int(b[2]), int(b[3])),
                (0,255,0),
                2
            )

        cv2.imshow("CPU Detector (PyTorch)", frame)

        if cv2.waitKey(1) == 27:
            rclpy.shutdown()



# ============================
def main():

    rclpy.init()

    node = CPURosDetector()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
