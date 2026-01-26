# SPDX-License-Identifier: MulanPSL-2.0

"""
Copyright (c) 2026 composable-tu
This project is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
"""

import os
from pathlib import Path

import cv2
import mediapipe
import numpy
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

REFERENCE_PTS = numpy.array([[38.2946, 51.6963],  # 左眼
                             [73.5318, 51.5014],  # 右眼
                             [56.0252, 71.7366],  # 鼻尖
                             [56.1396, 92.2048]  # 嘴中心
                             ], dtype=numpy.float32)


class FaceAligner:
    def __init__(self, model_path):
        # 初始化 MediaPipe Face Detector
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE,
                                             min_detection_confidence=0.5)
        self.detector = vision.FaceDetector.create_from_options(options)

    def process(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return None
        h, w = img.shape[:2]

        mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        detection_result = self.detector.detect(mp_image)

        if not detection_result.detections:
            print(f"No face detected in {image_path}")
            return None

        detection = detection_result.detections[0]
        keypoints = detection.keypoints

        src_pts = numpy.array([[keypoints[0].x * w, keypoints[0].y * h],  # 左眼
                               [keypoints[1].x * w, keypoints[1].y * h],  # 右眼
                               [keypoints[2].x * w, keypoints[2].y * h],  # 鼻尖
                               [keypoints[3].x * w, keypoints[3].y * h],  # 嘴中心
                               [keypoints[4].x * w, keypoints[4].y * h],  # 左耳
                               [keypoints[5].x * w, keypoints[5].y * h]  # 右耳
                               ], dtype=numpy.float32)

        dst_pts = REFERENCE_PTS

        M, _ = cv2.estimateAffinePartial2D(src_pts[:4], dst_pts)

        if M is None: return None

        # 执行变换
        face_aligned = cv2.warpAffine(img, M, (112, 112), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return face_aligned


# 目录遍历
def process_directory(source_dir, target_dir, _aligner):
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    all_files = [item for item in source_path.rglob('*') if item.is_file() and item.suffix.lower() in extensions]

    total_files = len(all_files)
    if total_files == 0:
        print("未发现有效图片文件。")
        return

    with tqdm(total=total_files, desc="Processing Faces", unit="img") as pbar:
        for item in all_files:
            rel_path = item.relative_to(source_path)
            target_file = target_path / rel_path
            target_file.parent.mkdir(parents=True, exist_ok=True)

            # 处理图像
            result = _aligner.process(str(item))

            if result is not None:
                try:
                    cv2.imwrite(str(target_file), result)
                    pbar.set_postfix({"last_file": item.name}, refresh=True)
                except Exception as e:
                    tqdm.write(f"写入文件失败 {target_file}: {str(e)}")
            else:
                tqdm.write(f"无法对齐人脸: {item}")

            pbar.update(1)


if __name__ == "__main__":
    MODEL_PATH = "./model/blaze_face_short_range.tflite"

    if not os.path.exists(MODEL_PATH):
        print(f"错误: 找不到模型文件 {MODEL_PATH}")
    else:
        aligner = FaceAligner(MODEL_PATH)
        source_directory = "./source-datasets"
        target_directory = "./processed-datasets"
        process_directory(source_directory, target_directory, aligner)
