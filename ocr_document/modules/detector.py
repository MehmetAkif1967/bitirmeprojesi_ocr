from typing import Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO


class HandwritingDetector:
    def __init__(self, model_path: str, device: str = "cuda", conf_threshold: float = 0.25):
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = YOLO(model_path)
        self.is_custom_handwriting_model = self._check_handwriting_class()

    def _check_handwriting_class(self) -> bool:
        names = getattr(self.model, "names", {})
        lower_names = {str(v).lower() for v in names.values()}
        return any("handwrit" in name or "el_yazisi" in name for name in lower_names)

    def detect_and_mask(
        self,
        image_rgb: np.ndarray,
        mock_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        force_untrained_yolo: bool = False,
    ) -> Dict:
        """
        Detects handwriting bounding boxes, crops them for HTR, and masks them
        with white pixels on a copy of the image for PaddleOCR.
        """
        h, w = image_rgb.shape[:2]
        detections: List[Dict] = []

        if mock_boxes:
            for (x1, y1, x2, y2) in mock_boxes:
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    detections.append({"bbox": [x1, y1, x2, y2], "confidence": 1.0, "label": "mock_handwriting"})
        else:
            results = self.model.predict(
                source=np.ascontiguousarray(image_rgb[..., ::-1]),  # Ultralytics expects BGR arrays
                device=self.device,
                conf=self.conf_threshold,
                verbose=False,
            )
            if self.is_custom_handwriting_model or force_untrained_yolo:
                for res in results:
                    if res.boxes is None:
                        continue
                    for box in res.boxes:
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        conf = float(box.conf[0].item())
                        cls_id = int(box.cls[0].item())
                        label = self.model.names.get(cls_id, str(cls_id))
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf, "label": label})

        masked_image = image_rgb.copy()
        crops: List[Dict] = []

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Signatures are masked but never sent to TrOCR (SDD 4.2)
            if det["label"] != "imza":
                crops.append({
                    "image": image_rgb[y1:y2, x1:x2].copy(),
                    "bbox": [x1, y1, x2, y2],
                    "det_confidence": det["confidence"],
                    "label": det["label"],
                })
            # Mask detected handwriting area with white pixels to prevent duplicate OCR reads
            masked_image[y1:y2, x1:x2] = 255

        return {
            "detections": detections,
            "crops": crops,
            "masked_image": masked_image,
            "used_untrained_bypass": (not self.is_custom_handwriting_model and not mock_boxes and not force_untrained_yolo),
        }