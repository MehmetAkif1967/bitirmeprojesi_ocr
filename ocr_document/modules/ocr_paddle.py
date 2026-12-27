from typing import Dict, List
import cv2
import numpy as np
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR


class PrintedTextRecognizer:
    """
    Runs PP-OCRv6 detection and recognition models directly on PyTorch CUDA via RapidOCR.
    Avoids Windows CUDA DLL conflicts between PyTorch and PaddlePaddle.
    """

    def __init__(self, lang: str = "tr", use_torch_gpu: bool = True, device: str = "cuda", model_size: str = "medium"):
        self.lang = lang
        model_type = ModelType.MEDIUM if model_size == "medium" else ModelType.SMALL

        if use_torch_gpu:
            self.ocr = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Det.engine_type": EngineType.TORCH,
                    "Det.lang_type": LangDet.CH,
                    "Det.ocr_version": OCRVersion.PPOCRV6,
                    "Det.model_type": model_type,
                    "Rec.engine_type": EngineType.TORCH,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.model_type": model_type,
                    "EngineConfig.torch.use_cuda": device == "cuda",
                    "EngineConfig.torch.cuda_ep_cfg.device_id": 0,
                }
            )
            self.backend_used = f"rapidocr_ppocrv6_{model_size}_torch_{device}"
        else:
            self.ocr = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Det.engine_type": EngineType.ONNXRUNTIME,
                    "Det.lang_type": LangDet.CH,
                    "Det.ocr_version": OCRVersion.PPOCRV6,
                    "Det.model_type": model_type,
                    "Rec.engine_type": EngineType.ONNXRUNTIME,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.model_type": model_type,
                }
            )
            self.backend_used = f"rapidocr_ppocrv6_{model_size}_onnxruntime"

    def recognize(self, masked_image_rgb: np.ndarray) -> List[Dict]:
        image_bgr = cv2.cvtColor(masked_image_rgb, cv2.COLOR_RGB2BGR)
        result = self.ocr(image_bgr)
        blocks: List[Dict] = []

        if result is None or result.boxes is None or result.txts is None:
            return blocks

        scores = result.scores if result.scores is not None else [0.0] * len(result.txts)

        for poly, text, score in zip(result.boxes, result.txts, scores):
            cleaned = str(text).strip()
            if not cleaned:
                continue
            pts = np.array(poly)
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
            blocks.append({
                "text": cleaned,
                "bbox": [x1, y1, x2, y2],
                "confidence": float(score),
                "source": "printed",
            })

        return blocks