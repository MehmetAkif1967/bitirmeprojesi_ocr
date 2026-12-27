from typing import Dict, List
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class HandwritingRecognizer:
    def __init__(self, model_name: str, device: str = "cuda"):
        self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _is_mostly_blank(crop_rgb: np.ndarray, dark_pixel_threshold: int = 220, min_ink_ratio: float = 0.003) -> bool:
        """Filters out blank or near-blank crops to avoid unnecessary decoding."""
        if crop_rgb.size == 0:
            return True
        gray = crop_rgb.mean(axis=2)
        ink_ratio = float(np.mean(gray < dark_pixel_threshold))
        return ink_ratio < min_ink_ratio

    @torch.inference_mode()
    def recognize_crops(self, crops: List[Dict], batch_size: int = 8) -> List[Dict]:
        """Runs TrOCR-Handwritten on non-blank cropped RGB regions."""
        valid_crops = [c for c in crops if not self._is_mostly_blank(c["image"])]
        if not valid_crops:
            return []

        results: List[Dict] = []
        use_amp = self.device == "cuda"

        for i in range(0, len(valid_crops), batch_size):
            batch = valid_crops[i : i + batch_size]
            pil_images = [Image.fromarray(item["image"]).convert("RGB") for item in batch]

            pixel_values = self.processor(images=pil_images, return_tensors="pt").pixel_values.to(self.device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = self.model.generate(
                    pixel_values,
                    max_new_tokens=48,
                    num_beams=1,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            generated_ids = out.sequences
            # Mean token probability of each line, padding excluded
            token_probs = self.model.compute_transition_scores(generated_ids, out.scores, normalize_logits=True).float().exp()
            valid = (generated_ids[:, -token_probs.shape[1]:] != self.processor.tokenizer.pad_token_id).float()
            confidences = ((token_probs.nan_to_num() * valid).sum(1) / valid.sum(1).clamp(min=1)).tolist()

            decoded_texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)

            for item, text, conf in zip(batch, decoded_texts, confidences):
                cleaned = text.strip()
                if cleaned:
                    results.append({
                        "text": cleaned,
                        "bbox": item["bbox"],
                        "confidence": conf,
                        "source": "handwritten",
                    })

        return results