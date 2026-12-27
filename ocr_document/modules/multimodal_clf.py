from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from transformers import AutoModel, AutoTokenizer


class MultimodalFusionClassifier(nn.Module):
    """
    Late-fusion classifier combining ResNet-18 (512-d) visual embeddings
    and BERTurk (768-d) textual embeddings via LayerNorm + Concat + MLP + Softmax.
    """

    def __init__(self, bert_model_name: str, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()

        # Visual backbone: ResNet-18 (pretrained on ImageNet)
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        resnet.fc = nn.Identity()
        self.visual_encoder = resnet
        self.visual_dim = 512

        # Textual backbone: BERTurk
        self.text_encoder = AutoModel.from_pretrained(bert_model_name)
        self.text_dim = self.text_encoder.config.hidden_size  # 768

        # Feature normalization before late fusion (SRS Section 4.6.5)
        self.visual_norm = nn.LayerNorm(self.visual_dim)
        self.text_norm = nn.LayerNorm(self.text_dim)

        # Fusion MLP head (randomly initialized until fine-tuning)
        fusion_dim = self.visual_dim + self.text_dim  # 1280
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        image_tensor: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        has_text: bool = True,
    ) -> torch.Tensor:
        v_feat = self.visual_encoder(image_tensor)
        v_feat = self.visual_norm(v_feat)

        if has_text:
            text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            # Mean pooling over valid tokens
            token_embeddings = text_outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            t_feat = sum_embeddings / sum_mask
        else:
            t_feat = torch.zeros((image_tensor.size(0), self.text_dim), device=image_tensor.device)

        t_feat = self.text_norm(t_feat)

        fused = torch.cat([v_feat, t_feat], dim=1)
        logits = self.fusion_mlp(fused)
        return logits


class MultimodalClassifierWrapper:
    def __init__(
        self,
        bert_model_name: str,
        class_names: List[str],
        device: str = "cuda",
        weights_path: str = None,
    ):
        self.device = device
        self.class_names = class_names
        self.is_trained_head = False
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model_name)

        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.model = MultimodalFusionClassifier(
            bert_model_name=bert_model_name,
            num_classes=len(class_names),
        ).to(self.device)

        if weights_path:
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.visual_norm.load_state_dict(ckpt["visual_norm"])
            self.model.text_norm.load_state_dict(ckpt["text_norm"])
            self.model.fusion_mlp.load_state_dict(ckpt["fusion_mlp"])
            self.is_trained_head = True
            print(f"[INFO] Loaded trained fusion head from: {weights_path}")

        self.model.eval()

    @torch.inference_mode()
    def predict(self, image_rgb: np.ndarray, merged_text: str) -> Dict:
        pil_img = Image.fromarray(image_rgb).convert("RGB")
        image_tensor = self.image_transform(pil_img).unsqueeze(0).to(self.device)

        has_text = bool(merged_text and merged_text.strip())
        encoded = self.tokenizer(
            merged_text if has_text else "",
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        logits = self.model(image_tensor, input_ids, attention_mask, has_text=has_text)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        best_idx = int(np.argmax(probs))
        return {
            "predicted_class": self.class_names[best_idx],
            "confidence": float(probs[best_idx]),
            "method": "multimodal_fusion_trained_head" if self.is_trained_head else "multimodal_fusion_untrained_head",
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(self.class_names, probs)},
        }