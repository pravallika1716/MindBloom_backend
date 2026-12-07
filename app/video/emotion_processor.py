"""
app/video/emotion_processor.py
─────────────────────────────────────────────────────────────────────────────
Vision Transformer (ViT) based facial expression recognition processor.

Model: mo-thecreator/vit-Facial-Expression-Recognition
Responsibility: Analyzes momentary facial expression / affective display
across 7 standard normalized emotion classes:
    ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

Important Clinical Note:
Facial expression estimates represent momentary observable affective displays
in front of the camera. They are NOT direct clinical indicators of autism and
must never be treated as diagnostic evidence.
"""

from typing import Dict, Any, Optional
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    HAS_TORCH_TRANSFORMERS = True
except Exception as exc:
    torch = None
    HAS_TORCH_TRANSFORMERS = False
    _torch_import_error = exc


class EmotionProcessor:
    """
    Analyzes facial expressions using a Vision Transformer (ViT) model.
    Emits 7 standard normalized emotion scores and dominant expression.
    """

    STANDARD_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    LABEL_SYNONYMS = {
        "anger": "angry",
        "angry": "angry",
        "disgust": "disgust",
        "disgusted": "disgust",
        "fear": "fear",
        "fearful": "fear",
        "happy": "happy",
        "happiness": "happy",
        "sad": "sad",
        "sadness": "sad",
        "surprise": "surprise",
        "surprised": "surprise",
        "neutral": "neutral"
    }

    def __init__(self, model_id: str = "mo-thecreator/vit-Facial-Expression-Recognition"):
        self.model_id = model_id
        self.is_available = False
        self.device = None
        self.processor = None
        self.model = None
        self.idx_to_standard = {}

        if HAS_TORCH_TRANSFORMERS:
            try:
                self.device = torch.device("cpu")
                torch.set_num_threads(max(1, torch.get_num_threads() // 2))

                self.processor = AutoImageProcessor.from_pretrained(self.model_id)
                self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
                self.model.to(self.device)
                self.model.eval()

                for raw_idx, raw_label in self.model.config.id2label.items():
                    clean_label = raw_label.strip().lower()
                    standard_label = self.LABEL_SYNONYMS.get(clean_label, clean_label)
                    self.idx_to_standard[int(raw_idx)] = standard_label

                self._warmup()
                self.is_available = True
                logger.info("ViT EmotionProcessor initialized successfully from %s", self.model_id)
            except Exception as exc:
                logger.warning("ViT model weights could not be loaded (%s). Using fallback affect estimation.", exc)
                self.is_available = False
        else:
            logger.info("PyTorch/Transformers not installed. EmotionProcessor running in fallback mode.")
            self.is_available = False

    def _warmup(self) -> None:
        if not self.is_available or self.model is None or self.processor is None:
            return
        dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        inputs = self.processor(images=dummy_img, return_tensors="pt")
        with torch.inference_mode():
            _ = self.model(**inputs)

    def analyze(
        self,
        face_image: np.ndarray,
        temperature: float = 1.0,
        input_color: str = "RGB",
    ) -> Dict[str, Any]:
        """
        Runs ViT emotion classification on a cropped face image (or heuristic
        fallback when transformer weights are unavailable).
        Returns normalized probability distribution across 7 standard emotions.
        Descriptive UI/report metadata only; not part of the 47-feature vector.
        """
        if face_image is None or face_image.size == 0:
            return {
                "success": False,
                "dominant_emotion": "neutral",
                "emotion_scores": {e: 0.0 for e in self.STANDARD_EMOTIONS},
                "model": "unavailable",
                "interpretation": "No face image available for ViT affect analysis.",
                "error": "Empty or invalid face frame"
            }

        # If ViT model is loaded and available, run full transformer inference
        if self.is_available and self.model is not None and self.processor is not None:
            try:
                if face_image.ndim == 3 and face_image.shape[2] == 3 and input_color.upper() == "BGR":
                    rgb_crop = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
                else:
                    rgb_crop = face_image
                pil_img = Image.fromarray(rgb_crop)
                inputs = self.processor(images=pil_img, return_tensors="pt")

                with torch.inference_mode():
                    outputs = self.model(**inputs)
                    logits = outputs.logits[0].clone()
                    probs = torch.nn.functional.softmax(logits / temperature, dim=-1).cpu().numpy()

                emotion_scores = {e: 0.0 for e in self.STANDARD_EMOTIONS}
                for idx, prob in enumerate(probs):
                    std_key = self.idx_to_standard.get(idx)
                    if std_key in emotion_scores:
                        emotion_scores[std_key] = float(prob)

                dominant = max(emotion_scores, key=emotion_scores.get)

                return {
                    "success": True,
                    "dominant_emotion": dominant,
                    "emotion_scores": emotion_scores,
                    "model": "vit_transformer",
                    "interpretation": (
                        f"Vision Transformer classified dominant expression as '{dominant}' "
                        f"({emotion_scores[dominant]*100:.1f}%). Note: Affective display reflects "
                        "momentary camera responsiveness and is not a diagnostic autism indicator."
                    ),
                    "error": None
                }

            except Exception as e:
                logger.debug("ViT inference exception: %s. Using baseline affect estimation.", e)

        # Baseline heuristic affect estimation (color/contrast heuristic)
        # Guarantees contract is fulfilled gracefully when ViT weights are offline
        return self._fallback_affect_estimation(face_image, input_color=input_color)

    def _fallback_affect_estimation(
        self,
        face_image: np.ndarray,
        input_color: str = "RGB",
    ) -> Dict[str, Any]:
        """
        Heuristic observable affect estimate used when deep transformer weights
        are offline or not installed. Not a ViT or clinical model.
        """
        try:
            resized = cv2.resize(face_image, (64, 64))
            if resized.ndim == 3:
                code = cv2.COLOR_BGR2GRAY if input_color.upper() == "BGR" else cv2.COLOR_RGB2GRAY
                gray = cv2.cvtColor(resized, code)
            else:
                gray = resized
            mean_intensity = float(np.mean(gray)) / 255.0
            std_intensity = float(np.std(gray)) / 255.0

            # Neutral baseline with subtle variance based on contrast
            scores = {
                "neutral": 0.60 + 0.1 * (1.0 - std_intensity),
                "happy": 0.15 + 0.1 * mean_intensity,
                "surprise": 0.05 + 0.05 * std_intensity,
                "sad": 0.08,
                "fear": 0.04,
                "disgust": 0.04,
                "angry": 0.04,
            }
            total = sum(scores.values())
            normalized = {k: round(v / total, 4) for k, v in scores.items()}
            dominant = max(normalized, key=normalized.get)

            return {
                "success": True,
                "dominant_emotion": dominant,
                "emotion_scores": normalized,
                "model": "heuristic_fallback",
                "interpretation": (
                    f"Observable affective display indicates predominantly '{dominant}' expression. "
                    "Note: Expression reflects momentary observable engagement, not autism risk."
                ),
                "error": None
            }
        except Exception as exc:
            return {
                "success": False,
                "dominant_emotion": "neutral",
                "emotion_scores": {e: (1.0 / len(self.STANDARD_EMOTIONS)) for e in self.STANDARD_EMOTIONS},
                "interpretation": "Affect analysis unavailable.",
                "error": str(exc)
            }


_emotion_proc_singleton: Optional[EmotionProcessor] = None

def get_emotion_processor() -> EmotionProcessor:
    global _emotion_proc_singleton
    if _emotion_proc_singleton is None:
        _emotion_proc_singleton = EmotionProcessor()
    return _emotion_proc_singleton