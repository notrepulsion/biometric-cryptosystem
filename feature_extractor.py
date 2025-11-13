"""
Feature Extraction Module
Uses FaceNet (InceptionResnetV1) for extracting 512-dimensional facial embeddings
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
import numpy as np
from PIL import Image
import cv2
import warnings
warnings.filterwarnings('ignore')


def _configure_model_cache(weights_dir: str | None) -> Path | None:
    """Ensure TORCH_HOME points to a directory with cached weights if available."""
    candidates = []

    if weights_dir:
        candidates.append(Path(weights_dir))
    elif "BIOMETRIC_MODEL_DIR" in os.environ:
        candidates.append(Path(os.environ["BIOMETRIC_MODEL_DIR"]))
    else:
        candidates.append(Path(__file__).resolve().parent / "models")

    for candidate in candidates:
        expanded = candidate.expanduser()
        if expanded.is_dir():
            os.environ.setdefault("TORCH_HOME", str(expanded))
            return expanded
    return None


class FeatureExtractor:
    """Extracts normalized 512-dimensional facial feature vectors using FaceNet."""

    def __init__(self, weights_dir: str | None = None):
        """Initialize MTCNN and InceptionResnetV1 with exact parameters from the paper."""

        cache_dir = _configure_model_cache(weights_dir)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        try:
            self.mtcnn = MTCNN(
                image_size=160,  # FaceNet expects 160x160
                margin=20,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device=self.device,
                keep_all=False  # Only detect single most prominent face
            )

            # InceptionResnetV1 MUST use vggface2 pretrained
            print("Loading InceptionResnetV1 with vggface2 weights...")
            self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        except FileNotFoundError as exc:  # pragma: no cover - aids offline diagnostics
            hint = (
                "Pretrained weights could not be located. Run "
                "'python scripts/download_models.py' while online or set TORCH_HOME to "
                "a directory containing the FaceNet/MTCNN checkpoints."
            )
            if cache_dir:
                hint += f" (Checked: {cache_dir})"
            raise RuntimeError(hint) from exc

        print("✓ Feature extractor initialized")
    
    def extract(self, image_path):
        """
        Extract 512-dimensional L2-normalized features from face image.
        
        Args:
            image_path: Path to face image
            
        Returns:
            numpy array of shape (512,) or None if no face detected
        """
        try:
            # Load image
            img = Image.open(image_path).convert('RGB')
            
            # Detect and align face
            img_cropped = self.mtcnn(img)
            
            if img_cropped is None:
                print(f"⚠️  No face detected in {image_path}")
                return None  # No face detected
            
            # Get embedding
            img_cropped = img_cropped.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.resnet(img_cropped).cpu().numpy()[0]
            
            # L2 normalize (CRITICAL for consistency)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding  # Shape: (512,)
            
        except Exception as e:
            print(f"❌ Error processing {image_path}: {str(e)}")
            return None
    
    def extract_batch(self, image_paths):
        """
        Extract features from multiple images.
        
        Args:
            image_paths: List of paths to face images
            
        Returns:
            List of embeddings (512,) - None entries for failed extractions
        """
        embeddings = []
        for img_path in image_paths:
            emb = self.extract(img_path)
            embeddings.append(emb)
        return embeddings


# Test the feature extractor
if __name__ == "__main__":
    print("="*60)
    print("FEATURE EXTRACTOR TEST")
    print("="*60)
    
    extractor = FeatureExtractor()
    print(f"\nDevice: {extractor.device}")
    print(f"Model: InceptionResnetV1 (vggface2)")
    print(f"Output dimension: 512")
    print(f"Normalization: L2")
    print("\n✓ Feature extractor ready for use")
