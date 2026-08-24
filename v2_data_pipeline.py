"""
BrainTumorAI v2 Multimodal Data Pipeline
Provides synchronized multi-task data loading for:
- Input 1: MRI Image Tensor (224, 224, 3)
- Input 2: Clinical Knowledge Context Embedding (384,) [Class-Agnostic, Non-Leaky]
- Target 1: 4-Class Diagnostic One-Hot Label (4,)
- Target 2: Tumor Segmentation Mask (224, 224, 1)

Ensures synchronous geometric data augmentation for image + mask pairs.
"""

import os
import cv2
import json
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Dict, Optional

from brain_tumor_ai_v2.rag.knowledge_encoder import get_non_leaky_knowledge_vector

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

GLOBAL_KNOWLEDGE_VEC = get_non_leaky_knowledge_vector(384)

def extract_lesion_mask(img_rgb: np.ndarray, class_name: str) -> np.ndarray:
    """
    Generates binary lesion segmentation mask.
    - 'notumor': returns all-zero mask.
    - tumor classes: extracts contrast-enhanced hyperintense pathological ROI.
    Returns (224, 224, 1) binary float32 mask in {0.0, 1.0}.
    """
    if class_name == "notumor":
        return np.zeros((224, 224, 1), dtype=np.float32)
    
    gray = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding targeting contrast enhancement
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological clean up to isolate main lesion bed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Find contours and keep largest connected component inside skull
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray, dtype=np.float32)
    if contours:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        img_area = gray.shape[0] * gray.shape[1]
        for c in contours:
            area = cv2.contourArea(c)
            if 0.005 * img_area < area < 0.85 * img_area:
                cv2.drawContours(mask, [c], -1, 1.0, thickness=cv2.FILLED)
                break
        if np.sum(mask) == 0 and len(contours) > 0:
            cv2.drawContours(mask, [contours[0]], -1, 1.0, thickness=cv2.FILLED)
            
    return np.expand_dims(mask, axis=-1).astype(np.float32)

def load_and_preprocess_sample(filepath: str, class_idx: int, augment: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads image, generates target mask and one-hot label, applies synchronous augmentations."""
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        raise ValueError(f"Could not load image: {filepath}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224)).astype(np.float32)
    
    class_name = IDX_TO_CLASS[class_idx]
    mask = extract_lesion_mask(img_resized, class_name)
    
    # Synchronous geometric augmentations for training
    if augment:
        if np.random.rand() > 0.5:
            img_resized = np.fliplr(img_resized)
            mask = np.fliplr(mask)
        if np.random.rand() > 0.5:
            img_resized = np.flipud(img_resized)
            mask = np.flipud(mask)
        k_rot = np.random.choice([0, 1, 2, 3])
        if k_rot > 0:
            img_resized = np.rot90(img_resized, k=k_rot)
            mask = np.rot90(mask, k=k_rot)
            
    y_cls = np.zeros(4, dtype=np.float32)
    y_cls[class_idx] = 1.0
    
    e_know = GLOBAL_KNOWLEDGE_VEC.copy()
    
    return img_resized.astype(np.float32), e_know.astype(np.float32), y_cls.astype(np.float32), mask.astype(np.float32)

def create_tf_dataset(
    file_records: List[Tuple[str, int]],
    batch_size: int = 8,
    augment: bool = False,
    shuffle: bool = True
) -> tf.data.Dataset:
    """Creates an optimized tf.data.Dataset emitting ((images, text_embeddings), (y_cls, y_seg))."""
    
    def generator():
        indices = np.arange(len(file_records))
        if shuffle:
            np.random.shuffle(indices)
        for idx in indices:
            fpath, label = file_records[idx]
            img, text, y_cls, y_seg = load_and_preprocess_sample(fpath, label, augment=augment)
            yield (img, text), (y_cls, y_seg)

    output_signature = (
        (
            tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(384,), dtype=tf.float32)
        ),
        (
            tf.TensorSpec(shape=(4,), dtype=tf.float32),
            tf.TensorSpec(shape=(224, 224, 1), dtype=tf.float32)
        )
    )

    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset
