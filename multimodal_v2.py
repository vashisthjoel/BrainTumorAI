"""
BrainTumorAI v2 Multimodal Architecture
Combines:
1. ConvNeXt-Tiny visual feature encoder
2. Lightweight segmentation decoder (for tumor mask prediction)
3. Segmentation-guided feature extraction
4. Clinical knowledge context embedding (CPU-retrieved, GPU-projected)
5. Multimodal gated fusion layer
6. 4-class diagnostic classification head
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_multimodal_v2_model(
    input_shape=(224, 224, 3),
    num_classes=4,
    text_dim=384,
    projection_dim=256,
    freeze_backbone=True
):
    """
    Builds the complete Multimodal V2 Model with Dual Heads (Classification + Segmentation).
    Runs entirely on GPU:0 for neural-network computation.
    """
    # 1. Inputs
    image_input = layers.Input(shape=input_shape, name="mri_input")
    text_input = layers.Input(shape=(text_dim,), name="clinical_knowledge_embedding")

    # 2. Visual Encoder (ConvNeXt-Tiny backbone)
    # Extract features using pre-trained ConvNeXt-Tiny
    backbone = keras.applications.ConvNeXtTiny(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
        include_preprocessing=True
    )
    
    if freeze_backbone:
        for layer in backbone.layers:
            layer.trainable = False

    # Extract intermediate features for skip-connection / decoder
    # Bottleneck stage: 7x7x768
    encoder_features = backbone.output  # (B, 7, 7, 768)

    # 3. Visual Feature Pooling
    vis_gap = layers.GlobalAveragePooling2D(name="visual_gap")(encoder_features)
    vis_proj = layers.Dense(projection_dim, activation="relu", name="vis_projection")(vis_gap)
    vis_proj = layers.LayerNormalization(name="vis_norm")(vis_proj)

    # 4. Segmentation Decoder (Lightweight Transpose/Upsampling)
    # 7x7 -> 14x14 -> 28x28 -> 56x56 -> 112x112 -> 224x224
    d1 = layers.Conv2DTranspose(256, 3, strides=2, padding="same", activation="relu", name="dec_upsample_1")(encoder_features) # 14x14
    d1 = layers.BatchNormalization()(d1)
    
    d2 = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu", name="dec_upsample_2")(d1) # 28x28
    d2 = layers.BatchNormalization()(d2)
    
    d3 = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu", name="dec_upsample_3")(d2) # 56x56
    d3 = layers.BatchNormalization()(d3)
    
    d4 = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu", name="dec_upsample_4")(d3) # 112x112
    d4 = layers.BatchNormalization()(d4)
    
    d5 = layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu", name="dec_upsample_5")(d4) # 224x224
    d5 = layers.BatchNormalization()(d5)

    # Segmentation Head Output (Pixel-wise Binary Mask)
    seg_output = layers.Conv2D(1, 1, activation="sigmoid", name="segmentation_output")(d5)

    # 5. Segmentation Feature Extraction (Spatial Bottleneck Summary)
    seg_features = layers.GlobalAveragePooling2D(name="seg_gap")(d2) # 28x28x128 -> 128
    seg_proj = layers.Dense(projection_dim // 2, activation="relu", name="seg_projection")(seg_features)
    seg_proj = layers.LayerNormalization(name="seg_norm")(seg_proj)

    # 6. Clinical Knowledge Context Projection
    text_proj = layers.Dense(projection_dim // 2, activation="relu", name="text_projection")(text_input)
    text_proj = layers.LayerNormalization(name="text_norm")(text_proj)

    # 7. Multimodal Fusion Layer
    # Concat: Visual (256) + Segmentation Features (128) + Knowledge Text (128) = 512
    fused = layers.Concatenate(name="multimodal_concat")([vis_proj, seg_proj, text_proj])
    fused = layers.Dense(projection_dim, activation="relu", name="fusion_dense_1")(fused)
    fused = layers.Dropout(0.3, name="fusion_dropout_1")(fused)
    fused = layers.Dense(projection_dim // 2, activation="relu", name="fusion_dense_2")(fused)
    fused = layers.LayerNormalization(name="fusion_norm")(fused)

    # 8. Diagnostic Classification Head
    cls_output = layers.Dense(num_classes, activation="softmax", name="classification_output")(fused)

    # Build Complete Dual-Head Model
    model = keras.Model(
        inputs=[image_input, text_input],
        outputs=[cls_output, seg_output],
        name="BrainTumorAI_v2_Multimodal"
    )

    return model
