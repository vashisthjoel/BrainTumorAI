"""
Grad-CAM Visual Explanations for BrainTumorAI v2.
Generates Class Activation Maps for ConvNeXt-Tiny predictions and overlays attention on MRI scans.
Saves artifacts to results/v2_gradcam/.
"""

import os
import time
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
from PIL import Image
import cv2


class GradCAMGenerator:
    """Calculates Gradient-weighted Class Activation Mapping (Grad-CAM) for ConvNeXt-Tiny models."""

    def __init__(self, default_layer_name: str = "layer_normalization", output_dir: str = "results/v2_gradcam"):
        self.default_layer_name = default_layer_name
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

    def _find_target_conv_layer(self, model) -> str:
        """Locates the final 4D convolutional/normalization layer before Global Average Pooling."""
        try:
            if self.default_layer_name in [l.name for l in model.layers]:
                return self.default_layer_name
        except Exception:
            pass

        # Dynamic fallback: find the last layer with a 4D output shape
        for layer in reversed(model.layers):
            try:
                out_shape = layer.output.shape
                if len(out_shape) == 4 and out_shape[1] is not None and out_shape[1] > 1:
                    return layer.name
            except Exception:
                continue

        return "layer_normalization"

    def generate(
        self,
        model,
        img_tensor: np.ndarray,
        original_rgb: np.ndarray,
        pred_index: Optional[int] = None,
        pred_label: str = "prediction",
        alpha: float = 0.4,
        save_to_disk: bool = True,
        filename_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Computes Grad-CAM heatmap and overlays it onto the original RGB image.

        Args:
            model: Compiled or loaded Keras model.
            img_tensor: Preprocessed (1, 224, 224, 3) float32 image batch.
            original_rgb: (224, 224, 3) or original dimensions uint8 RGB image.
            pred_index: Target class index (0-3). If None, uses top predicted class.
            pred_label: Diagnostic class name for file naming.
            alpha: Heatmap blend opacity factor (0.0 to 1.0).
            save_to_disk: Whether to save resulting overlay to results/v2_gradcam/.
            filename_prefix: Optional custom filename stem.

        Returns:
            {
              "heatmap": np.ndarray (224, 224) float32 in [0, 1],
              "overlay": np.ndarray (224, 224, 3) uint8 RGB,
              "saved_path": str or None,
              "target_layer": str
            }
        """
        import tensorflow as tf

        layer_name = self._find_target_conv_layer(model)
        target_layer = model.get_layer(layer_name)

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            if pred_index is None:
                pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]

        # Gradients of predicted class output w.r.t feature map activations
        grads = tape.gradient(class_channel, conv_outputs)
        # Global average pool the gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight feature map channels by pooled gradients
        conv_output_0 = conv_outputs[0]
        heatmap = conv_output_0 @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU to keep only positive contributions and normalize to [0, 1]
        heatmap = tf.maximum(heatmap, 0)
        max_heat = tf.math.reduce_max(heatmap)
        if max_heat > 0:
            heatmap = heatmap / max_heat
        heatmap_np = heatmap.numpy()

        # Resize heatmap to match original RGB image dimensions
        target_h, target_w = original_rgb.shape[:2]
        heatmap_resized = cv2.resize(heatmap_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))

        # Colorize using Jet colormap
        color_heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        color_heatmap_rgb = cv2.cvtColor(color_heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Superimpose heatmap onto original image
        overlay = cv2.addWeighted(original_rgb.astype(np.uint8), 1 - alpha, color_heatmap_rgb, alpha, 0)

        saved_path = None
        if save_to_disk:
            os.makedirs(self.output_dir, exist_ok=True)
            timestamp = int(time.time() * 1000)
            prefix = filename_prefix or f"gradcam_{pred_label.lower().replace(' ', '_')}_{timestamp}"
            saved_filename = f"{prefix}.jpg"
            saved_path = os.path.join(self.output_dir, saved_filename)

            # Create side-by-side visualization: [Original | Heatmap | Overlay]
            h, w = original_rgb.shape[:2]
            combined_panel = np.zeros((h, w * 3, 3), dtype=np.uint8)
            combined_panel[:, 0:w, :] = original_rgb.astype(np.uint8)
            combined_panel[:, w:2*w, :] = color_heatmap_rgb
            combined_panel[:, 2*w:3*w, :] = overlay

            # Save in RGB -> BGR for OpenCV writer
            cv2.imwrite(saved_path, cv2.cvtColor(combined_panel, cv2.COLOR_RGB2BGR))

        return {
            "heatmap": heatmap_resized,
            "overlay": overlay,
            "saved_path": saved_path,
            "target_layer": layer_name,
        }
