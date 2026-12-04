
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .volumes import starts
except ImportError:
    from volumes import starts


def gradcam_3d(model, images, device, patch, channels, target_class=3):
    if isinstance(target_class, bool) or target_class not in (1, 2, 3):
        raise ValueError("Select tumour class 1, 2 or 3.")

    patch = tuple(int(v) for v in patch)
    channels = tuple(int(v) for v in channels)

    if len(patch) != 3 or any(v <= 0 for v in patch):
        raise ValueError("Patch must contain three positive dimensions.")

    if images.ndim != 4 or len(channels) == 0:
        raise ValueError("Expected a four-dimensional MRI input and valid channels.")

    if max(channels) >= images.shape[1] or min(channels) < 0:
        raise ValueError("Invalid MRI channel selection.")

    if not np.isfinite(images).all():
        raise ValueError("MRI input contains non-finite values.")

    shape = (images.shape[0], images.shape[2], images.shape[3])

    heat_sum = np.zeros(shape, dtype=np.float32)
    heat_count = np.zeros(shape, dtype=np.float32)

    original_modes = [(module, module.training) for module in model.modules()]
    activations = {}

    def capture_activation(module, inputs, output):
        activations["value"] = output

    target_layer = model.d1.layers[3]
    handle = target_layer.register_forward_hook(capture_activation)

    try:
        model.eval()

        for start in product(
            *(starts(n, p) for n, p in zip(shape, patch))
        ):
            lengths = tuple(
                min(p, n - s)
                for s, p, n in zip(start, patch, shape)
            )

            slices = tuple(
                slice(s, s + length)
                for s, length in zip(start, lengths)
            )

            x = np.array(
                images[slices[0], :, slices[1], slices[2]],
                dtype=np.float32
            ).transpose(1, 0, 2, 3)[list(channels)]

            x = np.pad(
                x,
                [(0, 0)] + [
                    (0, p - length)
                    for p, length in zip(patch, lengths)
                ]
            )

            tensor = torch.from_numpy(
                np.ascontiguousarray(x)
            )[None].to(device)

            model.zero_grad(set_to_none=True)
            activations.clear()

            with torch.enable_grad():
                logits = model(tensor)

                if logits.ndim != 5 or logits.shape[1] != 4:
                    raise ValueError("Model must return four-class 3D logits.")

                activation = activations.get("value")

                if activation is None or not activation.requires_grad:
                    raise RuntimeError("Grad-CAM activation was not captured.")

                predicted = logits.detach().argmax(dim=1)
                selected = predicted == target_class

                if not torch.any(selected):
                    continue

                score = logits[:, target_class][selected].mean()

                gradients = torch.autograd.grad(
                    score,
                    activation,
                    retain_graph=False,
                    create_graph=False
                )[0]

                weights = gradients.mean(dim=(2, 3, 4), keepdim=True)

                cam = torch.relu(
                    (weights * activation).sum(dim=1, keepdim=True)
                )

                cam = F.interpolate(
                    cam,
                    size=patch,
                    mode="trilinear",
                    align_corners=False
                )[0, 0]

            cam = cam.detach().cpu().numpy()

            cam = cam[
                :lengths[0],
                :lengths[1],
                :lengths[2]
            ]

            heat_sum[slices] += cam
            heat_count[slices] += 1

        valid = heat_count > 0

        if not np.any(valid):
            raise ValueError(
                "The selected tumour class was not predicted in any patch."
            )

        heatmap = np.zeros(shape, dtype=np.float32)
        heatmap[valid] = heat_sum[valid] / heat_count[valid]

        maximum = float(heatmap.max())

        if not np.isfinite(heatmap).all() or maximum <= 0:
            raise ValueError("Grad-CAM produced an invalid or empty heatmap.")

        heatmap = np.clip(heatmap / maximum, 0, 1)

        return heatmap.transpose(2, 1, 0)

    finally:
        handle.remove()

        for module, training in original_modes:
            module.training = training

        model.zero_grad(set_to_none=True)
