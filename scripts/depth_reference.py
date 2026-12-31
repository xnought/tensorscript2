"""Create local parity fixtures for tests/depth.test.ts (transformers 4.57.3, torch, Pillow)."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoModelForDepthEstimation

root = Path(__file__).resolve().parents[1]
folder = root / '.cache/models/depth'
model = AutoModelForDepthEstimation.from_pretrained(folder).eval()
print(model.config.backbone_config.layer_norm_eps)
with torch.no_grad():
    for w, h in [(336, 196), (224, 126), (448, 252)]:
        image = ImageOps.fit(Image.open(root / 'demo/public/datasets/train/img_00.jpg'), (w, h))
        rgb = np.asarray(image, dtype=np.float32) / 255
        x = (rgb - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        x.tofile(folder / f'{w}-input.bin')
        inp = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        def tap(name):
            def save(module, args, output):
                for i, tensor in enumerate(output if isinstance(output, (list, tuple)) else [output]):
                    if tensor.ndim == 4:
                        tensor = tensor.permute(0, 2, 3, 1)
                    tensor.contiguous().numpy().tofile(folder / f'{w}-{name}{i}.bin')
            return save
        hooks = [model.neck.register_forward_hook(tap('fusion')),
                 model.backbone.embeddings.register_forward_hook(tap('embed'))]
        for i, layer in enumerate(model.backbone.encoder.layer):
            hooks.append(layer.register_forward_hook(tap(f'block{i}-')))
        depth = model(inp).predicted_depth
        depth.numpy().tofile(folder / f'{w}-output.bin')
        print(w, depth.min().item(), depth.max().item())
        for hook in hooks:
            hook.remove()
