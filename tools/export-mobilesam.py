#!/usr/bin/env python3
"""Export MobileSAM's two ONNX files for omalift from the official checkpoint.

    python -I tools/export-mobilesam.py --mobilesam <clone of ChaoningZhang/MobileSAM> --output <folder>

Needs torch, torchvision, timm and onnx (onnxruntime too, for the check at the
end). The checkpoint, weights/mobile_sam.pt in the clone, is read with
torch.load(weights_only=True): tensors only, nothing unpickled that could run
code. If that load fails the export stops; it never falls back.

The files have the interface omalift's src/segment.cpp uses:

  vision_encoder.onnx
    pixel_values [1,3,1024,1024] float: the picture scaled so its longer side
      is 1024, normalised with ImageNet's mean and spread on 0-1 values, and
      padded with zeros at the right and bottom
    -> image_embeddings [1,256,64,64], image_positional_embeddings [1,256,64,64]

  prompt_encoder_mask_decoder.onnx
    image_embeddings, image_positional_embeddings [1,256,64,64] float
    input_points [1,1,N,2] float, in the 1024 square's pixels
    input_labels [1,1,N] int64: 1 include, 0 exclude, 2 and 3 a box's
      top-left and bottom-right corners
    -> iou_scores [1,1,3], pred_masks [1,1,3,256,256]: the three multimask
      readings as logits over the 1024 square, a quarter of its size

As in SAM's predictor without a box, a padding point (label -1) is always
appended after the prompt points.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from torch import nn


def load_mobilesam(source: Path, checkpoint: Path) -> nn.Module:
    # The clone's own model code; its build_sam() would torch.load() the
    # checkpoint without weights_only, so the weights are loaded here instead.
    sys.path.insert(0, str(source))
    from mobile_sam.build_sam import build_sam_vit_t

    sam = build_sam_vit_t(None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, strict=True)
    return sam.eval()


class Encoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder

    def forward(self, pixel_values):
        embeddings = self.image_encoder(pixel_values)
        positional = self.prompt_encoder.get_dense_pe().expand(embeddings.shape[0], -1, -1, -1)
        return embeddings, positional


class Decoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder

    def forward(self, image_embeddings, image_positional_embeddings, input_points, input_labels):
        prompt = self.prompt_encoder
        points = input_points[:, 0] + 0.5  # the centre of the pixel, as SAM's prompt encoder
        labels = input_labels[:, 0]
        points = torch.cat([points, points.new_zeros((points.shape[0], 1, 2))], dim=1)
        labels = torch.cat([labels, labels.new_full((labels.shape[0], 1), -1)], dim=1)
        embedded = prompt.pe_layer.forward_with_coords(points, prompt.input_image_size)
        # SAM's _embed_points and _embed_boxes, without in-place indexing:
        # -1 is not a point; 0 and 1 exclude and include; 2 and 3 a box's corners.
        unused = (labels == -1).unsqueeze(-1)
        embedded = torch.where(unused, prompt.not_a_point_embed.weight, embedded)
        for label, embedding in enumerate(prompt.point_embeddings):
            embedded = embedded + (labels == label).unsqueeze(-1).to(embedded.dtype) * embedding.weight
        side = image_embeddings.shape[-1]
        dense = prompt.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(points.shape[0], -1, side, side)
        masks, scores = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_positional_embeddings,
            sparse_prompt_embeddings=embedded,
            dense_prompt_embeddings=dense,
            multimask_output=True,
        )
        return scores.unsqueeze(1), masks.unsqueeze(1)


def export(sam, output: Path, opset: int):
    output.mkdir(parents=True, exist_ok=True)
    encoder, decoder = Encoder(sam).eval(), Decoder(sam).eval()
    pixels = torch.zeros(1, 3, 1024, 1024)
    embedding = torch.zeros(1, 256, 64, 64)
    points = torch.tensor([[[[400.0, 300.0], [100.0, 120.0], [800.0, 700.0]]]])
    labels = torch.tensor([[[1, 2, 3]]], dtype=torch.int64)
    with torch.no_grad():
        torch.onnx.export(
            encoder, (pixels,), str(output / "vision_encoder.onnx"),
            input_names=["pixel_values"],
            output_names=["image_embeddings", "image_positional_embeddings"],
            opset_version=opset, dynamo=False,
        )
        torch.onnx.export(
            decoder, (embedding, embedding, points, labels), str(output / "prompt_encoder_mask_decoder.onnx"),
            input_names=["image_embeddings", "image_positional_embeddings", "input_points", "input_labels"],
            output_names=["iou_scores", "pred_masks"],
            dynamic_axes={"input_points": {2: "nb_points_per_image"}, "input_labels": {2: "nb_points_per_image"}},
            opset_version=opset, dynamo=False,
        )
    return encoder, decoder


def check(encoder, decoder, output: Path):
    """Runs both files in onnxruntime against PyTorch on a random picture."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is not installed: the exported files were not checked")
        return True
    generator = torch.Generator().manual_seed(0)
    pixels = torch.randn(1, 3, 1024, 1024, generator=generator)
    session = lambda name: ort.InferenceSession(str(output / name), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        embedding, positional = encoder(pixels)
    got = session("vision_encoder.onnx").run(None, {"pixel_values": pixels.numpy()})
    worst = max(float(np.abs(got[0] - embedding.numpy()).max()), float(np.abs(got[1] - positional.numpy()).max()))
    print(f"encoder: largest difference from PyTorch {worst:.2e}")
    good = worst < 1e-3
    decoding = session("prompt_encoder_mask_decoder.onnx")
    for prompt in ([[400.0, 300.0]], [1]), ([[400.0, 300.0], [700.0, 650.0]], [1, 0]), \
                  ([[100.0, 120.0], [800.0, 700.0]], [2, 3]), ([[400.0, 300.0], [100.0, 120.0], [800.0, 700.0]], [1, 2, 3]):
        points = torch.tensor([[prompt[0]]])
        labels = torch.tensor([[prompt[1]]], dtype=torch.int64)
        with torch.no_grad():
            scores, masks = decoder(embedding, positional, points, labels)
        got = decoding.run(None, {"image_embeddings": embedding.numpy(), "image_positional_embeddings": positional.numpy(),
                                  "input_points": points.numpy(), "input_labels": labels.numpy()})
        score = float(np.abs(got[0] - scores.numpy()).max())
        mask = float(np.abs(got[1] - masks.numpy()).max())
        print(f"decoder, labels {prompt[1]}: shapes {got[0].shape} {got[1].shape}, "
              f"largest difference from PyTorch {score:.2e} (scores) {mask:.2e} (mask logits)")
        good = good and got[0].shape == (1, 1, 3) and got[1].shape == (1, 1, 3, 256, 256) and score < 1e-3 and mask < 1e-2
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mobilesam", type=Path, required=True, help="a clone of github.com/ChaoningZhang/MobileSAM")
    parser.add_argument("--checkpoint", type=Path, help="default: weights/mobile_sam.pt in the clone")
    parser.add_argument("--output", type=Path, required=True, help="folder for the two .onnx files")
    parser.add_argument("--opset", type=int, default=17)
    arguments = parser.parse_args()
    checkpoint = arguments.checkpoint or arguments.mobilesam / "weights" / "mobile_sam.pt"
    print(f"checkpoint {checkpoint}: sha256 {hashlib.sha256(checkpoint.read_bytes()).hexdigest()}")
    try:
        sam = load_mobilesam(arguments.mobilesam.resolve(), checkpoint)
    except Exception as error:  # noqa: BLE001 - says why and stops, never retries unsafely
        sys.exit(f"Could not load {checkpoint} as weights only: {error}")
    encoder, decoder = export(sam, arguments.output, arguments.opset)
    for name in ("vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx"):
        path = arguments.output / name
        print(f"{path}: {path.stat().st_size} bytes, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    if not check(encoder, decoder, arguments.output):
        sys.exit("The exported files do not match PyTorch")


if __name__ == "__main__":
    main()
