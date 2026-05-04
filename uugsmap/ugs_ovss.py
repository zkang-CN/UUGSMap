from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mmseg.models.segmentors import BaseSegmentor
    from mmseg.models.data_preprocessor import SegDataPreProcessor
    from mmengine.structures import PixelData
    from mmseg.registry import MODELS
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "UGSOVSS requires mmsegmentation and mmengine. Install the full GPU environment "
        "described in docs/installation.md."
    ) from exc

try:
    from open_clip import tokenizer, create_model
except Exception as exc:  # pragma: no cover
    raise ImportError("Please install open_clip_torch to use UGSOVSS inference.") from exc

from .prompts import openai_imagenet_template


def get_cls_idx(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        name_sets = f.readlines()
    class_names, class_indices = [], []
    for idx, line in enumerate(name_sets):
        names_i = [x.strip() for x in line.split(",") if x.strip()]
        class_names += names_i
        class_indices += [idx for _ in names_i]
    return class_names, class_indices


class BilinearUpsampler(nn.Module):
    """Dependency-light feature upsampler used as the public default."""

    def __init__(self, scale_factor: int = 16):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, source, guidance):
        return F.interpolate(source, size=guidance.shape[-2:], mode="bilinear", align_corners=False)


@MODELS.register_module()
class UGSOVSS(BaseSegmentor):
    """Open-vocabulary semantic segmentation model used by UUGSMap.

    The public version keeps the core UGS-OVSS components needed for reproducible
    city-scale inference: CLIP/OpenCLIP image-text encoding, optional
    neighbour-consistent feature smoothing, dense cross-modal matching, and
    sliding-window prediction. Heavy third-party learned upsamplers can still be
    added externally, while the default uses dependency-light bilinear upsampling.
    """

    def __init__(
        self,
        clip_type="CLIP",
        vit_type="B",
        model_type="CLIP",
        name_path="prompts/cls_UG_RGB_MultiKeys.txt",
        device=torch.device("cuda"),
        ignore_residual=True,
        prob_thd=0.0,
        logit_scale=50,
        slide_stride=112,
        slide_crop=224,
        cls_token_lambda=0,
        bg_idx=0,
        feature_up=True,
        feature_up_cfg=None,
        use_neighbour_consistency=True,
        neighbour_kernel_size=5,
        neighbour_sigma=1.5,
        neighbour_alpha=0.3,
        neighbour_apply_before_up=True,
    ):
        data_preprocessor = SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323],
            bgr_to_rgb=True,
        )
        super().__init__(data_preprocessor=data_preprocessor)
        self.device = device

        if clip_type == "CLIP":
            model_name = "ViT-B/16" if "B" in vit_type else "ViT-L-14"
            pretrained = "openai"
        elif clip_type == "OpenCLIP":
            model_name = "ViT-B/16" if "B" in vit_type else "ViT-L-14"
            pretrained = "laion2b_s34b_b88k" if "B" in vit_type else "laion2b_s32b_b82k"
        else:
            raise ValueError(
                f"clip_type={clip_type!r} is not bundled in the lightweight public release. "
                "Use CLIP or OpenCLIP, or extend this class with your own checkpoint loader."
            )

        precision = "fp16" if torch.cuda.is_available() else "fp32"
        self.net = create_model(model_name, pretrained=pretrained, precision=precision)
        self.net.eval().to(device)
        self.tokenizer = tokenizer.tokenize

        self.clip_type = clip_type
        self.vit_type = vit_type
        self.model_type = model_type
        self.feature_up = feature_up
        self.cls_token_lambda = cls_token_lambda
        self.output_cls_token = cls_token_lambda != 0
        self.bg_idx = bg_idx
        self.ignore_residual = ignore_residual
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.use_neighbour_consistency = use_neighbour_consistency
        self.neighbour_kernel_size = neighbour_kernel_size
        self.neighbour_sigma = neighbour_sigma
        self.neighbour_alpha = neighbour_alpha
        self.neighbour_apply_before_up = neighbour_apply_before_up

        self.patch_size = self.net.visual.patch_size
        if isinstance(self.patch_size, int):
            self.patch_size = (self.patch_size, self.patch_size)

        query_words, self.query_idx = get_cls_idx(name_path)
        self.num_queries = len(query_words)
        self.num_classes = max(self.query_idx) + 1
        self.query_idx = torch.tensor(self.query_idx, dtype=torch.int64, device=device)

        query_features = []
        with torch.no_grad():
            for qw in query_words:
                query = self.tokenizer([temp(qw) for temp in openai_imagenet_template]).to(device)
                feature = self.net.encode_text(query)
                feature = feature / feature.norm(dim=-1, keepdim=True)
                feature = feature.mean(dim=0)
                feature = feature / feature.norm()
                query_features.append(feature.unsqueeze(0))
        self.query_features = torch.cat(query_features, dim=0)
        self.dtype = self.query_features.dtype
        self.feat_dim = self.query_features.shape[-1]
        self.upsampler = BilinearUpsampler() if feature_up else None

    def build_gaussian_depthwise_kernel(self, channels, kernel_size, sigma, device, dtype):
        assert kernel_size % 2 == 1, "kernel_size should be odd"
        radius = kernel_size // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.to(dtype=dtype).view(1, 1, kernel_size, kernel_size)
        return kernel.repeat(channels, 1, 1, 1)

    def neighbour_consistency_2d(self, feat_2d):
        _, channels, _, _ = feat_2d.shape
        kernel = self.build_gaussian_depthwise_kernel(
            channels, self.neighbour_kernel_size, self.neighbour_sigma, feat_2d.device, feat_2d.dtype
        )
        padding = self.neighbour_kernel_size // 2
        neigh_feat = F.conv2d(feat_2d, kernel, padding=padding, groups=channels)
        out = (1.0 - self.neighbour_alpha) * feat_2d + self.neighbour_alpha * neigh_feat
        return out / (out.norm(dim=1, keepdim=True) + 1e-6)

    def encode_image_tokens(self, img):
        try:
            return self.net.encode_image(img, self.model_type, self.ignore_residual, self.output_cls_token)
        except TypeError:
            return self.net.encode_image(img)

    def forward_feature(self, img, logit_size=None):
        if isinstance(img, list):
            img = img[0]
        image_features = self.encode_image_tokens(img)
        if self.output_cls_token:
            image_cls_token, image_features = image_features
            image_cls_token = image_cls_token / image_cls_token.norm(dim=-1, keepdim=True)
            cls_logits = image_cls_token @ self.query_features.T

        # Some open_clip builds return a global embedding instead of patch tokens.
        if image_features.dim() == 2:
            raise RuntimeError(
                "The selected CLIP model returned only global image features. Use a model/build that exposes patch tokens "
                "or integrate the original SegEarth/GEM feature extractor."
            )

        feature_w = img.shape[-2] // self.patch_size[0]
        feature_h = img.shape[-1] // self.patch_size[1]
        image_w, image_h = img.shape[-2], img.shape[-1]

        if self.feature_up:
            image_features = image_features.permute(0, 2, 1).view(1, self.feat_dim, feature_w, feature_h)
            if self.use_neighbour_consistency and self.neighbour_apply_before_up:
                image_features = self.neighbour_consistency_2d(image_features)
            image_features = self.upsampler(image_features, img).to(self.query_features.dtype)
            if self.use_neighbour_consistency and not self.neighbour_apply_before_up:
                image_features = self.neighbour_consistency_2d(image_features)
            image_features = image_features.view(1, self.feat_dim, image_w * image_h).permute(0, 2, 1)
        elif self.use_neighbour_consistency:
            image_features = image_features.permute(0, 2, 1).view(1, self.feat_dim, feature_w, feature_h)
            image_features = self.neighbour_consistency_2d(image_features)
            image_features = image_features.view(1, self.feat_dim, feature_w * feature_h).permute(0, 2, 1)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logits = image_features @ self.query_features.T
        if self.output_cls_token:
            logits = logits + cls_logits * self.cls_token_lambda

        w = image_w if self.feature_up else feature_w
        h = image_h if self.feature_up else feature_h
        out_dim = logits.shape[-1]
        logits = logits.permute(0, 2, 1).reshape(-1, out_dim, w, h)
        target_size = img.shape[-2:] if logit_size is None else logit_size
        return F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)

    def compute_padsize(self, H: int, W: int, patch_size: int):
        l = r = t = b = 0
        if W % patch_size:
            lr = patch_size - (W % patch_size)
            l = lr // 2
            r = lr - l
        if H % patch_size:
            tb = patch_size - (H % patch_size)
            t = tb // 2
            b = tb - t
        return l, r, t, b

    def forward_slide(self, img, img_metas, stride=112, crop_size=224):
        if isinstance(img, list):
            img = img[0].unsqueeze(0)
        stride = (stride, stride) if isinstance(stride, int) else stride
        crop_size = (crop_size, crop_size) if isinstance(crop_size, int) else crop_size
        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_queries
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img), dtype=self.query_features.dtype)
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img), dtype=self.query_features.dtype)
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                H, W = crop_img.shape[2:]
                pad = self.compute_padsize(H, W, self.patch_size[0])
                if any(pad):
                    crop_img = F.pad(crop_img, pad)
                crop_seg_logit = self.forward_feature(crop_img)
                if any(pad):
                    l, t = pad[0], pad[2]
                    crop_seg_logit = crop_seg_logit[:, :, t:t + H, l:l + W]
                preds[:, :, y1:y2, x1:x2] += crop_seg_logit
                count_mat[:, :, y1:y2, x1:x2] += 1
        preds = preds / count_mat
        img_size = img_metas[0]["ori_shape"][:2]
        return F.interpolate(preds, size=img_size, mode="bilinear", align_corners=False)

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        batch_img_metas = [dict(ori_shape=inputs.shape[2:], img_shape=inputs.shape[2:])] * inputs.shape[0]
        inputs = inputs.to(self.device)
        if torch.cuda.is_available():
            inputs = inputs.half()
        if self.slide_crop > 0:
            seg_logits = self.forward_slide(inputs, batch_img_metas, self.slide_stride, self.slide_crop)
        else:
            seg_logits = self.forward_feature(inputs, batch_img_metas[0]["ori_shape"])
        return self.postprocess_result(seg_logits, data_samples)

    def postprocess_result(self, seg_logits, data_samples=None):
        batch_size = seg_logits.shape[0]
        outputs = []
        for i in range(batch_size):
            logits_i = seg_logits[i] * self.logit_scale
            probs = logits_i.softmax(0)
            num_cls, num_queries = max(self.query_idx) + 1, len(self.query_idx)
            if num_cls != num_queries:
                cls_index = F.one_hot(self.query_idx).T.view(num_cls, num_queries, 1, 1)
                probs = (probs.unsqueeze(0) * cls_index).max(1)[0]
            seg_pred = probs.argmax(0, keepdim=True)
            seg_pred[probs.max(0, keepdim=True)[0] < self.prob_thd] = self.bg_idx
            if data_samples is None:
                outputs.append(seg_pred)
            else:
                data_samples[i].set_data({
                    "seg_logits": PixelData(**{"data": probs}),
                    "pred_sem_seg": PixelData(**{"data": seg_pred}),
                })
        return outputs[0] if data_samples is None and len(outputs) == 1 else data_samples

    def loss(self, inputs, data_samples):
        raise NotImplementedError("UUGSMap public release supports inference only.")

    def _forward(self, data_samples):
        raise NotImplementedError
