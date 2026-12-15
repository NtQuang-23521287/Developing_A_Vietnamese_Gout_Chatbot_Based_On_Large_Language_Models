"""Train DPO/SFT có adapter bf16 trên GPU không có bf16 thật (T4, compute capability 7.5).

Ba lỗi đã gặp khi train DPO v2 trên T4 (12/2026) và cách vá:
1. torch.cuda.is_bf16_supported() trả True nhờ giả lập, nên code chọn bf16 rồi lỗi GEMM ("compute capability 8.0").
   -> báo không có bf16, code chọn fp16.
2. Adapter SFT được lưu ở bf16, AMP fp16 không unscale được gradient bf16 ("..._unscale_cuda not implemented for
   'BFloat16'"). -> đổi các tham số được train (LoRA) sang float32 ngay trước khi tạo optimizer.
3. GradScaler mặc định init_scale=65536 làm tràn số: grad_norm nan, mọi bước bị bỏ qua, adapter không đổi.
   -> init_scale=1024.

Chỉ áp dụng khi GPU có compute capability < 8; GPU có bf16 thật (L4, A100) giữ nguyên hành vi cũ.
"""
from __future__ import annotations

import functools

T4_INIT_SCALE = 2.0 ** 10
_APPLIED = False


def needs_patch() -> bool:
    import torch
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8


def apply_if_needed() -> bool:
    """Vá ba lỗi trên nếu GPU không có bf16 thật. Trả True nếu đã vá (gọi nhiều lần vẫn chỉ vá một lần)."""
    global _APPLIED
    if _APPLIED:
        return True
    if not needs_patch():
        return False
    import torch
    import transformers

    torch.cuda.is_bf16_supported = lambda *a, **k: False

    original_create_optimizer = transformers.Trainer.create_optimizer

    @functools.wraps(original_create_optimizer)
    def create_optimizer(self, *args, **kwargs):
        n = 0
        for p in self.model.parameters():
            if p.requires_grad and p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.float()
                n += 1
        print(f"[T4] {n} tensor được train chuyển sang float32", flush=True)
        return original_create_optimizer(self, *args, **kwargs)

    transformers.Trainer.create_optimizer = create_optimizer

    original_scaler_init = torch.amp.GradScaler.__init__

    @functools.wraps(original_scaler_init)
    def scaler_init(self, *args, **kwargs):
        if kwargs.get("init_scale", 2.0 ** 16) == 2.0 ** 16:
            kwargs["init_scale"] = T4_INIT_SCALE
        original_scaler_init(self, *args, **kwargs)
        print(f"[T4] GradScaler init_scale={self._init_scale}", flush=True)

    torch.amp.GradScaler.__init__ = scaler_init
    _APPLIED = True
    print(f"[T4] {torch.cuda.get_device_name(0)} không có bf16 thật: fp16 + LoRA float32 + "
          f"GradScaler init_scale={T4_INIT_SCALE:g}", flush=True)
    return True
