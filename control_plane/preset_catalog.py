"""Hardware-aware preset catalog, compatibility evaluator, and auto-setup engine.

Generates tailored Strata launch configurations (Catalog model, Context, KV Cache,
Parallel slots, Vision, Tune mode, and Advanced Parameters such as Drafting,
Draft Vocab, Effort, Loop, PLE, Ling Tier, Budget, Kernel flags, and STRATA_SET)
for SaladCloud GPU nodes, Google Colab runtimes, multi-GPU hosts, and CPU fallbacks.
"""

from __future__ import annotations

import copy
from typing import Any


HARDWARE_PROFILES: list[dict[str, Any]] = [
    {
        "id": "colab_t4_free",
        "label": "Google Colab Free — T4 (15 GB VRAM / 12.7 GB RAM)",
        "vram_gb": 15.0,
        "ram_gb": 12.7,
        "disk_gb": 110.0,
        "arch": "sm_75",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "colab_t4_highram",
        "label": "Google Colab Pro — T4 High-RAM (15 GB VRAM / 51 GB RAM)",
        "vram_gb": 15.0,
        "ram_gb": 51.0,
        "disk_gb": 160.0,
        "arch": "sm_75",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "colab_v100",
        "label": "Google Colab — V100 High-RAM (16 GB VRAM / 51 GB RAM)",
        "vram_gb": 16.0,
        "ram_gb": 51.0,
        "disk_gb": 160.0,
        "arch": "sm_70",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "colab_l4",
        "label": "Google Colab Pro — L4 (22.5 GB VRAM / 53 GB RAM)",
        "vram_gb": 22.5,
        "ram_gb": 53.0,
        "disk_gb": 235.0,
        "arch": "sm_89",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "colab_a100_40",
        "label": "Google Colab Pro+ — A100 40GB (40 GB VRAM / 83.5 GB RAM)",
        "vram_gb": 40.0,
        "ram_gb": 83.5,
        "disk_gb": 235.0,
        "arch": "sm_80",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "colab_a100_80",
        "label": "Google Colab — A100 80GB (80 GB VRAM / 167 GB RAM)",
        "vram_gb": 80.0,
        "ram_gb": 167.0,
        "disk_gb": 235.0,
        "arch": "sm_80",
        "gpu_count": 1,
        "platform": "colab",
    },
    {
        "id": "consumer_12g",
        "label": "RTX 3060 / 4070 / 5070 (12 GB VRAM / 32 GB RAM)",
        "vram_gb": 12.0,
        "ram_gb": 32.0,
        "disk_gb": 150.0,
        "arch": "sm_86",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "consumer_16g",
        "label": "RTX 4080 / 5080 (16 GB VRAM / 32 GB RAM)",
        "vram_gb": 16.0,
        "ram_gb": 32.0,
        "disk_gb": 150.0,
        "arch": "sm_120",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "rtx_4090_24g",
        "label": "RTX 3090 / 4090 (24 GB VRAM / 64 GB RAM)",
        "vram_gb": 24.0,
        "ram_gb": 64.0,
        "disk_gb": 200.0,
        "arch": "sm_89",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "rtx_5090_32g",
        "label": "RTX 5090 (32 GB VRAM / 64 GB RAM)",
        "vram_gb": 32.0,
        "ram_gb": 64.0,
        "disk_gb": 250.0,
        "arch": "sm_120",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "datacenter_48g",
        "label": "L40S / A6000 / RTX PRO (48 GB VRAM / 96 GB RAM)",
        "vram_gb": 48.0,
        "ram_gb": 96.0,
        "disk_gb": 300.0,
        "arch": "sm_89",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "datacenter_80g",
        "label": "A100 / H100 (80 GB VRAM / 128 GB RAM)",
        "vram_gb": 80.0,
        "ram_gb": 128.0,
        "disk_gb": 400.0,
        "arch": "sm_80",
        "gpu_count": 1,
        "platform": "salad",
    },
    {
        "id": "cpu_32g",
        "label": "CPU-Only Fallback (0 GB VRAM / 32 GB RAM)",
        "vram_gb": 0.0,
        "ram_gb": 32.0,
        "disk_gb": 120.0,
        "arch": "",
        "gpu_count": 0,
        "platform": "host",
    },
]


# Each preset encodes exact, validated `strata launch` fields plus compatibility bounds.
BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "colab-t4-free-inkling-sq10",
        "name": "Colab T4 Free — Inkling-2-Mini SQ-10 (Fast Resident)",
        "tier_label": "12–16 GB VRAM • 12+ GB RAM",
        "category": "speed",
        "summary": "Toàn bộ model ~10.5 GB gọn trong 15 GB VRAM của T4 mà không cần High-RAM. Tốc độ cao với DFlash2 + FP8 KV.",
        "tags": ["colab", "t4", "low-ram", "fast", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 11.5,
        "ideal_vram_gb": 15.0,
        "max_ideal_vram_gb": 18.0,
        "min_ram_gb": 9.0,
        "ideal_ram_gb": 12.5,
        "max_ideal_ram_gb": 28.0,
        "min_disk_gb": 16.0,
        "priority_bonus": 20,
        "params": {
            "family": "inkling-2-mini",
            "model": "SQ-10",
            "context": "65536",
            "kv": "fp8",
            "parallel": "1",
            "vision": "cpu",
            "tune": "skip",
            "drafting": "dflash2",
            "draft_vocab": "en",
            "extra_sets": ["STRATA_ADAPT_FETCH=2"],
        },
    },
    {
        "id": "colab-t4-free-qwen4-compact-eco",
        "name": "12–16 GB VRAM (Low-RAM <=24 GB) — Qwen4-35B Compact Eco",
        "tier_label": "12–16 GB VRAM • 11+ GB RAM",
        "category": "balanced",
        "summary": "Dùng Qwen4-35B Compact (PLE Q4, KV q4_0, tắt Vision/MTP để tiết kiệm RAM/VRAM) cho máy T4 Free hoặc GPU 12 GB ít RAM.",
        "tags": ["colab", "t4", "low-ram", "qwen4"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 8.0,
        "ideal_vram_gb": 14.5,
        "max_ideal_vram_gb": 18.0,
        "min_ram_gb": 11.0,
        "ideal_ram_gb": 16.0,
        "max_ideal_ram_gb": 28.0,
        "min_disk_gb": 34.0,
        "priority_bonus": 10,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Compact",
            "context": "32768",
            "kv": "q4_0",
            "parallel": "1",
            "vision": "off",
            "tune": "skip",
            "drafting": "off",
            "mtp": "off",
            "effort": "low",
            "loop": "off",
            "ple": "q4",
            "extra_sets": ["STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "colab-t4-highram-qwen4-compact",
        "name": "Colab T4 High-RAM / 16 GB — Qwen4-35B Compact (Recommended)",
        "tier_label": "12–16 GB VRAM • 32–64 GB RAM",
        "category": "quality",
        "summary": "Lựa chọn cân bằng nhất cho Colab T4 High-RAM (51 GB RAM) hoặc RTX 4080/5080 16 GB: Qwen4 Compact + PLE Q4 + MTP Auto.",
        "tags": ["colab", "t4-highram", "16gb", "qwen4", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 11.5,
        "ideal_vram_gb": 15.5,
        "max_ideal_vram_gb": 19.5,
        "min_ram_gb": 28.0,
        "ideal_ram_gb": 48.0,
        "max_ideal_ram_gb": 96.0,
        "min_disk_gb": 36.0,
        "priority_bonus": 32,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Compact",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "cpu",
            "tune": "quick",
            "drafting": "auto",
            "mtp": "auto",
            "effort": "high",
            "loop": "off",
            "ple": "q4",
            "extra_sets": ["prefill=32768", "STRATA_PIN_BY_NEED=1", "STRATA_ADAPT_FETCH=2"],
        },
    },
    {
        "id": "vram-16g-inkling-sq15",
        "name": "16 GB VRAM — Inkling-2-Mini SQ-15 (Multi-Slot Speed)",
        "tier_label": "15–20 GB VRAM • 16+ GB RAM",
        "category": "speed",
        "summary": "Bản SQ-15 chất lượng hơn SQ-10, chạy mượt 128K context và nhận song song 2 request trên GPU 16 GB.",
        "tags": ["colab", "16gb", "fast", "vision", "parallel"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 14.5,
        "ideal_vram_gb": 16.0,
        "max_ideal_vram_gb": 21.0,
        "min_ram_gb": 15.0,
        "ideal_ram_gb": 32.0,
        "max_ideal_ram_gb": 96.0,
        "min_disk_gb": 20.0,
        "priority_bonus": 14,
        "params": {
            "family": "inkling-2-mini",
            "model": "SQ-15",
            "context": "131072",
            "kv": "fp8",
            "parallel": "2",
            "vision": "cpu",
            "tune": "skip",
            "drafting": "dflash2",
            "draft_vocab": "en",
        },
    },
    {
        "id": "vram-16g-coder-iq1m",
        "name": "16 GB VRAM / 32+ GB RAM — Qwen3.8 Coder IQ1_M (Hybrid Coding)",
        "tier_label": "12–20 GB VRAM • 28+ GB RAM",
        "category": "coding",
        "summary": "Bản Coder tối ưu lập trình, chạy hybrid VRAM + RAM với MTP draft layer và từ điển draft EN.",
        "tags": ["coding", "16gb", "hybrid", "qwen3.8"],
        "colab_ready": False,
        "requires_gpu": True,
        "min_vram_gb": 12.0,
        "ideal_vram_gb": 16.0,
        "max_ideal_vram_gb": 22.0,
        "min_ram_gb": 28.0,
        "ideal_ram_gb": 48.0,
        "max_ideal_ram_gb": 96.0,
        "min_disk_gb": 65.0,
        "priority_bonus": 6,
        "params": {
            "family": "coder",
            "model": "IQ1_M",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "off",
            "tune": "quick",
            "drafting": "mtp",
            "draft_vocab": "en",
            "extra_sets": ["prefill=32768", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "colab-l4-24g-qwen4-balanced",
        "name": "Colab L4 / RTX 3090 / 4090 (22–24 GB) — Qwen4-35B Balanced",
        "tier_label": "22–28 GB VRAM • 40–64+ GB RAM",
        "category": "quality",
        "summary": "Cấu hình chuẩn cho L4 (22.5 GB) và RTX 4090 (24 GB): Qwen4 Balanced 128K + MTP Auto, tự động chọn PLE Q8 nếu đủ RAM (>=54 GB).",
        "tags": ["colab", "l4", "4090", "24gb", "qwen4", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 21.0,
        "ideal_vram_gb": 23.5,
        "max_ideal_vram_gb": 29.0,
        "min_ram_gb": 36.0,
        "ideal_ram_gb": 53.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 48.0,
        "priority_bonus": 34,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Balanced",
            "context": "131072",
            "kv": "int8",
            "parallel": "2",
            "vision": "cpu",
            "tune": "quick",
            "drafting": "auto",
            "mtp": "auto",
            "effort": "high",
            "loop": "off",
            "ple": "q4",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-24g-inkling-sq20",
        "name": "22–24 GB VRAM (L4 / RTX 4090) — Inkling-2-Mini SQ-20 (256K x4 Slots)",
        "tier_label": "20–28 GB VRAM • 24+ GB RAM",
        "category": "speed",
        "summary": "Model Inkling cao cấp nhất (SQ-20), chạy full VRAM với 256K context và phục vụ song song 4 API clients cùng lúc.",
        "tags": ["colab", "l4", "4090", "fast", "parallel", "long-context", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 20.0,
        "ideal_vram_gb": 23.0,
        "max_ideal_vram_gb": 29.0,
        "min_ram_gb": 20.0,
        "ideal_ram_gb": 32.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 26.0,
        "priority_bonus": 16,
        "params": {
            "family": "inkling-2-mini",
            "model": "SQ-20",
            "context": "262144",
            "kv": "fp8",
            "parallel": "4",
            "vision": "on",
            "tune": "skip",
            "drafting": "dflash2",
            "draft_vocab": "en",
        },
    },
    {
        "id": "vram-24g-qwen38-q2",
        "name": "24 GB VRAM / 48+ GB RAM — Qwen3.8-Flash-Next Q2_0 (80B MoE)",
        "tier_label": "22–30 GB VRAM • 44+ GB RAM",
        "category": "reasoning",
        "summary": "Chạy mô hình 80B MoE hybrid trên RTX 4090 / L4 với 128K context, tune quick và STRATA_PIN_BY_NEED=1.",
        "tags": ["colab", "l4", "4090", "80b", "qwen3.8", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 22.0,
        "ideal_vram_gb": 24.0,
        "max_ideal_vram_gb": 29.5,
        "min_ram_gb": 42.0,
        "ideal_ram_gb": 60.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 74.0,
        "priority_bonus": 10,
        "params": {
            "family": "qwen",
            "model": "Q2_0",
            "context": "131072",
            "kv": "int8",
            "parallel": "2",
            "vision": "on",
            "tune": "quick",
            "drafting": "auto",
            "draft_vocab": "en",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-32g-rtx5090-qwen4-balanced",
        "name": "RTX 5090 (32 GB / 64 GB RAM) — Qwen4-35B Balanced 256K + PLE Q8",
        "tier_label": "30–36 GB VRAM • 54+ GB RAM",
        "category": "quality",
        "summary": "Tối ưu cho RTX 5090 (như Salad strata-api2): Qwen4 Balanced 256K, PLE Q8 nằm trong RAM, MTP Auto (~345 tok/s) và 4 slot song song.",
        "tags": ["5090", "salad", "qwen4", "long-context", "parallel", "vision"],
        "colab_ready": False,
        "requires_gpu": True,
        "min_vram_gb": 28.0,
        "ideal_vram_gb": 31.5,
        "max_ideal_vram_gb": 37.5,
        "min_ram_gb": 44.0,
        "ideal_ram_gb": 60.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 55.0,
        "priority_bonus": 38,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Balanced",
            "context": "262144",
            "kv": "int8",
            "parallel": "4",
            "vision": "on",
            "tune": "quick",
            "drafting": "auto",
            "mtp": "auto",
            "effort": "high",
            "loop": "off",
            "ple": "q8",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-32g-rtx5090-qwen4-ultra",
        "name": "RTX 5090 (32 GB / 64 GB RAM) — Qwen4-35B Ultra 128K + PLE Q8",
        "tier_label": "30–39 GB VRAM • 54+ GB RAM",
        "category": "reasoning",
        "summary": "Độ chính xác tối đa trên RTX 5090 với bản Ultra (28.08 GB) + PLE Q8 + Effort xhigh + ép MTP sidecar.",
        "tags": ["5090", "salad", "qwen4", "ultra", "reasoning", "vision"],
        "colab_ready": False,
        "requires_gpu": True,
        "min_vram_gb": 29.5,
        "ideal_vram_gb": 32.0,
        "max_ideal_vram_gb": 38.0,
        "min_ram_gb": 48.0,
        "ideal_ram_gb": 62.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 60.0,
        "priority_bonus": 22,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Ultra",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "on",
            "tune": "quick",
            "drafting": "mtp",
            "mtp": "on",
            "effort": "xhigh",
            "loop": "off",
            "ple": "q8",
            "extra_sets": ["prefill=65536"],
        },
    },
    {
        "id": "vram-32g-qwen4-deep-loop",
        "name": "24–32 GB VRAM — Qwen4-35B Balanced Deep Loop (--loop on, xhigh)",
        "tier_label": "24–36 GB VRAM • 46+ GB RAM",
        "category": "reasoning",
        "summary": "Bật Looped Transformer (--loop on) giúp mỗi token suy nghĩ 2 nhịp để tăng chất lượng suy luận/coding ở chế độ 1 luồng.",
        "tags": ["5090", "4090", "qwen4", "loop", "reasoning"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 23.0,
        "ideal_vram_gb": 31.5,
        "max_ideal_vram_gb": 38.0,
        "min_ram_gb": 44.0,
        "ideal_ram_gb": 60.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 55.0,
        "priority_bonus": 12,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Balanced",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "on",
            "tune": "skip",
            "drafting": "mtp",
            "mtp": "auto",
            "effort": "xhigh",
            "loop": "on",
            "ple": "q8",
            "extra_sets": ["prefill=65536"],
        },
    },
    {
        "id": "vram-32g-qwen38-iq3xxs",
        "name": "32 GB VRAM / 56+ GB RAM — Qwen3.8 IQ3_XXS + DFlash2",
        "tier_label": "28–38 GB VRAM • 48+ GB RAM",
        "category": "coding",
        "summary": "Qwen3.8-Flash-Next 80B MoE quant IQ3_XXS kèm DFlash2 block drafter cho prompt dài và coding đơn luồng.",
        "tags": ["5090", "qwen3.8", "dflash2", "coding", "vision"],
        "colab_ready": False,
        "requires_gpu": True,
        "min_vram_gb": 28.0,
        "ideal_vram_gb": 32.0,
        "max_ideal_vram_gb": 38.0,
        "min_ram_gb": 48.0,
        "ideal_ram_gb": 62.0,
        "max_ideal_ram_gb": 128.0,
        "min_disk_gb": 85.0,
        "priority_bonus": 10,
        "params": {
            "family": "qwen",
            "model": "IQ3_XXS",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "on",
            "tune": "quick",
            "drafting": "dflash2",
            "draft_vocab": "en",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-40g-a100-qwen4-ultra",
        "name": "Colab A100 40G / L40S 48G — Qwen4-35B Ultra 256K + PLE Q8",
        "tier_label": "38–56 GB VRAM • 54+ GB RAM",
        "category": "quality",
        "summary": "Lý tưởng cho Colab A100 40 GB hoặc L40S/A6000 48 GB: bản Ultra nằm gọn hoàn toàn trong VRAM, context 256K và 4 slot song song.",
        "tags": ["colab", "a100", "48gb", "qwen4", "ultra", "long-context", "parallel", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 36.0,
        "ideal_vram_gb": 44.0,
        "max_ideal_vram_gb": 64.0,
        "min_ram_gb": 48.0,
        "ideal_ram_gb": 80.0,
        "max_ideal_ram_gb": 256.0,
        "min_disk_gb": 62.0,
        "priority_bonus": 36,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Ultra",
            "context": "262144",
            "kv": "int8",
            "parallel": "4",
            "vision": "on",
            "tune": "thorough",
            "drafting": "auto",
            "mtp": "auto",
            "effort": "high",
            "loop": "off",
            "ple": "q8",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-40g-a100-unsloth-q4",
        "name": "A100 40G / L40S 48G — Unsloth Qwen3.8 UD-Q4_K_XL (80B 4-bit)",
        "tier_label": "38–64 GB VRAM • 72+ GB RAM",
        "category": "reasoning",
        "summary": "Chạy bản 80B MoE 4-bit chất lượng cao (UD-Q4_K_XL) trên card 40–48 GB + 80 GB RAM.",
        "tags": ["colab", "a100", "48gb", "80b", "unsloth", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 36.0,
        "ideal_vram_gb": 48.0,
        "max_ideal_vram_gb": 68.0,
        "min_ram_gb": 70.0,
        "ideal_ram_gb": 83.0,
        "max_ideal_ram_gb": 256.0,
        "min_disk_gb": 122.0,
        "priority_bonus": 18,
        "params": {
            "family": "unsloth",
            "model": "UD-Q4_K_XL",
            "context": "131072",
            "kv": "int8",
            "parallel": "2",
            "vision": "on",
            "tune": "quick",
            "drafting": "mtp",
            "draft_vocab": "en",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-48g-hy4-sq64",
        "name": "40–48 GB VRAM / 64+ GB RAM — Hy4-Flash SQ-64 (DFly2 Built-in)",
        "tier_label": "36–64 GB VRAM • 58+ GB RAM",
        "category": "reasoning",
        "summary": "Dòng Hy4-Flash chuyên dụng với DFly2 drafter tích hợp sẵn bên trong model, tự động chạy chế độ DFly.",
        "tags": ["colab", "a100", "48gb", "hy4", "dfly", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 32.0,
        "ideal_vram_gb": 48.0,
        "max_ideal_vram_gb": 68.0,
        "min_ram_gb": 56.0,
        "ideal_ram_gb": 88.0,
        "max_ideal_ram_gb": 256.0,
        "min_disk_gb": 145.0,
        "priority_bonus": 10,
        "params": {
            "family": "hy4-flash",
            "model": "SQ-64",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "on",
            "tune": "quick",
            "drafting": "auto",
            "extra_sets": ["prefill=65536"],
        },
    },
    {
        "id": "vram-80g-unsloth-q4-resident",
        "name": "Colab A100 / H100 (80 GB VRAM) — Unsloth UD-Q4_K_XL Resident 256K",
        "tier_label": "74+ GB VRAM • 96+ GB RAM",
        "category": "quality",
        "summary": "Cấu hình đỉnh cho GPU 80 GB: toàn bộ Qwen3.8 80B UD-Q4_K_XL nằm trong VRAM + 256K context + 4 slot song song.",
        "tags": ["colab", "a100-80g", "h100", "80gb", "unsloth", "long-context", "parallel", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 72.0,
        "ideal_vram_gb": 80.0,
        "max_ideal_vram_gb": 256.0,
        "min_ram_gb": 80.0,
        "ideal_ram_gb": 128.0,
        "max_ideal_ram_gb": 512.0,
        "min_disk_gb": 130.0,
        "priority_bonus": 38,
        "params": {
            "family": "unsloth",
            "model": "UD-Q4_K_XL",
            "context": "262144",
            "kv": "int8",
            "parallel": "4",
            "vision": "on",
            "tune": "thorough",
            "drafting": "mtp",
            "draft_vocab": "en",
            "extra_sets": ["prefill=65536", "STRATA_PIN_BY_NEED=1"],
        },
    },
    {
        "id": "vram-80g-ling32-tiered",
        "name": "48–80 GB VRAM — Ling-3.2-Air SQ-96 (--tier, --thinking, Budget)",
        "tier_label": "44+ GB VRAM • 64+ GB RAM",
        "category": "reasoning",
        "summary": "Ling-3.2-Air với cấu hình Tier A/B/C tự động theo VRAM+RAM, kiểm soát vram/ram budget và bật thinking.",
        "tags": ["colab", "a100-80g", "h100", "48gb", "ling32", "tier", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 44.0,
        "ideal_vram_gb": 80.0,
        "max_ideal_vram_gb": 256.0,
        "min_ram_gb": 64.0,
        "ideal_ram_gb": 120.0,
        "max_ideal_ram_gb": 512.0,
        "min_disk_gb": 100.0,
        "priority_bonus": 16,
        "params": {
            "family": "ling-3.2-air",
            "model": "SQ-96",
            "context": "131072",
            "kv": "int8",
            "parallel": "1",
            "vision": "on",
            "tune": "quick",
            "drafting": "mtp",
            "mtp": "auto",
            "thinking": "on",
            "tier": "auto",
            "vram_budget_gib": "74",
            "ram_budget_gib": "110",
        },
    },
    {
        "id": "vram-80g-qwen4-ultra-512k",
        "name": "80 GB VRAM — Qwen4-35B Ultra 512K Extreme Context + xhigh",
        "tier_label": "72+ GB VRAM • 64+ GB RAM",
        "category": "long-context",
        "summary": "Tận dụng 80 GB VRAM cho 512K context cực dài, PLE Q8, Effort xhigh, tune thorough và 4 slot song song.",
        "tags": ["colab", "a100-80g", "h100", "80gb", "qwen4", "long-context", "vision"],
        "colab_ready": True,
        "requires_gpu": True,
        "min_vram_gb": 70.0,
        "ideal_vram_gb": 80.0,
        "max_ideal_vram_gb": 256.0,
        "min_ram_gb": 56.0,
        "ideal_ram_gb": 96.0,
        "max_ideal_ram_gb": 512.0,
        "min_disk_gb": 60.0,
        "priority_bonus": 20,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Ultra",
            "context": "524288",
            "kv": "int8",
            "parallel": "4",
            "vision": "on",
            "tune": "thorough",
            "drafting": "mtp",
            "mtp": "on",
            "effort": "xhigh",
            "loop": "off",
            "ple": "q8",
            "extra_sets": ["prefill=65536"],
        },
    },
    {
        "id": "cpu-only-qwen4-compact",
        "name": "CPU-Only (0 GB VRAM / 28+ GB RAM) — Qwen4-35B Compact",
        "tier_label": "0 GB VRAM • 28+ GB RAM",
        "category": "fallback",
        "summary": "Chạy hoàn toàn trên CPU + System RAM khi runtime chưa gắn GPU, dùng KV q4_0, context 32K, tắt Vision/MTP.",
        "tags": ["cpu", "colab", "fallback", "qwen4"],
        "colab_ready": True,
        "requires_gpu": False,
        "min_vram_gb": 0.0,
        "ideal_vram_gb": 0.0,
        "max_ideal_vram_gb": 8.0,
        "min_ram_gb": 24.0,
        "ideal_ram_gb": 32.0,
        "max_ideal_ram_gb": 256.0,
        "min_disk_gb": 34.0,
        "priority_bonus": 8,
        "params": {
            "family": "qwen4-35b-a3b",
            "model": "Compact",
            "context": "32768",
            "kv": "q4_0",
            "parallel": "1",
            "vision": "off",
            "tune": "skip",
            "drafting": "off",
            "mtp": "off",
            "effort": "low",
            "loop": "off",
            "ple": "q4",
            "extra_sets": ["STRATA_PIN_BY_NEED=1"],
        },
    },
]


def _extract_hardware_metrics(
    system_info: dict[str, Any] | None,
    *,
    simulate_vram_gb: float | None = None,
    simulate_ram_gb: float | None = None,
    simulate_disk_gb: float | None = None,
    simulate_arch: str | None = None,
    simulate_gpu_count: int | None = None,
    simulate_platform: str | None = None,
) -> dict[str, Any]:
    sys_d = system_info or {}
    gpu = sys_d.get("gpu") or {}
    mem = sys_d.get("memory") or {}
    disk = sys_d.get("storage") or {}
    runtime = sys_d.get("runtime") or {}
    salad = sys_d.get("salad") or {}

    if simulate_vram_gb is not None:
        vram_gb = max(0.0, float(simulate_vram_gb))
        gpu_count = int(simulate_gpu_count if simulate_gpu_count is not None else (1 if vram_gb > 0 else 0))
        sm_arch = (simulate_arch or "").strip() or (
            "sm_120" if vram_gb >= 30 else ("sm_89" if vram_gb >= 20 else ("sm_75" if vram_gb > 0 else ""))
        )
        simulated = True
    else:
        vram_gb = float(gpu.get("total_vram_gb") or 0.0) if gpu.get("available") else 0.0
        gpu_count = int(gpu.get("count") or (1 if vram_gb > 0 else 0))
        gpus_list = gpu.get("gpus") or []
        sm_arch = str(gpus_list[0].get("sm_arch") or "") if gpus_list else ""
        simulated = False

    if simulate_ram_gb is not None:
        ram_gb = max(0.0, float(simulate_ram_gb))
    else:
        ram_gb = float(mem.get("total_gb") or 0.0)

    if simulate_disk_gb is not None:
        disk_free_gb = max(0.0, float(simulate_disk_gb))
    elif simulated:
        disk_free_gb = 500.0
    else:
        disk_free_gb = float(disk.get("free_gb") or 0.0)

    if simulate_platform:
        platform = str(simulate_platform)
    elif runtime.get("platform"):
        platform = str(runtime["platform"])
    elif salad.get("on_salad"):
        platform = "salad"
    else:
        platform = "host"

    return {
        "vram_gb": round(vram_gb, 2),
        "ram_gb": round(ram_gb, 2),
        "disk_free_gb": round(disk_free_gb, 2),
        "gpu_count": gpu_count,
        "sm_arch": sm_arch,
        "platform": platform,
        "on_colab": platform == "colab" or bool((runtime.get("colab") or {}).get("on_colab")),
        "simulated": simulated,
    }


def _adapt_params_to_hardware(
    preset: dict[str, Any],
    hw: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Fine-tune preset parameters (PLE, Vision, Parallel, Tier, Split-Engine, Budgets) for exact hardware."""
    params = copy.deepcopy(preset.get("params") or {})
    notes: list[str] = []
    vram = float(hw.get("vram_gb") or 0.0)
    ram = float(hw.get("ram_gb") or 0.0)
    gpu_count = int(hw.get("gpu_count") or 0)
    family = str(params.get("family") or "")

    if gpu_count > 1:
        params.setdefault("split_engine", "auto")
        notes.append(f"Multi-GPU ({gpu_count}x): bật --split-engine auto")

    # Dynamically tailor Qwen4 PLE / Vision / Parallel / Context
    if family == "qwen4-35b-a3b":
        # Q8 PLE table (21.8 GB) requires generous RAM alongside spilled experts
        if str(params.get("ple") or "") == "q8" and ram < 52.0:
            params["ple"] = "q4"
            notes.append(f"RAM {ram:.1f} GB < 52 GB: tự chuyển --ple q8 -> q4")
        elif str(params.get("ple") or "") == "q4" and ram >= 58.0 and vram >= 22.0 and params.get("model") != "Compact":
            params["ple"] = "q8"
            notes.append(f"RAM {ram:.1f} GB đủ lớn: tự nâng cấp --ple q4 -> q8")

        if vram > 0 and vram < 23.0 and params.get("vision") == "on":
            params["vision"] = "cpu"
            notes.append(f"VRAM {vram:.1f} GB < 23 GB: chạy Vision encoder trên CPU (--vision cpu)")
        if ram > 0 and ram < 18.0 and params.get("vision") not in ("off", None):
            params["vision"] = "off"
            notes.append("RAM hệ thống thấp (<18 GB): tắt Vision (--vision off)")

    # Dynamically tailor Ling-3.2-Air Tier + Budgets
    if family == "ling-3.2-air":
        v_budget = max(8.0, round(vram - 4.0, 1)) if vram >= 12.0 else max(0.0, round(vram * 0.8, 1))
        r_budget = max(12.0, round(ram - 8.0, 1)) if ram >= 20.0 else max(4.0, round(ram * 0.75, 1))
        if vram >= 88.0:
            params["tier"] = "A"
        elif vram + ram >= 96.0:
            params["tier"] = "B"
        else:
            params["tier"] = "C"
            params["turbo_ssd"] = True
            notes.append("VRAM+RAM < 96 GB: tự chọn Tier C + --turbo-ssd")
        params["vram_budget_gib"] = str(v_budget)
        params["ram_budget_gib"] = str(r_budget)

    # Multi-slot safety when DFlash2 is explicitly requested
    if str(params.get("drafting") or "").lower() == "dflash2" and int(params.get("parallel") or 1) > 1 and family != "inkling-2-mini":
        params["parallel"] = "1"
        notes.append("DFlash2 chạy 1 request/lần: giữ --parallel 1")

    return params, notes


def evaluate_presets(
    system_info: dict[str, Any] | None = None,
    *,
    simulate_vram_gb: float | None = None,
    simulate_ram_gb: float | None = None,
    simulate_disk_gb: float | None = None,
    simulate_arch: str | None = None,
    simulate_gpu_count: int | None = None,
    simulate_platform: str | None = None,
    installed_configs: list[Any] | None = None,
    compat_filter: str = "all",
    family_filter: str = "",
    colab_only: bool = False,
    search: str = "",
) -> dict[str, Any]:
    """Evaluate all built-in presets against real or simulated hardware and rank compatibility."""
    hw = _extract_hardware_metrics(
        system_info,
        simulate_vram_gb=simulate_vram_gb,
        simulate_ram_gb=simulate_ram_gb,
        simulate_disk_gb=simulate_disk_gb,
        simulate_arch=simulate_arch,
        simulate_gpu_count=simulate_gpu_count,
        simulate_platform=simulate_platform,
    )
    vram = hw["vram_gb"]
    ram = hw["ram_gb"]
    disk_free = hw["disk_free_gb"]
    has_gpu = hw["gpu_count"] > 0 and vram > 0
    on_colab = hw["on_colab"]

    installed_pairs: set[tuple[str, str]] = set()
    for item in installed_configs or []:
        if isinstance(item, dict):
            f = str(item.get("family") or "").strip().lower()
            m = str(item.get("model") or "").strip().lower()
            if f and m:
                installed_pairs.add((f, m))

    evaluated: list[dict[str, Any]] = []
    for raw_preset in BUILTIN_PRESETS:
        p = copy.deepcopy(raw_preset)
        params, adaptations = _adapt_params_to_hardware(p, hw)
        min_vram = float(p.get("min_vram_gb") or 0.0)
        ideal_vram = float(p.get("ideal_vram_gb") or min_vram)
        max_ideal_vram = float(p.get("max_ideal_vram_gb") or 999.0)
        min_ram = float(p.get("min_ram_gb") or 0.0)
        ideal_ram = float(p.get("ideal_ram_gb") or min_ram)
        max_ideal_ram = float(p.get("max_ideal_ram_gb") or 999.0)
        min_disk = float(p.get("min_disk_gb") or 0.0)
        requires_gpu = bool(p.get("requires_gpu", True))

        reasons: list[str] = []
        compat = "compatible"
        score = float(p.get("priority_bonus") or 0.0)

        if requires_gpu and not has_gpu:
            compat = "incompatible"
            reasons.append("Cần NVIDIA/CUDA GPU")
            score -= 500
        elif has_gpu and not requires_gpu:
            # CPU-only preset on a GPU machine
            compat = "compatible"
            reasons.append("Preset CPU-only (máy đang có GPU, nên chọn preset GPU để nhanh hơn)")
            score -= 40
        else:
            if vram + 0.5 < min_vram:
                deficit = min_vram - vram
                if deficit <= 4.0 and ram >= min_ram + 8.0:
                    compat = "tight"
                    reasons.append(f"VRAM thiếu ~{deficit:.1f} GB (sẽ spill bớt sang RAM)")
                    score -= 15 + deficit * 4
                else:
                    compat = "incompatible"
                    reasons.append(f"VRAM {vram:.1f} GB < tối thiểu {min_vram:.1f} GB")
                    score -= 200 + deficit * 5

            if ram > 0 and ram + 1.0 < min_ram:
                deficit_r = min_ram - ram
                if deficit_r <= 4.0 and disk_free >= min_disk:
                    if compat != "incompatible":
                        compat = "tight"
                    reasons.append(f"RAM {ram:.1f} GB hơi sát mức {min_ram:.1f} GB (có thể stream từ SSD)")
                    score -= 18 + deficit_r * 3
                else:
                    compat = "incompatible"
                    reasons.append(f"RAM {ram:.1f} GB < tối thiểu {min_ram:.1f} GB")
                    score -= 180 + deficit_r * 4

        if disk_free > 0 and min_disk > 0 and disk_free + 2.0 < min_disk:
            if compat != "incompatible":
                compat = "tight"
            reasons.append(f"Ổ trống {disk_free:.1f} GB < đề xuất {min_disk:.0f} GB")
            score -= 25

        # Score how tightly this preset's sweet-spot matches actual VRAM + RAM
        if compat in ("compatible", "tight"):
            if min_vram <= vram <= max_ideal_vram and (ram == 0 or min_ram <= ram <= max_ideal_ram):
                score += 45.0
                # Extra closeness score toward ideal_vram
                score += max(0.0, 20.0 - abs(vram - ideal_vram) * 1.8)
                if ram > 0:
                    score += max(0.0, 12.0 - abs(ram - ideal_ram) * 0.3)
            elif vram >= ideal_vram and ram >= ideal_ram:
                score += 22.0
                # Avoid wasting huge GPUs on tiny 10GB models
                over_vram = max(0.0, vram - max_ideal_vram)
                score -= min(28.0, over_vram * 0.6)
            else:
                score += max(0.0, 15.0 - abs(vram - ideal_vram) * 1.2)

            if on_colab and p.get("colab_ready"):
                score += 18.0
            if (str(params.get("family") or "").lower(), str(params.get("model") or "").lower()) in installed_pairs:
                score += 15.0
                reasons.insert(0, "Đã tải sẵn trên ổ đĩa")

            if not reasons:
                reasons.append(
                    f"Phù hợp {vram:.1f} GB VRAM / {ram:.1f} GB RAM (tải ~{min_disk:.0f} GB)"
                )

        if adaptations:
            reasons.extend(adaptations)

        evaluated.append(
            {
                "id": p["id"],
                "name": p["name"],
                "tier_label": p["tier_label"],
                "category": p["category"],
                "summary": p["summary"],
                "tags": p["tags"],
                "colab_ready": bool(p.get("colab_ready")),
                "requirements": {
                    "min_vram_gb": min_vram,
                    "ideal_vram_gb": ideal_vram,
                    "min_ram_gb": min_ram,
                    "ideal_ram_gb": ideal_ram,
                    "min_disk_gb": min_disk,
                    "requires_gpu": requires_gpu,
                },
                "compat": compat,
                "compat_reason": " • ".join(reasons),
                "score": round(score, 2),
                "params": params,
            }
        )

    # Pick highest-scoring compatible (or tight fallback) preset and tag it `recommended`
    best_idx = None
    best_score = -1e9
    for idx, item in enumerate(evaluated):
        if item["compat"] == "compatible" and item["score"] > best_score:
            best_score = item["score"]
            best_idx = idx
    if best_idx is None:
        for idx, item in enumerate(evaluated):
            if item["compat"] == "tight" and item["score"] > best_score:
                best_score = item["score"]
                best_idx = idx

    auto_preset_id: str | None = None
    if best_idx is not None:
        evaluated[best_idx]["compat"] = "recommended"
        auto_preset_id = evaluated[best_idx]["id"]

    # Sort: recommended -> compatible -> tight -> incompatible, then score desc
    rank_order = {"recommended": 0, "compatible": 1, "tight": 2, "incompatible": 3}
    evaluated.sort(key=lambda x: (rank_order.get(x["compat"], 9), -x["score"]))

    # Apply requested filters
    cf = (compat_filter or "all").strip().lower()
    ff = (family_filter or "").strip().lower()
    q = (search or "").strip().lower()
    filtered: list[dict[str, Any]] = []
    for item in evaluated:
        c = item["compat"]
        if cf == "recommended" and c != "recommended":
            continue
        if cf == "compatible" and c not in ("recommended", "compatible"):
            continue
        if cf == "usable" and c not in ("recommended", "compatible", "tight"):
            continue
        if cf == "tight" and c != "tight":
            continue
        if cf == "incompatible" and c != "incompatible":
            continue
        if colab_only and not item["colab_ready"]:
            continue
        if ff and str(item["params"].get("family") or "").lower() != ff:
            continue
        if q:
            hay = " ".join(
                [
                    item["id"],
                    item["name"],
                    item["tier_label"],
                    item["category"],
                    item["summary"],
                    " ".join(item["tags"]),
                    str(item["params"].get("family") or ""),
                    str(item["params"].get("model") or ""),
                ]
            ).lower()
            if q not in hay:
                continue
        filtered.append(item)

    return {
        "schema_version": 1,
        "hardware": hw,
        "auto_preset_id": auto_preset_id,
        "total_presets": len(evaluated),
        "filtered_count": len(filtered),
        "presets": filtered,
        "hardware_profiles": HARDWARE_PROFILES,
    }


def resolve_preset_by_id(
    preset_id: str,
    system_info: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve a preset by id (or best match if 'auto'), returning adapted params."""
    res = evaluate_presets(system_info)
    target = (preset_id or "").strip().lower()
    if not target or target == "auto":
        target = str(res.get("auto_preset_id") or "").lower()
    for item in res["presets"]:
        if item["id"].lower() == target:
            return item
    return res["presets"][0] if res["presets"] else None
