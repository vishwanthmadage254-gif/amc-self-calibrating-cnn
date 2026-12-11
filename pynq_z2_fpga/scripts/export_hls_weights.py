"""
Export trained Python INT8 AMC CNN weights + golden test vectors to C++ headers
for Vivado HLS 2018.3 (PYNQ-Z2 xc7z020clg400-1).
"""

import json
from pathlib import Path
import numpy as np

SRC_MODEL = Path(r"E:\PBL DCS\python_amc\exports\amc_model_int8.json")
SRC_GOLDEN = Path(r"E:\PBL DCS\python_amc\exports\golden_test_vectors.json")
HLS_DIR = Path(r"E:\PBL DCS\pynq_z2_fpga\hls_src")
HLS_DIR.mkdir(parents=True, exist_ok=True)


def fmt_int8_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    dims = "".join(f"[{d}]" for d in arr.shape)
    lines = [f"static const int8_t {name}{dims} = {{"]
    row = []
    for i, v in enumerate(flat):
        row.append(f"{int(v):4d}")
        if len(row) == 16 or i == len(flat) - 1:
            comma = "," if i < len(flat) - 1 else ""
            lines.append("    " + ", ".join(row) + comma)
            row = []
    lines.append("};\n")
    return "\n".join(lines)


def fmt_float_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    dims = "".join(f"[{d}]" for d in arr.shape)
    lines = [f"static const float {name}{dims} = {{"]
    row = []
    for i, v in enumerate(flat):
        row.append(f"{float(v):.8e}f")
        if len(row) == 6 or i == len(flat) - 1:
            comma = "," if i < len(flat) - 1 else ""
            lines.append("    " + ", ".join(row) + comma)
            row = []
    lines.append("};\n")
    return "\n".join(lines)


def main():
    meta = json.loads(SRC_MODEL.read_text())
    golden = json.loads(SRC_GOLDEN.read_text())

    # 1. Write amc_weights_int8.h
    out = [
        "#ifndef AMC_WEIGHTS_INT8_H",
        "#define AMC_WEIGHTS_INT8_H",
        "",
        "#include <stdint.h>",
        "",
        "// Auto-generated from python_amc/exports/amc_model_int8.json",
        "// 4-Class Self-Calibrating Quantized AMC CNN (BPSK, QPSK, 8PSK, 16QAM)",
        "// Weight footprint: ~21.56 KB INT8 (fits 100% in PYNQ-Z2 Zynq-7020 BRAM)",
        "",
    ]

    for layer in meta["layers"]:
        nm = layer["name"]
        shape = tuple(layer["shape"])
        w_ml = np.array(layer["w_int8"], dtype=np.int8).reshape(shape)
        scale = np.array(layer["w_scale"], dtype=np.float32).reshape(-1)
        bias = np.array(layer["bias_f32"], dtype=np.float32).reshape(-1)

        if layer["type"] == "conv2d_fused":
            # Convert [1, K, Cin, Cout] -> [Cout, Cin, K] for HLS loop order
            w_hls = np.transpose(w_ml[0], (2, 1, 0))
            out.append(fmt_int8_array(f"{nm}_w", w_hls))
            out.append(fmt_float_array(f"{nm}_scale", scale))
            out.append(fmt_float_array(f"{nm}_bias", bias))
        elif layer["type"] == "fc":
            # [Cout, Cin]
            out.append(fmt_int8_array(f"{nm}_w", w_ml))
            out.append(fmt_float_array(f"{nm}_scale", scale))
            out.append(fmt_float_array(f"{nm}_bias", bias))

    out.append("#endif // AMC_WEIGHTS_INT8_H\n")
    (HLS_DIR / "amc_weights_int8.h").write_text("\n".join(out))
    print(f"Wrote: {HLS_DIR / 'amc_weights_int8.h'}")

    # 2. Write golden_vectors.h (12 stratified test frames: 3 per class for fast HLS C-Sim)
    classes = golden["modClasses"]
    raw_I = np.array(golden["raw_I"], dtype=np.float32)
    raw_Q = np.array(golden["raw_Q"], dtype=np.float32)
    int8_pred = golden["int8_pred"]
    true_lbl = golden["true_label"]

    pick = [0, 10, 19, 20, 30, 39, 40, 50, 59, 60, 70, 79]
    gv = [
        "#ifndef GOLDEN_VECTORS_H",
        "#define GOLDEN_VECTORS_H",
        "",
        f"#define NUM_TB_FRAMES {len(pick)}",
        "",
    ]
    iq_packed = np.zeros((len(pick), 2048), dtype=np.float32)
    exp_cls = np.zeros(len(pick), dtype=np.int32)
    true_cls = np.zeros(len(pick), dtype=np.int32)
    for idx, p in enumerate(pick):
        iq_packed[idx, :1024] = raw_I[p]
        iq_packed[idx, 1024:] = raw_Q[p]
        exp_cls[idx] = classes.index(int8_pred[p])
        true_cls[idx] = classes.index(true_lbl[p])

    gv.append(fmt_float_array("tb_iq_in", iq_packed))
    gv.append("static const int tb_expected_pred[NUM_TB_FRAMES] = {" + ", ".join(map(str, exp_cls)) + "};")
    gv.append("static const int tb_true_label[NUM_TB_FRAMES]    = {" + ", ".join(map(str, true_cls)) + "};")
    gv.append("\n#endif // GOLDEN_VECTORS_H\n")
    (HLS_DIR / "golden_vectors.h").write_text("\n".join(gv))
    print(f"Wrote: {HLS_DIR / 'golden_vectors.h'}")


if __name__ == "__main__":
    main()
