# PYNQ-Z2 Practical Hardware Implementation Guide

Target Board: **PYNQ-Z2 (Zynq-7020: `xc7z020clg400-1`)**

---

## Folder Contents (`E:\PBL DCS\pynq_z2_fpga\`)

```text
pynq_z2_fpga/
├── pynq_notebook_bundle/              <-- Upload THIS folder to PYNQ-Z2 Jupyter!
│   ├── PYNQ_Z2_AMC_Demo.ipynb         # Interactive PYNQ-Z2 demo (ARM PS + FPGA PL + LEDs!)
│   ├── amc_model_int8.json            # 4-Class INT8 weights (21.56 KB)
│   ├── golden_test_vectors.json       # 80 stratified impaired I/Q frames
│   ├── amc_v2_8class_int8.json        # 8-Class Multi-Fading INT8 weights (117.55 KB)
│   └── golden_test_vectors_v2.json    # 120 stratified fading+impaired I/Q frames
├── hls_src/                           <-- Run in Vivado HLS / Vitis HLS on Lab PC
│   ├── amc_cnn_accel.cpp / .h         # Synthesizable C++ Self-Calibration + INT8 CNN IP
│   ├── amc_weights_int8.h             # Auto-generated INT8 weights ROM (21.56 KB)
│   ├── tb_amc_cnn.cpp                 # C-Sim testbench (verifies 100% match vs Python/MATLAB)
│   ├── golden_vectors.h               # 12 golden frames for fast C-Sim
│   └── run_hls.tcl                    # 1-command HLS C-Sim + Synthesis + IP Export
├── vivado/
│   └── build_pynq_z2_bitstream.tcl    # 1-command Vivado Block Design + .bit + .hwh generator
└── scripts/
    └── export_hls_weights.py          # Regenerates C++ weight headers if you retrain
```

---

## Part 1: Run Immediately on PYNQ-Z2 (5 Minutes — No Bitstream Build Needed)

1. Connect your PYNQ-Z2 via Ethernet to your PC (`192.168.2.1` static IP on PC, PYNQ-Z2 at `192.168.2.99`), switch boot jumper to **SD**, and power on.
2. Open Chrome and go to **`http://192.168.2.99:9090`** (password: `xilinx`).
3. Create a folder `amc_demo` in Jupyter and upload all 5 files from `pynq_z2_fpga\pynq_notebook_bundle\`.
4. Open **`PYNQ_Z2_AMC_Demo.ipynb`** and click **Run All**:
   - Plots **Before vs. After Self-Calibration** on impaired I/Q frames.
   - Verifies **100.00% agreement** with MATLAB/Python INT8 on both **4-Class** and **8-Class Multi-Fading** models.
   - Measures real **PYNQ-Z2 ARM Cortex-A9 latency & throughput**.
   - Lights physical PYNQ-Z2 LEDs **`LD0–LD3`** for each predicted modulation (`LD0=BPSK`, `LD1=QPSK`, `LD2=8PSK`, `LD3=16QAM`)!

---

## Part 2: Build Custom FPGA Fabric Bitstream (`.bit` + `.hwh`) on Lab PC with Vivado HLS

1. Copy `pynq_z2_fpga` to a PC with **Xilinx Vivado 2018.3+** (or Vitis HLS 2020+).
2. Open **Vivado HLS Command Prompt** and run:
   ```cmd
   cd pynq_z2_fpga\hls_src
   vivado_hls -f run_hls.tcl
   ```
   *(Runs C-Simulation verifying 100% golden match, synthesizes to Verilog for `xc7z020clg400-1` @ 100 MHz, and exports the IP core.)*
3. Open **Vivado Tcl Shell** and run:
   ```cmd
   cd ..\vivado
   vivado -mode batch -source build_pynq_z2_bitstream.tcl
   ```
   *(Builds the Zynq PS + AXI-Lite + AXI-HP0 Block Design, generates `amc_pynq_z2.bit` + `amc_pynq_z2.hwh`, and exports `fpga_utilization_report.txt` and `fpga_timing_report.txt` directly into `pynq_notebook_bundle\`!)*
4. Upload `amc_pynq_z2.bit` and `amc_pynq_z2.hwh` to your PYNQ-Z2 `amc_demo` folder and re-run Cell 3 of **`PYNQ_Z2_AMC_Demo.ipynb`** — it will automatically run on the **Zynq-7020 FPGA fabric (PL)** and print the **FPGA vs. ARM PS speedup**!
