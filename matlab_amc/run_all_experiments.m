%% RUN_ALL_EXPERIMENTS One-click runner for the complete MATLAB AMC Pipeline
% Runs Steps 1, 2, and 3 sequentially:
%   Step 1: Generate simulated I/Q datasets (BPSK, QPSK, 8PSK, 16QAM) + impairments
%   Step 2: Train & compare Experiments A, B, C, and D (FP32)
%   Step 3: INT8 Quantization (Experiment E) + Export ONNX, INT8 weights & Golden Vectors
%
% Tip: Set fastMode = true for a quick 1-minute sanity run, or false for full results.

clear; clc; close all;

% Toggle fastMode here:
fastMode = true;

tAll = tic;
fprintf('==============================================================\n');
fprintf(' SELF-CALIBRATING QUANTIZED AMC CNN - FULL MATLAB PIPELINE\n');
fprintf('==============================================================\n\n');

% Step 1: Dataset Generation
run('step1_generate_dataset.m');

% Step 2: Experiments A, B, C, D
run('step2_train_experiments_ABCD.m');

% Step 3: Experiment E (INT8 Quantization + PYNQ Export)
run('step3_quantize_and_export_E.m');

fprintf('\n==============================================================\n');
fprintf(' ALL EXPERIMENTS (A-E) COMPLETE in %.1f seconds!\n', toc(tAll));
fprintf(' Check results/figures/ for plots and exports/ for PYNQ files.\n');
fprintf('==============================================================\n');
