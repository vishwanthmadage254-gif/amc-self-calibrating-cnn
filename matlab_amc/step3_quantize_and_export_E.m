%% STEP 3: INT8 Model Quantization & PYNQ FPGA Export (Experiment E)
% Takes the best trained model (Exp D: Self-Calibrating + Impairment-Aware):
%   1. Folds BatchNormalization into Conv2D weights/biases (FPGA-ready).
%   2. Quantizes weights to symmetric per-channel INT8 [-127, 127].
%   3. Evaluates FP32 vs INT8 accuracy across all 4 controlled test suites.
%   4. Exports ONNX, JSON INT8 weights, and golden test vectors for PYNQ FPGA.
%
% Outputs:
%   - exports/amc_cnn_fp32.onnx (if ONNX Support Package is installed)
%   - exports/amc_model_int8.json & exports/amc_model_int8.mat
%   - exports/golden_test_vectors.json & exports/golden_test_vectors.mat
%   - results/figures/fig5_fp32_vs_int8.png

clearvars -except fastMode tAll; clc; close all;
addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));

rootDir   = fileparts(mfilename('fullpath'));
dataFile  = fullfile(rootDir, 'data', 'amc_datasets.mat');
modelFile = fullfile(rootDir, 'models', 'ExpD_net.mat');

assert(exist(dataFile, 'file') == 2,  'Run step1_generate_dataset.m first!');
assert(exist(modelFile, 'file') == 2, 'Run step2_train_experiments_ABCD.m first!');

load(dataFile, 'ds', 'cfg');
load(modelFile, 'net', 'expCfg', 'numParams', 'fp32SizeKB');

fprintf('==========================================================\n');
fprintf(' STEP 3: INT8 Quantization & PYNQ Export (Experiment E)\n');
fprintf('==========================================================\n');

%% 1. Fold BatchNorm into Conv2D + Apply Symmetric Per-Channel INT8 Quantization
% Folding BN into Conv removes BN layers completely for FPGA hardware efficiency:
%   W_fused = W * (gamma / sqrt(var + eps))
%   b_fused = (b - mean) * (gamma / sqrt(var + eps)) + beta

lgraph = layerGraph(net);
layers = net.Layers;

int8Export = struct();
int8Export.modClasses = cellstr(cfg.modClasses);
int8Export.spf        = cfg.spf;
int8Export.fs         = cfg.fs;
int8Export.layers     = {};

% Build a new dequantized-weight MATLAB network (simulating INT8 weight precision)
quantLayers = [];
i = 1;
totalWeightParams = 0;

while i <= numel(layers)
    L = layers(i);

    if isa(L, 'nnet.cnn.layer.Convolution2DLayer') && i < numel(layers) && ...
       isa(layers(i+1), 'nnet.cnn.layer.BatchNormalizationLayer')

        BN = layers(i+1);
        W  = double(L.Weights);   % [1, K, Cin, Cout]
        b  = double(L.Bias(:));   % [Cout, 1]

        gamma = double(BN.Scale(:));
        beta  = double(BN.Offset(:));
        mu    = double(BN.TrainedMean(:));
        v     = double(BN.TrainedVariance(:));
        ep    = double(BN.Epsilon);

        scaleBN = gamma ./ sqrt(v + ep);  % [Cout, 1]
        Cout = numel(scaleBN);

        W_fused = W;
        for oc = 1:Cout
            W_fused(:, :, :, oc) = W(:, :, :, oc) * scaleBN(oc);
        end
        b_fused = (b - mu) .* scaleBN + beta;

        % Symmetric per-output-channel INT8 quantization
        W_int8   = zeros(size(W_fused), 'int8');
        W_scales = zeros(Cout, 1, 'single');
        W_deq    = zeros(size(W_fused), 'single');

        for oc = 1:Cout
            wSlice = W_fused(:, :, :, oc);
            maxAbs = max(abs(wSlice(:))) + 1e-12;
            s = maxAbs / 127.0;
            q = int8(max(min(round(wSlice / s), 127), -127));
            W_int8(:, :, :, oc) = q;
            W_scales(oc)        = single(s);
            W_deq(:, :, :, oc)  = single(double(q) * s);
        end

        % Create fused Conv2D layer with INT8-dequantized weights for MATLAB eval
        newConv = convolution2dLayer(L.FilterSize, L.NumFilters, ...
            'Padding', 'same', 'Name', L.Name);
        newConv.Weights = W_deq;
        newConv.Bias    = reshape(single(b_fused), [1, 1, Cout]);

        quantLayers = [quantLayers; newConv]; %#ok<AGROW>
        totalWeightParams = totalWeightParams + numel(W_int8) + numel(b_fused);

        % Store for JSON/PYNQ export
        entry = struct();
        entry.type     = 'conv2d_fused';
        entry.name     = L.Name;
        entry.shape    = size(W_int8);
        entry.w_int8   = W_int8;
        entry.w_scale  = W_scales;
        entry.bias_f32 = single(b_fused);
        int8Export.layers{end+1} = entry;

        i = i + 2; % Skip folded BN layer

    elseif isa(L, 'nnet.cnn.layer.FullyConnectedLayer')
        W = double(L.Weights);  % [Cout, Cin]
        b = double(L.Bias(:));
        Cout = size(W, 1);

        W_int8   = zeros(size(W), 'int8');
        W_scales = zeros(Cout, 1, 'single');
        W_deq    = zeros(size(W), 'single');

        for oc = 1:Cout
            wRow   = W(oc, :);
            maxAbs = max(abs(wRow)) + 1e-12;
            s = maxAbs / 127.0;
            q = int8(max(min(round(wRow / s), 127), -127));
            W_int8(oc, :) = q;
            W_scales(oc)  = single(s);
            W_deq(oc, :)  = single(double(q) * s);
        end

        newFC = fullyConnectedLayer(L.OutputSize, 'Name', L.Name);
        newFC.Weights = W_deq;
        newFC.Bias    = single(b);

        quantLayers = [quantLayers; newFC]; %#ok<AGROW>
        totalWeightParams = totalWeightParams + numel(W_int8) + numel(b);

        entry = struct();
        entry.type     = 'fc';
        entry.name     = L.Name;
        entry.shape    = size(W_int8);
        entry.w_int8   = W_int8;
        entry.w_scale  = W_scales;
        entry.bias_f32 = single(b);
        int8Export.layers{end+1} = entry;

        i = i + 1;

    elseif isa(L, 'nnet.cnn.layer.DropoutLayer')
        % Skip dropout at inference time
        i = i + 1;
    else
        quantLayers = [quantLayers; L]; %#ok<AGROW>
        i = i + 1;
    end
end

netINT8 = assembleNetwork(quantLayers);

% Optional: Also run MATLAB's dlquantizer if Deep Learning Quantization Library is available
hasDLQuantizer = (exist('dlquantizer', 'file') == 2);
if hasDLQuantizer
    fprintf('Note: MATLAB dlquantizer detected. You can also run hardware-specific calibration with dlquantizer(net).\n');
end

%% 2. Compare FP32 vs INT8 Across All 4 Test Suites
testSuites = ["test_clean", "test_gain", "test_dc", "test_combined"];
testLabels = ["Clean AWGN", "Gain Shift", "DC Offset", "Combined Impairments"];

fp32Acc = zeros(1, numel(testSuites));
int8Acc = zeros(1, numel(testSuites));
fp32Res = struct();
int8Res = struct();

fprintf('\n--- FP32 vs INT8 Accuracy Comparison (Exp D vs Exp E) ---\n');
for t = 1:numel(testSuites)
    ts = testSuites(t);
    fp32Res.(ts) = evaluate_amc_model(net,     ds.(ts).iq, ds.(ts).label, ds.(ts).snr, cfg, true);
    int8Res.(ts) = evaluate_amc_model(netINT8, ds.(ts).iq, ds.(ts).label, ds.(ts).snr, cfg, true);
    fp32Acc(t) = fp32Res.(ts).overallAcc;
    int8Acc(t) = int8Res.(ts).overallAcc;
    fprintf('  %-15s | FP32: %6.2f%% | INT8: %6.2f%% | Diff: %+5.2f%%\n', ...
        ts, fp32Acc(t), int8Acc(t), int8Acc(t) - fp32Acc(t));
end

int8SizeKB = (totalWeightParams * 1) / 1024;  % 1 byte per INT8 weight
fprintf('\nModel Weight Memory: FP32 = %.2f KB -> INT8 = %.2f KB (%.2fx compression)\n', ...
    fp32SizeKB, int8SizeKB, fp32SizeKB / max(int8SizeKB, 1e-6));

%% 3. Plot FP32 vs INT8 Accuracy vs SNR
fig5 = figure('Name', 'FP32 vs INT8 Accuracy Comparison', 'Position', [100 100 1000 450]);
subplot(1, 2, 1);
plot(fp32Res.test_clean.snrValues, fp32Res.test_clean.accBySNR, 'b-o', 'LineWidth', 1.8); hold on;
plot(int8Res.test_clean.snrValues, int8Res.test_clean.accBySNR, 'r--s', 'LineWidth', 1.8);
grid on; ylim([0 105]);
xlabel('SNR (dB)'); ylabel('Accuracy (%)');
title('Clean AWGN: FP32 vs INT8');
legend('Exp D (FP32)', 'Exp E (INT8)', 'Location', 'southeast');

subplot(1, 2, 2);
plot(fp32Res.test_combined.snrValues, fp32Res.test_combined.accBySNR, 'b-o', 'LineWidth', 1.8); hold on;
plot(int8Res.test_combined.snrValues, int8Res.test_combined.accBySNR, 'r--s', 'LineWidth', 1.8);
grid on; ylim([0 105]);
xlabel('SNR (dB)'); ylabel('Accuracy (%)');
title('Combined Impairments: FP32 vs INT8');
legend('Exp D (FP32)', 'Exp E (INT8)', 'Location', 'southeast');

sgtitle(sprintf('Quantization Trade-off (FP32 %.1f KB -> INT8 %.1f KB)', fp32SizeKB, int8SizeKB));
saveas(fig5, fullfile(cfg.figuresDir, 'fig5_fp32_vs_int8.png'));

%% 4. Export Artifacts for PYNQ FPGA Deployment
% 4a. Save MATLAB INT8 model & weights
save(fullfile(cfg.exportsDir, 'amc_model_int8.mat'), 'netINT8', 'int8Export', 'cfg', 'fp32Acc', 'int8Acc');

% 4b. Export JSON INT8 weights for Python / PYNQ
jsonStr = jsonencode(int8Export);
fid = fopen(fullfile(cfg.exportsDir, 'amc_model_int8.json'), 'w');
fwrite(fid, jsonStr, 'char');
fclose(fid);
fprintf('Exported INT8 weights JSON: %s\n', fullfile(cfg.exportsDir, 'amc_model_int8.json'));

% 4c. Export ONNX (for FINN / Vitis AI / ONNX Runtime on PYNQ)
onnxPath = fullfile(cfg.exportsDir, 'amc_cnn_fp32.onnx');
try
    exportONNXNetwork(net, onnxPath);
    fprintf('Exported ONNX network: %s\n', onnxPath);
catch ME
    warning('ONNX export skipped (%s). Install Deep Learning Toolbox Converter for ONNX Model Format if needed.', ME.message);
end

% 4d. Export 80 Golden Test Vectors (20 per class from test_combined) for PYNQ verification
goldenIdx = [];
for cIdx = 1:cfg.numClasses
    clsIndices = find(ds.test_combined.label == cfg.modClasses(cIdx));
    pick = clsIndices(1 : min(20, numel(clsIndices)));
    goldenIdx = [goldenIdx; pick(:)]; %#ok<AGROW>
end

golden.raw_I       = real(ds.test_combined.iq(:, goldenIdx)).';   % [N_g x spf]
golden.raw_Q       = imag(ds.test_combined.iq(:, goldenIdx)).';   % [N_g x spf]
golden.true_label  = cellstr(ds.test_combined.label(goldenIdx));
golden.snr_dB      = double(ds.test_combined.snr(goldenIdx));
golden.fp32_pred   = cellstr(fp32Res.test_combined.yPred(goldenIdx));
golden.int8_pred   = cellstr(int8Res.test_combined.yPred(goldenIdx));
golden.modClasses  = cellstr(cfg.modClasses);

save(fullfile(cfg.exportsDir, 'golden_test_vectors.mat'), 'golden');
fid = fopen(fullfile(cfg.exportsDir, 'golden_test_vectors.json'), 'w');
fwrite(fid, jsonencode(golden), 'char');
fclose(fid);
fprintf('Exported %d golden verification vectors for PYNQ: %s\n', ...
    numel(goldenIdx), fullfile(cfg.exportsDir, 'golden_test_vectors.json'));
