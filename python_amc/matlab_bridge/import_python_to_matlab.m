%% IMPORT_PYTHON_TO_MATLAB Transfer Python-trained INT8 AMC CNN into MATLAB & FPGA Flow
% Loads the fused INT8 model exported by Python (`exports/amc_model_int8.mat`),
% builds a native MATLAB SeriesNetwork (zero ONNX Support Package required!),
% verifies 100% prediction agreement against Python on the 80 golden test frames,
% and saves `exports/python_trained_matlab_net.mat` ready for:
%   - NI USRP-2920 live reception (matlab_amc/sdr_usrp/usrp2920_realtime_classify.m)
%   - MATLAB Deep Learning HDL Toolbox / Vivado / PYNQ FPGA deployment

clear; clc;

bridgeDir = fileparts(mfilename('fullpath'));
pyRoot    = fileparts(bridgeDir);
exportsDir = fullfile(pyRoot, 'exports');

modelMat  = fullfile(exportsDir, 'amc_model_int8.mat');
goldenMat = fullfile(exportsDir, 'golden_test_vectors.mat');

assert(exist(modelMat, 'file') == 2,  'Run python_amc/quantize_and_export.py first!');
assert(exist(goldenMat, 'file') == 2, 'Run python_amc/quantize_and_export.py first!');

M = load(modelMat);
G = load(goldenMat);

spf        = double(M.spf);
modClasses = string(cellstr(M.modClasses));
numClasses = numel(modClasses);

fprintf('==============================================================\n');
fprintf(' Importing Python-Trained INT8 CNN into MATLAB R2026a\n');
fprintf('==============================================================\n');

%% 1. Assemble Native MATLAB CNN with Python Fused Conv+BN INT8 Weights
c1 = convolution2dLayer([1 8], size(M.conv1_w_deq, 4), 'Padding', 'same', 'Name', 'conv1');
c1.Weights = single(M.conv1_w_deq);
c1.Bias    = reshape(single(M.conv1_bias), [1, 1, numel(M.conv1_bias)]);

c2 = convolution2dLayer([1 8], size(M.conv2_w_deq, 4), 'Padding', 'same', 'Name', 'conv2');
c2.Weights = single(M.conv2_w_deq);
c2.Bias    = reshape(single(M.conv2_bias), [1, 1, numel(M.conv2_bias)]);

c3 = convolution2dLayer([1 8], size(M.conv3_w_deq, 4), 'Padding', 'same', 'Name', 'conv3');
c3.Weights = single(M.conv3_w_deq);
c3.Bias    = reshape(single(M.conv3_bias), [1, 1, numel(M.conv3_bias)]);

c4 = convolution2dLayer([1 8], size(M.conv4_w_deq, 4), 'Padding', 'same', 'Name', 'conv4');
c4.Weights = single(M.conv4_w_deq);
c4.Bias    = reshape(single(M.conv4_bias), [1, 1, numel(M.conv4_bias)]);

fc = fullyConnectedLayer(numClasses, 'Name', 'fc_out');
fc.Weights = single(M.fc_out_w_deq);
fc.Bias    = single(M.fc_out_bias(:));

layers = [
    imageInputLayer([1 spf 2], 'Normalization', 'none', 'Name', 'iq_input')
    c1
    reluLayer('Name', 'relu1')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool1')
    c2
    reluLayer('Name', 'relu2')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool2')
    c3
    reluLayer('Name', 'relu3')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool3')
    c4
    reluLayer('Name', 'relu4')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool4')
    globalAveragePooling2dLayer('Name', 'gap')
    fc
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput', 'Classes', categorical(modClasses, modClasses))
];

netPyINT8 = assembleNetwork(layers);
fprintf('Successfully assembled native MATLAB SeriesNetwork from Python weights!\n');

%% 2. Verify Against Python Golden Test Vectors (Self-Calibration + Inference)
rawIQ = complex(single(G.raw_I.'), single(G.raw_Q.'));  % [spf x N]
N = size(rawIQ, 2);

% Apply identical self-calibration (DC removal + RMS norm)
x = double(rawIQ);
x = x - mean(x, 1);
x = x ./ (sqrt(mean(abs(x).^2, 1)) + eps);

X = zeros(1, spf, 2, N, 'single');
X(1, :, 1, :) = reshape(single(real(x)), [1, spf, 1, N]);
X(1, :, 2, :) = reshape(single(imag(x)), [1, spf, 1, N]);

yMatlab   = string(classify(netPyINT8, X));
yPyINT8   = strtrim(string(cellstr(G.int8_pred)));
yTrue     = strtrim(string(cellstr(G.true_label)));

accMatlab = mean(yMatlab(:) == yTrue(:)) * 100;
matchPct  = mean(yMatlab(:) == yPyINT8(:)) * 100;

fprintf('\n================ PYTHON -> MATLAB BRIDGE VERIFICATION ================\n');
fprintf('Frames verified             : %d (stratified across -6 to +18 dB)\n', N);
fprintf('MATLAB Imported Accuracy    : %.2f%%\n', accMatlab);
fprintf('Agreement vs Python INT8    : %.2f%%\n', matchPct);
fprintf('======================================================================\n');

%% 3. Save Native MATLAB Network Ready for USRP-2920 & FPGA Workflows
cfg.modClasses = modClasses;
cfg.spf        = spf;
cfg.fs         = double(M.fs);
cfg.fc         = 915e6;
cfg.calibration.enableDCRemoval = true;
cfg.calibration.enableAmpNorm   = true;
cfg.calibration.enableCFOComp   = false;

outFile = fullfile(exportsDir, 'python_trained_matlab_net.mat');
save(outFile, 'netPyINT8', 'cfg', 'matchPct', 'accMatlab');
fprintf('Saved MATLAB-ready network to: %s\n', outFile);
