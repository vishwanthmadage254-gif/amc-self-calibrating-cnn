%% IMPORT_PYTHON_V2_TO_MATLAB Transfer Upgraded 8-Class Multi-Fading INT8 CNN to MATLAB & FPGA
clear; clc;

bridgeDir  = fileparts(mfilename('fullpath'));
pyRoot     = fileparts(bridgeDir);
exportsDir = fullfile(pyRoot, 'exports');

M = load(fullfile(exportsDir, 'amc_v2_8class_int8.mat'));
G = load(fullfile(exportsDir, 'golden_test_vectors_v2.mat'));

spf        = double(M.spf);
modClasses = string(cellstr(M.modClasses));
numClasses = numel(modClasses);

convNames = {'conv1', 'conv2', 'conv3', 'conv4', 'conv5'};
layers = [imageInputLayer([1 spf 2], 'Normalization', 'none', 'Name', 'iq_input')];

for i = 1:numel(convNames)
    nm = convNames{i};
    w  = single(M.([nm '_w_deq']));
    b  = single(M.([nm '_bias']));
    cL = convolution2dLayer([1 8], size(w, 4), 'Padding', 'same', 'Name', nm);
    cL.Weights = w;
    cL.Bias    = reshape(b, [1, 1, numel(b)]);
    layers = [layers; cL; reluLayer('Name', ['relu' num2str(i)]); ...
              maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', ['pool' num2str(i)])]; %#ok<AGROW>
end

fc = fullyConnectedLayer(numClasses, 'Name', 'fc_out');
fc.Weights = single(M.fc_out_w_deq);
fc.Bias    = single(M.fc_out_bias(:));

layers = [
    layers
    globalAveragePooling2dLayer('Name', 'gap')
    fc
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput', 'Classes', categorical(modClasses, modClasses))
];

netPyV2_INT8 = assembleNetwork(layers);

% Verify on 120 stratified golden frames (combined fading + impairments)
rawIQ = complex(single(G.raw_I.'), single(G.raw_Q.'));
x = double(rawIQ);
x = x - mean(x, 1);
x = x ./ (sqrt(mean(abs(x).^2, 1)) + eps);

N = size(x, 2);
X = zeros(1, spf, 2, N, 'single');
X(1, :, 1, :) = reshape(single(real(x)), [1, spf, 1, N]);
X(1, :, 2, :) = reshape(single(imag(x)), [1, spf, 1, N]);

yMatlab = string(classify(netPyV2_INT8, X));
yPyINT8 = strtrim(string(cellstr(G.int8_pred)));
yTrue   = strtrim(string(cellstr(G.true_label)));

accMatlab = mean(yMatlab(:) == yTrue(:)) * 100;
matchPct  = mean(yMatlab(:) == yPyINT8(:)) * 100;

fprintf('================ v2 8-CLASS PYTHON -> MATLAB VERIFICATION ================\n');
fprintf('Classes                     : %s\n', strjoin(modClasses, ', '));
fprintf('Frames verified             : %d (stratified -6 to +18 dB, fading+imp)\n', N);
fprintf('MATLAB Imported Accuracy    : %.2f%%\n', accMatlab);
fprintf('Agreement vs Python INT8    : %.2f%%\n', matchPct);
fprintf('==========================================================================\n');

cfg.modClasses = modClasses;
cfg.spf = spf;
cfg.fs  = double(M.fs);
cfg.fc  = 915e6;
cfg.calibration.enableDCRemoval = true;
cfg.calibration.enableAmpNorm   = true;
cfg.calibration.enableCFOComp   = false;

save(fullfile(exportsDir, 'python_v2_matlab_net.mat'), 'netPyV2_INT8', 'cfg', 'matchPct', 'accMatlab');
fprintf('Saved MATLAB-ready 8-class network: %s\n', fullfile(exportsDir, 'python_v2_matlab_net.mat'));
