function layers = build_amc_cnn(cfg)
% BUILD_AMC_CNN Construct a lightweight, PYNQ-FPGA-friendly 1D/2D CNN for AMC.
%   layers = build_amc_cnn(cfg)
%
% Architecture design goals:
%   - Input: [1, spf, 2] with Normalization="none" so self-calibration vs raw
%     baseline can be measured cleanly without hidden input z-scoring.
%   - Uses only INT8-quantizable, FPGA-friendly layers: Conv2D (1xK), BatchNorm
%     (fusable into Conv weights), ReLU, MaxPool2D, GlobalAveragePool2D, FC.
%   - Compact (~22k params, ~88 KB FP32 / ~22 KB INT8) for PYNQ BRAM/DSP efficiency.

spf        = cfg.spf;
numClasses = cfg.numClasses;

layers = [
    imageInputLayer([1 spf 2], 'Normalization', 'none', 'Name', 'iq_input')

    % Conv Block 1
    convolution2dLayer([1 8], 16, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool1')

    % Conv Block 2
    convolution2dLayer([1 8], 24, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool2')

    % Conv Block 3
    convolution2dLayer([1 8], 32, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool3')

    % Conv Block 4
    convolution2dLayer([1 8], 48, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    reluLayer('Name', 'relu4')
    maxPooling2dLayer([1 2], 'Stride', [1 2], 'Name', 'pool4')

    % Global pooling eliminates huge flattened FC layer -> ideal for FPGA BRAM
    globalAveragePooling2dLayer('Name', 'gap')
    dropoutLayer(0.2, 'Name', 'drop1')
    fullyConnectedLayer(numClasses, 'Name', 'fc_out')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput')
];
end
