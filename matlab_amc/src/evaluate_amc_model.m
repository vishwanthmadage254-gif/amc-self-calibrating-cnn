function metrics = evaluate_amc_model(net, iqFrames, labels, snrs, cfg, applyCalibration)
% EVALUATE_AMC_MODEL Evaluate a trained AMC CNN on a test suite.
%   metrics = evaluate_amc_model(net, iqFrames, labels, snrs, cfg, applyCalibration)
%
% Returns struct with:
%   overallAcc, accBySNR, snrValues, confMat, precision, recall,
%   yPred, scores, latencyMsPerFrame

X = iq_to_tensor(iqFrames, cfg, applyCalibration);
numSamples = size(X, 4);

% Warm-up + timed inference
if numSamples >= 16
    [~, ~] = classify(net, X(:, :, :, 1:16));
end

tStart = tic;
[yPred, scores] = classify(net, X, 'MiniBatchSize', cfg.miniBatchSize);
elapsedSec = toc(tStart);

overallAcc = mean(yPred == labels) * 100;

% Accuracy vs SNR
snrValues = unique(snrs);
accBySNR = zeros(numel(snrValues), 1);
for i = 1:numel(snrValues)
    idx = (snrs == snrValues(i));
    accBySNR(i) = mean(yPred(idx) == labels(idx)) * 100;
end

% Confusion matrix & per-class precision/recall
classOrder = categorical(cfg.modClasses, cfg.modClasses);
confMat = confusionmat(labels, yPred, 'Order', classOrder);

numC = numel(classOrder);
precision = zeros(numC, 1);
recall    = zeros(numC, 1);
for c = 1:numC
    tp = confMat(c, c);
    fp = sum(confMat(:, c)) - tp;
    fn = sum(confMat(c, :)) - tp;
    precision(c) = tp / max(tp + fp, 1) * 100;
    recall(c)    = tp / max(tp + fn, 1) * 100;
end

metrics.overallAcc        = overallAcc;
metrics.snrValues         = snrValues;
metrics.accBySNR          = accBySNR;
metrics.confMat           = confMat;
metrics.precision         = precision;
metrics.recall            = recall;
metrics.yPred             = yPred;
metrics.scores            = scores;
metrics.latencyMsPerFrame = (elapsedSec / numSamples) * 1000;
end
