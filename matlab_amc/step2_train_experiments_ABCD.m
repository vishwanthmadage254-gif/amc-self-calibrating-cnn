%% STEP 2: Train and Compare Experiments A, B, C, and D
% Controlled comparison matching Project Roadmap Section 5:
%   Exp A: Baseline (raw I/Q)     + Clean AWGN Training      (Reference)
%   Exp B: Self-Calibration       + Clean AWGN Training      (Calibration benefit)
%   Exp C: Baseline (raw I/Q)     + Impairment-Aware Training (Augmentation benefit)
%   Exp D: Self-Calibration       + Impairment-Aware Training (Combined benefit)
%
% Outputs:
%   - models/expA_net.mat .. expD_net.mat
%   - results/experiment_results_ABCD.mat & results/experiment_summary.csv
%   - results/figures/fig2_accuracy_vs_snr.png
%   - results/figures/fig3_robustness_bar.png
%   - results/figures/fig4_confusion_matrices.png

clearvars -except fastMode tAll; clc; close all;
addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));

dataFile = fullfile(fileparts(mfilename('fullpath')), 'data', 'amc_datasets.mat');
assert(exist(dataFile, 'file') == 2, 'Run step1_generate_dataset.m first!');
load(dataFile, 'ds', 'cfg');

fprintf('==========================================================\n');
fprintf(' STEP 2: Training Experiments A, B, C, D\n');
fprintf('==========================================================\n');

experiments = {
    struct('id', 'ExpA', 'name', 'A: Baseline + Clean Train',         'trainSplit', 'trainClean', 'valSplit', 'valClean', 'calibrate', false)
    struct('id', 'ExpB', 'name', 'B: Self-Cal + Clean Train',         'trainSplit', 'trainClean', 'valSplit', 'valClean', 'calibrate', true)
    struct('id', 'ExpC', 'name', 'C: Baseline + Impairment Train',    'trainSplit', 'trainImp',   'valSplit', 'valImp',   'calibrate', false)
    struct('id', 'ExpD', 'name', 'D: Self-Cal + Impairment Train',    'trainSplit', 'trainImp',   'valSplit', 'valImp',   'calibrate', true)
};

testSuites = ["test_clean", "test_gain", "test_dc", "test_combined"];
testLabels = ["Clean AWGN", "Gain Shift", "DC Offset", "Combined Impairments"];

results = struct();
summaryRows = {};

for e = 1:numel(experiments)
    expCfg = experiments{e};
    fprintf('\n--- Running %s ---\n', expCfg.name);
    rng(cfg.seed);

    % Prepare 4D tensors
    XTrain = iq_to_tensor(ds.(expCfg.trainSplit).iq, cfg, expCfg.calibrate);
    YTrain = ds.(expCfg.trainSplit).label;
    XVal   = iq_to_tensor(ds.(expCfg.valSplit).iq,   cfg, expCfg.calibrate);
    YVal   = ds.(expCfg.valSplit).label;

    % Build fresh CNN with identical architecture & seed
    layers = build_amc_cnn(cfg);

    options = trainingOptions('adam', ...
        'InitialLearnRate',     cfg.initialLearnRate, ...
        'LearnRateSchedule',    'piecewise', ...
        'LearnRateDropPeriod',  cfg.learnRateDropEvery, ...
        'LearnRateDropFactor',  cfg.learnRateDropFac, ...
        'MaxEpochs',            cfg.maxEpochs, ...
        'MiniBatchSize',        cfg.miniBatchSize, ...
        'Shuffle',              'every-epoch', ...
        'ValidationData',       {XVal, YVal}, ...
        'ValidationFrequency',  max(1, floor(numel(YTrain) / cfg.miniBatchSize)), ...
        'L2Regularization',     cfg.l2Regularization, ...
        'ExecutionEnvironment', cfg.executionEnv, ...
        'Verbose',              true, ...
        'VerboseFrequency',     50, ...
        'Plots',                'none');

    tTrain = tic;
    [net, trainInfo] = trainNetwork(XTrain, YTrain, layers, options);
    trainTimeSec = toc(tTrain);
    fprintf('Trained %s in %.1f s (Final Val Acc: %.2f%%)\n', ...
        expCfg.id, trainTimeSec, trainInfo.FinalValidationAccuracy);

    % Count parameters & estimate FP32 memory
    numParams = 0;
    for lIdx = 1:numel(net.Layers)
        L = net.Layers(lIdx);
        if isprop(L, 'Weights') && ~isempty(L.Weights)
            numParams = numParams + numel(L.Weights);
        end
        if isprop(L, 'Bias') && ~isempty(L.Bias)
            numParams = numParams + numel(L.Bias);
        end
    end
    fp32SizeKB = (numParams * 4) / 1024;

    % Save trained model
    modelFile = fullfile(cfg.modelsDir, sprintf('%s_net.mat', expCfg.id));
    save(modelFile, 'net', 'trainInfo', 'expCfg', 'cfg', 'numParams', 'fp32SizeKB');

    % Evaluate across ALL 4 controlled test suites
    expRes = struct();
    expRes.expCfg       = expCfg;
    expRes.trainTimeSec = trainTimeSec;
    expRes.numParams    = numParams;
    expRes.fp32SizeKB   = fp32SizeKB;

    accVec = zeros(1, numel(testSuites));
    for t = 1:numel(testSuites)
        tSuite = testSuites(t);
        m = evaluate_amc_model(net, ds.(tSuite).iq, ds.(tSuite).label, ds.(tSuite).snr, cfg, expCfg.calibrate);
        expRes.(tSuite) = m;
        accVec(t) = m.overallAcc;
        fprintf('  %-15s : %.2f%% (%.3f ms/frame)\n', tSuite, m.overallAcc, m.latencyMsPerFrame);
    end

    results.(expCfg.id) = expRes;
    summaryRows(end+1, :) = {expCfg.id, expCfg.name, accVec(1), accVec(2), accVec(3), accVec(4), ...
                             expRes.test_combined.latencyMsPerFrame, numParams, fp32SizeKB}; %#ok<SAGROW>
end

%% Save Summary Table (CSV) & Full Results (MAT)
summaryTable = cell2table(summaryRows, 'VariableNames', ...
    {'Experiment', 'Configuration', 'Acc_Clean_Pct', 'Acc_Gain_Pct', ...
     'Acc_DC_Pct', 'Acc_Combined_Pct', 'Latency_ms', 'NumParams', 'FP32_KB'});

disp(' ');
disp('================ EXPERIMENT SUMMARY (A - D) ================');
disp(summaryTable);

writetable(summaryTable, fullfile(cfg.resultsDir, 'experiment_summary.csv'));
save(fullfile(cfg.resultsDir, 'experiment_results_ABCD.mat'), 'results', 'summaryTable', 'cfg');

%% Plot 1: Accuracy vs SNR across all 4 test conditions
fig2 = figure('Name', 'Accuracy vs SNR (Experiments A-D)', 'Position', [80 80 1200 780]);
colors = [0.85 0.20 0.20; 0.10 0.55 0.85; 0.90 0.55 0.10; 0.10 0.65 0.30];
markers = {'o-', 's-', '^-', 'd-'};
expIds = {'ExpA', 'ExpB', 'ExpC', 'ExpD'};
expLeg = {'A: Baseline + Clean', 'B: Self-Cal + Clean', 'C: Baseline + Imp-Aware', 'D: Self-Cal + Imp-Aware'};

for t = 1:numel(testSuites)
    subplot(2, 2, t);
    hold on; grid on;
    for e = 1:numel(expIds)
        m = results.(expIds{e}).(testSuites(t));
        plot(m.snrValues, m.accBySNR, markers{e}, 'Color', colors(e, :), 'LineWidth', 1.8, 'MarkerSize', 6);
    end
    xlabel('SNR (dB)'); ylabel('Classification Accuracy (%)');
    title(testLabels(t));
    ylim([0 105]);
    legend(expLeg, 'Location', 'southeast');
end
sgtitle('AMC Accuracy vs. SNR Under Controlled Receiver Impairments');
saveas(fig2, fullfile(cfg.figuresDir, 'fig2_accuracy_vs_snr.png'));

%% Plot 2: Robustness Comparison Bar Chart
fig3 = figure('Name', 'Robustness Bar Comparison', 'Position', [120 120 960 480]);
barData = [summaryTable.Acc_Clean_Pct, summaryTable.Acc_Gain_Pct, ...
           summaryTable.Acc_DC_Pct, summaryTable.Acc_Combined_Pct].';
b = bar(barData);
for e = 1:numel(b)
    b(e).FaceColor = colors(e, :);
end
xticklabels(testLabels);
ylabel('Overall Accuracy (%)');
ylim([0 105]);
grid on;
legend(expLeg, 'Location', 'southoutside', 'Orientation', 'horizontal');
title('Overall Accuracy Comparison Across Receiver Impairment Regimes (Experiments A–D)');
saveas(fig3, fullfile(cfg.figuresDir, 'fig3_robustness_bar.png'));

%% Plot 3: Confusion Matrices on Combined Impairments (Exp A vs Exp D)
fig4 = figure('Name', 'Confusion Matrices (Combined Impairments)', 'Position', [100 100 1050 450]);
subplot(1, 2, 1);
cmA = confusionchart(results.ExpA.test_combined.confMat, cfg.modClasses);
cmA.Title = sprintf('Exp A (Baseline): %.1f%%', results.ExpA.test_combined.overallAcc);
cmA.RowSummary = 'row-normalized';

subplot(1, 2, 2);
cmD = confusionchart(results.ExpD.test_combined.confMat, cfg.modClasses);
cmD.Title = sprintf('Exp D (Self-Cal + Imp-Aware): %.1f%%', results.ExpD.test_combined.overallAcc);
cmD.RowSummary = 'row-normalized';
saveas(fig4, fullfile(cfg.figuresDir, 'fig4_confusion_matrices.png'));

fprintf('\nSaved all figures to: %s\n', cfg.figuresDir);
