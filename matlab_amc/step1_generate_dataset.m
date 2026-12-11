%% STEP 1: Signal Generation, Impairment Simulation & Dataset Preparation
% Generates reproducible I/Q datasets for:
%   - Clean AWGN training & validation (Experiments A & B)
%   - Impairment-aware training & validation (Experiments C & D)
%   - 4 controlled held-out test sets (clean, gain, dc, combined) from the
%     exact same independent test transmissions for fair comparison.
%
% Output: data/amc_datasets.mat + constellation/calibration inspection plots.

clearvars -except fastMode tAll; clc; close all;
addpath(fullfile(fileparts(mfilename('fullpath')), 'src'));

% Set fastMode = true for a quick ~30s test, false for full publication dataset
if ~exist('fastMode', 'var')
    fastMode = false;
end
cfg = config_amc(fastMode);
rng(cfg.seed);

fprintf('==========================================================\n');
fprintf(' STEP 1: Generating AMC I/Q Datasets (fastMode = %d)\n', fastMode);
fprintf(' Classes: %s | SPF: %d | SNRs: %d to %d dB\n', ...
    strjoin(cfg.modClasses, ', '), cfg.spf, cfg.snrRange(1), cfg.snrRange(end));
fprintf('==========================================================\n');

numSNR    = numel(cfg.snrRange);
nPerCell  = cfg.framesPerModPerSNR;

nTrainCell = round(nPerCell * cfg.trainRatio);
nValCell   = round(nPerCell * cfg.valRatio);
nTestCell  = nPerCell - nTrainCell - nValCell;

nTrain = cfg.numClasses * numSNR * nTrainCell;
nVal   = cfg.numClasses * numSNR * nValCell;
nTest  = cfg.numClasses * numSNR * nTestCell;

fprintf('Split per (Mod, SNR): Train=%d, Val=%d, Test=%d (Total: %d / %d / %d)\n', ...
    nTrainCell, nValCell, nTestCell, nTrain, nVal, nTest);

% Preallocate complex single arrays [spf x N]
ds.trainClean.iq    = complex(zeros(cfg.spf, nTrain, 'single'));
ds.trainClean.label = strings(nTrain, 1);
ds.trainClean.snr   = zeros(nTrain, 1, 'single');

ds.trainImp.iq      = complex(zeros(cfg.spf, nTrain, 'single'));
ds.trainImp.label   = strings(nTrain, 1);
ds.trainImp.snr     = zeros(nTrain, 1, 'single');

ds.valClean.iq      = complex(zeros(cfg.spf, nVal, 'single'));
ds.valClean.label   = strings(nVal, 1);
ds.valClean.snr     = zeros(nVal, 1, 'single');

ds.valImp.iq        = complex(zeros(cfg.spf, nVal, 'single'));
ds.valImp.label     = strings(nVal, 1);
ds.valImp.snr       = zeros(nVal, 1, 'single');

% 4 Controlled Test Suites (same underlying transmitted frames for fair A/B/C/D comparison)
testModes = ["clean", "gain", "dc", "combined"];
for m = 1:numel(testModes)
    tName = "test_" + testModes(m);
    ds.(tName).iq    = complex(zeros(cfg.spf, nTest, 'single'));
    ds.(tName).label = strings(nTest, 1);
    ds.(tName).snr   = zeros(nTest, 1, 'single');
end

idxTr = 0; idxVa = 0; idxTe = 0;

for cIdx = 1:cfg.numClasses
    modName = cfg.modClasses(cIdx);
    fprintf('Generating %-6s ... ', modName);
    tMod = tic;

    for sIdx = 1:numSNR
        snrVal = cfg.snrRange(sIdx);

        % --- Train frames (independent transmissions) ---
        for k = 1:nTrainCell
            idxTr = idxTr + 1;
            tx = generate_modulated_frame(modName, cfg);
            [rxClean, ~] = apply_channel_impairments(tx, snrVal, cfg, "clean");
            [rxImp,   ~] = apply_channel_impairments(tx, snrVal, cfg, "combined");

            ds.trainClean.iq(:, idxTr)  = rxClean;
            ds.trainClean.label(idxTr)  = modName;
            ds.trainClean.snr(idxTr)    = snrVal;

            ds.trainImp.iq(:, idxTr)    = rxImp;
            ds.trainImp.label(idxTr)    = modName;
            ds.trainImp.snr(idxTr)      = snrVal;
        end

        % --- Validation frames (independent transmissions) ---
        for k = 1:nValCell
            idxVa = idxVa + 1;
            tx = generate_modulated_frame(modName, cfg);
            [rxClean, ~] = apply_channel_impairments(tx, snrVal, cfg, "clean");
            [rxImp,   ~] = apply_channel_impairments(tx, snrVal, cfg, "combined");

            ds.valClean.iq(:, idxVa)  = rxClean;
            ds.valClean.label(idxVa)  = modName;
            ds.valClean.snr(idxVa)    = snrVal;

            ds.valImp.iq(:, idxVa)    = rxImp;
            ds.valImp.label(idxVa)    = modName;
            ds.valImp.snr(idxVa)      = snrVal;
        end

        % --- Held-out Test frames (evaluated under all 4 conditions) ---
        for k = 1:nTestCell
            idxTe = idxTe + 1;
            tx = generate_modulated_frame(modName, cfg);
            for m = 1:numel(testModes)
                tName = "test_" + testModes(m);
                [rxTest, ~] = apply_channel_impairments(tx, snrVal, cfg, testModes(m));
                ds.(tName).iq(:, idxTe)  = rxTest;
                ds.(tName).label(idxTe)  = modName;
                ds.(tName).snr(idxTe)    = snrVal;
            end
        end
    end
    fprintf('done (%.1f s)\n', toc(tMod));
end

% Convert string labels to ordered categoricals
classOrder = cfg.modClasses;
splitNames = ["trainClean", "trainImp", "valClean", "valImp", ...
              "test_clean", "test_gain", "test_dc", "test_combined"];
for i = 1:numel(splitNames)
    sName = splitNames(i);
    ds.(sName).label = categorical(ds.(sName).label, classOrder);
end

% Save dataset
outFile = fullfile(cfg.dataDir, 'amc_datasets.mat');
save(outFile, 'ds', 'cfg', '-v7.3');
fprintf('Saved dataset to: %s\n', outFile);

%% Phase 2 Visual Inspection: Constellations & Self-Calibration Effect
fig1 = figure('Name', 'Constellations & Self-Calibration Demo', 'Position', [100 100 1100 520], 'Visible', 'on');
highSNR = max(cfg.snrRange);

for cIdx = 1:cfg.numClasses
    modName = cfg.modClasses(cIdx);
    matchIdx = find(ds.test_combined.label == modName & ds.test_combined.snr == highSNR, 1);
    rawIQ = ds.test_combined.iq(:, matchIdx);
    [calIQ, ~] = self_calibrate_iq(rawIQ, cfg);

    % Top row: Raw impaired I/Q
    subplot(2, cfg.numClasses, cIdx);
    scatter(real(rawIQ(1:cfg.sps:end)), imag(rawIQ(1:cfg.sps:end)), 14, 'filled', 'MarkerFaceAlpha', 0.7);
    grid on; axis equal;
    title(sprintf('%s Raw Impaired (SNR=%ddB)', modName, highSNR));
    xlabel('I'); ylabel('Q');

    % Bottom row: After Self-Calibration
    subplot(2, cfg.numClasses, cfg.numClasses + cIdx);
    scatter(real(calIQ(1:cfg.sps:end)), imag(calIQ(1:cfg.sps:end)), 14, [0.1 0.6 0.3], 'filled', 'MarkerFaceAlpha', 0.7);
    grid on; axis equal;
    title(sprintf('%s Self-Calibrated', modName));
    xlabel('I'); ylabel('Q');
end
sgtitle('Effect of Receiver Self-Calibration (DC-Offset Removal + RMS Normalization)');
saveas(fig1, fullfile(cfg.figuresDir, 'fig1_constellation_calibration.png'));
fprintf('Saved figure: %s\n', fullfile(cfg.figuresDir, 'fig1_constellation_calibration.png'));
