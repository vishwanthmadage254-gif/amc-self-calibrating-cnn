function cfg = config_amc(fastMode)
% CONFIG_AMC Central configuration for the Self-Calibrating AMC CNN project.
%   cfg = config_amc() returns the full experimental configuration.
%   cfg = config_amc(true) returns a faster configuration for quick smoke tests.
%
% Project: Design and FPGA Implementation of a Self-Calibrating, Quantized CNN
%          for Robust Automatic Modulation Classification (NI USRP-2920 + PYNQ)

if nargin < 1
    fastMode = false;
end

%% Reproducibility
cfg.seed = 42;

%% Modulation Classes & Waveform Parameters
cfg.modClasses = ["BPSK", "QPSK", "8PSK", "16QAM"];
cfg.numClasses = numel(cfg.modClasses);

cfg.sps         = 8;          % Samples per symbol
cfg.spf         = 1024;       % Samples per frame (I/Q window length = 128 symbols)
cfg.rrcRolloff  = 0.35;       % Root-raised cosine roll-off factor
cfg.rrcSpan     = 4;          % Filter span in symbols

% NI USRP-2920 compatible RF parameters (MasterClockRate = 100 MHz, Decimation = 500)
cfg.fs          = 200e3;      % Baseband sample rate (200 kHz)
cfg.fc          = 915e6;      % Center frequency (915 MHz ISM band; USRP-2920: 50 MHz - 2.2 GHz)

%% Dataset Generation Parameters
if fastMode
    cfg.snrRange           = -4:4:16;   % 6 SNR points
    cfg.framesPerModPerSNR = 40;        % 4 * 6 * 40 = 960 frames
    cfg.maxEpochs          = 10;
else
    cfg.snrRange           = -6:2:18;   % 13 SNR points (-6 dB to +18 dB)
    cfg.framesPerModPerSNR = 120;       % 4 * 13 * 120 = 6,240 frames
    cfg.maxEpochs          = 20;
end

% Strict session/frame-level split (no overlapping windows across splits)
cfg.trainRatio = 0.70;
cfg.valRatio   = 0.15;
cfg.testRatio  = 0.15;

%% Receiver Impairment Ranges (for Impairment-Aware Training & Stress Tests)
cfg.impairments.dcOffsetRange    = [-0.25, 0.25];  % I and Q DC bias
cfg.impairments.gainRange        = [0.25, 3.00];   % Receiver gain scaling
cfg.impairments.cfoRangeHz       = [-150, 150];    % Carrier frequency offset (Hz)
cfg.impairments.phaseOffsetRange = [-pi, pi];      % Random carrier phase (rad)

%% Self-Calibration Options
% Scope note: DC-offset removal and amplitude normalization are core targets.
% Coarse CFO compensation is an optional extension (toggleable for ablation).
cfg.calibration.enableDCRemoval    = true;
cfg.calibration.enableAmpNorm      = true;
cfg.calibration.enableCFOComp      = false;

%% CNN Training Hyperparameters
cfg.miniBatchSize      = 64;
cfg.initialLearnRate   = 2e-3;
cfg.learnRateDropEvery = 7;
cfg.learnRateDropFac   = 0.5;
cfg.l2Regularization   = 1e-4;
cfg.executionEnv       = 'auto';  % Uses GPU automatically if available, else CPU

%% Output Directories
rootDir = fileparts(mfilename('fullpath'));
cfg.rootDir    = rootDir;
cfg.dataDir    = fullfile(rootDir, 'data');
cfg.modelsDir  = fullfile(rootDir, 'models');
cfg.resultsDir = fullfile(rootDir, 'results');
cfg.figuresDir = fullfile(rootDir, 'results', 'figures');
cfg.exportsDir = fullfile(rootDir, 'exports');

dirs = {cfg.dataDir, cfg.modelsDir, cfg.resultsDir, cfg.figuresDir, cfg.exportsDir};
for i = 1:numel(dirs)
    if ~exist(dirs{i}, 'dir')
        mkdir(dirs{i});
    end
end
end
