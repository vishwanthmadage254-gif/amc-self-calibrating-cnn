%% NI USRP-2920: Real-Time Self-Calibrating AMC Live Classifier
% Streams live I/Q frames from an NI USRP-2920, applies the Self-Calibration
% module (DC-offset removal + RMS normalization), and classifies the modulation
% in real time using the trained CNN (Exp D FP32 or Exp E INT8).

clear; clc; close all;
rootDir = fileparts(fileparts(mfilename('fullpath')));
addpath(rootDir, fullfile(rootDir, 'src'));

%% Load Trained Self-Calibrating Model (INT8 if available, else FP32 Exp D)
int8File = fullfile(rootDir, 'exports', 'amc_model_int8.mat');
fp32File = fullfile(rootDir, 'models',  'ExpD_net.mat');

if exist(int8File, 'file') == 2
    S = load(int8File, 'netINT8', 'cfg');
    net = S.netINT8;
    cfg = S.cfg;
    modelLabel = 'Exp E (INT8 Quantized + Self-Cal)';
elseif exist(fp32File, 'file') == 2
    S = load(fp32File, 'net', 'cfg');
    net = S.net;
    cfg = S.cfg;
    modelLabel = 'Exp D (FP32 + Self-Cal)';
else
    error('No trained model found! Run run_all_experiments.m first.');
end

%% Configure NI USRP-2920 Receiver
usrpIP          = '192.168.10.2';
centerFreqHz    = cfg.fc;            % 915 MHz
masterClockRate = 100e6;
decimFactor     = round(masterClockRate / cfg.fs); % 500 -> 200 kHz
rxGain_dB       = 20;
numLiveFrames   = 300;               % Set higher for continuous demo

rx = comm.SDRuReceiver( ...
    'Platform',           'N200/N210/USRP2', ...
    'IPAddress',          usrpIP, ...
    'CenterFrequency',    centerFreqHz, ...
    'MasterClockRate',    masterClockRate, ...
    'DecimationFactor',   decimFactor, ...
    'Gain',               rxGain_dB, ...
    'SamplesPerFrame',    cfg.spf, ...
    'OutputDataType',     'single');

fprintf('Starting Real-Time AMC on NI USRP-2920 (%s)...\n', modelLabel);
fprintf('Press Ctrl+C or close figure window to stop.\n');

fig = figure('Name', 'NI USRP-2920 Live Self-Calibrating AMC', 'Position', [100 100 1050 450]);

try
    for k = 1:numLiveFrames
        if ~ishandle(fig)
            break;
        end

        [rawIQ, dataLen, ~] = rx();
        if dataLen < cfg.spf
            continue;
        end

        % 1. Receiver Self-Calibration (DC-offset removal + RMS norm)
        [calIQ, stats] = self_calibrate_iq(rawIQ(:), cfg);

        % 2. CNN Inference
        X = zeros(1, cfg.spf, 2, 1, 'single');
        X(1, :, 1, 1) = real(calIQ);
        X(1, :, 2, 1) = imag(calIQ);
        [predLabel, scores] = classify(net, X);

        % 3. Live Visualization
        subplot(1, 2, 1);
        scatter(real(calIQ), imag(calIQ), 10, [0.1 0.5 0.8], 'filled', 'MarkerFaceAlpha', 0.6);
        grid on; axis equal; xlim([-2.5 2.5]); ylim([-2.5 2.5]);
        title(sprintf('Calibrated I/Q | DC=(%.3f, %.3f) | RMS=%.3f', ...
            real(stats.dcEst), imag(stats.dcEst), stats.rmsEst));
        xlabel('I'); ylabel('Q');

        subplot(1, 2, 2);
        bar(categorical(cfg.modClasses, cfg.modClasses), scores * 100, 'FaceColor', [0.15 0.60 0.35]);
        ylim([0 100]); grid on;
        ylabel('Confidence (%)');
        title(sprintf('Predicted: %s (%.1f%%) | Frame %d', ...
            string(predLabel), max(scores) * 100, k));

        drawnow limitrate;
    end
catch ME
    release(rx);
    rethrow(ME);
end
release(rx);
fprintf('Live USRP-2920 classification finished.\n');
