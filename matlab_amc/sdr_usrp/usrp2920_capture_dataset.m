%% NI USRP-2920: Labelled I/Q Dataset Capture Script (Phase 1 / Physical Validation)
% Captures real over-the-air or cabled (with 30 dB attenuator!) I/Q frames
% from an NI USRP-2920 and saves them with full acquisition metadata.
%
% Prerequisites:
%   - Communications Toolbox Support Package for USRP Radio
%   - Host PC Ethernet set to static IP 192.168.10.1 / 255.255.255.0
%   - NI USRP-2920 connected via Gigabit Ethernet (default IP: 192.168.10.2)
%
% NOTE: Always use at least a 30 dB RF attenuator if cabling TX directly to RX!

clear; clc;
rootDir = fileparts(fileparts(mfilename('fullpath')));
addpath(rootDir, fullfile(rootDir, 'src'));
cfg = config_amc(false);

%% User Capture Settings (Edit before running in lab)
usrpIP          = '192.168.10.2';
centerFreqHz    = cfg.fc;            % 915 MHz (USRP-2920 range: 50 MHz - 2.2 GHz)
masterClockRate = 100e6;             % Fixed 100 MHz on NI USRP-2920
decimFactor     = round(masterClockRate / cfg.fs); % 500 -> fs = 200 kHz
rxGain_dB       = 20;                % Adjust between 0 and 31.5 dB
numFramesPerMod = 200;               % Frames to record per modulation class
sessionTag      = datestr(now, 'yyyymmdd_HHMMSS');

fprintf('==========================================================\n');
fprintf(' NI USRP-2920 I/Q Dataset Capture (Session: %s)\n', sessionTag);
fprintf(' IP: %s | fc: %.2f MHz | fs: %.1f kHz | Gain: %.1f dB\n', ...
    usrpIP, centerFreqHz/1e6, (masterClockRate/decimFactor)/1e3, rxGain_dB);
fprintf('==========================================================\n');

%% Configure NI USRP-2920 Receiver
rx = comm.SDRuReceiver( ...
    'Platform',           'N200/N210/USRP2', ...
    'IPAddress',          usrpIP, ...
    'CenterFrequency',    centerFreqHz, ...
    'MasterClockRate',    masterClockRate, ...
    'DecimationFactor',   decimFactor, ...
    'Gain',               rxGain_dB, ...
    'SamplesPerFrame',    cfg.spf, ...
    'OutputDataType',     'single');

sdrData.iq         = complex(zeros(cfg.spf, numFramesPerMod * cfg.numClasses, 'single'));
sdrData.label      = strings(numFramesPerMod * cfg.numClasses, 1);
sdrData.sessionTag = sessionTag;
sdrData.settings   = struct('ip', usrpIP, 'fc', centerFreqHz, ...
    'fs', masterClockRate / decimFactor, 'gain_dB', rxGain_dB, 'spf', cfg.spf);

frameIdx = 0;

try
    for cIdx = 1:cfg.numClasses
        modName = cfg.modClasses(cIdx);
        fprintf('\nSet transmitter to [%s] at %.2f MHz, then press ENTER to capture %d frames...\n', ...
            modName, centerFreqHz/1e6, numFramesPerMod);
        pause;

        % Flush initial AGC/buffer transient frames
        for w = 1:10
            rx();
        end

        captured = 0;
        while captured < numFramesPerMod
            [data, dataLen, overrun] = rx();
            if dataLen == cfg.spf && ~overrun
                captured = captured + 1;
                frameIdx = frameIdx + 1;
                sdrData.iq(:, frameIdx) = data(:);
                sdrData.label(frameIdx) = modName;
            end
        end
        fprintf('Captured %d frames for %s.\n', captured, modName);
    end
catch ME
    release(rx);
    rethrow(ME);
end
release(rx);

sdrData.label = categorical(sdrData.label, cfg.modClasses);
outFile = fullfile(cfg.dataDir, sprintf('usrp2920_capture_%s.mat', sessionTag));
save(outFile, 'sdrData', 'cfg', '-v7.3');
fprintf('\nSaved USRP-2920 dataset to: %s\n', outFile);
