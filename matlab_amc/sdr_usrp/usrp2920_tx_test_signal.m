%% NI USRP-2920: Modulated Test Signal Transmitter (Optional TX Radio)
% Use this on a SECOND NI USRP-2920 (or a second MATLAB session) to transmit
% BPSK, QPSK, 8PSK, or 16QAM signals for live over-the-air / cabled testing.
%
% WARNING: If connecting TX directly to RX via SMA cable, ALWAYS insert at
% least a 30 dB attenuator to avoid damaging the USRP-2920 RF front-end!

clear; clc;
rootDir = fileparts(fileparts(mfilename('fullpath')));
addpath(rootDir, fullfile(rootDir, 'src'));
cfg = config_amc(false);

%% Transmitter Settings
txModType       = "16QAM";          % Choose: "BPSK", "QPSK", "8PSK", "16QAM"
usrpTxIP        = '192.168.10.3';   % IP of TX USRP-2920 (change if single unit)
centerFreqHz    = cfg.fc;           % 915 MHz
masterClockRate = 100e6;
interpFactor    = round(masterClockRate / cfg.fs); % 500 -> 200 kHz
txGain_dB       = 10;               % Keep conservative (0 - 15 dB)
numFramesToTx   = 2000;

tx = comm.SDRuTransmitter( ...
    'Platform',            'N200/N210/USRP2', ...
    'IPAddress',           usrpTxIP, ...
    'CenterFrequency',     centerFreqHz, ...
    'MasterClockRate',     masterClockRate, ...
    'InterpolationFactor', interpFactor, ...
    'Gain',                txGain_dB);

fprintf('Transmitting %s on NI USRP-2920 (%s) at %.2f MHz (fs = %.1f kHz)...\n', ...
    txModType, usrpTxIP, centerFreqHz/1e6, cfg.fs/1e3);

try
    for k = 1:numFramesToTx
        frame = generate_modulated_frame(txModType, cfg);
        % Scale peak amplitude to < 0.7 to prevent DAC clipping on USRP-2920
        frame = 0.5 * frame / (max(abs(frame)) + eps);
        tx(frame);
    end
catch ME
    release(tx);
    rethrow(ME);
end
release(tx);
fprintf('Transmission complete.\n');
