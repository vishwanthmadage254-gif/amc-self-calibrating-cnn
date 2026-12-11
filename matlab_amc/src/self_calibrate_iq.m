function [xCal, stats] = self_calibrate_iq(rxFrame, cfg)
% SELF_CALIBRATE_IQ Lightweight receiver self-calibration front-end for AMC.
%   [xCal, stats] = self_calibrate_iq(rxFrame, cfg)
%
% Stages:
%   1. I/Q DC-offset estimation and removal: subtracts complex sample mean.
%   2. Amplitude / RMS normalization: normalizes frame to unit RMS power to
%      remove sensitivity to receiver gain changes.
%   3. Optional coarse CFO estimation & compensation (extension): 4th-power
%      FFT peak estimator when cfg.calibration.enableCFOComp == true.
%
% Works identically for single column vector (spf x 1) or matrix (spf x N).

x = double(rxFrame);
wasRow = isrow(x);
if wasRow
    x = x(:);
end

[spf, numFrames] = size(x);

% Stage 1: I/Q DC-Offset Removal
if cfg.calibration.enableDCRemoval
    dcEst = mean(x, 1);
    x = x - dcEst;
else
    dcEst = zeros(1, numFrames);
end

% Stage 2: Amplitude / RMS Normalization
if cfg.calibration.enableAmpNorm
    rmsEst = sqrt(mean(abs(x).^2, 1)) + eps;
    x = x ./ rmsEst;
else
    rmsEst = ones(1, numFrames);
end

% Stage 3 (Optional Extension): Blind Coarse CFO Compensation
cfoEstHz = zeros(1, numFrames);
if isfield(cfg.calibration, 'enableCFOComp') && cfg.calibration.enableCFOComp
    t = (0:spf-1).' / cfg.fs;
    nfft = 4 * spf;
    fAxis = (-nfft/2 : nfft/2 - 1) * (cfg.fs / nfft);
    for k = 1:numFrames
        % 4th-power spectrum raises BPSK/QPSK/16-QAM phase modulation to reveal 4*f_cfo
        spec4 = abs(fftshift(fft(x(:, k).^4, nfft)));
        [~, idx] = max(spec4);
        fEst = fAxis(idx) / 4;
        % Clamp to physically plausible small CFO to avoid false low-SNR peaks
        maxCfo = max(abs(cfg.impairments.cfoRangeHz)) * 1.5;
        fEst = max(min(fEst, maxCfo), -maxCfo);
        cfoEstHz(k) = fEst;
        x(:, k) = x(:, k) .* exp(-1j * 2 * pi * fEst * t);
    end
end

if wasRow
    x = x.';
end

xCal = complex(single(real(x)), single(imag(x)));

stats.dcEst    = dcEst;
stats.rmsEst   = rmsEst;
stats.cfoEstHz = cfoEstHz;
end
