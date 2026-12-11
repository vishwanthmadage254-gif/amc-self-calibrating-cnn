function [rxFrame, meta] = apply_channel_impairments(txFrame, snr_dB, cfg, mode)
% APPLY_CHANNEL_IMPAIRMENTS Pass baseband I/Q frame through AWGN + RF impairments.
%   [rxFrame, meta] = apply_channel_impairments(txFrame, snr_dB, cfg, mode)
%
% Modes:
%   "clean"    : AWGN + random carrier phase only
%   "gain"     : AWGN + random phase + receiver gain variation
%   "dc"       : AWGN + random phase + receiver I/Q DC offset
%   "combined" : AWGN + random phase + gain + DC offset + small CFO

x = double(txFrame(:));
N = numel(x);
t = (0:N-1).' / cfg.fs;

% 1. Random carrier phase (always present in asynchronous wireless reception)
pRange = cfg.impairments.phaseOffsetRange;
phaseOffset = pRange(1) + (pRange(2) - pRange(1)) * rand();
x = x .* exp(1j * phaseOffset);

% 2. Carrier Frequency Offset (only in "combined" mode)
cfoHz = 0;
if string(mode) == "combined"
    cRange = cfg.impairments.cfoRangeHz;
    cfoHz = cRange(1) + (cRange(2) - cRange(1)) * rand();
    x = x .* exp(1j * 2 * pi * cfoHz * t);
end

% 3. Additive White Gaussian Noise (AWGN) at exact target SNR (dB)
sigPower   = mean(abs(x).^2);
snrLinear  = 10^(snr_dB / 10);
noisePower = sigPower / snrLinear;
noise      = sqrt(noisePower / 2) * (randn(N, 1) + 1j * randn(N, 1));
x          = x + noise;

% 4. Receiver gain scaling
gain = 1.0;
if string(mode) == "gain" || string(mode) == "combined"
    gRange = cfg.impairments.gainRange;
    % Sample log-uniformly so attenuation (<1) and amplification (>1) are balanced
    logG = log(gRange(1)) + (log(gRange(2)) - log(gRange(1))) * rand();
    gain = exp(logG);
    x = gain * x;
end

% 5. Receiver I/Q DC offset
dcI = 0;
dcQ = 0;
if string(mode) == "dc" || string(mode) == "combined"
    dRange = cfg.impairments.dcOffsetRange;
    dcI = dRange(1) + (dRange(2) - dRange(1)) * rand();
    dcQ = dRange(1) + (dRange(2) - dRange(1)) * rand();
    x = x + (dcI + 1j * dcQ);
end

rxFrame = complex(single(real(x)), single(imag(x)));

meta.snr_dB      = snr_dB;
meta.phaseOffset = phaseOffset;
meta.cfoHz       = cfoHz;
meta.gain        = gain;
meta.dcI         = dcI;
meta.dcQ         = dcQ;
end
