function txFrame = generate_modulated_frame(modType, cfg)
% GENERATE_MODULATED_FRAME Generate one pulse-shaped complex baseband I/Q frame.
%   txFrame = generate_modulated_frame(modType, cfg) generates a column vector
%   of length cfg.spf normalized to unit RMS power.
%
% Supported modType: "BPSK", "QPSK", "8PSK", "16QAM"

sps = cfg.sps;
spf = cfg.spf;

% Extra symbols to discard RRC filter startup/tail transients
numSymbols = ceil(spf / sps) + 2 * cfg.rrcSpan + 4;

switch string(modType)
    case "BPSK"
        M = 2;
        data = randi([0 M-1], numSymbols, 1);
        symbols = pskmod(data, M, 0, 'gray');
    case "QPSK"
        M = 4;
        data = randi([0 M-1], numSymbols, 1);
        symbols = pskmod(data, M, pi/4, 'gray');
    case "8PSK"
        M = 8;
        data = randi([0 M-1], numSymbols, 1);
        symbols = pskmod(data, M, 0, 'gray');
    case "16QAM"
        M = 16;
        data = randi([0 M-1], numSymbols, 1);
        symbols = qammod(data, M, 'gray', 'UnitAveragePower', true);
    otherwise
        error('Unsupported modulation type: %s', string(modType));
end

% Root-Raised Cosine (RRC) pulse shaping (matches practical SDR transmission)
rrcFilter = rcosdesign(cfg.rrcRolloff, cfg.rrcSpan, sps, 'sqrt');
shaped = upfirdn(symbols, rrcFilter, sps);

% Remove filter transient delay and extract exact window length
delay = cfg.rrcSpan * sps;
startIdx = delay + randi([1, sps]);  % Random symbol timing phase for realism
txFrame = shaped(startIdx : startIdx + spf - 1);

% Normalize clean transmit frame to unit RMS power
txFrame = txFrame / (sqrt(mean(abs(txFrame).^2)) + eps);
txFrame = complex(single(real(txFrame)), single(imag(txFrame)));
end
