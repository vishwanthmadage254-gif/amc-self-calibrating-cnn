function X = iq_to_tensor(iqMatrix, cfg, applyCalibration)
% IQ_TO_TENSOR Convert complex I/Q frames (spf x N) to 4D CNN tensor [1, spf, 2, N].
%   X = iq_to_tensor(iqMatrix, cfg, applyCalibration)
%
% Input:
%   iqMatrix         : [spf x N] complex single/double matrix
%   cfg              : config struct from config_amc()
%   applyCalibration : logical (true = apply self_calibrate_iq, false = raw I/Q)
%
% Output:
%   X : [1, spf, 2, N] single tensor (Channel 1 = I, Channel 2 = Q)

if applyCalibration
    [iqProc, ~] = self_calibrate_iq(iqMatrix, cfg);
else
    iqProc = complex(single(real(iqMatrix)), single(imag(iqMatrix)));
end

[spf, N] = size(iqProc);
X = zeros(1, spf, 2, N, 'single');
X(1, :, 1, :) = reshape(real(iqProc), [1, spf, 1, N]);
X(1, :, 2, :) = reshape(imag(iqProc), [1, spf, 1, N]);
end
