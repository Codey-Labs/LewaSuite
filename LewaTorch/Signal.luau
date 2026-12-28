--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Signal  torch.signal-compatible windows and STFT/ISTFT
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local FFT = require(script.Parent.FFT)
local Types = C.Types
type Tensor = Types.Tensor
type ComplexTensor = Types.ComplexTensor
type DTypeSpec = Types.DTypeSpec
type WindowSpec = Tensor | {number}
local Signal = {}

local PI = math.pi
local TWO_PI = 2 * PI

local function i0Scalar(x: number): number
    local ax = math.abs(x)
    if ax >= 20 then
        return math.exp(ax) / math.sqrt(TWO_PI * ax) * (1 + 1 / (8 * ax) + 9 / (128 * ax * ax))
    end
    local sum, term, half = 1, 1, x * x / 4
    for k = 1, 50 do
        term *= half / (k * k)
        sum += term
        if math.abs(term) < 1e-16 * math.abs(sum) then break end
    end
    return sum
end

local function makeWindow(n: number, periodic: boolean?, dtype: DTypeSpec, fn: (number, number) -> number): Tensor
    assert(n >= 1 and n % 1 == 0, "window length must be a positive integer")
    local vals = table.create(n)
    if n == 1 then
        vals[1] = 1
    else
        local denom = if periodic == false then n - 1 else n
        for k = 0, n - 1 do vals[k + 1] = fn(k, denom) end
    end
    return C.fromFlat({ n }, vals, dtype or C.Enums.DType.Float32)
end

function Signal.hann_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
    return makeWindow(window_length, periodic, dtype or C.Enums.DType.Float32,
        function(k, denom) return 0.5 - 0.5 * math.cos(TWO_PI * k / denom) end)
end

function Signal.hamming_window(window_length: number, periodic: boolean?, alpha: number?, beta: number?, dtype: DTypeSpec?): Tensor
    local a = alpha or 0.54
    local b = beta or 0.46
    return makeWindow(window_length, periodic, dtype or C.Enums.DType.Float32,
        function(k, denom) return a - b * math.cos(TWO_PI * k / denom) end)
end

function Signal.blackman_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
    return makeWindow(window_length, periodic, dtype or C.Enums.DType.Float32,
        function(k, denom)
            local x = TWO_PI * k / denom
            return 0.42 - 0.5 * math.cos(x) + 0.08 * math.cos(2 * x)
        end)
end

function Signal.bartlett_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
    return makeWindow(window_length, periodic, dtype or C.Enums.DType.Float32,
        function(k, denom) return 1 - math.abs(2 * k / denom - 1) end)
end

function Signal.kaiser_window(window_length: number, periodic: boolean?, beta: number?, dtype: DTypeSpec?): Tensor
    local b = beta or 12.0
    local denomI0 = i0Scalar(b)
    return makeWindow(window_length, periodic, dtype or C.Enums.DType.Float32,
        function(k, denom)
            local r = 2 * k / denom - 1
            local arg = 1 - r * r
            if arg < 0 then arg = 0 end
            return i0Scalar(b * math.sqrt(arg)) / denomI0
        end)
end

local function buildWindow(n: number, dtype: DTypeSpec?, fn: (number) -> number): Tensor
    assert(n >= 1 and n % 1 == 0, "window length must be a positive integer")
    local vals = table.create(n)
    if n == 1 then
        vals[1] = 1
    else
        for k = 0, n - 1 do vals[k + 1] = fn(k) end
    end
    return C.fromFlat({ n }, vals, dtype or C.Enums.DType.Float32)
end

local function windowSinc(x: number): number
    if x == 0 then return 1 end
    local px = PI * x
    return math.sin(px) / px
end

function Signal.cosine_window(window_length: number, sym: boolean?, dtype: DTypeSpec?): Tensor
    -- Same definition as PyTorch: sin(pi * (n + 0.5) / (M + 1 if periodic and M > 1 else M)).
    local symOn = sym ~= false
    local denom = if not symOn and window_length > 1 then window_length + 1 else window_length
    return buildWindow(window_length, dtype, function(k)
        return math.sin(PI * (k + 0.5) / denom)
    end)
end

function Signal.exponential_window(window_length: number, center: number?, tau: number?, sym: boolean?, dtype: DTypeSpec?): Tensor
    local symOn = sym ~= false
    if symOn and center ~= nil then
        error("exponential_window: center must be nil for symmetric windows", 2)
    end
    local t = tau or 1.0
    assert(type(t) == "number" and t > 0, "exponential_window: tau must be > 0")
    if center ~= nil and type(center) ~= "number" then
        error("exponential_window: center must be a number", 2)
    end
    local c = center
    if c == nil then
        c = if not symOn and window_length > 1 then window_length / 2 else (window_length - 1) / 2
    end
    return buildWindow(window_length, dtype, function(k)
        return math.exp(-math.abs(k - c) / t)
    end)
end

function Signal.gaussian_window(window_length: number, std: number, sym: boolean?, dtype: DTypeSpec?): Tensor
    assert(type(std) == "number" and std > 0, "gaussian_window: std must be > 0")
    local symOn = sym ~= false
    return buildWindow(window_length, dtype, function(k)
        local shift = if symOn then (window_length - 1) / 2 else window_length / 2
        local x = (k - shift) / std
        return math.exp(-0.5 * x * x)
    end)
end

function Signal.general_cosine_window(window_length: number, a: {number}, sym: boolean?, dtype: DTypeSpec?): Tensor
    assert(type(a) == "table" and #a >= 1, "general_cosine_window: a must be a non-empty table of coefficients")
    for i = 1, #a do
        assert(type(a[i]) == "number", "general_cosine_window: coefficient " .. tostring(i) .. " must be a number")
    end
    local symOn = sym ~= false
    return buildWindow(window_length, dtype, function(k)
        local denom = if symOn then window_length - 1 else window_length
        local sum = 0
        for j = 0, #a - 1 do
            local sign = if j % 2 == 0 then 1 else -1
            sum += sign * a[j + 1] * math.cos(TWO_PI * j * k / denom)
        end
        return sum
    end)
end

function Signal.general_hamming_window(window_length: number, alpha: number, sym: boolean?, dtype: DTypeSpec?): Tensor
    if type(alpha) ~= "number" then
        error("general_hamming_window: alpha must be a number", 2)
    end
    return Signal.general_cosine_window(window_length, { alpha, 1 - alpha }, sym, dtype)
end

function Signal.lanczos_window(window_length: number, sym: boolean?, dtype: DTypeSpec?): Tensor
    local symOn = sym ~= false
    return buildWindow(window_length, dtype, function(k)
        local denom = if symOn then window_length - 1 else window_length
        local shift = denom / 2
        return windowSinc(2 * (k - shift) / denom)
    end)
end

function Signal.nuttall_window(window_length: number, sym: boolean?, dtype: DTypeSpec?): Tensor
    return Signal.general_cosine_window(window_length, { 0.3635819, 0.4891775, 0.1365995, 0.0106411 }, sym, dtype)
end

local function readWindow(window: WindowSpec?, winLength: number, nFft: number): {number}
    local w: {number}
    if window == nil then
        w = table.create(winLength, 1)
    elseif C.isTensor(window) then
        w = C.flatTable(window)
        assert(#w == winLength or #w == nFft, "stft: window length does not match win_length/n_fft")
    elseif type(window) == "table" then
        w = {}
        for i = 1, #window do w[i] = window[i] end
    else
        error("stft: window must be a Tensor, table, or nil")
    end
    if #w < nFft then
        -- centre the window in n_fft zeros (same as PyTorch when win_length < n_fft)
        local padded = table.create(nFft, 0)
        local off = (nFft - #w) // 2
        for i = 1, #w do padded[off + i] = w[i] end
        w = padded
    elseif #w > nFft then
        local trimmed = table.create(nFft)
        for i = 1, nFft do trimmed[i] = w[i] end
        w = trimmed
    end
    return w
end

function Signal.stft(
    input: Tensor,
    n_fft: number,
    hop_length: number?,
    win_length: number?,
    window: WindowSpec?,
    center: boolean?,
    pad_mode: string?,
    normalized: boolean?,
    onesided: boolean?,
    return_complex: boolean?
): ComplexTensor
    C.check(input, "signal.stft")
    assert(input.ndim == 1, "signal.stft: input must be 1-D in this build")
    assert(n_fft >= 1 and n_fft % 1 == 0, "signal.stft: n_fft must be a positive integer")
    local hop = hop_length or (n_fft // 4)
    if hop < 1 then hop = 1 end
    local winLen = win_length or n_fft
    assert(winLen >= 1 and winLen <= n_fft, "signal.stft: win_length must be in 1..n_fft")
    local win = readWindow(window, winLen, n_fft)
    local sig = C.flatTable(input)
    local L = #sig
    local doCenter = if center == nil then true else center
    if doCenter then
        local pad = n_fft // 2
        local mode = pad_mode or "reflect"
        local padded = table.create(L + 2 * pad)
        for i = 0, L + 2 * pad - 1 do
            local src = i - pad
            local v: number
            if src >= 0 and src < L then v = sig[src + 1]
            elseif mode == "constant" then v = 0
            elseif mode == "replicate" then v = sig[math.clamp(src, 0, math.max(L - 1, 0)) + 1]
            elseif L <= 1 then v = sig[1]
            else
                -- reflect (no edge repeat), closed form so it cannot loop
                local span = 2 * (L - 1)
                local m = src % span
                if m < 0 then m += span end
                if m >= L then m = span - m end
                v = sig[m + 1]
            end
            padded[i + 1] = v
        end
        sig = padded
        L = #sig
    end
    if L < n_fft then
        local padded = table.create(n_fft, 0)
        for i = 1, L do padded[i] = sig[i] end
        sig = padded
        L = n_fft
    end
    local frames = 1 + (L - n_fft) // hop
    local freqLen = if onesided == false then n_fft else n_fft // 2 + 1
    local outR, outI = table.create(freqLen * frames, 0), table.create(freqLen * frames, 0)
    local dtype = if input.dtype == C.Enums.DType.Float64 then C.Enums.DType.Float64 else C.Enums.DType.Float32
    local normScale = if normalized then 1 / math.sqrt(n_fft) else 1
    for f = 0, frames - 1 do
        local base = f * hop
        local frame = table.create(n_fft)
        for i = 0, n_fft - 1 do
            frame[i + 1] = sig[base + i + 1] * win[i + 1]
        end
        local frameT = C.fromFlat({ n_fft }, frame, dtype)
        local spec = FFT.rfft(frameT, n_fft, 1, "backward", onesided)
        local reVals, imVals = C.flatTable(spec.real), C.flatTable(spec.imag)
        for k = 1, freqLen do
            local idx = (k - 1) * frames + f + 1
            outR[idx] = reVals[k] * normScale
            outI[idx] = imVals[k] * normScale
        end
    end
    return {
        real = C.fromFlat({ freqLen, frames }, outR, dtype),
        imag = C.fromFlat({ freqLen, frames }, outI, dtype),
    }
end

function Signal.istft(
    input: Tensor | ComplexTensor,
    n_fft: number,
    hop_length: number?,
    win_length: number?,
    window: WindowSpec?,
    center: boolean?,
    length: number?,
    normalized: boolean?,
    onesided: boolean?
): Tensor
    local pair = input
    if not FFT.isComplex(pair) then
        C.check(input, "signal.istft")
        pair = { real = input, imag = C.fromFlat(input.shape, table.create(input.numel, 0), input.dtype) }
    end
    local shp = pair.real.shape
    assert(#shp == 2, "signal.istft: input must have shape {freqs, frames}")
    local freqLen, frames = shp[1], shp[2]
    local hop = hop_length or (n_fft // 4)
    if hop < 1 then hop = 1 end
    local winLen = win_length or n_fft
    local win = readWindow(window, winLen, n_fft)
    local dtype = pair.real.dtype
    local dtypeOut = if dtype == C.Enums.DType.Float64 then C.Enums.DType.Float64 else C.Enums.DType.Float32
    local reVals, imVals = C.flatTable(pair.real), C.flatTable(pair.imag)
    local totalLen = (frames - 1) * hop + n_fft
    local acc = table.create(totalLen, 0)
    local wsum = table.create(totalLen, 0)
    local normScale = if normalized then math.sqrt(n_fft) else 1
    for f = 0, frames - 1 do
        local colR, colI = table.create(freqLen), table.create(freqLen)
        for k = 1, freqLen do
            local idx = (k - 1) * frames + f + 1
            colR[k] = reVals[idx] * normScale
            colI[k] = imVals[idx] * normScale
        end
        local col = {
            real = C.fromFlat({ freqLen }, colR, dtypeOut),
            imag = C.fromFlat({ freqLen }, colI, dtypeOut),
        }
        local frame = FFT.irfft(col, n_fft, 1, "backward")
        local fv = C.flatTable(frame)
        local base = f * hop
        for i = 0, n_fft - 1 do
            acc[base + i + 1] += fv[i + 1] * win[i + 1]
            wsum[base + i + 1] += win[i + 1] * win[i + 1]
        end
    end
    local startOff = 0
    local outLen = totalLen
    if center ~= false then
        local pad = n_fft // 2
        startOff = pad
        outLen = totalLen - 2 * pad
    end
    if length ~= nil then outLen = length end
    local out = table.create(outLen, 0)
    for i = 1, outLen do
        local src = startOff + i
        if src >= 1 and src <= totalLen then
            local w = wsum[src]
            out[i] = if w > 1e-12 then acc[src] / w else acc[src]
        end
    end
    return C.fromFlat({ outLen }, out, dtypeOut)
end

Signal.windows = {
    hann = Signal.hann_window,
    hamming = Signal.hamming_window,
    blackman = Signal.blackman_window,
    bartlett = Signal.bartlett_window,
    kaiser = Signal.kaiser_window,
    cosine = Signal.cosine_window,
    exponential = Signal.exponential_window,
    gaussian = Signal.gaussian_window,
    general_cosine = Signal.general_cosine_window,
    general_hamming = Signal.general_hamming_window,
    lanczos = Signal.lanczos_window,
    nuttall = Signal.nuttall_window,
}

return Signal
