--!optimize 2
--////////////////////////////////////////////////////////////////////
-- FFT  torch.fft-compatible transforms for LewaTorch
--
-- Complex values are represented as a pair table `{ real = Tensor, imag = Tensor }`
-- because LewaTorch has no complex dtype. Real inputs are accepted by fft/ifft
-- and every transform returns a pair; irfft/hfft return a real Tensor.
-- Transforms are exact DFTs (radix-2 for power-of-two lengths, naive DFT
-- otherwise) with `norm = "backward" | "forward" | "ortho"`.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor
type ComplexTensor = Types.ComplexTensor
type ComplexInput = Tensor | ComplexTensor
type DimArg = number | {number}
type DTypeSpec = Types.DTypeSpec
local FFT = {}
local PI = math.pi
local TWO_PI = 2 * PI

local function isComplex(z: ComplexInput | number | {number}): boolean
    return typeof(z) == "table" and z.real ~= nil and z.imag ~= nil
        and C.isTensor(z.real) and C.isTensor(z.imag)
end
FFT.isComplex = isComplex

local function floatDType(t: Tensor): Types.DType
    if t.dtype == C.Enums.DType.Float64 then return C.Enums.DType.Float64 end
    return C.Enums.DType.Float32
end

local function readPair(input: ComplexInput, name: string): (Tensor, {number}, {number}, {number})
    if isComplex(input) then
        local reT, imT = input.real, input.imag
        assert(#reT.shape == #imT.shape, name .. ": real and imag shapes differ")
        for i = 1, #reT.shape do
            assert(reT.shape[i] == imT.shape[i], name .. ": real and imag shapes differ")
        end
        local re, im = C.flatTable(reT), C.flatTable(imT)
        assert(#re == #im, name .. ": real and imag sizes differ")
        return reT, re, im, table.clone(reT.shape)
    end
    C.check(input, name)
    local shape = table.clone(input.shape)
    local re = C.flatTable(input)
    local im = table.create(#re, 0)
    return input, re, im, shape
end

local function pairToTensors(re: {number}, im: {number}, shape: {number}, dtype: Types.DType): ComplexTensor
    return {
        real = C.fromFlat(shape, re, dtype),
        imag = C.fromFlat(shape, im, dtype),
    }
end

local function isPow2(n: number): boolean
    return n > 0 and bit32.band(n, n - 1) == 0
end

local function fftLinePow2(re: {number}, im: {number}, inverse: boolean): ({number}, {number})
    local n = #re
    if n == 1 then return { re[1] }, { im[1] } end
    local half = n // 2
    local er, ei, orr, oi = table.create(half), table.create(half), table.create(half), table.create(half)
    for i = 1, half do
        er[i] = re[2 * i - 1]
        ei[i] = im[2 * i - 1]
        orr[i] = re[2 * i]
        oi[i] = im[2 * i]
    end
    local ar, ai = fftLinePow2(er, ei, inverse)
    local br, bi = fftLinePow2(orr, oi, inverse)
    local outR, outI = table.create(n), table.create(n)
    local sign = if inverse then 1 else -1
    for k = 0, half - 1 do
        local ang = sign * TWO_PI * k / n
        local wr, wi = math.cos(ang), math.sin(ang)
        local tr = br[k + 1] * wr - bi[k + 1] * wi
        local ti = br[k + 1] * wi + bi[k + 1] * wr
        outR[k + 1] = ar[k + 1] + tr
        outI[k + 1] = ai[k + 1] + ti
        outR[k + 1 + half] = ar[k + 1] - tr
        outI[k + 1 + half] = ai[k + 1] - ti
    end
    return outR, outI
end

local function dftLineNaive(re: {number}, im: {number}, inverse: boolean): ({number}, {number})
    local n = #re
    local outR, outI = table.create(n, 0), table.create(n, 0)
    local sign = if inverse then 1 else -1
    for k = 0, n - 1 do
        local sr, si = 0, 0
        for j = 0, n - 1 do
            local ang = sign * TWO_PI * j * k / n
            local wr, wi = math.cos(ang), math.sin(ang)
            sr += re[j + 1] * wr - im[j + 1] * wi
            si += re[j + 1] * wi + im[j + 1] * wr
        end
        outR[k + 1] = sr
        outI[k + 1] = si
    end
    return outR, outI
end

local function dftLine(re: {number}, im: {number}, inverse: boolean): ({number}, {number})
    if isPow2(#re) then return fftLinePow2(re, im, inverse) end
    return dftLineNaive(re, im, inverse)
end

-- Transform one axis. `n` is the output length along the axis (zero-pad or crop).
local function axisTransform(re: {number}, im: {number}, shape: {number}, dim: number, n: number?, inverse: boolean): ({number}, {number}, {number})
    local len = shape[dim]
    local target = n or len
    assert(target >= 1 and target % 1 == 0, "fft: transform length must be a positive integer")
    local outShape = table.clone(shape)
    outShape[dim] = target
    local total = C.prod(outShape)
    local outR, outI = table.create(total, 0), table.create(total, 0)
    if shape[dim] == 1 and target == 1 then
        -- nothing to transform
        for i = 1, total do outR[i] = re[i]; outI[i] = im[i] end
        return outR, outI, outShape
    end
    local strides = C.stridesOf(shape)
    local outStrides = C.stridesOf(outShape)
    local stride = strides[dim]
    local outStride = outStrides[dim]
    local numel = C.prod(shape)
    local lines = numel // len
    local coords = table.create(#shape)
    local lineR, lineI = table.create(len), table.create(len)
    for flat = 0, numel - 1 do
        -- visit only line starts (coordinate along `dim` is 1)
        local rem = flat
        local onStart = true
        for d = 1, #shape do
            local c = rem // strides[d]
            rem -= c * strides[d]
            coords[d] = c + 1
            if d == dim and c ~= 0 then onStart = false end
        end
        if onStart then
            for k = 0, len - 1 do
                local idx = flat + k * stride + 1
                lineR[k + 1] = re[idx]
                lineI[k + 1] = im[idx]
            end
            -- pad or crop to target
            for k = len + 1, target do lineR[k] = 0; lineI[k] = 0 end
            for k = target + 1, len do lineR[k] = nil; lineI[k] = nil end
            local outLineR, outLineI = dftLine(lineR, lineI, inverse)
            local outStart = 0
            for d = 1, #shape do outStart += (coords[d] - 1) * outStrides[d] end
            for k = 0, target - 1 do
                local idx = outStart + k * outStride + 1
                outR[idx] = outLineR[k + 1]
                outI[idx] = outLineI[k + 1]
            end
        end
    end
    return outR, outI, outShape
end

local function normFactor(n: number, inverse: boolean, norm: string?): number
    local mode = norm or "backward"
    if mode == "backward" then return if inverse then 1 / n else 1 end
    if mode == "forward" then return if inverse then 1 else 1 / n end
    if mode == "ortho" then return 1 / math.sqrt(n) end
    error("fft: norm must be 'backward', 'forward', or 'ortho', got " .. tostring(norm))
end

local function scaleArrays(re: {number}, im: {number}, factor: number)
    if factor == 1 then return end
    for i = 1, #re do
        re[i] *= factor
        im[i] *= factor
    end
end

local function normalizeDims(dims: DimArg, ndim: number, name: string): {number}
    if dims == nil then
        local out = {}
        for d = 1, ndim do out[d] = d end
        return out
    end
    return C.dimList(dims, ndim, name)
end

local function transformMany(re: {number}, im: {number}, shape: {number}, dims: {number}, sizes: DimArg?, inverse: boolean): ({number}, {number}, {number}, number)
    local curR, curI, curShape = re, im, shape
    local total = 1
    for i = 1, #dims do
        local d = dims[i]
        local n = nil
        if type(sizes) == "number" and #dims == 1 then
            n = sizes
        elseif type(sizes) == "table" then
            n = sizes[i]
        end
        local target = n or curShape[d]
        total *= target
        curR, curI, curShape = axisTransform(curR, curI, curShape, d, n, inverse)
    end
    return curR, curI, curShape, total
end

-- Take (or pad) the last axis of a pair to `newLen`.
local function cropAxis(re: {number}, im: {number}, shape: {number}, dim: number, newLen: number, offset: number?): ({number}, {number}, {number})
    local outShape = table.clone(shape)
    outShape[dim] = newLen
    local total = C.prod(outShape)
    local outR, outI = table.create(total, 0), table.create(total, 0)
    local strides = C.stridesOf(shape)
    local outStrides = C.stridesOf(outShape)
    local numel = C.prod(shape)
    local startOff = offset or 0
    local len = shape[dim]
    local coords = table.create(#shape)
    for flat = 0, numel - 1 do
        local rem = flat
        for d = 1, #shape do
            local c = rem // strides[d]
            rem -= c * strides[d]
            coords[d] = c
        end
        if coords[dim] == 0 then
            local outStart = 0
            for d = 1, #shape do
                local c = coords[d]
                if d == dim then c = 0 end
                outStart += c * outStrides[d]
            end
            for k = 0, newLen - 1 do
                local srcK = k + startOff
                local idx = outStart + k * outStrides[dim] + 1
                if srcK >= 0 and srcK < len then
                    outR[idx] = re[flat + srcK * strides[dim] + 1]
                    outI[idx] = im[flat + srcK * strides[dim] + 1]
                end
            end
        end
    end
    return outR, outI, outShape
end

local function fftImpl(input: ComplexInput, n: number?, dim: number?, norm: string?, inverse: boolean, name: string): ComplexTensor
    local syntheticImag = not isComplex(input)
    local src, re, im, shape = readPair(input, name)
    local d = if dim ~= nil then C.dim(dim, #shape, name) else #shape
    local target = n or shape[d]
    local r2, i2, shape2, total = transformMany(re, im, shape, { d }, target, inverse)
    local forwardScale = normFactor(total, inverse, norm)
    scaleArrays(r2, i2, forwardScale)
    local dtype = floatDType(src)
    local pair = pairToTensors(r2, i2, shape2, dtype)
    local srcIm = if syntheticImag then nil else input.imag
    if C.Config.IsGradEnabled() and (src.requires_grad or (not syntheticImag and srcIm.requires_grad)) then
        local inShape = table.clone(shape)
        local outShape = table.clone(shape2)
        local inNumel = C.prod(inShape)
        local parents = if syntheticImag then { src } else { src, srcIm }
        local function makeBackward(useImagOut: boolean)
            return function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local fullNumel = C.prod(outShape)
                local fullR = table.create(fullNumel, 0)
                local fullI = table.create(fullNumel, 0)
                if useImagOut then fullI = table.clone(gv)
                else fullR = table.clone(gv) end
                -- The adjoint of a forward transform is an inverse transform, and vice versa.
                local ir, ii = transformMany(fullR, fullI, shape2, { d }, target, not inverse)
                local gxR = table.create(inNumel, 0)
                local gxI = table.create(inNumel, 0)
                local inStrides = C.stridesOf(inShape)
                local tStrides = C.stridesOf(shape2)
                for flat = 0, inNumel - 1 do
                    local rem = flat
                    local tFlat = 0
                    local valid = true
                    for k = 1, #inShape do
                        local c = rem // inStrides[k]
                        rem -= c * inStrides[k]
                        if k == d and c >= target then
                            valid = false
                            break
                        end
                        tFlat += c * tStrides[k]
                    end
                    if valid then
                        gxR[flat + 1] = ir[tFlat + 1] * forwardScale
                        gxI[flat + 1] = ii[tFlat + 1] * forwardScale
                    end
                end
                if syntheticImag then
                    return { C.fromFlat(inShape, gxR, dtype) }
                end
                return { C.fromFlat(inShape, gxR, dtype), C.fromFlat(inShape, gxI, dtype) }
            end
        end
        pair.real = C.attachBackward(pair.real, parents, name, makeBackward(false))
        pair.imag = C.attachBackward(pair.imag, parents, name, makeBackward(true))
    end
    return pair
end

function FFT.fft(input: ComplexInput, n: number?, dim: number?, norm: string?): ComplexTensor
    return fftImpl(input, n, dim, norm, false, "fft.fft")
end
function FFT.ifft(input: ComplexInput, n: number?, dim: number?, norm: string?): ComplexTensor
    return fftImpl(input, n, dim, norm, true, "fft.ifft")
end

local function ndImpl(input: ComplexInput, dims: DimArg?, sizes: DimArg?, norm: string?, inverse: boolean, name: string, defaultDims: {number}?): ComplexTensor
    local syntheticImag = not isComplex(input)
    local src, re, im, shape = readPair(input, name)
    local ds: {number}
    if dims ~= nil then
        ds = normalizeDims(dims, #shape, name)
    elseif defaultDims ~= nil then
        ds = {}
        for i = 1, #defaultDims do
            local d = defaultDims[i]
            if d < 0 then d += #shape end
            assert(d >= 1 and d <= #shape, name .. ": dim out of range")
            ds[i] = d
        end
    else
        ds = normalizeDims(nil, #shape, name)
    end
    assert(type(sizes) ~= "number" or #ds == 1, name .. ": sizes must be a table for multi-dim transforms")
    local r2, i2, shape2, total = transformMany(re, im, shape, ds, sizes, inverse)
    local forwardScale = normFactor(total, inverse, norm)
    scaleArrays(r2, i2, forwardScale)
    local dtype = floatDType(src)
    local pair = pairToTensors(r2, i2, shape2, dtype)
    local srcIm = if syntheticImag then nil else input.imag
    if C.Config.IsGradEnabled() and (src.requires_grad or (not syntheticImag and srcIm.requires_grad)) then
        local inShape = table.clone(shape)
        local outShape = table.clone(shape2)
        local inNumel = C.prod(inShape)
        local parents = if syntheticImag then { src } else { src, srcIm }
        local transformed = table.create(#inShape, false)
        for _, d in ipairs(ds) do transformed[d] = true end
        local function makeBackward(useImagOut: boolean)
            return function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local fullNumel = C.prod(outShape)
                local fullR = table.create(fullNumel, 0)
                local fullI = table.create(fullNumel, 0)
                if useImagOut then fullI = table.clone(gv)
                else fullR = table.clone(gv) end
                local ir, ii = transformMany(fullR, fullI, outShape, ds, nil, not inverse)
                local gxR = table.create(inNumel, 0)
                local gxI = table.create(inNumel, 0)
                local inStrides = C.stridesOf(inShape)
                local tStrides = C.stridesOf(outShape)
                for flat = 0, inNumel - 1 do
                    local rem = flat
                    local tFlat = 0
                    local valid = true
                    for k = 1, #inShape do
                        local c = rem // inStrides[k]
                        rem -= c * inStrides[k]
                        if transformed[k] and c >= outShape[k] then
                            valid = false
                            break
                        end
                        tFlat += c * tStrides[k]
                    end
                    if valid then
                        gxR[flat + 1] = ir[tFlat + 1] * forwardScale
                        gxI[flat + 1] = ii[tFlat + 1] * forwardScale
                    end
                end
                if syntheticImag then
                    return { C.fromFlat(inShape, gxR, dtype) }
                end
                return { C.fromFlat(inShape, gxR, dtype), C.fromFlat(inShape, gxI, dtype) }
            end
        end
        pair.real = C.attachBackward(pair.real, parents, name, makeBackward(false))
        pair.imag = C.attachBackward(pair.imag, parents, name, makeBackward(true))
    end
    return pair
end

function FFT.fftn(input: ComplexInput, s: DimArg?, dims: DimArg?, norm: string?): ComplexTensor
    return ndImpl(input, dims, s, norm, false, "fft.fftn")
end
function FFT.ifftn(input: ComplexInput, s: DimArg?, dims: DimArg?, norm: string?): ComplexTensor
    return ndImpl(input, dims, s, norm, true, "fft.ifftn")
end
function FFT.fft2(input: ComplexInput, s: DimArg?, dim: DimArg?, norm: string?): ComplexTensor
    -- PyTorch fft2(input, s=None, dim=(-2,-1), norm=None)
    local _, _, _, shape = readPair(input, "fft.fft2")
    local dims = dim
    if dims == nil then
        dims = { #shape - 1, #shape }
    elseif type(dims) == "number" then
        dims = { dims }
    end
    return ndImpl(input, dims, s, norm, false, "fft.fft2")
end
function FFT.ifft2(input: ComplexInput, s: DimArg?, dim: DimArg?, norm: string?): ComplexTensor
    local _, _, _, shape = readPair(input, "fft.ifft2")
    local dims = dim
    if dims == nil then dims = { #shape - 1, #shape } elseif type(dims) == "number" then dims = { dims } end
    return ndImpl(input, dims, s, norm, true, "fft.ifft2")
end

function FFT.rfft(input: Tensor, n: number?, dim: number?, norm: string?, onesided: boolean?): ComplexTensor
    assert(not isComplex(input), "fft.rfft: input must be a real Tensor")
    C.check(input, "fft.rfft")
    local shape = table.clone(input.shape)
    local d = if dim ~= nil then C.dim(dim, #shape, "fft.rfft") else #shape
    local target = n or shape[d]
    local re = C.flatTable(input)
    local im = table.create(#re, 0)
    local r2, i2, shape2, total = transformMany(re, im, shape, { d }, target, false)
    local forwardScale = normFactor(total, false, norm)
    scaleArrays(r2, i2, forwardScale)
    local outLen = if onesided == false then target else target // 2 + 1
    local r3, i3, shape3 = cropAxis(r2, i2, shape2, d, outLen, 0)
    local pair = pairToTensors(r3, i3, shape3, floatDType(input))
    if C.Config.IsGradEnabled() and input.requires_grad then
        local srcShape = table.clone(shape)
        local outShape = table.clone(shape3)
        local dtype = floatDType(input)
        local inputNumel = input.numel
        local function makeBackward(useImag: boolean)
            return function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local fullNumel = C.prod(shape2)
                local fullR = table.create(fullNumel, 0)
                local fullI = table.create(fullNumel, 0)
                local gStrides = C.stridesOf(outShape)
                local fStrides = C.stridesOf(shape2)
                local outNumel = C.prod(outShape)
                for flat = 0, outNumel - 1 do
                    local rem = flat
                    local fFlat = 0
                    for dim = 1, #shape2 do
                        local c = rem // gStrides[dim]
                        rem -= c * gStrides[dim]
                        fFlat += c * fStrides[dim]
                    end
                    if useImag then fullI[fFlat + 1] = gv[flat + 1]
                    else fullR[fFlat + 1] = gv[flat + 1] end
                end
                local ir = transformMany(fullR, fullI, shape2, { d }, target, true)
                local gxVals = table.create(inputNumel, 0)
                local inStrides = C.stridesOf(shape2)
                local srcStrides = C.stridesOf(srcShape)
                for flat = 0, inputNumel - 1 do
                    local rem = flat
                    local fFlat = 0
                    local valid = true
                    for dim = 1, #srcShape do
                        local c = rem // srcStrides[dim]
                        rem -= c * srcStrides[dim]
                        if dim == d and c >= target then
                            valid = false
                            break
                        end
                        fFlat += c * inStrides[dim]
                    end
                    if valid then gxVals[flat + 1] = ir[fFlat + 1] * forwardScale end
                end
                return { C.fromFlat(srcShape, gxVals, dtype) }
            end
        end
        pair.real = C.attachBackward(pair.real, { input }, "rfft", makeBackward(false))
        pair.imag = C.attachBackward(pair.imag, { input }, "rfft", makeBackward(true))
    end
    return pair
end

local function expandHalfToFull(re: {number}, im: {number}, shape: {number}, dim: number, n: number): ({number}, {number}, {number})
    local m = shape[dim]
    assert(n >= 2 * (m - 1), "fft.irfft: n is too small for the half spectrum")
    local outShape = table.clone(shape)
    outShape[dim] = n
    local total = C.prod(outShape)
    local outR, outI = table.create(total, 0), table.create(total, 0)
    local strides = C.stridesOf(shape)
    local outStrides = C.stridesOf(outShape)
    local numel = C.prod(shape)
    local coords = table.create(#shape)
    for flat = 0, numel - 1 do
        local rem = flat
        for d = 1, #shape do
            local c = rem // strides[d]
            rem -= c * strides[d]
            coords[d] = c
        end
        if coords[dim] == 0 then
            local outStart = 0
            for d = 1, #shape do
                local c = coords[d]
                if d == dim then c = 0 end
                outStart += c * outStrides[d]
            end
            for k = 1, n do
                local idx = outStart + (k - 1) * outStrides[dim] + 1
                if k <= m then
                    outR[idx] = re[flat + (k - 1) * strides[dim] + 1]
                    outI[idx] = im[flat + (k - 1) * strides[dim] + 1]
                else
                    -- Hermitian mirror: X[k] = conj(X[n-k]) with 1-based k
                    local mirror = n - k + 2
                    if mirror >= 1 and mirror <= m then
                        outR[idx] = re[flat + (mirror - 1) * strides[dim] + 1]
                        outI[idx] = -im[flat + (mirror - 1) * strides[dim] + 1]
                    end
                end
            end
        end
    end
    return outR, outI, outShape
end

local function irfftImpl(input: ComplexInput, n: number?, dim: number?, norm: string?, name: string): Tensor
    local pair = input
    local syntheticImag = not isComplex(input)
    if syntheticImag then
        C.check(input, name)
        pair = { real = input, imag = C.fromFlat(input.shape, table.create(input.numel, 0), floatDType(input)) }
    end
    local srcRe, srcIm = pair.real, pair.imag
    assert(#srcRe.shape == #srcIm.shape, name .. ": real and imag shapes differ")
    local shape = table.clone(srcRe.shape)
    local d = if dim ~= nil then C.dim(dim, #shape, name) else #shape
    local target = n or (shape[d] - 1) * 2
    assert(target >= 1, name .. ": invalid output length")
    local fullR, fullI, fullShape = expandHalfToFull(C.flatTable(srcRe), C.flatTable(srcIm), shape, d, target)
    local r2, i2, shape2, total = transformMany(fullR, fullI, fullShape, { d }, target, true)
    local inverseScale = normFactor(total, true, norm)
    scaleArrays(r2, i2, inverseScale)
    local dtype = floatDType(srcRe)
    local out = C.fromFlat(shape2, r2, dtype)
    if C.Config.IsGradEnabled() and (srcRe.requires_grad or (not syntheticImag and srcIm.requires_grad)) then
        local inShape = table.clone(shape)
        local halfLen = shape[d]
        local parents = if syntheticImag then { srcRe } else { srcRe, srcIm }
        local function backward(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local zeros = table.create(#gv, 0)
            local fr, fi = transformMany(gv, zeros, shape2, { d }, target, false)
            local inNumel = C.prod(inShape)
            local gRe = table.create(inNumel, 0)
            local gIm = table.create(inNumel, 0)
            local inStrides = C.stridesOf(inShape)
            local yStrides = C.stridesOf(shape2)
            for flat = 0, inNumel - 1 do
                local rem = flat
                local yFlat = 0
                local a0 = 0
                for dim = 1, #inShape do
                    local c = rem // inStrides[dim]
                    rem -= c * inStrides[dim]
                    if dim == d then a0 = c end
                    yFlat += c * yStrides[dim]
                end
                local a1 = a0 + 1
                gRe[flat + 1] = fr[yFlat + 1] * inverseScale
                gIm[flat + 1] = fi[yFlat + 1] * inverseScale
                local k1 = target - a1 + 2
                if k1 > halfLen and k1 <= target then
                    local k0 = k1 - 1
                    local yMirror = yFlat + (k0 - a0) * yStrides[d]
                    gRe[flat + 1] += fr[yMirror + 1] * inverseScale
                    gIm[flat + 1] -= fi[yMirror + 1] * inverseScale
                end
            end
            if syntheticImag then
                return { C.fromFlat(inShape, gRe, dtype) }
            end
            return { C.fromFlat(inShape, gRe, dtype), C.fromFlat(inShape, gIm, dtype) }
        end
        C.attachBackward(out, parents, if syntheticImag then "irfft" else "irfft_complex", backward)
    end
    return out
end

function FFT.irfft(input: ComplexInput, n: number?, dim: number?, norm: string?): Tensor
    return irfftImpl(input, n, dim, norm, "fft.irfft")
end

function FFT.rfftn(input: Tensor, s: DimArg?, dims: DimArg?, norm: string?): ComplexTensor
    assert(not isComplex(input), "fft.rfftn: input must be a real Tensor")
    C.check(input, "fft.rfftn")
    local shape = table.clone(input.shape)
    local ds = normalizeDims(dims, #shape, "fft.rfftn")
    local sizes = s
    local re = C.flatTable(input)
    local im = table.create(#re, 0)
    local r2, i2, shape2, total = transformMany(re, im, shape, ds, sizes, false)
    local forwardScale = normFactor(total, false, norm)
    scaleArrays(r2, i2, forwardScale)
    local lastDim = ds[#ds]
    local outLen = shape2[lastDim] // 2 + 1
    local r3, i3, shape3 = cropAxis(r2, i2, shape2, lastDim, outLen, 0)
    local pair = pairToTensors(r3, i3, shape3, floatDType(input))
    if C.Config.IsGradEnabled() and input.requires_grad then
        local srcShape = table.clone(shape)
        local fullShape = table.clone(shape2)
        local outShape = table.clone(shape3)
        local dtype = floatDType(input)
        local inputNumel = input.numel
        local transformed = table.create(#shape, false)
        for _, d in ipairs(ds) do transformed[d] = true end
        local function makeBackward(useImag: boolean)
            return function(_self: Tensor, grad: Tensor): {Tensor?}
                local gv = C.flatTable(grad)
                local fullNumel = C.prod(fullShape)
                local fullR = table.create(fullNumel, 0)
                local fullI = table.create(fullNumel, 0)
                local gStrides = C.stridesOf(outShape)
                local fStrides = C.stridesOf(fullShape)
                local outNumel = C.prod(outShape)
                for flat = 0, outNumel - 1 do
                    local rem = flat
                    local fFlat = 0
                    for dim = 1, #fullShape do
                        local c = rem // gStrides[dim]
                        rem -= c * gStrides[dim]
                        fFlat += c * fStrides[dim]
                    end
                    if useImag then fullI[fFlat + 1] = gv[flat + 1]
                    else fullR[fFlat + 1] = gv[flat + 1] end
                end
                local ir, _ii = transformMany(fullR, fullI, fullShape, ds, nil, true)
                local gxVals = table.create(inputNumel, 0)
                local inStrides = C.stridesOf(fullShape)
                local srcStrides = C.stridesOf(srcShape)
                for flat = 0, inputNumel - 1 do
                    local rem = flat
                    local fFlat = 0
                    local valid = true
                    for dim = 1, #srcShape do
                        local c = rem // srcStrides[dim]
                        rem -= c * srcStrides[dim]
                        if transformed[dim] and c >= fullShape[dim] then
                            valid = false
                            break
                        end
                        fFlat += c * inStrides[dim]
                    end
                    if valid then gxVals[flat + 1] = ir[fFlat + 1] * forwardScale end
                end
                return { C.fromFlat(srcShape, gxVals, dtype) }
            end
        end
        pair.real = C.attachBackward(pair.real, { input }, "rfftn", makeBackward(false))
        pair.imag = C.attachBackward(pair.imag, { input }, "rfftn", makeBackward(true))
    end
    return pair
end

function FFT.rfft2(input: Tensor, s: DimArg?, dim: DimArg?, norm: string?): ComplexTensor
    local _, _, _, shape = readPair(input, "fft.rfft2")
    local dims = dim
    if dims == nil then dims = { #shape - 1, #shape } elseif type(dims) == "number" then dims = { dims } end
    return FFT.rfftn(input, s, dims, norm)
end

function FFT.irfft2(input: ComplexInput, s: DimArg?, dim: DimArg?, norm: string?): Tensor
    local shape = if isComplex(input) then input.real.shape else input.shape
    local dims = dim
    if dims == nil then dims = { #shape - 1, #shape } elseif type(dims) == "number" then dims = { dims } end
    return FFT.irfftn(input, s, dims, norm)
end

function FFT.irfftn(input: ComplexInput, s: DimArg?, dims: DimArg?, norm: string?): Tensor
    local pair = input
    local syntheticImag = not isComplex(input)
    if syntheticImag then
        C.check(input, "fft.irfftn")
        pair = { real = input, imag = C.fromFlat(input.shape, table.create(input.numel, 0), floatDType(input)) }
    end
    local srcRe, srcIm = pair.real, pair.imag
    local shape = table.clone(srcRe.shape)
    local ds = normalizeDims(dims, #shape, "fft.irfftn")
    local lastDim = ds[#ds]
    local nLast = nil
    if type(s) == "table" then nLast = s[#ds] end
    if nLast == nil then nLast = (shape[lastDim] - 1) * 2 end
    local fullR, fullI, fullShape = expandHalfToFull(C.flatTable(srcRe), C.flatTable(srcIm), shape, lastDim, nLast)
    local sizes = if type(s) == "table" then s else nil
    local r2, i2, shape2, total = transformMany(fullR, fullI, fullShape, ds, sizes, true)
    local inverseScale = normFactor(total, true, norm)
    scaleArrays(r2, i2, inverseScale)
    local dtype = floatDType(srcRe)
    local out = C.fromFlat(shape2, r2, dtype)
    if C.Config.IsGradEnabled() and (srcRe.requires_grad or (not syntheticImag and srcIm.requires_grad)) then
        local inShape = table.clone(shape)
        local halfLen = shape[lastDim]
        local parents = if syntheticImag then { srcRe } else { srcRe, srcIm }
        local transformed = table.create(#shape, false)
        for _, d in ipairs(ds) do transformed[d] = true end
        local function backward(_self: Tensor, grad: Tensor): {Tensor?}
            local gv = C.flatTable(grad)
            local zeros = table.create(#gv, 0)
            local fr, fi = transformMany(gv, zeros, shape2, ds, nil, false)
            local inNumel = C.prod(inShape)
            local gRe = table.create(inNumel, 0)
            local gIm = table.create(inNumel, 0)
            local inStrides = C.stridesOf(inShape)
            local yStrides = C.stridesOf(shape2)
            for flat = 0, inNumel - 1 do
                local rem = flat
                local yFlat = 0
                local a0 = 0
                local valid = true
                for dim = 1, #inShape do
                    local c = rem // inStrides[dim]
                    rem -= c * inStrides[dim]
                    if dim == lastDim then a0 = c
                    elseif transformed[dim] and c >= shape2[dim] then valid = false; break end
                    yFlat += c * yStrides[dim]
                end
                if valid and a0 < shape2[lastDim] then
                    gRe[flat + 1] = fr[yFlat + 1] * inverseScale
                    gIm[flat + 1] = fi[yFlat + 1] * inverseScale
                    local a1 = a0 + 1
                    local k1 = shape2[lastDim] - a1 + 2
                    if k1 > halfLen and k1 <= shape2[lastDim] then
                        local k0 = k1 - 1
                        local yMirror = yFlat + (k0 - a0) * yStrides[lastDim]
                        gRe[flat + 1] += fr[yMirror + 1] * inverseScale
                        gIm[flat + 1] -= fi[yMirror + 1] * inverseScale
                    end
                end
            end
            if syntheticImag then
                return { C.fromFlat(inShape, gRe, dtype) }
            end
            return { C.fromFlat(inShape, gRe, dtype), C.fromFlat(inShape, gIm, dtype) }
        end
        C.attachBackward(out, parents, if syntheticImag then "irfftn" else "irfftn_complex", backward)
    end
    return out
end

function FFT.hfft(input: ComplexInput, n: number?, dim: number?, norm: string?): Tensor
    -- FFT of a Hermitian-symmetric spectrum gives a real signal.
    local pair = input
    if not isComplex(pair) then
        C.check(input, "fft.hfft")
        pair = { real = input, imag = C.fromFlat(input.shape, table.create(input.numel, 0), floatDType(input)) }
    end
    local conj = { real = pair.real, imag = pair.imag:neg() }
    return irfftImpl(conj, n, dim, norm, "fft.hfft")
end
function FFT.ihfft(input: ComplexInput, n: number?, dim: number?, norm: string?): ComplexTensor
    assert(not isComplex(input), "fft.ihfft: input must be a real Tensor")
    local r = FFT.rfft(input, n, dim, norm, true)
    return { real = r.real, imag = r.imag:neg() }
end

function FFT.ihfftn(input: ComplexInput, s: DimArg?, dims: DimArg?, norm: string?): ComplexTensor
    assert(not isComplex(input), "fft.ihfftn: input must be a real Tensor")
    C.check(input, "fft.ihfftn")
    local r = FFT.rfftn(input, s, dims, norm)
    return { real = r.real, imag = r.imag:neg() }
end

function FFT.ihfft2(input: ComplexInput, s: DimArg?, dim: DimArg?, norm: string?): ComplexTensor
    assert(not isComplex(input), "fft.ihfft2: input must be a real Tensor")
    C.check(input, "fft.ihfft2")
    local shape = input.shape
    local ds = dim
    if ds == nil then ds = { #shape - 1, #shape } elseif type(ds) == "number" then ds = { ds } end
    return FFT.ihfftn(input, s, ds, norm)
end

function FFT.hfftn(input: ComplexInput, s: DimArg?, dims: DimArg?, norm: string?): Tensor
    local pair = input
    if not isComplex(pair) then
        C.check(input, "fft.hfftn")
        pair = { real = input, imag = C.fromFlat(input.shape, table.create(input.numel, 0), floatDType(input)) }
    end
    local conj = { real = pair.real, imag = pair.imag:neg() }
    return FFT.irfftn(conj, s, dims, norm)
end

function FFT.hfft2(input: ComplexInput, s: DimArg?, dim: DimArg?, norm: string?): Tensor
    local shape = if isComplex(input) then input.real.shape else input.shape
    local dims = dim
    if dims == nil then dims = { #shape - 1, #shape } elseif type(dims) == "number" then dims = { dims } end
    return FFT.hfftn(input, s, dims, norm)
end

local function shiftImpl(input: ComplexInput, dim: DimArg?, inverseShift: boolean, name: string): Tensor | ComplexTensor
    local function shiftFlat(vals: {number}, shape: {number}, inv: boolean): ({number}, {number})
        local total = C.prod(shape)
        local out = table.create(total, 0)
        local dims = normalizeDims(dim, #shape, name)
        local shift = {}
        for i = 1, #shape do shift[i] = 0 end
        for _, d in ipairs(dims) do
            local n = shape[d]
            shift[d] = if inv then (n + 1) // 2 else n // 2
        end
        local st = C.stridesOf(shape)
        local coords = table.create(#shape)
        for flat = 0, total - 1 do
            local rem = flat
            for d = 1, #shape do
                local c = rem // st[d]
                rem -= c * st[d]
                coords[d] = c
            end
            local srcCoords = table.create(#shape)
            local srcFlat = 0
            for d = 1, #shape do
                local sc = ((coords[d] - shift[d]) % shape[d] + shape[d]) % shape[d]
                srcCoords[d] = sc + 1
                srcFlat += sc * st[d]
            end
            out[flat + 1] = vals[srcFlat + 1]
        end
        return out, shape
    end
    if isComplex(input) then
        local shape = table.clone(input.real.shape)
        local r, _ = shiftFlat(C.flatTable(input.real), shape, inverseShift)
        local i, _ = shiftFlat(C.flatTable(input.imag), shape, inverseShift)
        local out = pairToTensors(r, i, shape, floatDType(input.real))
        if C.Config.IsGradEnabled() then
            local function makeBackward(src: Tensor)
                local dt = floatDType(src)
                return function(_self: Tensor, grad: Tensor): {Tensor?}
                    local g, _ = shiftFlat(C.flatTable(grad), shape, not inverseShift)
                    return { C.fromFlat(shape, g, dt) }
                end
            end
            if input.real.requires_grad then C.attachBackward(out.real, { input.real }, name, makeBackward(input.real)) end
            if input.imag.requires_grad then C.attachBackward(out.imag, { input.imag }, name, makeBackward(input.imag)) end
        end
        return out
    end
    C.check(input, name)
    local shape = table.clone(input.shape)
    local r, _ = shiftFlat(C.flatTable(input), shape, inverseShift)
    local out = C.fromFlat(shape, r, input.dtype)
    if C.Config.IsGradEnabled() and input.requires_grad then
        local dt = input.dtype
        C.attachBackward(out, { input }, name, function(_self: Tensor, grad: Tensor): {Tensor?}
            local g, _ = shiftFlat(C.flatTable(grad), shape, not inverseShift)
            return { C.fromFlat(shape, g, dt) }
        end)
    end
    return out
end

function FFT.fftshift(input: ComplexInput, dim: DimArg?): Tensor | ComplexTensor return shiftImpl(input, dim, false, "fft.fftshift") end
function FFT.ifftshift(input: ComplexInput, dim: DimArg?): Tensor | ComplexTensor return shiftImpl(input, dim, true, "fft.ifftshift") end

function FFT.fftfreq(n: number, d: number?, dtype: DTypeSpec?): Tensor
    assert(n >= 1 and n % 1 == 0, "fft.fftfreq: n must be a positive integer")
    local step = d or 1
    assert(step ~= 0, "fft.fftfreq: d must be non-zero")
    local vals = table.create(n)
    local half = (n + 1) // 2
    for k = 0, n - 1 do
        if k < half then vals[k + 1] = k / (n * step) else vals[k + 1] = (k - n) / (n * step) end
    end
    return C.fromFlat({ n }, vals, dtype or C.Enums.DType.Float32)
end

function FFT.rfftfreq(n: number, d: number?, dtype: DTypeSpec?): Tensor
    assert(n >= 1 and n % 1 == 0, "fft.rfftfreq: n must be a positive integer")
    local step = d or 1
    assert(step ~= 0, "fft.rfftfreq: d must be non-zero")
    local m = n // 2 + 1
    local vals = table.create(m)
    for k = 0, m - 1 do vals[k + 1] = k / (n * step) end
    return C.fromFlat({ m }, vals, dtype or C.Enums.DType.Float32)
end

return FFT
