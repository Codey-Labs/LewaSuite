--!strict
-- LewaTorch.NN.FunctionalInterp
-- Spatial resampling, grid sampling and layout helpers merged into NN.Functional.
local Types = require(script.Parent.Parent.Types)
local ExtraCommon = require(script.Parent.Parent.ExtraCommon)
type Tensor = Types.Tensor
type DType = Types.DType
export type NumberOrTable = number | {number}
local Enums = Types.Enums
local M = {}

local function floatingDtype(dt: DType): DType
    local Desc = require(script.Parent.Parent.Core.DType.Descriptor)
    if Desc.IsFloating(dt) then return dt end
    return Enums.DType.Float32
end

local function stridesOf(shape: {number}): {number}
    local st = table.create(#shape)
    local s = 1
    for d = #shape, 1, -1 do
        st[d] = s
        s *= shape[d]
    end
    return st
end

local function prodOf(shape: {number}, from: number?, to: number?): number
    local p = 1
    local a = from or 1
    local b = to or #shape
    for i = a, b do p *= shape[i] end
    return p
end

local function linearTaps(dst: number, inSize: number, outSize: number, alignCorners: boolean): ({number}, {number})
    local s
    if alignCorners then
        s = if outSize <= 1 then 0 else dst * (inSize - 1) / (outSize - 1)
    else
        s = (dst + 0.5) * inSize / outSize - 0.5
    end
    s = math.max(0, math.min(inSize - 1, s))
    local i0 = math.floor(s)
    local f = s - i0
    local i1 = math.min(i0 + 1, inSize - 1)
    if i0 == i1 then return { i0 + 1 }, { 1 } end
    return { i0 + 1, i1 + 1 }, { 1 - f, f }
end

local function cubicKernel(x: number): number
    local ax = math.abs(x)
    if ax <= 1 then return (1.5 * ax - 2.5) * ax * ax + 1 end
    if ax < 2 then return ((-0.5 * ax + 2.5) * ax - 4) * ax + 2 end
    return 0
end

local function cubicTaps(dst: number, inSize: number, outSize: number, alignCorners: boolean): ({number}, {number})
    local s
    if alignCorners then
        s = if outSize <= 1 then 0 else dst * (inSize - 1) / (outSize - 1)
    else
        s = (dst + 0.5) * inSize / outSize - 0.5
    end
    local base = math.floor(s)
    local idx = {}
    local ws = {}
    local sum = 0
    for j = -1, 2 do
        local p = base + j
        local pc = math.max(0, math.min(inSize - 1, p))
        local w = cubicKernel(s - p)
        idx[#idx + 1] = pc + 1
        ws[#ws + 1] = w
        sum += w
    end
    if sum ~= 0 then
        for i = 1, #ws do ws[i] /= sum end
    end
    return idx, ws
end

local function makeTaps(dst: number, inSize: number, outSize: number, mode: string, alignCorners: boolean): ({number}, {number})
    if mode == "nearest" then
        local s = math.min(inSize - 1, math.max(0, math.floor(dst * inSize / outSize)))
        return { s + 1 }, { 1 }
    elseif mode == "linear" then
        return linearTaps(dst, inSize, outSize, alignCorners)
    elseif mode == "cubic" then
        return cubicTaps(dst, inSize, outSize, alignCorners)
    end
    error("interpolate: unsupported resampling mode " .. tostring(mode))
end

local function resampleND(input: Tensor, outSpatial: {number}, tapMode: string, alignCorners: boolean): Tensor
    local shape = input.shape
    local ndim = #shape
    local K = ndim - 2
    local N, C = shape[1], shape[2]
    local inSpatial = table.create(K)
    for d = 1, K do inSpatial[d] = shape[d + 2] end
    local inSt = stridesOf(shape)
    local outShape = { N, C }
    for d = 1, K do outShape[d + 2] = outSpatial[d] end
    local outSt = stridesOf(outShape)
    local src = input:to_table()
    local vals = table.create(prodOf(outShape), 0)
    local taps = {}
    for d = 1, K do
        local list = table.create(outSpatial[d])
        for o = 0, outSpatial[d] - 1 do
            list[o + 1] = { makeTaps(o, inSpatial[d], outSpatial[d], tapMode, alignCorners) }
        end
        taps[d] = list
    end
    local outCoord = table.create(K, 1)
    local function rec(d: number, outOff: number, srcOff: number, weight: number)
        if d > K then
            if weight ~= 0 then vals[outOff + 1] += weight * src[srcOff + 1] end
            return
        end
        local pairT = taps[d][outCoord[d]]
        local tIdx, tW = pairT[1], pairT[2]
        -- outOff already holds the full spatial output offset (built in the
        -- per-output loop below); only the input offset changes per tap.
        local iStride = inSt[d + 2]
        for t = 1, #tIdx do
            rec(d + 1, outOff, srcOff + (tIdx[t] - 1) * iStride, weight * tW[t])
        end
    end
    local spatialOut = prodOf(outSpatial)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            local baseOut = n * outSt[1] + c * outSt[2]
            local baseSrc = n * inSt[1] + c * inSt[2]
            if K == 0 then
                vals[baseOut + 1] = src[baseSrc + 1]
            else
                for s = 0, spatialOut - 1 do
                    local rem = s
                    local outOff = 0
                    for d = K, 1, -1 do
                        local sz = outSpatial[d]
                        local o = rem % sz
                        rem = math.floor(rem / sz)
                        outCoord[d] = o + 1
                        outOff += o * outSt[d + 2]
                    end
                    rec(1, baseOut + outOff, baseSrc, 1)
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(input.dtype))
end

function M.interpolate(input: Tensor, size: NumberOrTable?, scale_factor: NumberOrTable?, mode: string?, align_corners: boolean?, recompute_scale_factor: boolean?, antialias: boolean?): Tensor
    local x = ExtraCommon.check(input, "interpolate")
    local shape = x.shape
    local ndim = #shape
    assert(ndim == 3 or ndim == 4 or ndim == 5, "interpolate: expected 3-D, 4-D or 5-D input, got ndim " .. tostring(ndim))
    local K = ndim - 2
    local inSpatial = table.create(K)
    for d = 1, K do inSpatial[d] = shape[d + 2] end
    local outSpatial = {}
    if size ~= nil then
        local sz = if type(size) == "number" then { size } else size
        assert(type(sz) == "table" and #sz == K, "interpolate: size must have " .. K .. " entries")
        for d = 1, K do
            assert(type(sz[d]) == "number" and sz[d] >= 1 and sz[d] % 1 == 0, "interpolate: size entries must be positive integers")
            outSpatial[d] = sz[d]
        end
    elseif scale_factor ~= nil then
        local sf = if type(scale_factor) == "number" then table.create(K, scale_factor) else scale_factor
        assert(type(sf) == "table" and #sf == K, "interpolate: scale_factor must have " .. K .. " entries")
        for d = 1, K do
            assert(type(sf[d]) == "number" and sf[d] > 0, "interpolate: scale_factor entries must be positive")
            outSpatial[d] = math.max(1, math.floor(inSpatial[d] * sf[d]))
        end
    else
        error("interpolate: either size or scale_factor must be given")
    end
    local m = mode or "nearest"
    local tapMode
    if m == "nearest" then
        tapMode = "nearest"
    elseif m == "linear" then
        assert(K == 1, "interpolate: mode 'linear' expects a 3-D input")
        tapMode = "linear"
    elseif m == "bilinear" then
        assert(K == 2, "interpolate: mode 'bilinear' expects a 4-D input")
        tapMode = "linear"
    elseif m == "bicubic" then
        assert(K == 2, "interpolate: mode 'bicubic' expects a 4-D input")
        tapMode = "cubic"
    elseif m == "trilinear" then
        assert(K == 3, "interpolate: mode 'trilinear' expects a 5-D input")
        tapMode = "linear"
    else
        error("interpolate: unsupported mode '" .. tostring(m) .. "'")
    end
    if antialias == true then
        error("interpolate: antialias=True is not implemented")
    end
    return resampleND(x, outSpatial, tapMode, align_corners == true)
end

local function outputSizeTable(outputSize: NumberOrTable, K: number, name: string): {number}
    if type(outputSize) == "number" then return { outputSize } end
    assert(type(outputSize) == "table" and #outputSize == K, name .. ": output_size must be a number or a table of " .. K .. " entries")
    return outputSize
end

function M.upsample_nearest1d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 1, "upsample_nearest1d"), nil, "nearest") end
    return M.interpolate(input, nil, scales, "nearest")
end
function M.upsample_nearest2d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 2, "upsample_nearest2d"), nil, "nearest") end
    return M.interpolate(input, nil, scales, "nearest")
end
function M.upsample_nearest3d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 3, "upsample_nearest3d"), nil, "nearest") end
    return M.interpolate(input, nil, scales, "nearest")
end
function M.upsample_linear1d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 1, "upsample_linear1d"), nil, "linear", align_corners) end
    return M.interpolate(input, nil, scales, "linear", align_corners)
end
function M.upsample_bilinear2d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 2, "upsample_bilinear2d"), nil, "bilinear", align_corners) end
    return M.interpolate(input, nil, scales, "bilinear", align_corners)
end
function M.upsample_trilinear3d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?): Tensor
    if output_size ~= nil then return M.interpolate(input, outputSizeTable(output_size, 3, "upsample_trilinear3d"), nil, "trilinear", align_corners) end
    return M.interpolate(input, nil, scales, "trilinear", align_corners)
end

function M.grid_sample(input: Tensor, grid: Tensor, mode: string?, padding_mode: string?, align_corners: boolean?): Tensor
    local x = ExtraCommon.check(input, "grid_sample")
    local g = ExtraCommon.check(grid, "grid_sample")
    assert(x.ndim == 4, "grid_sample: only 4-D input [N,C,H,W] is supported")
    assert(g.ndim == 4 and g.shape[4] == 2, "grid_sample: grid must be [N,Hout,Wout,2]")
    local N, C, H, W = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    assert(g.shape[1] == N, "grid_sample: batch size of grid must match input")
    local Hout, Wout = g.shape[2], g.shape[3]
    local m = mode or "bilinear"
    assert(m == "bilinear" or m == "nearest", "grid_sample: mode must be 'bilinear' or 'nearest'")
    local pm = padding_mode or "zeros"
    assert(pm == "zeros" or pm == "border" or pm == "reflection", "grid_sample: padding_mode must be zeros, border or reflection")
    local alignCorners = align_corners == true
    local src = x:to_table()
    local gv = g:to_table()
    local outShape = { N, C, Hout, Wout }
    local outVals = table.create(N * C * Hout * Wout, 0)
    local function mapCoord(v: number, size: number): number
        if alignCorners then return (v + 1) * (size - 1) / 2 end
        return ((v + 1) * size - 1) / 2
    end
    local function reflect(c: number, size: number): number
        if size <= 1 then return 0 end
        local high = size - 1
        local period = 2 * high
        local t = c % period
        if t > high then t = period - t end
        return t
    end
    local function sample(n: number, c: number, iy: number, ix: number, pidx: number): number
        local val
        if pm == "border" then
            local cy = math.max(0, math.min(H - 1, iy))
            local cx = math.max(0, math.min(W - 1, ix))
            val = src[((n * C + c) * H + cy) * W + cx + 1]
        elseif pm == "reflection" then
            local cy = reflect(iy, H)
            local cx = reflect(ix, W)
            val = src[((n * C + c) * H + cy) * W + cx + 1]
        else
            if iy < 0 or iy >= H or ix < 0 or ix >= W then return 0 end
            val = src[((n * C + c) * H + iy) * W + ix + 1]
        end
        return val * pidx
    end
    for n = 0, N - 1 do
        for oh = 0, Hout - 1 do
            for ow = 0, Wout - 1 do
                local gi = ((n * Hout + oh) * Wout + ow) * 2
                local gx = gv[gi + 1]
                local gy = gv[gi + 2]
                local ix = mapCoord(gx, W)
                local iy = mapCoord(gy, H)
                for c = 0, C - 1 do
                    local value = 0
                    if m == "nearest" then
                        local sx = math.floor(ix + 0.5)
                        local sy = math.floor(iy + 0.5)
                        value = sample(n, c, sy, sx, 1)
                    else
                        local x0 = math.floor(ix)
                        local y0 = math.floor(iy)
                        local fx = ix - x0
                        local fy = iy - y0
                        value = sample(n, c, y0, x0, (1 - fx) * (1 - fy))
                            + sample(n, c, y0, x0 + 1, fx * (1 - fy))
                            + sample(n, c, y0 + 1, x0, (1 - fx) * fy)
                            + sample(n, c, y0 + 1, x0 + 1, fx * fy)
                    end
                    local oi = ((n * C + c) * Hout + oh) * Wout + ow
                    outVals[oi + 1] = value
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, outVals, floatingDtype(x.dtype))
end

function M.affine_grid(theta: Tensor, size: {number}, align_corners: boolean?): Tensor
    local th = ExtraCommon.check(theta, "affine_grid")
    assert(th.ndim == 3 and th.shape[2] == 2 and th.shape[3] == 3, "affine_grid: theta must be [N,2,3]")
    assert(type(size) == "table" and #size == 4, "affine_grid: size must be {N,C,H,W}")
    local N = size[1]
    local H, W = size[3], size[4]
    assert(th.shape[1] == N, "affine_grid: theta batch must match size[1]")
    local alignCorners = align_corners == true
    local tv = th:to_table()
    local outShape = { N, H, W, 2 }
    local vals = table.create(N * H * W * 2, 0)
    for n = 0, N - 1 do
        local base = n * 6
        local t00, t01, t02 = tv[base + 1], tv[base + 2], tv[base + 3]
        local t10, t11, t12 = tv[base + 4], tv[base + 5], tv[base + 6]
        for h = 0, H - 1 do
            local y
            if alignCorners then y = if H <= 1 then 0 else -1 + 2 * h / (H - 1)
            else y = (2 * h + 1 - H) / H end
            for w = 0, W - 1 do
                local x
                if alignCorners then x = if W <= 1 then 0 else -1 + 2 * w / (W - 1)
                else x = (2 * w + 1 - W) / W end
                local oi = ((n * H + h) * W + w) * 2
                vals[oi + 1] = t00 * x + t01 * y + t02
                vals[oi + 2] = t10 * x + t11 * y + t12
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(th.dtype))
end

local function pairArg(v: NumberOrTable, name: string): {number}
    if type(v) == "number" then return { v, v } end
    if type(v) == "table" then
        if #v == 1 then return { v[1], v[1] } end
        assert(#v == 2, name .. ": expected a number or a table of 2")
        return v
    end
    error(name .. ": expected a number or a table")
end

function M.pixel_shuffle(input: Tensor, upscale_factor: number): Tensor
    local x = ExtraCommon.check(input, "pixel_shuffle")
    local r = upscale_factor
    assert(type(r) == "number" and r >= 1 and r % 1 == 0, "pixel_shuffle: upscale_factor must be a positive integer")
    assert(x.ndim == 4, "pixel_shuffle: expected 4-D input")
    local N, Cin, H, W = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    local rr = r * r
    assert(Cin % rr == 0, "pixel_shuffle: channels must be divisible by r^2")
    local C = math.floor(Cin / rr)
    local src = x:to_table()
    local outShape = { N, C, H * r, W * r }
    local vals = table.create(N * C * H * r * W * r, 0)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            for h = 0, H - 1 do
                for w = 0, W - 1 do
                    for i = 0, r - 1 do
                        for j = 0, r - 1 do
                            local oh = h * r + i
                            local ow = w * r + j
                            local ch = c * rr + i * r + j
                            vals[(((n * C + c) * (H * r) + oh) * (W * r) + ow) + 1] = src[((n * Cin + ch) * H + h) * W + w + 1]
                        end
                    end
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

function M.pixel_unshuffle(input: Tensor, downscale_factor: number): Tensor
    local x = ExtraCommon.check(input, "pixel_unshuffle")
    local r = downscale_factor
    assert(type(r) == "number" and r >= 1 and r % 1 == 0, "pixel_unshuffle: downscale_factor must be a positive integer")
    assert(x.ndim == 4, "pixel_unshuffle: expected 4-D input")
    local N, C, Hout, Wout = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    assert(Hout % r == 0 and Wout % r == 0, "pixel_unshuffle: spatial sizes must be divisible by r")
    local H = math.floor(Hout / r)
    local W = math.floor(Wout / r)
    local rr = r * r
    local src = x:to_table()
    local outShape = { N, C * rr, H, W }
    local vals = table.create(N * C * rr * H * W, 0)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            for oh = 0, Hout - 1 do
                local h = math.floor(oh / r)
                local i = oh % r
                for ow = 0, Wout - 1 do
                    local w = math.floor(ow / r)
                    local j = ow % r
                    local ch = c * rr + i * r + j
                    vals[((n * (C * rr) + ch) * H + h) * W + w + 1] = src[((n * C + c) * Hout + oh) * Wout + ow + 1]
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

function M.unfold(input: Tensor, kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?): Tensor
    local x = ExtraCommon.check(input, "unfold")
    assert(x.ndim == 4, "unfold: expected 4-D input [N,C,H,W]")
    local N, C, H, W = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    local k = pairArg(kernel_size, "unfold kernel_size")
    local d = if dilation == nil then { 1, 1 } else pairArg(dilation, "unfold dilation")
    local p = if padding == nil then { 0, 0 } else pairArg(padding, "unfold padding")
    local s = if stride == nil then { 1, 1 } else pairArg(stride, "unfold stride")
    for i = 1, 2 do
        assert(k[i] >= 1 and k[i] % 1 == 0, "unfold: kernel_size must be positive integers")
        assert(d[i] >= 1 and d[i] % 1 == 0, "unfold: dilation must be positive integers")
        assert(s[i] >= 1 and s[i] % 1 == 0, "unfold: stride must be positive integers")
        assert(p[i] >= 0, "unfold: padding must be non-negative")
    end
    local outH = math.floor((H + 2 * p[1] - d[1] * (k[1] - 1) - 1) / s[1]) + 1
    local outW = math.floor((W + 2 * p[2] - d[2] * (k[2] - 1) - 1) / s[2]) + 1
    assert(outH >= 1 and outW >= 1, "unfold: calculated output size is non-positive")
    local L = outH * outW
    local kk = k[1] * k[2]
    local src = x:to_table()
    local outShape = { N, C * kk, L }
    local vals = table.create(N * C * kk * L, 0)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            for ki = 0, k[1] - 1 do
                for kj = 0, k[2] - 1 do
                    local row = (c * k[1] + ki) * k[2] + kj
                    for oh = 0, outH - 1 do
                        local ih = oh * s[1] - p[1] + ki * d[1]
                        for ow = 0, outW - 1 do
                            local iw = ow * s[2] - p[2] + kj * d[2]
                            if ih >= 0 and ih < H and iw >= 0 and iw < W then
                                local l = oh * outW + ow
                                local oi = (n * (C * kk) + row) * L + l
                                vals[oi + 1] = src[((n * C + c) * H + ih) * W + iw + 1]
                            end
                        end
                    end
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

function M.fold(input: Tensor, output_size: NumberOrTable, kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?): Tensor
    local x = ExtraCommon.check(input, "fold")
    assert(x.ndim == 3, "fold: expected 3-D input [N, C*kh*kw, L]")
    local o = pairArg(output_size, "fold output_size")
    local k = pairArg(kernel_size, "fold kernel_size")
    local d = if dilation == nil then { 1, 1 } else pairArg(dilation, "fold dilation")
    local p = if padding == nil then { 0, 0 } else pairArg(padding, "fold padding")
    local s = if stride == nil then { 1, 1 } else pairArg(stride, "fold stride")
    local outH, outW = o[1], o[2]
    assert(outH >= 1 and outW >= 1 and outH % 1 == 0 and outW % 1 == 0, "fold: output_size must be positive integers")
    local outHChk = math.floor((outH + 2 * p[1] - d[1] * (k[1] - 1) - 1) / s[1]) + 1
    local outWChk = math.floor((outW + 2 * p[2] - d[2] * (k[2] - 1) - 1) / s[2]) + 1
    local N, Ck, L = x.shape[1], x.shape[2], x.shape[3]
    local kk = k[1] * k[2]
    assert(Ck % kk == 0, "fold: channels must be C * kernel_size product")
    local C = math.floor(Ck / kk)
    assert(L == outHChk * outWChk, "fold: L does not match output_size, kernel_size, dilation, padding and stride")
    local src = x:to_table()
    local outShape = { N, C, outH, outW }
    local vals = table.create(N * C * outH * outW, 0)
    for n = 0, N - 1 do
        for c = 0, C - 1 do
            for ki = 0, k[1] - 1 do
                for kj = 0, k[2] - 1 do
                    local row = (c * k[1] + ki) * k[2] + kj
                    for oh = 0, outHChk - 1 do
                        local ih = oh * s[1] - d[1] * ki + p[1]
                        for ow = 0, outWChk - 1 do
                            local iw = ow * s[2] - d[2] * kj + p[2]
                            if ih >= 0 and ih < outH and iw >= 0 and iw < outW then
                                local l = oh * outWChk + ow
                                local srcI = (n * Ck + row) * L + l
                                local dstI = ((n * C + c) * outH + ih) * outW + iw
                                vals[dstI + 1] += src[srcI + 1]
                            end
                        end
                    end
                end
            end
        end
    end
    return ExtraCommon.fromFlat(outShape, vals, floatingDtype(x.dtype))
end

return M
