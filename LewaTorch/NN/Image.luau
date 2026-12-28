--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Image  resampling for [N, C, H, W] (Conv2d's layout)
--
-- interpolate(input, {H_out, W_out}, mode, {align_corners}) with mode
-- "nearest", "bilinear", "area" or "bicubic". align_corners defaults to FALSE:
-- with it false, source coordinates are (dst + 0.5) * (Din/Dout) - 0.5 clamped to
-- [0, Din-1]; with it true they are dst * (Din-1)/(Dout-1) and the corners map
-- exactly. Nearest uses floor(dst * Din/Dout) when false and round() when true.
-- "area" (task 207) uses adaptive average-pooling windows: start=floor(i*Din/Dout),
-- end=ceil((i+1)*Din/Dout), so a 4x4 -> 2x2 resize is exactly avg_pool2d(2).
-- "bicubic" (task 207) uses keys cubic convolution with a = -0.5 (exact for
-- quadratics in the interior), 4 clamped taps per axis, edge samples clamped.
-- Both modes attach a manual autograd node (task 205/207): nearest/bilinear/area
-- scatter the incoming gradient; bicubic scatters grad * wy * wx over the 4x4 taps.
-- Task 206: forward reads the whole input once through Store.readFlatInto (span reads),
-- caches source rows per output row, and writes the result with one Store.storeFlat.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local Store = require(script.Parent.Parent.Kernels.Store)

local Image = {}

local function srcCoord(dst: number, din: number, dout: number, align: boolean, isNearest: boolean): number
	if dout == 1 then return 0 end
	if align then
		local r = dst * (din - 1) / (dout - 1)
		if isNearest then return math.floor(r + 0.5) end
		return r
	end
	local scale = din / dout
	if isNearest then return math.floor(dst * scale) end
	return (dst + 0.5) * scale - 0.5
end

local function nearestIndex(dst: number, din: number, dout: number, align: boolean): number
	local s = srcCoord(dst, din, dout, align, true)
	if s < 0 then s = 0 elseif s > din - 1 then s = din - 1 end
	return s
end

-- Returns 0-based y0, y1 and weight wy, with the same boundary clamping as the
-- original inline code (out-of-range rows collapse to the edge with weight 0).
local function bilinearCoords(dst: number, din: number, dout: number, align: boolean): (number, number, number)
	local s = srcCoord(dst, din, dout, align, false)
	local i0 = math.floor(s)
	local w = s - i0
	if i0 < 0 then
		return 0, 0, 0
	elseif i0 >= din - 1 then
		return din - 1, din - 1, 0
	end
	return i0, i0 + 1, w
end

local function areaRange(dst: number, din: number, dout: number): (number, number)
	return math.floor((dst * din) / dout), math.ceil(((dst + 1) * din) / dout)
end

-- Keys cubic convolution with a = -0.5 (exact for quadratics in the interior).
local function cubicWeight(x: number): number
	local a = -0.5
	local ax = math.abs(x)
	if ax <= 1 then
		return (a + 2) * ax * ax * ax - (a + 3) * ax * ax + 1
	elseif ax < 2 then
		return a * ax * ax * ax - 5 * a * ax * ax + 8 * a * ax - 4 * a
	end
	return 0
end

local function bicubicCoord(dst: number, din: number, dout: number, align: boolean): number
	if dout == 1 then return 0 end
	if align then return dst * (din - 1) / (dout - 1) end
	return (dst + 0.5) * (din / dout) - 0.5
end

local function clampTap(i: number, n: number): number
	if i < 0 then return 0 elseif i >= n then return n - 1 end
	return i
end

local function prepareArea(ho: number, wo: number, hi: number, wi: number)
	local y0s: { number } = table.create(ho)
	local y1s: { number } = table.create(ho)
	for oh = 1, ho do
		local a, b = areaRange(oh - 1, hi, ho)
		y0s[oh], y1s[oh] = a, b
	end
	local x0s: { number } = table.create(wo)
	local x1s: { number } = table.create(wo)
	for ow = 1, wo do
		local a, b = areaRange(ow - 1, wi, wo)
		x0s[ow], x1s[ow] = a, b
	end
	return y0s, y1s, x0s, x1s
end

local function prepareBicubic(ho: number, wo: number, hi: number, wi: number, align: boolean)
	local yTaps: { { number } } = table.create(ho)
	local yWeights: { { number } } = table.create(ho)
	for oh = 1, ho do
		local s = bicubicCoord(oh - 1, hi, ho, align)
		local f = math.floor(s)
		local t = s - f
		local taps: { number } = {
			clampTap(f - 1, hi), clampTap(f, hi), clampTap(f + 1, hi), clampTap(f + 2, hi),
		}
		local ws: { number } = { cubicWeight(t + 1), cubicWeight(t), cubicWeight(1 - t), cubicWeight(2 - t) }
		yTaps[oh], yWeights[oh] = taps, ws
	end
	local xTaps: { { number } } = table.create(wo)
	local xWeights: { { number } } = table.create(wo)
	for ow = 1, wo do
		local s = bicubicCoord(ow - 1, wi, wo, align)
		local f = math.floor(s)
		local t = s - f
		local taps: { number } = {
			clampTap(f - 1, wi), clampTap(f, wi), clampTap(f + 1, wi), clampTap(f + 2, wi),
		}
		local ws: { number } = { cubicWeight(t + 1), cubicWeight(t), cubicWeight(1 - t), cubicWeight(2 - t) }
		xTaps[ow], xWeights[ow] = taps, ws
	end
	return yTaps, yWeights, xTaps, xWeights
end

local function attachBackward(out: Tensor, input: Tensor, mode: string, align: boolean, ho: number, wo: number): Tensor
	if not input.requires_grad or not ConfigMod.IsGradEnabled() then return out end
	local outT: Tensor = out
	outT.requires_grad = true
	outT._op = "interpolate"
	outT._children = { input }
	outT._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
		local g = TensorMod.new(input.shape, { dtype = input.dtype })
		local n, cn, hi, wi = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
		local planeSize = hi * wi
		local gFlat = table.create(input.numel, 0)
		local gradFlat = table.create(grad.numel)
		local src = Store.readFlatInto(grad, gradFlat)
		-- Keep non-f64 accumulations rounded after every contribution, matching the old
		-- get/set loop bit for bit (see task 205a); f64 accumulates directly in doubles.
		local addAt: (number, number) -> ()
		if input.dtype == Types.Enums.DType.Float64 then
			addAt = function(index: number, value: number)
				gFlat[index] = gFlat[index] + value
			end
		else
			local codec = Codec.Get(input.dtype)
			local sc = buffer.create(32)
			addAt = function(index: number, value: number)
				codec.Write(sc, 0, gFlat[index] + value)
				gFlat[index] = codec.Read(sc, 0)
			end
		end
		local gi = 0
		if mode == "nearest" then
			local nearX = table.create(wo)
			for ow = 1, wo do nearX[ow] = nearestIndex(ow - 1, wi, wo, align) end
			for b = 1, n do
				for ch = 1, cn do
					local plane = ((b - 1) * cn + (ch - 1)) * planeSize
					for oh = 1, ho do
						local rowBase = plane + nearestIndex(oh - 1, hi, ho, align) * wi
						for ow = 1, wo do
							gi += 1
							addAt(rowBase + nearX[ow] + 1, gradFlat[gi])
						end
					end
				end
			end
		elseif mode == "bilinear" then
			local x0s, x1s, wxs = table.create(wo), table.create(wo), table.create(wo)
			for ow = 1, wo do
				local a, b, w = bilinearCoords(ow - 1, wi, wo, align)
				x0s[ow], x1s[ow], wxs[ow] = a, b, w
			end
			for b = 1, n do
				for ch = 1, cn do
					local plane = ((b - 1) * cn + (ch - 1)) * planeSize
					for oh = 1, ho do
						local y0c, y1c, wy = bilinearCoords(oh - 1, hi, ho, align)
						local wy0 = 1 - wy
						local row0 = plane + y0c * wi
						local row1 = plane + y1c * wi
						for ow = 1, wo do
							gi += 1
							local x0c, x1c, wx = x0s[ow], x1s[ow], wxs[ow]
							local wx0 = 1 - wx
							local gv = gradFlat[gi]
							addAt(row0 + x0c + 1, gv * (wx0 * wy0))
							addAt(row0 + x1c + 1, gv * (wx * wy0))
							addAt(row1 + x0c + 1, gv * (wx0 * wy))
							addAt(row1 + x1c + 1, gv * (wx * wy))
						end
					end
				end
			end
		elseif mode == "area" then
			local y0s, y1s, x0s, x1s = prepareArea(ho, wo, hi, wi)
			for b = 1, n do
				for ch = 1, cn do
					local plane = ((b - 1) * cn + (ch - 1)) * planeSize
					for oh = 1, ho do
						local y0, y1 = y0s[oh], y1s[oh]
						for ow = 1, wo do
							gi += 1
							local x0, x1 = x0s[ow], x1s[ow]
							local share = gradFlat[gi] / ((y1 - y0) * (x1 - x0))
							for y = y0, y1 - 1 do
								local rowBase = plane + y * wi
								for x = x0, x1 - 1 do
									local idx = rowBase + x + 1
									gFlat[idx] += share
								end
							end
						end
					end
				end
			end
		else
			local yTaps, yW, xTaps, xW = prepareBicubic(ho, wo, hi, wi, align)
			for b = 1, n do
				for ch = 1, cn do
					local plane = ((b - 1) * cn + (ch - 1)) * planeSize
					for oh = 1, ho do
						local yt, yw = yTaps[oh], yW[oh]
						for ow = 1, wo do
							gi += 1
							local xt, xw = xTaps[ow], xW[ow]
							local gv = gradFlat[gi]
							for r = 1, 4 do
								local rowBase = plane + yt[r] * wi
								local wy = gv * yw[r]
								for c = 1, 4 do
									local idx = rowBase + xt[c] + 1
									gFlat[idx] += wy * xw[c]
								end
							end
						end
					end
				end
			end
		end
		Store.storeFlat(g, 0, g.numel, gFlat)
		if src ~= grad then src:destroy() end
		return { g }
	end
	return out
end

function Image.interpolate(input: Tensor, size: { number }, mode: string?, opts: { align_corners: boolean? }?): Tensor
	local m = mode or "nearest"
	assert(m == "nearest" or m == "bilinear" or m == "area" or m == "bicubic",
		"interpolate mode must be nearest, bilinear, area or bicubic")
	assert(#input.shape == 4, "interpolate expects [N, C, H, W]")
	local align = false
	if opts ~= nil and opts.align_corners ~= nil then align = opts.align_corners end
	local ho, wo = size[1], size[2]
	assert(ho ~= nil and wo ~= nil and ho >= 1 and wo >= 1, "interpolate needs size = {H_out, W_out}")
	local n, cn, hi, wi = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
	local out = TensorMod.new({ n, cn, ho, wo }, { dtype = input.dtype })
	local inFlat = table.create(input.numel)
	Store.readFlatInto(input, inFlat)
	local outFlat = table.create(out.numel)
	local planeSize = hi * wi
	local k = 0
	if m == "nearest" then
		local nearY = table.create(ho)
		for oh = 1, ho do nearY[oh] = nearestIndex(oh - 1, hi, ho, align) end
		local nearX = table.create(wo)
		for ow = 1, wo do nearX[ow] = nearestIndex(ow - 1, wi, wo, align) end
		for b = 1, n do
			for ch = 1, cn do
				local plane = ((b - 1) * cn + (ch - 1)) * planeSize
				for oh = 1, ho do
					local rowBase = plane + nearY[oh] * wi
					for ow = 1, wo do
						k += 1
						outFlat[k] = inFlat[rowBase + nearX[ow] + 1]
					end
				end
			end
		end
	elseif m == "area" then
		local y0s, y1s, x0s, x1s = prepareArea(ho, wo, hi, wi)
		for b = 1, n do
			for ch = 1, cn do
				local plane = ((b - 1) * cn + (ch - 1)) * planeSize
				for oh = 1, ho do
					local y0, y1 = y0s[oh], y1s[oh]
					for ow = 1, wo do
						local x0, x1 = x0s[ow], x1s[ow]
						local acc = 0
						for y = y0, y1 - 1 do
							local rowBase = plane + y * wi
							for x = x0, x1 - 1 do
								acc += inFlat[rowBase + x + 1]
							end
						end
						k += 1
						outFlat[k] = acc / ((y1 - y0) * (x1 - x0))
					end
				end
			end
		end
	elseif m == "bicubic" then
		local yTaps, yW, xTaps, xW = prepareBicubic(ho, wo, hi, wi, align)
		local rowA, rowB, rowC, rowD = table.create(wi), table.create(wi), table.create(wi), table.create(wi)
		local hA, hB, hC, hD = table.create(wo), table.create(wo), table.create(wo), table.create(wo)
		local rows = { rowA, rowB, rowC, rowD }
		local hs = { hA, hB, hC, hD }
		for b = 1, n do
			for ch = 1, cn do
				local plane = ((b - 1) * cn + (ch - 1)) * planeSize
				for oh = 1, ho do
					local yt, yw = yTaps[oh], yW[oh]
					for r = 1, 4 do
						local row = rows[r]
						local base = plane + yt[r] * wi
						for x = 1, wi do row[x] = inFlat[base + x] end
					end
					for r = 1, 4 do
						local row, h = rows[r], hs[r]
						for ow = 1, wo do
							local xt, xw = xTaps[ow], xW[ow]
							h[ow] = row[xt[1] + 1] * xw[1] + row[xt[2] + 1] * xw[2]
								+ row[xt[3] + 1] * xw[3] + row[xt[4] + 1] * xw[4]
						end
					end
					for ow = 1, wo do
						k += 1
						outFlat[k] = hA[ow] * yw[1] + hB[ow] * yw[2] + hC[ow] * yw[3] + hD[ow] * yw[4]
					end
				end
			end
		end
	else
		local y0s, y1s, wys = table.create(ho), table.create(ho), table.create(ho)
		for oh = 1, ho do
			local a, b, w = bilinearCoords(oh - 1, hi, ho, align)
			y0s[oh], y1s[oh], wys[oh] = a, b, w
		end
		local x0s, x1s, wxs = table.create(wo), table.create(wo), table.create(wo)
		for ow = 1, wo do
			local a, b, w = bilinearCoords(ow - 1, wi, wo, align)
			x0s[ow], x1s[ow], wxs[ow] = a, b, w
		end
		local row0 = table.create(wi)
		local row1 = table.create(wi)
		for b = 1, n do
			for ch = 1, cn do
				local plane = ((b - 1) * cn + (ch - 1)) * planeSize
				for oh = 1, ho do
					local y0c, y1c, wy = y0s[oh], y1s[oh], wys[oh]
					local base0 = plane + y0c * wi
					local base1 = plane + y1c * wi
					for x = 1, wi do
						row0[x] = inFlat[base0 + x]
						row1[x] = inFlat[base1 + x]
					end
					for ow = 1, wo do
						local xa, xb, wx = x0s[ow], x1s[ow], wxs[ow]
						local v00 = row0[xa + 1]
						local v01 = row0[xb + 1]
						local v10 = row1[xa + 1]
						local v11 = row1[xb + 1]
						local top = v00 + (v01 - v00) * wx
						local bot = v10 + (v11 - v10) * wx
						k += 1
						outFlat[k] = top + (bot - top) * wy
					end
				end
			end
		end
	end
	Store.storeFlat(out, 0, out.numel, outFlat)
	return attachBackward(out, input, m, align, ho, wo)
end

-- Task 207b: the default mode stays "nearest" (PyTorch compatibility). Callers that
-- shrink both spatial axes can ask for the area-friendly mode explicitly; this helper
-- returns "area" only when both H_out < H_in and W_out < W_in, else "nearest".
function Image.recommendedMode(input: Tensor, size: { number }): string
	assert(#input.shape == 4, "interpolate expects [N, C, H, W]")
	local ho, wo = size[1], size[2]
	assert(ho ~= nil and wo ~= nil and ho >= 1 and wo >= 1, "interpolate needs size = {H_out, W_out}")
	if ho < input.shape[3] and wo < input.shape[4] then return "area" end
	return "nearest"
end

return Image
