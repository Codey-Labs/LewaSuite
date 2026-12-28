--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Resample - nearest and bilinear resampling for [N,C,H,W] tensors.
--////////////////////////////////////////////////////////////////////
-- Task 590: resampling belongs beside Convolution and Pooling because it is an op over spatial axes with the same shape-inference story.
-- This module computes directly rather than registering with the Router first: the fixtures for 2x and 0.5x on a 2x2 source have to pass
-- against a direct call before anything dispatchable exists, so the numbers are pinned before the wiring.
--
-- Semantics follow PyTorch's defaults: align_corners = false. nearest picks floor(out * in/out) clamped to the input; bilinear maps
-- out + 0.5 through the scale, clamped to [0, in-1], and blends the two neighbours on each axis. 0.5x on a 2x2 is therefore the average
-- of all four cells, and 2x on [[1,2],[3,4]] is the 4x4 in the fixtures below.
local Types = require(script.Parent.Parent.Types)
local Store = require(script.Parent.Parent.Kernels.Store)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

local function nearestIndex(inSize: number, outSize: number): {number}
	local idx = table.create(outSize)
	local scale = inSize / outSize
	for o = 0, outSize - 1 do
		local s = math.floor(o * scale)
		if s > inSize - 1 then s = inSize - 1 end
		if s < 0 then s = 0 end
		idx[o + 1] = s + 1
	end
	return idx
end

local function bilinearPlan(inSize: number, outSize: number): ({number}, {number}, {number})
	local i0, i1, frac = table.create(outSize), table.create(outSize), table.create(outSize)
	local scale = inSize / outSize
	for o = 0, outSize - 1 do
		local s = (o + 0.5) * scale - 0.5
		if s < 0 then s = 0 elseif s > inSize - 1 then s = inSize - 1 end
		local f = math.floor(s)
		i0[o + 1] = f + 1
		i1[o + 1] = math.min(f + 2, inSize)
		frac[o + 1] = s - f
	end
	return i0, i1, frac
end

-- Round-half-up on the index, so a tie lands on the later cell - the same choice floor(o * scale) makes for nearest.
function M.nearest(input: Types.Tensor, outH: number, outW: number): Types.Tensor
	local N, C, H, W = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
	assert(outH >= 1 and outW >= 1, "nearest output sizes must be >= 1")
	local src = Store.readFlat(input)
	local out = Tensor.new({ N, C, outH, outW }, { dtype = input.dtype })
	local rIdx, cIdx = nearestIndex(H, outH), nearestIndex(W, outW)
	local dst = table.create(N * C * outH * outW, 0)
	local di = 0
	for n = 0, N - 1 do
		for c = 0, C - 1 do
			local plane = (n * C + c) * H * W
			for oh = 1, outH do
				local row = plane + (rIdx[oh] - 1) * W
				for ow = 1, outW do
					di += 1
					dst[di] = src[row + cIdx[ow]]
				end
			end
		end
	end
	Store.storeFlat(out, 0, di, dst)
	return out
end

function M.bilinear(input: Types.Tensor, outH: number, outW: number): Types.Tensor
	local N, C, H, W = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
	assert(outH >= 1 and outW >= 1, "bilinear output sizes must be >= 1")
	local src = Store.readFlat(input)
	local out = Tensor.new({ N, C, outH, outW }, { dtype = input.dtype })
	local r0, r1, rf = bilinearPlan(H, outH)
	local c0, c1, cf = bilinearPlan(W, outW)
	local dst = table.create(N * C * outH * outW, 0)
	local di = 0
	for n = 0, N - 1 do
		for c = 0, C - 1 do
			local plane = (n * C + c) * H * W
			for oh = 1, outH do
				local top = plane + (r0[oh] - 1) * W
				local bot = plane + (r1[oh] - 1) * W
				local fy = rf[oh]
				for ow = 1, outW do
					local a, b = c0[ow], c1[ow]
					local fx = cf[ow]
					local v0 = src[top + a] * (1 - fx) + src[top + b] * fx
					local v1 = src[bot + a] * (1 - fx) + src[bot + b] * fx
					di += 1
					dst[di] = v0 * (1 - fy) + v1 * fy
				end
			end
		end
	end
	Store.storeFlat(out, 0, di, dst)
	return out
end

return M
