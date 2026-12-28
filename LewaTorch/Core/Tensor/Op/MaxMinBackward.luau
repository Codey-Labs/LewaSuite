--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.MaxMinBackward
--
-- Task 213/215: one shared max/min reduction backward for Router.luau.
-- The old implementation had two diverging paths: a last-dim f32 span fast
-- path and a general flattened get/set loop for every other layout. This helper
-- keeps one span-scatter implementation for all layouts/dtypes (max and min
-- differ only by the comparison), and retains the old flattened loop as the
-- reference (`MaxMinBackward.reference` or _G.__lewaTorchMaxBwdGeneralRef).
--
-- Counters preserved: general layouts increment _G.__lewaTorchMaxBwdGeneral;
-- the old last-dim f32 contiguous fast layout increments
-- _G.__lewaTorchMaxBwdStats.scatter.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
local TensorModule = require(script.Parent.Parent.Tensor)
local Stride = require(script.Parent.Parent.Stride)
local Access = require(script.Parent.Parent.Parent.Storage.Access)
local Codec = require(script.Parent.Parent.Parent.DType.Codec)
local Descriptor = require(script.Parent.Parent.Parent.DType.Descriptor)
local Enums = Types.Enums
local M = {}

local function bumpGeneral()
	rawset(_G, "__lewaTorchMaxBwdGeneral", (rawget(_G, "__lewaTorchMaxBwdGeneral") or 0) + 1)
end

local function bumpFastScatter()
	local st = rawget(_G, "__lewaTorchMaxBwdStats")
	if type(st) ~= "table" then
		st = { scatter = 0 }
		rawset(_G, "__lewaTorchMaxBwdStats", st)
	end
	st.scatter += 1
end

local function layoutOf(inShape: { number }, dim: number): (number, number, number, number)
	local dimSize = inShape[dim]
	if dimSize == nil or dimSize <= 0 then return 0, 0, 0, 0 end
	local outer, inner = 1, 1
	for d = 1, dim - 1 do outer *= inShape[d] end
	for d = dim + 1, #inShape do inner *= inShape[d] end
	return dimSize, outer, inner, outer * inner
end

-- Old per-element flattened path, kept as the exact reference for pins.
function M.reference(opName: string, inp: Tensor, grad: Tensor, dim: number, inShape: { number }): Tensor?
	local dimSize, outer, inner, slices = layoutOf(inShape, dim)
	if slices <= 0 or grad.numel ~= slices or grad.numel == 0 then return nil end
	local wantMax = opName == "max"
	local xf = inp:contiguous():reshape({ inp.numel })
	local gf = grad:contiguous():reshape({ grad.numel })
	local store = TensorModule.new({ inp.numel }, { dtype = grad.dtype })
	store:zero_()
	for o = 1, outer do
		local obase = (o - 1) * dimSize * inner
		for gi = 1, inner do
			local best, bk = nil, 1
			for k = 1, dimSize do
				local v = xf:get({ obase + (k - 1) * inner + gi })
				if best == nil or (if wantMax then v > best else v < best) then
					best = v
					bk = k
				end
			end
			store:set_({ obase + (bk - 1) * inner + gi }, gf:get({ (o - 1) * inner + gi }))
		end
	end
	return store:reshape(inShape)
end

-- Span-scatter implementation for every layout/dtype. Returns nil only when the
-- caller's grad does not match the reduction shape (Router then falls back).
function M.backward(opName: string, inp: Tensor, grad: Tensor, dim: number, inShape: { number }): Tensor?
	local dimSize, outer, inner, slices = layoutOf(inShape, dim)
	if slices <= 0 or grad.numel ~= slices or grad.numel == 0 then return nil end
	local wantMax = opName == "max"
	local fastLayout = dim == #inShape and inner == 1
		and grad.dtype == Enums.DType.Float32 and inp.dtype == Enums.DType.Float32
		and Stride.IsContiguous(inp.shape, inp.strides)
		and grad.numel == outer and outer > 0 and dimSize > 0
	if rawget(_G, "__lewaTorchMaxBwdGeneralRef") == true then
		if fastLayout then bumpFastScatter() else bumpGeneral() end
		return M.reference(opName, inp, grad, dim, inShape)
	end

	-- Input: contiguous tensors are read directly from their storage; strided
	-- inputs get one contiguous copy (old path did the same before flattening).
	local inputStorage, inputOffset
	local inputT = inp
	if Stride.IsContiguous(inp.shape, inp.strides) then
		inputStorage = (inp :: Tensor)._storageHandle.storage
		inputOffset = (inp :: Tensor).offset
	else
		inputT = inp:contiguous()
		inputStorage = (inputT :: Tensor)._storageHandle.storage
		inputOffset = (inputT :: Tensor).offset
	end
	-- Grad: arbitrary shape/strides, but numel == outer * inner in row-major order.
	local gradStorage, gradOffset
	local gradT = grad
	if Stride.IsContiguous(grad.shape, grad.strides) then
		gradStorage = (grad :: Tensor)._storageHandle.storage
		gradOffset = (grad :: Tensor).offset
	else
		gradT = grad:contiguous()
		gradStorage = (gradT :: Tensor)._storageHandle.storage
		gradOffset = (gradT :: Tensor).offset
	end
	local inputBs = Descriptor.ByteSize(inp.dtype)
	local gradBs = Descriptor.ByteSize(grad.dtype)
	local outBs = gradBs
	local readIn = if inp.dtype == Enums.DType.Float32 then buffer.readf32 else Access.NumberReader(inp.dtype)
	local readGrad = if grad.dtype == Enums.DType.Float32 then buffer.readf32 else Access.NumberReader(grad.dtype)
	local writeOut = if grad.dtype == Enums.DType.Float32 then buffer.writef32 else Codec.Get(grad.dtype).Write

	local bestVals = table.create(slices)
	local winnerK = table.create(slices)
	local iSpans = inputStorage:GetSpans(inputOffset, inp.numel * inputBs)
	local ni = #iSpans
	if ni == 0 then return nil end
	local ii, ib = 1, iSpans[1].buffer
	local io, iEnd = iSpans[1].offset, iSpans[1].offset + iSpans[1].length
	-- Input pass: one sequential span read in row-major order. k=1 seeds each
	-- slice; later k values keep the first strict winner (same tie rule as old).
	for o = 0, outer - 1 do
		local base = o * inner
		for gi = 0, inner - 1 do
			local v = readIn(ib, io)
			io += inputBs
			if io >= iEnd and ii < ni then
				ii += 1
				ib = iSpans[ii].buffer
				io = iSpans[ii].offset
				iEnd = io + iSpans[ii].length
			end
			bestVals[base + gi] = v
			winnerK[base + gi] = 1
		end
		for k = 2, dimSize do
			for gi = 0, inner - 1 do
				local v = readIn(ib, io)
				io += inputBs
				if io >= iEnd and ii < ni then
					ii += 1
					ib = iSpans[ii].buffer
					io = iSpans[ii].offset
					iEnd = io + iSpans[ii].length
				end
				local idx = base + gi
				local bv = bestVals[idx]
				if (wantMax and v > bv) or ((not wantMax) and v < bv) then
					bestVals[idx] = v
					winnerK[idx] = k
				end
			end
		end
	end

	local gradVals = table.create(slices)
	local gSpans = gradStorage:GetSpans(gradOffset, grad.numel * gradBs)
	local ng = #gSpans
	if ng == 0 then return nil end
	local gi_, gb = 1, gSpans[1].buffer
	local go, gEnd = gSpans[1].offset, gSpans[1].offset + gSpans[1].length
	for idx = 0, slices - 1 do
		gradVals[idx] = readGrad(gb, go)
		go += gradBs
		if go >= gEnd and gi_ < ng then
			gi_ += 1
			gb = gSpans[gi_].buffer
			go = gSpans[gi_].offset
			gEnd = go + gSpans[gi_].length
		end
	end

	local store = TensorModule.new({ inp.numel }, { dtype = grad.dtype })
	local oSpans = ((store :: Tensor)._storageHandle.storage):GetSpans(0, inp.numel * outBs)
	local no = #oSpans
	if no == 0 then return nil end
	local oi, ob = 1, oSpans[1].buffer
	local oo, oEnd = oSpans[1].offset, oSpans[1].offset + oSpans[1].length
	-- Output pass: write every element through output spans in row-major order.
	for o = 0, outer - 1 do
		local base = o * inner
		for k = 1, dimSize do
			for gi = 0, inner - 1 do
				local idx = base + gi
				local val = if winnerK[idx] == k then gradVals[idx] else 0
				writeOut(ob, oo, val)
				oo += outBs
				if oo >= oEnd and oi < no then
					oi += 1
					ob = oSpans[oi].buffer
					oo = oSpans[oi].offset
					oEnd = oo + oSpans[oi].length
				end
			end
		end
	end
	if fastLayout then bumpFastScatter() else bumpGeneral() end
	return store:reshape(inShape)
end

return M
