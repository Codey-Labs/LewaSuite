--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Checkpoint  activation checkpointing
--
-- checkpoint(module, input) runs the forward with grad DISABLED so no
-- intermediates are retained, returns a detached copy of the output, and records
-- one node whose backward re-runs the forward with grad enabled and then
-- backprops through it. Memory trades for roughly one extra forward per segment.
--
-- Task 208: the Core.RNG state at the start of the segment is captured before the
-- forward and restored around the recompute, then the outer RNG state is put back,
-- so stochastic segments (Dropout) draw the exact same mask on recompute.
-- Task 209: accepts a list/tuple of inputs (via one table argument or varargs) and
-- returns one grad per requiring input; every entry must be a Tensor.
-- Task 211a: an invalid module (e.g. a number) raises the documented segment error.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local RNG = require(script.Parent.Parent.Core.RNG)
local ExtraCommon = require(script.Parent.Parent.ExtraCommon)
local Checkpoint = {}

export type ForwardObject = {
	forward: (self: ForwardObject, ...Tensor) -> Tensor,
}
export type CheckpointModule = ((...Tensor) -> Tensor) | ForwardObject

local function runSegment(module: CheckpointModule, inputs: { Tensor }, n: number): Tensor
	if type(module) == "function" then
		local fn = module :: (...Tensor) -> Tensor
		if n == 1 then return fn(inputs[1]) end
		return fn(table.unpack(inputs, 1, n))
	end
	if type(module) == "table" then
		local obj = module :: ForwardObject
		if type(obj.forward) == "function" then
			if n == 1 then return obj:forward(inputs[1]) end
			return obj:forward(table.unpack(inputs, 1, n))
		end
	end
	error("checkpoint: expected a function or an object with forward")
end

function Checkpoint.checkpoint(module: CheckpointModule, ...: Tensor): Tensor
	local args = table.pack(...)
	local inputs: { Tensor } = {}
	if args.n == 1 then
		local a = args[1]
		if type(a) == "table" and not ExtraCommon.isTensor(a) then
			local list = a :: { Tensor }
			for i = 1, #list do inputs[i] = list[i] end
			if #list == 0 then error("checkpoint: expected at least one Tensor input", 2) end
		else
			inputs[1] = a :: Tensor
		end
	elseif args.n > 1 then
		for i = 1, args.n do inputs[i] = args[i] end
	else
		error("checkpoint: expected at least one Tensor input", 2)
	end
	for i = 1, #inputs do
		if not ExtraCommon.isTensor(inputs[i]) then
			error("checkpoint: input " .. i .. " is not a Tensor", 2)
		end
	end
	local anyGrad = false
	for i = 1, #inputs do
		if inputs[i].requires_grad then anyGrad = true end
	end
	local rngBefore = RNG.get_state()
	local values: Tensor? = nil
	ConfigMod.DoWithGrad(false, function()
		values = runSegment(module, inputs, #inputs)
	end)
	if not ExtraCommon.isTensor(values) then
		error("checkpoint: module forward must return a Tensor, got " .. type(values), 2)
	end
	local out: Tensor = (values :: Tensor):clone()
	if not anyGrad then
		return out
	end
	out.requires_grad = true
	out._op = "checkpoint"
	out._children = inputs
	out._backward = function(_self: Types.Tensor, grad: Types.Tensor): { Types.Tensor? }
		local grads: { Types.Tensor? } = {}
		local prev = ConfigMod.IsGradEnabled()
		local prevRng = RNG.get_state()
		ConfigMod.SetGradEnabled(true)
		RNG.set_state(rngBefore)
		local ok, err = pcall(function()
			local leaves: { Tensor } = {}
			for i = 1, #inputs do
				local xi: Tensor = inputs[i]:detach()
				if inputs[i].requires_grad then
					pcall(function() xi:requires_grad_(true) end)
					if not xi.requires_grad then xi.requires_grad = true end
				end
				leaves[i] = xi
			end
			local y: Tensor = runSegment(module, leaves, #inputs)
			if not ExtraCommon.isTensor(y) then
				error("module forward must return a Tensor on recompute, got " .. type(y), 0)
			end
			y:backward(grad)
			for i = 1, #inputs do
				if inputs[i].requires_grad then grads[i] = leaves[i].grad end
			end
		end)
		RNG.set_state(prevRng)
		ConfigMod.SetGradEnabled(prev)
		if not ok then
			error("checkpoint backward failed: " .. tostring(err), 0)
		end
		return grads
	end
	return out
end

return Checkpoint
