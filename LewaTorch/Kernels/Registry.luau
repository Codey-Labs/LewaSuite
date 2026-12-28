--!strict
--////////////////////////////////////////////////////////////////////
-- Kernels.Registry
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext

local Registry = {}
local kernels: {[string]: Kernel} = {}

function Registry.Register(kernel: Kernel)
    kernels[kernel.name] = kernel
end

function Registry.Get(name: string): Kernel?
    return kernels[name]
end

function Registry.FindFor(opName: string, dtype: Types.DType, device: Types.Device): Kernel?
	-- Exact name match, then a signature match. The composite "name_dtype" key
	-- is never written by Register, so a missing entry here previously fell
	-- straight through to nil and Dispatch errored for any dtype-specific kernel.
	local generic = kernels[opName]
	if generic ~= nil then
		local sig = generic.signature
		if sig == nil or sig.dtype == nil or sig.dtype == dtype then
			return generic
		end
	end
	for _, k in pairs(kernels) do
		local sig = k.signature
		if sig ~= nil and sig.operation == opName then
			local dtypeOk = sig.dtype == nil or sig.dtype == dtype
			local deviceOk = sig.device == nil or sig.device == device
			if dtypeOk and deviceOk then
				return k
			end
		end
	end
	return nil
end

function Registry.All(): {[string]: Kernel}
    return kernels
end

return Registry
