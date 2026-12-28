--!strict
local Types = require(script.Parent.Parent.Types)
local Registry = require(script.Parent.Registry)
local Enums = Types.Enums
type Kernel = Types.Kernel

local copyKernel: Kernel = {
    name="copy",
    kind=Enums.KernelKind.Generic,
    signature={operation="copy", dtype=nil, device=Enums.Device.CPU, inputCount=2, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(self, ctx)
        local dst = ctx.inputs[1] :: Types.Tensor
        local src = ctx.inputs[2] :: Types.Tensor
        dst:copy_(src)
        ctx.outputs[1]=dst
    end,
}
Registry.Register(copyKernel)
return {}
