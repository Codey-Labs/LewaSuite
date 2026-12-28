--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Ops.Shape
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums
type PadContext = { padding: {number}?, mode: string? }

local shapeOps = {"reshape","view","flatten","transpose","permute","squeeze","unsqueeze","expand","repeat"}
for _, name in ipairs(shapeOps) do
    Operation.Register({
        name=name, differentiable=false, fusible=false,
        validate=function(ins) assert(#ins>=1) end,
        inferShape=function(ins) return (ins[1] :: Types.Tensor).shape end,
        inferDType=function(ins) return (ins[1] :: Types.Tensor).dtype end,
        inferDevice=function() return Enums.Device.CPU end,
    })
end

Operation.Register({
    name = "pad",
    differentiable = true, -- task 223: constant mode built from differentiable ops; non-constant refuses grad input
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs >= 1, "pad needs input")
        local t = inputs[1] :: Types.Tensor
        local padding = (ctx :: PadContext).padding or {}
        assert(#padding % 2 == 0, "pad: padding length must be even")
        assert(#padding / 2 <= t.ndim, "pad: padding covers more dims than input")
        local mode = (ctx :: PadContext).mode or "constant"
        assert(mode == "constant" or mode == "replicate" or mode == "reflect" or mode == "circular", "pad: unknown mode")
    end,
    inferShape = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
        local t = inputs[1] :: Types.Tensor
        local padding = (ctx :: PadContext).padding or {}
        local out = table.clone(t.shape)
        local npad = #padding / 2
        for e = 0, npad - 1 do
            local dd = #out - e
            out[dd] = out[dd] + padding[2 * e + 1] + padding[2 * e + 2]
        end
        return out
    end,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = function(): Types.Device
        return Enums.Device.CPU
    end,
})
return {}
