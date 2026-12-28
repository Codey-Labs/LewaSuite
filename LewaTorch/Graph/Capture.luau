--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Capture  single IR capture via Router
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Builder = require(script.Parent.Builder)
local Capture = {}
function Capture.Capture(fn: (...Types.Tensor) -> Types.RuntimeValue, inputs: {Types.Tensor}): (Types.GraphIR, Types.ClosureMap)
    local b = Builder.new()
    local inputIds = {}
    local idMap: {[Types.Tensor]: number} = {}
    for i, inp in ipairs(inputs) do
        local id = b:AddInput("input"..i, inp.shape, inp.dtype)
        table.insert(inputIds, id)
        idMap[inp] = id
    end
    local oldBuilder = rawget(_G, "__LewaTorchCaptureBuilder")
    local oldMap = rawget(_G, "__LewaTorchTensorIds")
    rawset(_G, "__LewaTorchCaptureBuilder", b)
    rawset(_G, "__LewaTorchTensorIds", idMap)
    local ok, result = pcall(fn, table.unpack(inputs))
    rawset(_G, "__LewaTorchCaptureBuilder", oldBuilder)
    rawset(_G, "__LewaTorchTensorIds", oldMap)
    if not ok then error(result) end
    if typeof(result) == "table" and (result :: Types.Tensor).shape ~= nil then
        local res = result :: Types.Tensor
        local outId = idMap[res]
        if outId == nil then
            local outputOp: Types.Operation = { name = "output", differentiable = false, fusible = false }
            outId = b:AddNode(outputOp, inputIds, res.shape, res.dtype)
        end
        b:AddOutput(outId)
    end
    -- Second return: replay closures stashed by Tensor-side ops (map/
    -- map2/sum_expr). Existing single-receiver callers are unaffected.
    return b:Build(), b.closures
end
return Capture
