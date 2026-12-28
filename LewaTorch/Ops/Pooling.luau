--!strict
--////////////////////////////////////////////////////////////////////
-- Ops.Pooling
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums
local function checkPoolField(value: Types.RuntimeValue, name: string, opName: string, allowZero: boolean)
    local v = value :: number
    if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge or v ~= math.floor(v) or (allowZero and v < 0 or not allowZero and v < 1) then
        error(opName .. ": " .. name .. " must be a " .. (if allowZero then "non-negative" else "positive") .. " integer, got " .. tostring(value), 3)
    end
end
local function validatePoolParams(ctx: Types.ExecutionContext, opName: string, dims: number)
    local c = ctx
    local kernel = c.kernel or table.create(dims, 2)
    local stride = c.stride or kernel
    local padding = c.padding or table.create(dims, 0)
    assert(type(kernel) == "table" and #kernel >= dims, opName .. ": kernel must be a number or " .. dims .. " numbers")
    assert(type(stride) == "table" and #stride >= dims, opName .. ": stride must be a number or " .. dims .. " numbers")
    assert(type(padding) == "table" and #padding >= dims, opName .. ": padding must be a number or " .. dims .. " numbers")
    for i = 1, dims do
        checkPoolField(kernel[i], "kernel_size", opName, false)
        checkPoolField(stride[i], "stride", opName, false)
        checkPoolField(padding[i], "padding", opName, true)
    end
end
local function inferPoolShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local c = ctx
    local kernel = c.kernel or {2, 2}
    local stride = c.stride or kernel
    local padding = c.padding or {0, 0}
    local N = input.shape[1]
    local C = input.shape[2]
    local H = input.shape[3]
    local W = input.shape[4]
    local H_out = math.floor((H + 2 * padding[1] - kernel[1]) / stride[1] + 1)
    local W_out = math.floor((W + 2 * padding[2] - kernel[2]) / stride[2] + 1)
    return {N, C, H_out, W_out}
end
for _, opName in ipairs({"max_pool2d", "avg_pool2d"}) do
    Operation.Register({
        name = opName,
        differentiable = true,
        fusible = false,
        validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
            assert(#inputs >= 1, opName .. " needs input")
            local input = inputs[1] :: Types.Tensor
            assert(input.ndim == 4, opName .. " input must be 4D [N,C,H,W]")
            validatePoolParams(ctx, opName, 2)
            local out = inferPoolShape(inputs, ctx)
            assert(out[3] >= 1 and out[4] >= 1, opName .. " output spatial size must be >= 1")
        end,
        inferShape = inferPoolShape,
        inferDType = function(inputs: Types.OperationInputs): Types.DType
            return (inputs[1] :: Types.Tensor).dtype
        end,
        inferDevice = function(): Types.Device
            return Enums.Device.CPU
        end,
    })
end
local function inferPool3DShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local c = ctx
    local kernel = c.kernel or {2, 2, 2}
    local stride = c.stride or kernel
    local padding = c.padding or {0, 0, 0}
    local N = input.shape[1]
    local C = input.shape[2]
    local D = input.shape[3]
    local H = input.shape[4]
    local W = input.shape[5]
    local D_out = math.floor((D + 2 * padding[1] - kernel[1]) / stride[1] + 1)
    local H_out = math.floor((H + 2 * padding[2] - kernel[2]) / stride[2] + 1)
    local W_out = math.floor((W + 2 * padding[3] - kernel[3]) / stride[3] + 1)
    return {N, C, D_out, H_out, W_out}
end
for _, opName in ipairs({"max_pool3d", "avg_pool3d"}) do
    Operation.Register({
        name = opName,
        differentiable = true, -- backward covers 2D and 3D
        fusible = false,
        validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
            assert(#inputs >= 1, opName .. " needs input")
            local input = inputs[1] :: Types.Tensor
            assert(input.ndim == 5, opName .. " input must be 5D [N,C,D,H,W]")
            validatePoolParams(ctx, opName, 3)
            local out = inferPool3DShape(inputs, ctx)
            assert(out[3] >= 1 and out[4] >= 1 and out[5] >= 1, opName .. " output spatial size must be >= 1")
        end,
        inferShape = inferPool3DShape,
        inferDType = function(inputs: Types.OperationInputs): Types.DType
            return (inputs[1] :: Types.Tensor).dtype
        end,
        inferDevice = function(): Types.Device
            return Enums.Device.CPU
        end,
    })
end
local function adaptiveOutSize(ctx: Types.ExecutionContext, dims: number): {number}
    local c = ctx
    local os = c.outputSize
    assert(os ~= nil, "adaptive pool needs outputSize in context")
    if typeof(os) == "number" then
        assert(type(os) == "number" and os == os and os == math.floor(os) and os >= 1,
            "adaptive pool output_size must be a positive integer, got " .. tostring(os))
        local out: {number} = {}
        for _ = 1, dims do table.insert(out, os) end
        return out
    end
    assert(type(os) == "table", "adaptive pool output_size must be a number or table of positive integers, got " .. typeof(os))
    local t = os :: {number}
    assert(#t == dims, "adaptive pool outputSize rank mismatch: expected " .. dims .. " dimensions, got " .. #t)
    for i = 1, dims do
        assert(type(t[i]) == "number" and t[i] == t[i] and t[i] == math.floor(t[i]) and t[i] >= 1,
            "adaptive pool output_size entry " .. i .. " must be a positive integer, got " .. tostring(t[i]))
    end
    return table.clone(t)
end
local function inferAdaptiveShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local dims = input.ndim - 2
    local os = adaptiveOutSize(ctx, dims)
    local out: Types.Shape = {input.shape[1], input.shape[2]}
    for e = 1, dims do table.insert(out, os[e]) end
    return out
end
for _, opName in ipairs({"adaptive_avg_pool2d", "adaptive_max_pool2d", "adaptive_avg_pool3d", "adaptive_max_pool3d"}) do
    Operation.Register({
        name = opName,
        differentiable = false, -- backward deferred; forward exact
        fusible = false,
        validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
            assert(#inputs >= 1, opName .. " needs input")
            local input = inputs[1] :: Types.Tensor
            assert(input.ndim == 4 or input.ndim == 5, opName .. " input must be 4D or 5D")
            local os = adaptiveOutSize(ctx, input.ndim - 2)
            for _, v in ipairs(os) do assert(v >= 1, opName .. " output size must be >= 1") end
        end,
        inferShape = inferAdaptiveShape,
        inferDType = function(inputs: Types.OperationInputs): Types.DType
            return (inputs[1] :: Types.Tensor).dtype
        end,
        inferDevice = function(): Types.Device
            return Enums.Device.CPU
        end,
    })
end
return {}
