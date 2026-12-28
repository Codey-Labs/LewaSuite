--!strict
--////////////////////////////////////////////////////////////////////
-- Ops.Convolution
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Enums = Types.Enums
local function params(ctx: Types.ExecutionContext): ({number}, {number}, {number}, number)
    local c = ctx
    local stride = c.stride or {1, 1}
    local padding = c.padding or {0, 0}
    local dilation = c.dilation or {1, 1}
    local groups = c.groups or 1
    return stride, padding, dilation, groups
end
local function inferConvShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local weight = inputs[2] :: Types.Tensor
    local stride, padding, dilation = params(ctx)
    local N = input.shape[1]
    local C_out = weight.shape[1]
    local H = input.shape[3]
    local W = input.shape[4]
    local KH = weight.shape[3]
    local KW = weight.shape[4]
    local H_out = math.floor((H + 2 * padding[1] - dilation[1] * (KH - 1) - 1) / stride[1] + 1)
    local W_out = math.floor((W + 2 * padding[2] - dilation[2] * (KW - 1) - 1) / stride[2] + 1)
    return {N, C_out, H_out, W_out}
end
Operation.Register({
    name = "conv2d",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs >= 2, "conv2d needs input and weight")
        local input = inputs[1] :: Types.Tensor
        local weight = inputs[2] :: Types.Tensor
        assert(input.ndim == 4, "conv2d input must be 4D [N,C,H,W]")
        assert(weight.ndim == 4, "conv2d weight must be 4D [C_out,C_in/groups,KH,KW]")
        local stride2, padding2, dilation2, groups = params(ctx)
        assert(groups == 1, "conv2d only supports groups=1 for now")
assert(#stride2 == 2 and #padding2 == 2 and #dilation2 == 2, "conv2d stride/padding/dilation must each have 2 entries")
for e = 1, 2 do
assert(stride2[e] ~= nil and stride2[e] % 1 == 0 and stride2[e] >= 1, "conv2d stride must be a positive integer")
assert(padding2[e] ~= nil and padding2[e] % 1 == 0 and padding2[e] >= 0, "conv2d padding must be a non-negative integer")
assert(dilation2[e] ~= nil and dilation2[e] % 1 == 0 and dilation2[e] >= 1, "conv2d dilation must be a positive integer")
end
        assert(weight.shape[2] == input.shape[2], "conv2d C_in mismatch")
        if #inputs >= 3 and typeof(inputs[3]) == "table" then
            local bias = inputs[3] :: Types.Tensor
            assert(bias.numel == weight.shape[1], "conv2d bias must match C_out")
        end
        local out = inferConvShape(inputs, ctx)
        assert(out[3] >= 1 and out[4] >= 1, "conv2d output spatial size must be >= 1")
    end,
    inferShape = inferConvShape,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = function(): Types.Device
        return Enums.Device.CPU
    end,
})
local function inferConv3DShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local weight = inputs[2] :: Types.Tensor
    local c = ctx
    local stride = c.stride or {1, 1, 1}
    local padding = c.padding or {0, 0, 0}
    local dilation = c.dilation or {1, 1, 1}
    local N = input.shape[1]
    local C_out = weight.shape[1]
    local D, H, W = input.shape[3], input.shape[4], input.shape[5]
    local KD, KH, KW = weight.shape[3], weight.shape[4], weight.shape[5]
    local D_out = math.floor((D + 2 * padding[1] - dilation[1] * (KD - 1) - 1) / stride[1] + 1)
    local H_out = math.floor((H + 2 * padding[2] - dilation[2] * (KH - 1) - 1) / stride[2] + 1)
    local W_out = math.floor((W + 2 * padding[3] - dilation[3] * (KW - 1) - 1) / stride[3] + 1)
    return {N, C_out, D_out, H_out, W_out}
end
Operation.Register({
    name = "conv3d",
    differentiable = true,
    fusible = false,
    validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
        assert(#inputs >= 2, "conv3d needs input and weight")
        local input = inputs[1] :: Types.Tensor
        local weight = inputs[2] :: Types.Tensor
        assert(input.ndim == 5, "conv3d input must be 5D [N,C,D,H,W]")
        assert(weight.ndim == 5, "conv3d weight must be 5D [C_out,C_in/groups,KD,KH,KW]")
        local c = ctx
        local groups = c.groups or 1
        assert(groups == 1, "conv3d only supports groups=1 for now")
local stride3 = c.stride or {1, 1, 1}
local padding3 = c.padding or {0, 0, 0}
local dilation3 = c.dilation or {1, 1, 1}
assert(#stride3 == 3 and #padding3 == 3 and #dilation3 == 3, "conv3d stride/padding/dilation must each have 3 entries")
for e = 1, 3 do
assert(stride3[e] ~= nil and stride3[e] % 1 == 0 and stride3[e] >= 1, "conv3d stride must be a positive integer")
assert(padding3[e] ~= nil and padding3[e] % 1 == 0 and padding3[e] >= 0, "conv3d padding must be a non-negative integer")
assert(dilation3[e] ~= nil and dilation3[e] % 1 == 0 and dilation3[e] >= 1, "conv3d dilation must be a positive integer")
end
        assert(weight.shape[2] == input.shape[2], "conv3d C_in mismatch")
        if #inputs >= 3 and typeof(inputs[3]) == "table" then
            local bias = inputs[3] :: Types.Tensor
            assert(bias.numel == weight.shape[1], "conv3d bias must match C_out")
        end
        local out = inferConv3DShape(inputs, ctx)
        assert(out[3] >= 1 and out[4] >= 1 and out[5] >= 1, "conv3d output spatial size must be >= 1")
    end,
    inferShape = inferConv3DShape,
    inferDType = function(inputs: Types.OperationInputs): Types.DType
        return (inputs[1] :: Types.Tensor).dtype
    end,
    inferDevice = function(): Types.Device
        return Enums.Device.CPU
    end,
})
local function inferConvTransposeShape(inputs: Types.OperationInputs, ctx: Types.ExecutionContext): Types.Shape
    local input = inputs[1] :: Types.Tensor
    local weight = inputs[2] :: Types.Tensor
    local c = ctx
    local nd = input.ndim
    local dims = nd - 2
    local stride = c.stride or table.create(dims, 1)
    local padding = c.padding or table.create(dims, 0)
    local outPad = c.outputPadding or table.create(dims, 0)
    local dilation = c.dilation or table.create(dims, 1)
    local out: Types.Shape = {input.shape[1], weight.shape[2]}
    for e = 1, dims do
        local n = input.shape[2 + e]
        local k = weight.shape[2 + e]
        table.insert(out, (n - 1) * stride[e] - 2 * padding[e] + dilation[e] * (k - 1) + outPad[e] + 1)
    end
    return out
end
for _, spec in ipairs({{"conv_transpose2d", 4}, {"conv_transpose3d", 5}}) do
    Operation.Register({
        name = spec[1] :: string,
        differentiable = true, -- backward lives in Execution/Router._makeBackward
        fusible = false,
        validate = function(inputs: Types.OperationInputs, ctx: Types.ExecutionContext)
            local nd = spec[2] :: number
            assert(#inputs >= 2, "conv_transpose needs input and weight")
            local input = inputs[1] :: Types.Tensor
            local weight = inputs[2] :: Types.Tensor
            assert(input.ndim == nd, "conv_transpose input has wrong ndim")
            assert(weight.ndim == nd, "conv_transpose weight has wrong ndim")
            local c = ctx
            local groups = c.groups or 1
            assert(groups == 1, "conv_transpose only supports groups=1 for now")
local ndims = nd - 2
local st = c.stride or table.create(ndims, 1)
local pd = c.padding or table.create(ndims, 0)
local op = c.outputPadding or table.create(ndims, 0)
local dl = c.dilation or table.create(ndims, 1)
assert(#st == ndims and #pd == ndims and #op == ndims and #dl == ndims, "conv_transpose params must match spatial dims")
for e = 1, ndims do
assert(st[e] ~= nil and st[e] % 1 == 0 and st[e] >= 1, "conv_transpose stride must be a positive integer")
assert(pd[e] ~= nil and pd[e] % 1 == 0 and pd[e] >= 0, "conv_transpose padding must be a non-negative integer")
assert(op[e] ~= nil and op[e] % 1 == 0 and op[e] >= 0, "conv_transpose outputPadding must be a non-negative integer")
assert(dl[e] ~= nil and dl[e] % 1 == 0 and dl[e] >= 1, "conv_transpose dilation must be a positive integer")
end
            assert(weight.shape[1] == input.shape[2], "conv_transpose C_in mismatch")
            if #inputs >= 3 and typeof(inputs[3]) == "table" then
                local bias = inputs[3] :: Types.Tensor
                assert(bias.numel == weight.shape[2], "conv_transpose bias must match C_out")
            end
        end,
        inferShape = inferConvTransposeShape,
        inferDType = function(inputs: Types.OperationInputs): Types.DType
            return (inputs[1] :: Types.Tensor).dtype
        end,
        inferDevice = function(): Types.Device
            return Enums.Device.CPU
        end,
    })
end
return {}
