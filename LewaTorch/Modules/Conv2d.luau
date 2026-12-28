--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Conv2d
--
-- 2D convolution over [N, C_in, H, W] with PyTorch weight layout
-- [C_out, C_in, KH, KW]. Xavier-uniform init, zero bias.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local Conv2d = {}
Conv2d.__index = Conv2d
setmetatable(Conv2d, {__index = ModuleBase})

export type Conv2d = typeof(setmetatable({} :: {
    in_channels: number,
    out_channels: number,
    kernel_size: number,
    stride: number,
    padding: number,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  Conv2d)) & Module

function Conv2d.new(in_channels: number, out_channels: number, kernel_size: number, stride: number?, padding: number?, useBias: boolean?, rng: (() -> number)?): Conv2d
    -- Task 174br: a userdata in useBias was read as false and never raised.
    if useBias ~= nil and type(useBias) ~= "boolean" then
        error("Conv2d useBias must be true or false, got " .. type(useBias), 2)
    end
    -- Task 382: an optional rng makes construction independent of the shared math.random stream.
    rng = ModuleBase.ValidateRng(rng, "Conv2d")
    local rand = rng or math.random
    assert(type(in_channels) == "number" and in_channels >= 1 and in_channels % 1 == 0, "Conv2d in_channels must be a positive integer, got " .. tostring(in_channels))
    assert(type(out_channels) == "number" and out_channels >= 1 and out_channels % 1 == 0, "Conv2d out_channels must be a positive integer, got " .. tostring(out_channels))
    assert(type(kernel_size) == "number" and kernel_size >= 1 and kernel_size % 1 == 0, "Conv2d kernel_size must be a positive integer, got " .. tostring(kernel_size))
    local s = stride or 1
    assert(type(s) == "number" and s >= 1 and s % 1 == 0, "Conv2d stride must be a positive integer, got " .. tostring(s))
    local pd = padding or 0
    assert(type(pd) == "number" and pd >= 0 and pd % 1 == 0, "Conv2d padding must be a non-negative integer, got " .. tostring(pd))
    local self: Conv2d = setmetatable(ModuleBase.new("Conv2d"), Conv2d) :: Conv2d
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = kernel_size
    self.stride = s
    self.padding = pd
    local fanIn = in_channels * kernel_size * kernel_size
    local fanOut = out_channels * kernel_size * kernel_size
    local std = math.sqrt(2 / (fanIn + fanOut))
    local xscale = std * math.sqrt(3)
    local weight = TensorMod.new({out_channels, in_channels, kernel_size, kernel_size})
    if not ModuleBase._skipInit then
        local total = out_channels * in_channels * kernel_size * kernel_size
        if weight.dtype == Types.Enums.DType.Float32 and total > 0 then
            local storage = weight._storageHandle.storage
            local spans = storage:GetSpans(0, total * 4)
            local si = 1
            local sp = spans[1]
            local buf, off, rem = sp.buffer, sp.offset, sp.length
            local done, nextYield = 0, 1048576
            while done < total do
                if rem < 4 then
                    si += 1
                    local nxt = spans[si]
                    buf, off, rem = nxt.buffer, nxt.offset, nxt.length
                end
                local m = rem // 4
                for _ = 1, m do
                    buffer.writef32(buf, off, (rand() * 2 - 1) * xscale)
                    off += 4
                end
                done += m
                rem -= m * 4
                if done >= nextYield then
                    nextYield += 1048576
                    if coroutine.isyieldable() then task.wait() end
                end
            end
        else
            for o = 1, out_channels do
                for i = 1, in_channels do
                    for kh = 1, kernel_size do
                        for kw = 1, kernel_size do
                            weight:set_({o, i, kh, kw}, (rand() * 2 - 1) * xscale)
                        end
                    end
                end
            end
        end
    end
    weight.requires_grad = true
    self:register_parameter("weight", weight)
    if useBias == nil or useBias == true then
        local bias = TensorMod.new({out_channels})
        bias:zero_()
        bias.requires_grad = true
        self:register_parameter("bias", bias)
    end
    return self
end

function Conv2d:forward(input: Tensor): Tensor
    local s = self :: Conv2d
    assert(input.ndim == 4, "Conv2d needs 4D [N,C,H,W] input")
    assert(input.shape[2] == s.in_channels, "Conv2d C_in mismatch")
    local weight: Tensor = s._parameters["weight"]
    local bias: Tensor? = s._parameters["bias"]
    return Functional.conv2d(input, weight, bias, s.stride, s.padding)
end

Conv2d.__call = ModuleBase.__call

return Conv2d
