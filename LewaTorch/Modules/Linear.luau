--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Linear
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type ReleasableTensor = Tensor & { _releaseOnGraphFree: boolean? }
type DestroyableTensor = Tensor & { _destroyed: boolean? }
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module

local Linear = {}
Linear.__index = Linear
setmetatable(Linear, {__index = ModuleBase})

export type Linear = typeof(setmetatable({} :: {
    weight: Tensor,
    bias: Tensor?,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Linear)) & Module

function Linear.new(in_features: number, out_features: number, useBias: boolean?, rng: (() -> number)?): Linear
    -- Task 174br: a userdata in useBias was read as false and never raised.
    if useBias ~= nil and type(useBias) ~= "boolean" then
        error("Linear useBias must be true or false, got " .. type(useBias), 2)
    end
    -- Task 382: an optional rng makes construction independent of the shared math.random stream.
    rng = ModuleBase.ValidateRng(rng, "Linear")
    local rand = rng or math.random
    local self: Linear = setmetatable(ModuleBase.new("Linear"), Linear) :: Linear
    -- He/Kaiming uniform for now, simple uniform [-0.1,0.1]
    local weight = require(script.Parent.Parent.Core.Tensor.Tensor).new({out_features, in_features})
    -- Xavier uniform: std = sqrt(2/(in+out)), bulk span fill (no per-element set_)
    local std = math.sqrt(2 / (in_features + out_features))
    local xscale = std * math.sqrt(3)
    local total = out_features * in_features
    if not ModuleBase._skipInit then
    if weight.dtype == Types.Enums.DType.Float32 and total > 0 then
    local wStor = weight._storageHandle.storage
    local sp = wStor:GetSpans(0, total * 4)
    local si = 1
    local buf, off, rem = sp[1].buffer, sp[1].offset, sp[1].length
    local done, nextYield = 0, 1048576
    while done < total do
    local m = rem // 4
    assert(m >= 1, "Linear init: span holds no whole element")
    for k = 1, m do
    buffer.writef32(buf, off, (rand() * 2 - 1) * xscale)
    off += 4
    end
    done += m
    rem -= m * 4
    if done >= nextYield then
    nextYield += 1048576
    if coroutine.isyieldable() then task.wait() end
    end
    if done < total and rem == 0 then si += 1 local ssp = sp[si] buf, off, rem = ssp.buffer, ssp.offset, ssp.length end
    end
    else
    for i=1,out_features do
        for j=1,in_features do
            local v = (rand() * 2 - 1) * std * math.sqrt(3)
            weight:set_({i, j}, v)
        end
    end
    end
    end
    weight.requires_grad = true
    self:register_parameter("weight", weight)
    if useBias == nil or useBias == true then
        local bias = require(script.Parent.Parent.Core.Tensor.Tensor).new({out_features})
        bias:zero_()
        bias.requires_grad = true
        self:register_parameter("bias", bias)
    end
    return self
end

function Linear:forward(input: Tensor): Tensor
    if type(input) ~= "table" or input.shape == nil then
        error("Linear:forward: input must be a Tensor, got " .. type(input), 2)
    end
    local weight: Tensor = self._parameters["weight"]
    local bias: Tensor? = self._parameters["bias"]
    local out: Tensor
    local temps: {Tensor} = {}
    local function markTemp(v: Tensor): Tensor
        (v :: ReleasableTensor)._releaseOnGraphFree = true
        table.insert(temps, v)
        return v
    end
    local wt = markTemp(weight:t()) -- [in, out]
    if input.ndim == 1 then
        -- Sweep fix: matmul requires 2D operands, so go straight through [1, in].
        local inp2 = markTemp(input:unsqueeze(1)) -- [1, in]
        local res2 = inp2:matmul(wt) -- [1, out]
        out = res2:squeeze(1)
    elseif input.ndim == 2 then
        -- [batch, in] @ [in, out] = [batch, out], bias fused via addmm
        if bias ~= nil then
            local bExpMod = markTemp(markTemp(bias:unsqueeze(1)):expand({input.shape[1], bias.shape[1]}))
            out = bExpMod:addmm(input, wt)
        else
            out = input:matmul(wt)
        end
    else
        error("Linear:forward only supports 1D or 2D input, got ndim " .. input.ndim)
    end
    if bias ~= nil and out.ndim == 1 then
        out = out:add(bias)
    end
    -- When out has a backward graph, the marked views (including a frozen weight's
    -- transpose) stay alive until Autograd.Backward frees the graph. Without a graph
    -- no backward will run, so release them now.
    if rawget(out, "_backward") == nil then
        for _, v in ipairs(temps) do
            local vv = v :: DestroyableTensor
            if not vv._destroyed then vv:destroy() end
        end
    end
    return out
end

Linear.__call = ModuleBase.__call

return Linear
