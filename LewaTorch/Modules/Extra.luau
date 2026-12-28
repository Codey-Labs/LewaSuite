--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra  additional torch.nn.modules classes
--
-- Merged into LewaTorch.Modules by Modules/init.luau. Every class
-- inherits the base Module (parameters, buffers, modules, train/eval,
-- state_dict) and composes existing Tensor / Functional primitives.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
export type NumberOrTable = number | { number }
export type ParameterData = Tensor | number | { [number]: ParameterData } | { [string]: ParameterData }
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local Functional = require(script.Parent.Parent.NN.Functional)
local Activations = require(script.Parent.Parent.NN.Activations)
local Norm = require(script.Parent.Parent.NN.Norm)
local ExtraC = require(script.Parent.Parent.ExtraCommon)

local M = {}

export type ClassLike = {
    __index: ClassLike?,
    __call: ((self: ClassLike, ...RuntimeValue) -> RuntimeValue)?,
}


local function newClass(name: string)
    local Cls = {}
    Cls.__index = Cls
    setmetatable(Cls, { __index = ModuleBase })
    Cls.__call = ModuleBase.__call
    return Cls
end

local function newOf(Cls: ClassLike, name: string): Module
    return setmetatable(ModuleBase.new(name), Cls) :: Module
end

local function fillRandom(weight: Tensor, bound: number)
    local st = {}
    local acc = 1
    for d = #weight.shape, 1, -1 do st[d] = acc; acc *= weight.shape[d] end
    for i = 1, weight.numel do
        local rem = i - 1
        local coords = table.create(#weight.shape)
        for d = 1, #weight.shape do
            local c = rem // st[d]
            rem -= c * st[d]
            coords[d] = c + 1
        end
        weight:set_(coords, (math.random() * 2 - 1) * bound)
    end
end

local function addWeightParam(self: Module, weight: Tensor): ()
    weight.requires_grad = true
    self:register_parameter("weight", weight)
end

local function paramOrNil(self: Module, name: string): Tensor?
    return self._parameters[name]
end

local function scalarOrPair(v: NumberOrTable, labels: string): number | { number }
    if type(v) == "number" then return v end
    assert(type(v) == "table" and #v >= 1, labels .. " must be a number or table")
    return v
end

local function firstInt(v: NumberOrTable): number
    if type(v) == "table" then return v[1] end
    return v
end

local function batchFirstToInternal(input: Tensor, batch_first: boolean?): Tensor
    -- LewaTorch uses [B, T, E] by default (like Modules.LSTM); a caller that
    -- explicitly passes batch_first=false gets PyTorch's [T, B, E] layout
    -- converted here. Returned outputs are always [B, T, H].
    if batch_first == false then
        return input:transpose(1, 2):contiguous()
    end
    return input
end

--////////////////////////////////////////////////////////////////////
-- Parameter, Identity, Flatten, Module containers
--////////////////////////////////////////////////////////////////////

local Parameter = {}
Parameter.new = function(data: ParameterData, requiresGrad: boolean?): Tensor
    local t: Tensor
    if type(data) == "table" and data.shape ~= nil and data.numel ~= nil then
        t = data:clone()
    elseif type(data) == "number" then
        t = TensorMod.new({})
        t:fill_(data)
    elseif type(data) == "table" then
        t = require(script.Parent.Parent.Extra).as_tensor(data)
    else
        error("Parameter: expected a Tensor, number, or nested table")
    end
    if requiresGrad ~= false then t.requires_grad = true end
    return t
end
setmetatable(Parameter, { __call = function(_: typeof(Parameter), data: ParameterData, requiresGrad: boolean?): Tensor return Parameter.new(data, requiresGrad) end })
M.Parameter = Parameter

local Identity = newClass("Identity")
function Identity.new(): Module
    return newOf(Identity, "Identity")
end
function Identity:forward(input: Tensor): Tensor
    if not ExtraC.isTensor(input) then
        error("Identity:forward: input must be a Tensor, got " .. typeof(input), 2)
    end
    return input
end
M.Identity = Identity

local Flatten = newClass("Flatten")
function Flatten.new(start_dim: number?, end_dim: number?): Module
    for name, v in ipairs({ start_dim, end_dim }) do
        local label = if name == 1 then "start_dim" else "end_dim"
        if v ~= nil then
            assert(type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge and v == math.floor(v),
                "Flatten " .. label .. " must be an integer, got " .. tostring(v))
        end
    end
    local self = newOf(Flatten, "Flatten")
    self.start_dim = start_dim or 1
    self.end_dim = end_dim
    return self
end
function Flatten:forward(input: Tensor): Tensor
    assert(type(input) == "table" and input.shape ~= nil, "Flatten: input must be a Tensor, got " .. type(input))
    local nd = input.ndim
    local s = self.start_dim
    if s < 0 then s = nd + s + 1 end
    local e = self.end_dim
    if e == nil then e = nd elseif e < 0 then e = nd + e + 1 end
    if s < 1 or s > nd or e < 1 or e > nd or s > e then
        error("Flatten: start_dim=" .. s .. " and end_dim=" .. e .. " are out of range for input with ndim=" .. nd .. " (need 1 <= start_dim <= end_dim <= ndim)", 2)
    end
    return input:flatten(s, e)
end
M.Flatten = Flatten

local Unflatten = newClass("Unflatten")
function Unflatten.new(dim: number, unflattened_size: NumberOrTable): Module
    assert(type(dim) == "number" and dim == dim and dim ~= math.huge and dim ~= -math.huge and dim == math.floor(dim),
        "Unflatten dim must be an integer, got " .. tostring(dim))
    assert(type(unflattened_size) == "table" and #unflattened_size >= 1, "Unflatten unflattened_size must be a non-empty table of integers")
    local minusOnes = 0
    for i, v in ipairs(unflattened_size) do
        assert(type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge and v == math.floor(v),
            "Unflatten unflattened_size entry " .. i .. " must be an integer, got " .. tostring(v))
        if v == -1 then
            minusOnes += 1
            assert(minusOnes <= 1, "Unflatten unflattened_size can contain at most one -1")
        else
            assert(v >= 1, "Unflatten unflattened_size entry " .. i .. " must be positive or -1, got " .. tostring(v))
        end
    end
    local self = newOf(Unflatten, "Unflatten")
    self.dim = dim
    self.size = unflattened_size
    return self
end
function Unflatten:forward(input: Tensor): Tensor
    assert(type(input) == "table" and input.shape ~= nil, "Unflatten: input must be a Tensor, got " .. type(input))
    local nd = input.ndim
    local d = self.dim
    if d < 0 then d = nd + d + 1 end
    if d < 1 or d > nd then
        error("Unflatten: dim=" .. self.dim .. " is out of range for input with ndim=" .. nd, 2)
    end
    local dimSize = input.shape[d]
    local product = 1
    for _, v in ipairs(self.size) do
        if v ~= -1 then product *= v end
    end
    if product == 0 or dimSize % product ~= 0 then
        error("Unflatten: input dimension " .. d .. " has size " .. dimSize .. ", which cannot be unflattened to size [" .. table.concat(self.size, "x") .. "]", 2)
    end
    local shape = {}
    for i = 1, d - 1 do shape[#shape + 1] = input.shape[i] end
    for _, v in ipairs(self.size) do
        shape[#shape + 1] = if v == -1 then dimSize // product else v
    end
    for i = d + 1, nd do shape[#shape + 1] = input.shape[i] end
    return input:reshape(shape)
end
M.Unflatten = Unflatten

local ModuleList = newClass("ModuleList")
function ModuleList.new(modules: { Module }?): Module
    local self = newOf(ModuleList, "ModuleList")
    self._list = {}
    if modules ~= nil then
        for i = 1, #modules do self:append(modules[i]) end
    end
    return self
end
function ModuleList:append(mod: Module): Module
    assert(type(mod) == "table" and mod.forward ~= nil, "ModuleList:append expects a Module")
    local idx = #self._list + 1
    table.insert(self._list, mod)
    self:register_module(tostring(idx), mod)
    return self
end
function ModuleList:extend(mods: { Module }): Module
    for i = 1, #mods do self:append(mods[i]) end
    return self
end
function ModuleList:get(index: number)
    return self._list[index]
end
function ModuleList:forward(input: RuntimeValue): RuntimeValue
    local out = input
    for _, m in ipairs(self._list) do out = m:forward(out) end
    return out
end
ModuleList.__len = function(self: { _list: { Module } }): number return #self._list end
M.ModuleList = ModuleList

local ModuleDict = newClass("ModuleDict")
function ModuleDict.new(modules: { [string]: Module }?): Module
    local self = newOf(ModuleDict, "ModuleDict")
    self._dict = {}
    self._keys = {}
    if modules ~= nil then
        for k, mod in pairs(modules) do self:set(k, mod) end
    end
    return self
end
function ModuleDict:set(key: string, mod: Module): Module
    assert(type(mod) == "table" and mod.forward ~= nil, "ModuleDict:set expects a Module")
    if self._dict[key] == nil then table.insert(self._keys, key) end
    self._dict[key] = mod
    self:register_module(tostring(key), mod)
    return self
end
function ModuleDict:get(key: string) return self._dict[key] end
function ModuleDict:keys() return table.clone(self._keys) end
function ModuleDict:items()
    local out = {}
    for _, k in ipairs(self._keys) do out[#out + 1] = { k, self._dict[k] } end
    return out
end
function ModuleDict:forward(input: RuntimeValue): RuntimeValue
    local out = input
    for _, k in ipairs(self._keys) do out = self._dict[k]:forward(out) end
    return out
end
ModuleDict.__len = function(self: { _keys: { string } }): number return #self._keys end
M.ModuleDict = ModuleDict

local ParameterList = newClass("ParameterList")
function ParameterList.new(params: { Tensor }?): Module
    local self = newOf(ParameterList, "ParameterList")
    self._list = {}
    if params ~= nil then
        for i = 1, #params do self:append(params[i]) end
    end
    return self
end
function ParameterList:append(p: Tensor)
    assert(type(p) == "table" and p.shape ~= nil, "ParameterList:append expects a Tensor")
    local idx = #self._list + 1
    table.insert(self._list, p)
    self:register_parameter(tostring(idx), p)
    return self
end
function ParameterList:extend(ps: { Tensor }): Module
    for i = 1, #ps do self:append(ps[i]) end
    return self
end
function ParameterList:get(index: number) return self._list[index] end
ParameterList.__len = function(self: { _list: { Tensor } }): number return #self._list end
M.ParameterList = ParameterList

local ParameterDict = newClass("ParameterDict")
function ParameterDict.new(params: { [string]: Tensor }?): Module
    local self = newOf(ParameterDict, "ParameterDict")
    self._dict = {}
    self._keys = {}
    if params ~= nil then
        for k, p in pairs(params) do self:set(k, p) end
    end
    return self
end
function ParameterDict:set(key: string, p: Tensor)
    assert(type(p) == "table" and p.shape ~= nil, "ParameterDict:set expects a Tensor")
    if self._dict[key] == nil then table.insert(self._keys, key) end
    self._dict[key] = p
    self:register_parameter(tostring(key), p)
    return self
end
function ParameterDict:get(key: string) return self._dict[key] end
function ParameterDict:keys() return table.clone(self._keys) end
ParameterDict.__len = function(self: { _keys: { string } }): number return #self._keys end
M.ParameterDict = ParameterDict

--////////////////////////////////////////////////////////////////////
-- Convolutions and transposed convolutions
--////////////////////////////////////////////////////////////////////

local Conv1d = newClass("Conv1d")
function Conv1d.new(in_channels: number, out_channels: number, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, dilation: NumberOrTable?, groups: number?, useBias: boolean?, padding_mode: string?): Module
    assert(in_channels >= 1 and out_channels >= 1 and groups ~= 0, "Conv1d: invalid channels/groups")
    local g = groups or 1
    assert(in_channels % g == 0 and out_channels % g == 0, "Conv1d: channels must be divisible by groups")
    local k = firstInt(kernel_size)
    local self = newOf(Conv1d, "Conv1d")
    self.in_channels, self.out_channels = in_channels, out_channels
    self.kernel_size, self.stride, self.padding, self.dilation = k, stride or 1, padding or 0, dilation or 1
    self.groups, self.padding_mode = g, padding_mode or "zeros"
    local weight = TensorMod.new({ out_channels, in_channels // g, k })
    local bound = math.sqrt(1 / (in_channels // g * k))
    fillRandom(weight, bound)
    addWeightParam(self, weight)
    if useBias ~= false then
        local bias = TensorMod.new({ out_channels })
        bias:zero_()
        bias.requires_grad = true
        self:register_parameter("bias", bias)
    end
    return self
end
function Conv1d:forward(input: Tensor): Tensor
    return Functional.conv1d(input, self._parameters["weight"], self._parameters["bias"], self.stride, self.padding, self.dilation, self.groups)
end
M.Conv1d = Conv1d

local Conv3d = newClass("Conv3d")
function Conv3d.new(in_channels: number, out_channels: number, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, dilation: NumberOrTable?, groups: number?, useBias: boolean?, padding_mode: string?): Module
    assert(in_channels >= 1 and out_channels >= 1, "Conv3d: invalid channels")
    local g = groups or 1
    assert(in_channels % g == 0 and out_channels % g == 0, "Conv3d: channels must be divisible by groups")
    local kd, kh, kw
    if type(kernel_size) == "table" then
        kd, kh, kw = kernel_size[1], kernel_size[2] or kernel_size[1], kernel_size[3] or kernel_size[1]
    else
        kd, kh, kw = kernel_size, kernel_size, kernel_size
    end
    local self = newOf(Conv3d, "Conv3d")
    self.in_channels, self.out_channels = in_channels, out_channels
    self.kernel_size, self.stride, self.padding, self.dilation = kernel_size, stride or 1, padding or 0, dilation or 1
    self.groups, self.padding_mode = g, padding_mode or "zeros"
    local weight = TensorMod.new({ out_channels, in_channels // g, kd, kh, kw })
    local bound = math.sqrt(1 / (in_channels // g * kd * kh * kw))
    fillRandom(weight, bound)
    addWeightParam(self, weight)
    if useBias ~= false then
        local bias = TensorMod.new({ out_channels })
        bias:zero_()
        bias.requires_grad = true
        self:register_parameter("bias", bias)
    end
    return self
end
function Conv3d:forward(input: Tensor): Tensor
    return Functional.conv3d(input, self._parameters["weight"], self._parameters["bias"], self.stride, self.padding, self.dilation, self.groups)
end
M.Conv3d = Conv3d

local ConvTranspose2d = newClass("ConvTranspose2d")
function ConvTranspose2d.new(in_channels: number, out_channels: number, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_padding: NumberOrTable?, groups: number?, useBias: boolean?, dilation: NumberOrTable?, padding_mode: string?): Module
    assert(in_channels >= 1 and out_channels >= 1, "ConvTranspose2d: invalid channels")
    local g = groups or 1
    assert(in_channels % g == 0 and out_channels % g == 0, "ConvTranspose2d: channels must be divisible by groups")
    local kh, kw
    if type(kernel_size) == "table" then kh, kw = kernel_size[1], kernel_size[2] or kernel_size[1]
    else kh, kw = kernel_size, kernel_size end
    local self = newOf(ConvTranspose2d, "ConvTranspose2d")
    self.in_channels, self.out_channels = in_channels, out_channels
    self.kernel_size, self.stride, self.padding, self.output_padding = kernel_size, stride or 1, padding or 0, output_padding or 0
    self.groups, self.dilation, self.padding_mode = g, dilation or 1, padding_mode or "zeros"
    local weight = TensorMod.new({ in_channels, out_channels // g, kh, kw })
    local bound = math.sqrt(1 / ((in_channels // g) * kh * kw))
    fillRandom(weight, bound)
    addWeightParam(self, weight)
    if useBias ~= false then
        local bias = TensorMod.new({ out_channels })
        bias:zero_()
        bias.requires_grad = true
        self:register_parameter("bias", bias)
    end
    return self
end
function ConvTranspose2d:forward(input: Tensor): Tensor
    return Functional.conv_transpose2d(input, self._parameters["weight"], self._parameters["bias"], self.stride, self.padding, self.output_padding, self.groups, self.dilation)
end
M.ConvTranspose2d = ConvTranspose2d

--////////////////////////////////////////////////////////////////////
-- Pooling
--////////////////////////////////////////////////////////////////////

local MaxPool2d = newClass("MaxPool2d")
function MaxPool2d.new(kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, dilation: NumberOrTable?, return_indices: boolean?, ceil_mode: boolean?): Module
    local self = newOf(MaxPool2d, "MaxPool2d")
    self.kernel_size, self.stride, self.padding = kernel_size, stride, padding or 0
    self.dilation, self.return_indices, self.ceil_mode = dilation or 1, return_indices == true, ceil_mode == true
    return self
end
function MaxPool2d:forward(input: Tensor): Tensor
    local dil = if self.dilation ~= 1 then self.dilation else nil
    return Functional.max_pool2d(input, self.kernel_size, self.stride, self.padding, dil, self.ceil_mode)
end
M.MaxPool2d = MaxPool2d

local AvgPool2d = newClass("AvgPool2d")
function AvgPool2d.new(kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, ceil_mode: boolean?, count_include_pad: boolean?, divisor_override: number?): Module
    local self = newOf(AvgPool2d, "AvgPool2d")
    self.kernel_size, self.stride, self.padding = kernel_size, stride, padding or 0
    self.ceil_mode = ceil_mode == true
    self.count_include_pad = if count_include_pad == nil then true else count_include_pad
    return self
end
function AvgPool2d:forward(input: Tensor): Tensor
    return Functional.avg_pool2d(input, self.kernel_size, self.stride, self.padding, self.ceil_mode, self.count_include_pad)
end
M.AvgPool2d = AvgPool2d

local AdaptiveAvgPool2d = newClass("AdaptiveAvgPool2d")
function AdaptiveAvgPool2d.new(output_size: NumberOrTable): Module
    local self = newOf(AdaptiveAvgPool2d, "AdaptiveAvgPool2d")
    self.output_size = output_size
    return self
end
function AdaptiveAvgPool2d:forward(input: Tensor): Tensor
    local os = self.output_size
    local size = if type(os) == "table" then os else { os, os }
    return Functional.adaptive_avg_pool2d(input, size)
end
M.AdaptiveAvgPool2d = AdaptiveAvgPool2d

local AdaptiveMaxPool2d = newClass("AdaptiveMaxPool2d")
function AdaptiveMaxPool2d.new(output_size: NumberOrTable): Module
    local self = newOf(AdaptiveMaxPool2d, "AdaptiveMaxPool2d")
    self.output_size = output_size
    return self
end
function AdaptiveMaxPool2d:forward(input: Tensor): Tensor
    local os = self.output_size
    local size = if type(os) == "table" then os else { os, os }
    return Functional.adaptive_max_pool2d(input, size)
end
M.AdaptiveMaxPool2d = AdaptiveMaxPool2d

--////////////////////////////////////////////////////////////////////
-- Normalization
--////////////////////////////////////////////////////////////////////

local function reduceKeep(t: Tensor, dims: {number}, how: string): Tensor
    local out = t
    for i = #dims, 1, -1 do
        if how == "mean" then out = out:mean(dims[i], true)
        else out = out:mean(dims[i], true) end
    end
    return out
end

local function makeChannelShape(ndim: number, channels: number): {number}
    local shape = table.create(ndim, 1)
    shape[2] = channels
    return shape
end

local function normForward(input: Tensor, self: Module, reduceDims: {number}, useRunning: boolean): Tensor
    local training = self:is_training()
    local channels = self.num_features
    local chShape = makeChannelShape(input.ndim, channels)
    local mean: Tensor
    local invStdMaster: Tensor
    local var: Tensor
    if useRunning and (not training) and self._buffers["running_mean"] ~= nil then
        mean = self._buffers["running_mean"]:reshape(chShape)
        var = self._buffers["running_var"]:reshape(chShape)
    else
        -- compute mean over the reduce dims (descending, keepdim)
        mean = input
        for i = #reduceDims, 1, -1 do mean = mean:mean(reduceDims[i], true) end
        local centered = input:sub(mean)
        var = centered:mul(centered)
        for i = #reduceDims, 1, -1 do var = var:mean(reduceDims[i], true) end
        if training and useRunning and self._buffers["running_mean"] ~= nil then
            local rm = mean:reshape({ channels })
            local rv = var:reshape({ channels })
            local momentum = self.momentum
            local rmBuf = self._buffers["running_mean"]
            local rvBuf = self._buffers["running_var"]
            local n = 1
            for _, d in ipairs(reduceDims) do n *= input.shape[d] end
            local rvUnbiased = if n > 1 then rv:mul(n / (n - 1)) else rv
            ConfigMod.DoWithGrad(false, function()
                rmBuf:copy_(rmBuf:mul(1 - momentum):add(rm:mul(momentum)))
                rvBuf:copy_(rvBuf:mul(1 - momentum):add(rvUnbiased:mul(momentum)))
            end)
            local nbt = self._buffers["num_batches_tracked"]
            if nbt ~= nil then
                ConfigMod.DoWithGrad(false, function() nbt:fill_((nbt:item() or 0) + 1) end)
            end
        end
    end
    local out = input:sub(mean):div(var:add(self.eps):sqrt())
    local weight = self._parameters["weight"]
    local bias = self._parameters["bias"]
    if weight ~= nil then out = out:mul(weight:reshape(chShape)) end
    if bias ~= nil then out = out:add(bias:reshape(chShape)) end
    return out
end

local function initNormClass(Cls: ClassLike, name: string, num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?, useRunning: boolean, inputDims: {number}): Module
    local self = newOf(Cls, name)
    self.num_features = num_features
    self.eps = eps or 1e-5
    self.momentum = momentum or 0.1
    self.affine = if affine == nil then (useRunning == true) else affine
    self.track_running_stats = if track_running_stats == nil then useRunning else track_running_stats
    if self.affine then
        local w = TensorMod.new({ num_features }); w:fill_(1); w.requires_grad = true
        self:register_parameter("weight", w)
        local b = TensorMod.new({ num_features }); b:zero_(); b.requires_grad = true
        self:register_parameter("bias", b)
    end
    if useRunning and self.track_running_stats then
        local rm = TensorMod.new({ num_features }); rm:zero_()
        self:register_buffer("running_mean", rm)
        local rv = TensorMod.new({ num_features }); rv:fill_(1)
        self:register_buffer("running_var", rv)
        local nbt = TensorMod.new({}); nbt:zero_()
        self:register_buffer("num_batches_tracked", nbt)
    end
    self._reduceDims = inputDims
    self._useRunning = useRunning
    return self
end

local BatchNorm1d = newClass("BatchNorm1d")
function BatchNorm1d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    return initNormClass(BatchNorm1d, "BatchNorm1d", num_features, eps, momentum, affine, track_running_stats, true, { 1 })
end
function BatchNorm1d:forward(input: Tensor): Tensor
    assert(input.ndim == 2 or input.ndim == 3, "BatchNorm1d expects 2-D or 3-D input")
    local dims = if input.ndim == 2 then { 1 } else { 1, 3 }
    return normForward(input, self, dims, self._useRunning)
end
M.BatchNorm1d = BatchNorm1d

local BatchNorm2d = newClass("BatchNorm2d")
function BatchNorm2d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    return initNormClass(BatchNorm2d, "BatchNorm2d", num_features, eps, momentum, affine, track_running_stats, true, { 1, 3, 4 })
end
function BatchNorm2d:forward(input: Tensor): Tensor
    assert(input.ndim == 4, "BatchNorm2d expects 4-D input [N,C,H,W]")
    return normForward(input, self, { 1, 3, 4 }, self._useRunning)
end
M.BatchNorm2d = BatchNorm2d

local GroupNorm = newClass("GroupNorm")
function GroupNorm.new(num_groups: number, num_channels: number, eps: number?, affine: boolean?): Module
    assert(num_groups >= 1 and num_channels % num_groups == 0, "GroupNorm: channels must be divisible by num_groups")
    local self = newOf(GroupNorm, "GroupNorm")
    self.num_groups, self.num_channels = num_groups, num_channels
    self.eps = eps or 1e-5
    local useAffine = if affine == nil then true else affine
    if useAffine then
        local w = TensorMod.new({ num_channels }); w:fill_(1); w.requires_grad = true
        self:register_parameter("weight", w)
        local b = TensorMod.new({ num_channels }); b:zero_(); b.requires_grad = true
        self:register_parameter("bias", b)
    end
    return self
end
function GroupNorm:forward(input: Tensor): Tensor
    local chShape = makeChannelShape(input.ndim, self.num_channels)
    local w = self._parameters["weight"]
    local b = self._parameters["bias"]
    return Norm.group_norm(input, self.num_groups,
        if w ~= nil then w:reshape(chShape) else nil,
        if b ~= nil then b:reshape(chShape) else nil, self.eps)
end
M.GroupNorm = GroupNorm

local InstanceNorm2d = newClass("InstanceNorm2d")
function InstanceNorm2d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    local self = initNormClass(InstanceNorm2d, "InstanceNorm2d", num_features, eps, momentum, affine, track_running_stats, track_running_stats == true, { 3, 4 })
    return self
end
function InstanceNorm2d:forward(input: Tensor): Tensor
    assert(input.ndim == 4, "InstanceNorm2d expects 4-D input [N,C,H,W]")
    return normForward(input, self, { 3, 4 }, self._useRunning)
end
M.InstanceNorm2d = InstanceNorm2d

--////////////////////////////////////////////////////////////////////
-- Dropout variants
--////////////////////////////////////////////////////////////////////

local function channelDropout(input: Tensor, p: number, training: boolean, spatialDims: number)
    if not training or p == 0 then return input end
    if p == 1 then return input:mul(0) end
    local chDim = if input.ndim >= 3 then 2 else input.ndim
    local keep = 1 - p
    local scale = 1 / keep
    local nd = input.ndim
    local shape = input.shape
    local st = {}
    local acc = 1
    for i = nd, 1, -1 do st[i] = acc; acc *= shape[i] end
    local mask = TensorMod.new(shape)
    local decisions = {}
    for i = 1, input.numel do
        local r2 = i - 1
        local coords = table.create(nd)
        for dd = 1, nd do
            local c = r2 // st[dd]
            r2 -= c * st[dd]
            coords[dd] = c + 1
        end
        local key = tostring(coords[chDim])
        if nd >= 2 and chDim ~= 1 then key = tostring(coords[1]) .. ":" .. key end
        if decisions[key] == nil then
            decisions[key] = if math.random() < keep then scale else 0
        end
        mask:set_(coords, decisions[key])
    end
    return input:mul(mask)
end

local Dropout1d = newClass("Dropout1d")
function Dropout1d.new(p: number?): Module
    local self = newOf(Dropout1d, "Dropout1d")
    self.p = p or 0.5
    assert(self.p >= 0 and self.p <= 1, "Dropout1d p must be in [0,1]")
    return self
end
function Dropout1d:forward(input: Tensor): Tensor
    return channelDropout(input, self.p, self:is_training(), 1)
end
M.Dropout1d = Dropout1d

local Dropout2d = newClass("Dropout2d")
function Dropout2d.new(p: number?): Module
    local self = newOf(Dropout2d, "Dropout2d")
    self.p = p or 0.5
    assert(self.p >= 0 and self.p <= 1, "Dropout2d p must be in [0,1]")
    return self
end
function Dropout2d:forward(input: Tensor): Tensor
    return channelDropout(input, self.p, self:is_training(), 2)
end
M.Dropout2d = Dropout2d

local Dropout3d = newClass("Dropout3d")
function Dropout3d.new(p: number?): Module
    local self = newOf(Dropout3d, "Dropout3d")
    self.p = p or 0.5
    assert(self.p >= 0 and self.p <= 1, "Dropout3d p must be in [0,1]")
    return self
end
function Dropout3d:forward(input: Tensor): Tensor
    return channelDropout(input, self.p, self:is_training(), 3)
end
M.Dropout3d = Dropout3d

--////////////////////////////////////////////////////////////////////
-- EmbeddingBag
--////////////////////////////////////////////////////////////////////

local EmbeddingBag = newClass("EmbeddingBag")
function EmbeddingBag.new(num_embeddings: number, embedding_dim: number, mode: string?, include_last_offset: boolean?, padding_idx: number?): Module
    assert(num_embeddings >= 1 and embedding_dim >= 1, "EmbeddingBag: invalid sizes")
    local self = newOf(EmbeddingBag, "EmbeddingBag")
    self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
    self.mode = mode or "mean"
    assert(self.mode == "mean" or self.mode == "sum" or self.mode == "max", "EmbeddingBag: mode must be mean, sum, or max")
    self.include_last_offset = include_last_offset == true
    local weight = TensorMod.new({ num_embeddings, embedding_dim })
    fillRandom(weight, 0.1)
    addWeightParam(self, weight)
    return self
end
local function toIndexTensor(values: {number}, maxN: number, what: string): Tensor
    local idx = TensorMod.new({ #values }, { dtype = Enums.DType.Int64 })
    for i = 1, #values do
        local v = values[i]
        assert(type(v) == "number" and v == math.floor(v) and v >= 1 and v <= maxN,
            string.format("EmbeddingBag: %s token ids must be integers in 1..%d, got %s", what, maxN, tostring(v)))
        idx:set_({ i }, v)
    end
    return idx
end

function EmbeddingBag:_bagReduce(emb: Tensor, weights: Tensor?): Tensor
    if weights ~= nil then
        emb = emb:mul(weights:reshape({ weights.shape[1], 1 }))
    end
    local L = emb.shape[1]
    if L == 0 then
        return TensorMod.new({ self.embedding_dim })
    end
    if self.mode == "sum" then
        return emb:sum(1, true):squeeze(1)
    elseif self.mode == "mean" then
        return emb:sum(1, true):div(L):squeeze(1)
    end
    local mx = emb:max(1, true)
    return mx:squeeze(1)
end
function EmbeddingBag:_bagEmbed(indices: Tensor, weights: Tensor?): Tensor
    local emb = self._parameters["weight"]:index_select(1, indices)
    return self:_bagReduce(emb, weights)
end
function EmbeddingBag:forward(input: Tensor, offsets: Tensor | { number }?, per_sample_weights: Tensor?): Tensor
    local weight = self._parameters["weight"]
    if input.ndim == 2 then
        local rows = {}
        for i = 1, input.shape[1] do
            local vals = table.create(input.shape[2])
            for j = 1, input.shape[2] do vals[j] = input:get({ i, j }) end
            local idx = toIndexTensor(vals, self.num_embeddings, "2-D input")
            local w = if per_sample_weights ~= nil then per_sample_weights:select(1, i) else nil
            rows[i] = self:_bagEmbed(idx, w)
        end
        assert(#rows > 0, "EmbeddingBag: empty input")
        if #rows == 1 then
            return rows[1]:unsqueeze(1)
        end
        local r = {}
        for i = 2, #rows do r[#r + 1] = rows[i] end
        return rows[1]:stack(r, 1)
    end
    assert(input.ndim == 1, "EmbeddingBag expects 1-D or 2-D input")
    local total = input.shape[1]
    local vals = table.create(total)
    for i = 1, total do vals[i] = input:get({ i }) end
    local idx = toIndexTensor(vals, self.num_embeddings, "1-D input")
    local offs: {number}
    if offsets == nil then
        offs = { 0 }
    elseif ExtraC.isTensor(offsets) then
        local ov = ExtraC.flatTable(offsets)
        offs = table.create(#ov)
        for i = 1, #ov do offs[i] = ov[i] end
    elseif type(offsets) == "table" then
        offs = {}
        for i = 1, #offsets do offs[i] = offsets[i] end
    else
        error("EmbeddingBag: offsets must be a tensor or a table")
    end
    for i = 1, #offs do
        assert(type(offs[i]) == "number" and offs[i] == math.floor(offs[i]),
            "EmbeddingBag: offsets must be integers")
    end
    local bagCount = if self.include_last_offset and #offs > 1 then #offs - 1 else #offs
    local rows = {}
    for i = 1, bagCount do
        -- PyTorch offsets are 0-based start positions; input indices are 1-based here.
        local s = offs[i] + 1
        local e = if i < #offs then offs[i + 1] else total
        local len = e - s + 1
        if len > 0 then
            local slice = idx:narrow(1, s, len)
            local w = if per_sample_weights ~= nil then per_sample_weights:narrow(1, s, len) else nil
            rows[#rows + 1] = self:_bagEmbed(slice, w)
        end
    end
    assert(#rows > 0, "EmbeddingBag: no bags to reduce")
    if #rows == 1 then
        return rows[1]:unsqueeze(1)
    end
    local rest = {}
    for i = 2, #rows do rest[#rest + 1] = rows[i] end
    return rows[1]:stack(rest, 1)
end
M.EmbeddingBag = EmbeddingBag

--////////////////////////////////////////////////////////////////////
-- Activation and regularization modules
--////////////////////////////////////////////////////////////////////

local PReLU = newClass("PReLU")
function PReLU.new(num_parameters: number?, init: number?): Module
    local n = num_parameters or 1
    local self = newOf(PReLU, "PReLU")
    local w = TensorMod.new({ n })
    w:fill_(init or 0.25)
    addWeightParam(self, w)
    return self
end
function PReLU:forward(input: Tensor): Tensor
    return Activations.prelu(input, self._parameters["weight"])
end
M.PReLU = PReLU

local RReLU = newClass("RReLU")
function RReLU.new(lower: number?, upper: number?, inplace: boolean?): Module
    local self = newOf(RReLU, "RReLU")
    self.lower, self.upper, self.inplace = lower or 1 / 8, upper or 1 / 3, inplace == true
    return self
end
function RReLU:forward(input: Tensor): Tensor
    return Activations.rrelu(input, self.lower, self.upper, self:is_training())
end
M.RReLU = RReLU

local CELU = newClass("CELU")
function CELU.new(alpha: number?, inplace: boolean?): Module
    local self = newOf(CELU, "CELU")
    self.alpha, self.inplace = alpha or 1, inplace == true
    return self
end
function CELU:forward(input: Tensor): Tensor return Activations.celu(input, self.alpha) end
M.CELU = CELU

local SELU = newClass("SELU")
function SELU.new(inplace: boolean?): Module
    local self = newOf(SELU, "SELU")
    self.inplace = inplace == true
    return self
end
function SELU:forward(input: Tensor): Tensor return Activations.selu(input) end
M.SELU = SELU

local Hardtanh = newClass("Hardtanh")
function Hardtanh.new(min_val: number?, max_val: number?, inplace: boolean?): Module
    local self = newOf(Hardtanh, "Hardtanh")
    self.min_val, self.max_val, self.inplace = min_val or -1, max_val or 1, inplace == true
    return self
end
function Hardtanh:forward(input: Tensor): Tensor return Activations.hardtanh(input, self.min_val, self.max_val) end
M.Hardtanh = Hardtanh

local Hardsigmoid = newClass("Hardsigmoid")
function Hardsigmoid.new(inplace: boolean?): Module
    local self = newOf(Hardsigmoid, "Hardsigmoid")
    self.inplace = inplace == true
    return self
end
function Hardsigmoid:forward(input: Tensor): Tensor return Activations.hardsigmoid(input) end
M.Hardsigmoid = Hardsigmoid

local Hardswish = newClass("Hardswish")
function Hardswish.new(inplace: boolean?): Module
    local self = newOf(Hardswish, "Hardswish")
    self.inplace = inplace == true
    return self
end
function Hardswish:forward(input: Tensor): Tensor return Activations.hardswish(input) end
M.Hardswish = Hardswish

local Mish = newClass("Mish")
function Mish.new(inplace: boolean?): Module
    local self = newOf(Mish, "Mish")
    self.inplace = inplace == true
    return self
end
function Mish:forward(input: Tensor): Tensor return Activations.mish(input) end
M.Mish = Mish

local Softsign = newClass("Softsign")
function Softsign.new(): Module
    return newOf(Softsign, "Softsign")
end
function Softsign:forward(input: Tensor): Tensor return Activations.softsign(input) end
M.Softsign = Softsign

local LogSigmoid = newClass("LogSigmoid")
function LogSigmoid.new(): Module
    return newOf(LogSigmoid, "LogSigmoid")
end
function LogSigmoid:forward(input: Tensor): Tensor return Activations.logsigmoid(input) end
M.LogSigmoid = LogSigmoid

local GLU = newClass("GLU")
function GLU.new(dim: number?): Module
    if dim ~= nil and (type(dim) ~= "number" or dim ~= dim or dim ~= math.floor(dim) or dim == 0) then
        error("GLU dim must be a non-zero integer or nil, got " .. tostring(dim))
    end
    local self = newOf(GLU, "GLU")
    self.dim = dim or -1
    return self
end
function GLU:forward(input: Tensor): Tensor
    assert(type(input) == "table" and input.shape ~= nil, "GLU: input must be a Tensor, got " .. type(input))
    local d = self.dim
    if d < 0 then d = input.ndim + d + 1 end
    return Activations.glu(input, d)
end
M.GLU = GLU

local LogSoftmax = newClass("LogSoftmax")
function LogSoftmax.new(dim: number?): Module
    if dim ~= nil and (type(dim) ~= "number" or dim ~= dim or dim ~= math.floor(dim) or dim == 0) then
        error("LogSoftmax dim must be a non-zero integer or nil, got " .. tostring(dim))
    end
    local self = newOf(LogSoftmax, "LogSoftmax")
    self.dim = dim or -1
    return self
end
function LogSoftmax:forward(input: Tensor): Tensor
    assert(type(input) == "table" and input.shape ~= nil, "LogSoftmax: input must be a Tensor, got " .. type(input))
    local d = self.dim
    if d < 0 then d = input.ndim + d + 1 end
    return Activations.log_softmax(input, d)
end
M.LogSoftmax = LogSoftmax

local Bilinear = newClass("Bilinear")
function Bilinear.new(in1_features: number, in2_features: number, out_features: number, useBias: boolean?): Module
    assert(in1_features >= 1 and in2_features >= 1 and out_features >= 1, "Bilinear: invalid sizes")
    local self = newOf(Bilinear, "Bilinear")
    self.in1_features, self.in2_features, self.out_features = in1_features, in2_features, out_features
    local w = TensorMod.new({ out_features, in1_features, in2_features })
    fillRandom(w, math.sqrt(1 / in1_features))
    addWeightParam(self, w)
    if useBias ~= false then
        local b = TensorMod.new({ out_features })
        b:zero_(); b.requires_grad = true
        self:register_parameter("bias", b)
    end
    return self
end
function Bilinear:forward(input1: Tensor, input2: Tensor): Tensor
    return Functional.bilinear(input1, input2, self._parameters["weight"], self._parameters["bias"])
end
M.Bilinear = Bilinear

--////////////////////////////////////////////////////////////////////
-- Padding modules
--////////////////////////////////////////////////////////////////////

local function normalizePadding(padding: NumberOrTable, dims: number): {number}
    local want = dims * 2
    if type(padding) == "number" then
        local out = {}
        for i = 1, want do out[i] = padding end
        return out
    end
    assert(type(padding) == "table", "padding must be a number or table")
    if #padding == want then
        local out = {}
        for i = 1, want do out[i] = padding[i] end
        return out
    elseif #padding == 1 then
        local out = {}
        for i = 1, want do out[i] = padding[1] end
        return out
    elseif dims == 2 and #padding == 2 then
        -- symmetric per spatial dim: {horizontal, vertical} -> {l, r, t, b}
        return { padding[1], padding[1], padding[2], padding[2] }
    elseif dims == 3 and #padding == 2 then
        return { padding[1], padding[1], padding[2], padding[2], padding[2], padding[2] }
    end
    error("padding table length must be " .. tostring(want) .. " or a supported symmetric size")
end

local function makePadClass(name: string, mode: string, dims: number, hasValue: boolean)
    local Cls = newClass(name)
    function Cls.new(padding: NumberOrTable, value: number?): Module
        local self = newOf(Cls, name)
        self.padding = normalizePadding(padding, dims)
        self.value = value or 0
        return self
    end
    function Cls:forward(input: Tensor): Tensor
        if mode == "constant" then
            return Functional.pad(input, self.padding, "constant", self.value)
        end
        return Functional.pad(input, self.padding, mode)
    end
    return Cls
end

M.ZeroPad2d = makePadClass("ZeroPad2d", "constant", 2, true)
M.ConstantPad1d = makePadClass("ConstantPad1d", "constant", 1, true)
M.ConstantPad2d = makePadClass("ConstantPad2d", "constant", 2, true)
M.ConstantPad3d = makePadClass("ConstantPad3d", "constant", 3, true)
M.ReflectionPad1d = makePadClass("ReflectionPad1d", "reflect", 1, false)
M.ReflectionPad2d = makePadClass("ReflectionPad2d", "reflect", 2, false)
M.ReflectionPad3d = makePadClass("ReflectionPad3d", "reflect", 3, false)
M.ReplicationPad1d = makePadClass("ReplicationPad1d", "replicate", 1, false)
M.ReplicationPad2d = makePadClass("ReplicationPad2d", "replicate", 2, false)
M.ReplicationPad3d = makePadClass("ReplicationPad3d", "replicate", 3, false)
M.CircularPad1d = makePadClass("CircularPad1d", "circular", 1, false)
M.CircularPad2d = makePadClass("CircularPad2d", "circular", 2, false)
M.CircularPad3d = makePadClass("CircularPad3d", "circular", 3, false)

--////////////////////////////////////////////////////////////////////
-- Recurrent modules: RNN and GRU
--////////////////////////////////////////////////////////////////////

local RNN = newClass("RNN")
function RNN.new(input_size: number, hidden_size: number, num_layers: number?, nonlinearity: string?, useBias: boolean?, batch_first: boolean?, dropout: number?, bidirectional: boolean?): Module
    assert(input_size >= 1 and hidden_size >= 1, "RNN: invalid sizes")
    local nl = num_layers or 1
    assert(nl >= 1, "RNN: num_layers >= 1")
    local nonlin = nonlinearity or "tanh"
    assert(nonlin == "tanh" or nonlin == "relu", "RNN nonlinearity must be 'tanh' or 'relu'")
    local self = newOf(RNN, "RNN")
    self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, nl
    self.nonlinearity = nonlin
    self.use_bias = useBias ~= false
    self.batch_first = batch_first
    self.dropout = dropout or 0
    self.bidirectional = bidirectional == true
    local dirs = if self.bidirectional then 2 else 1
    for layer = 1, nl do
        local inFeatures = if layer == 1 then input_size else hidden_size * dirs
        for di = 1, dirs do
            local suffix = (if di == 1 then "_l" .. tostring(layer) else "_l" .. tostring(layer) .. "_reverse")
            self:register_module("weight_ih" .. suffix, require(script.Parent.Linear).new(inFeatures, hidden_size, self.use_bias))
            self:register_module("weight_hh" .. suffix, require(script.Parent.Linear).new(hidden_size, hidden_size, self.use_bias))
        end
    end
    return self
end
function RNN:_runLayer(seq: Tensor, layer: number, di: number, h0: Tensor): (Tensor, Tensor)
    local H = self.hidden_size
    local B, T = seq.shape[1], seq.shape[2]
    local suffix = (if di == 1 then "_l" .. tostring(layer) else "_l" .. tostring(layer) .. "_reverse")
    local wIH = self._modules["weight_ih" .. suffix]
    local wHH = self._modules["weight_hh" .. suffix]
    local work = if di == 2 then seq:flip({ 2 }) else seq
    local h = h0
    local hs = {}
    for t = 1, T do
        local xt = work:narrow(2, t, 1):squeeze(2)
        local gates = wIH:forward(xt):add(wHH:forward(h))
        h = if self.nonlinearity == "relu" then Activations.relu(gates) else Activations.tanh(gates)
        hs[t] = h:unsqueeze(2)
    end
    local rest = {}
    for t = 2, T do rest[#rest + 1] = hs[t] end
    local stacked = hs[1]:cat(rest, 2)
    if di == 2 then stacked = stacked:flip({ 2 }) end
    return stacked, h
end
function RNN:forward(input: Tensor, hx: Tensor?)
    assert(input.ndim == 3, "RNN expects 3-D input")
    local seq = batchFirstToInternal(input, self.batch_first)
    local B, T = seq.shape[1], seq.shape[2]
    local H = self.hidden_size
    local dirs = if self.bidirectional then 2 else 1
    assert(seq.shape[3] == self.input_size, "RNN input_size mismatch")
    local hiddenStates = {}
    local x = seq
    for layer = 1, self.num_layers do
        local outs = {}
        for di = 1, dirs do
            local idx = (layer - 1) * dirs + di
            local h0: Tensor
            if hx ~= nil then
                h0 = hx:select(1, idx)
            else
                h0 = TensorMod.new({ B, H })
                h0:zero_()
            end
            local o, h = self:_runLayer(x, layer, di, h0)
            outs[di] = o
            hiddenStates[#hiddenStates + 1] = h
        end
        if dirs == 2 then
            x = outs[1]:cat({ outs[2] }, 3)
        else
            x = outs[1]
        end
        if self.dropout > 0 and layer < self.num_layers then
            x = Functional.dropout(x, self.dropout, self:is_training())
        end
    end
    local hRest = {}
    for i = 2, #hiddenStates do hRest[#hRest + 1] = hiddenStates[i] end
    local hN = hiddenStates[1]:stack(hRest, 1)
    return x, hN
end
M.RNN = RNN

local GRU = newClass("GRU")
function GRU.new(input_size: number, hidden_size: number, num_layers: number?, useBias: boolean?, batch_first: boolean?, dropout: number?, bidirectional: boolean?): Module
    assert(input_size >= 1 and hidden_size >= 1, "GRU: invalid sizes")
    local nl = num_layers or 1
    assert(nl >= 1, "GRU: num_layers >= 1")
    local self = newOf(GRU, "GRU")
    self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, nl
    self.use_bias = useBias ~= false
    self.batch_first = batch_first
    self.dropout = dropout or 0
    self.bidirectional = bidirectional == true
    local dirs = if self.bidirectional then 2 else 1
    for layer = 1, nl do
        local inFeatures = if layer == 1 then input_size else hidden_size * dirs
        for di = 1, dirs do
            local suffix = (if di == 1 then "_l" .. tostring(layer) else "_l" .. tostring(layer) .. "_reverse")
            self:register_module("weight_ih" .. suffix, require(script.Parent.Linear).new(inFeatures, 3 * hidden_size, false))
            self:register_module("weight_hh" .. suffix, require(script.Parent.Linear).new(hidden_size, 3 * hidden_size, false))
            if self.use_bias then
                local bi = TensorMod.new({ 3 * hidden_size })
                bi:zero_(); bi.requires_grad = true
                self:register_parameter("bias_ih" .. suffix, bi)
                local bh = TensorMod.new({ 3 * hidden_size })
                bh:zero_(); bh.requires_grad = true
                self:register_parameter("bias_hh" .. suffix, bh)
            end
        end
    end
    return self
end
function GRU:_runLayer(seq: Tensor, layer: number, di: number, h0: Tensor): (Tensor, Tensor)
    local H = self.hidden_size
    local B, T = seq.shape[1], seq.shape[2]
    local suffix = (if di == 1 then "_l" .. tostring(layer) else "_l" .. tostring(layer) .. "_reverse")
    local wIH = self._modules["weight_ih" .. suffix]
    local wHH = self._modules["weight_hh" .. suffix]
    local bih = self._parameters["bias_ih" .. suffix]
    local bhh = self._parameters["bias_hh" .. suffix]
    local work = if di == 2 then seq:flip({ 2 }) else seq
    local h = h0
    local hs = {}
    for t = 1, T do
        local xt = work:narrow(2, t, 1):squeeze(2)
        local gx = wIH:forward(xt)
        local gh = wHH:forward(h)
        if bih ~= nil then gx = gx:add(bih:unsqueeze(1)) end
        if bhh ~= nil then gh = gh:add(bhh:unsqueeze(1)) end
        local xr = gx:narrow(2, 1, H)
        local xz = gx:narrow(2, H + 1, H)
        local xn = gx:narrow(2, 2 * H + 1, H)
        local hr = gh:narrow(2, 1, H)
        local hz = gh:narrow(2, H + 1, H)
        local hn = gh:narrow(2, 2 * H + 1, H)
        local r = Activations.sigmoid(xr:add(hr))
        local z = Activations.sigmoid(xz:add(hz))
        local n = Activations.tanh(xn:add(r:mul(hn)))
        h = n:add(z:mul(h:sub(n)))
        hs[t] = h
    end
    local stacked = hs[1]:stack((function()
        local r = {}
        for t = 2, T do r[#r + 1] = hs[t] end
        return r
    end)(), 2)
    if di == 2 then stacked = stacked:flip({ 2 }) end
    return stacked, h
end
function GRU:forward(input: Tensor, hx: Tensor?)
    assert(input.ndim == 3, "GRU expects 3-D input")
    local seq = batchFirstToInternal(input, self.batch_first)
    local B, T = seq.shape[1], seq.shape[2]
    local H = self.hidden_size
    local dirs = if self.bidirectional then 2 else 1
    assert(seq.shape[3] == self.input_size, "GRU input_size mismatch")
    local hiddenStates = {}
    local x = seq
    for layer = 1, self.num_layers do
        local outs = {}
        for di = 1, dirs do
            local idx = (layer - 1) * dirs + di
            local h0: Tensor
            if hx ~= nil then h0 = hx:select(1, idx)
            else h0 = TensorMod.new({ B, H }); h0:zero_() end
            local o, h = self:_runLayer(x, layer, di, h0)
            outs[di] = o
            hiddenStates[#hiddenStates + 1] = h
        end
        if dirs == 2 then x = outs[1]:cat({ outs[2] }, 3) else x = outs[1] end
        if self.dropout > 0 and layer < self.num_layers then
            x = Functional.dropout(x, self.dropout, self:is_training())
        end
    end
    local hRest = {}
    for i = 2, #hiddenStates do hRest[#hRest + 1] = hiddenStates[i] end
    local hN = hiddenStates[1]:stack(hRest, 1)
    return x, hN
end
M.GRU = GRU

--////////////////////////////////////////////////////////////////////
-- Upsampling (task 205)
--////////////////////////////////////////////////////////////////////
local Upsample = newClass("Upsample")
function Upsample.new(size: NumberOrTable, mode: string?, opts: { align_corners: boolean? }?): Module
    local self = newOf(Upsample, "Upsample")
    if type(size) == "number" then
        self.size = { size, size }
    else
        assert(type(size) == "table" and size[1] ~= nil, "Upsample size must be a number or {H, W}")
        self.size = { size[1], size[2] or size[1] }
    end
    self.mode = mode or "nearest"
    self.opts = opts
    return self
end
function Upsample:forward(input: Tensor): Tensor
    local Image = require(script.Parent.Parent.NN.Image)
    return Image.interpolate(input, self.size, self.mode, self.opts)
end
M.Upsample = Upsample

return M
