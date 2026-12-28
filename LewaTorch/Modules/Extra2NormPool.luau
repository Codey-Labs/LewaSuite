--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra2NormPool  norm / pooling / pixel / pad classes
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
local TensorMod = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

export type NumberOrTable = number | { number }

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

local function initNorm(self: Module, num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): ()
    assert(type(num_features) == "number" and num_features >= 1 and num_features % 1 == 0,
        "normalization: num_features must be a positive integer")
    self.num_features = num_features
    self.eps = eps or 1e-5
    self.momentum = if momentum == nil then 0.1 else momentum
    self.affine = if affine == nil then true else affine
    self.track_running_stats = track_running_stats == true
    if self.affine then
        local w = TensorMod.new({ num_features }); w:fill_(1); w.requires_grad = true
        self:register_parameter("weight", w)
        local b = TensorMod.new({ num_features }); b:zero_(); b.requires_grad = true
        self:register_parameter("bias", b)
    end
    if self.track_running_stats then
        local rm = TensorMod.new({ num_features }); rm:zero_()
        self:register_buffer("running_mean", rm)
        local rv = TensorMod.new({ num_features }); rv:fill_(1)
        self:register_buffer("running_var", rv)
        local nbt = TensorMod.new({}); nbt:zero_()
        self:register_buffer("num_batches_tracked", nbt)
    end
end

local BatchNorm3d = newClass("BatchNorm3d")
function BatchNorm3d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    local self = newOf(BatchNorm3d, "BatchNorm3d")
    initNorm(self, num_features, eps, momentum, affine, if track_running_stats == nil then true else track_running_stats)
    return self
end
function BatchNorm3d:forward(input: Tensor): Tensor
    assert(input.ndim == 5, "BatchNorm3d expects 5-D input [N,C,D,H,W]")
    local training = self._training ~= false
    local rm = if self.track_running_stats then self._buffers["running_mean"] else nil
    local rv = if self.track_running_stats then self._buffers["running_var"] else nil
    return Functional.batch_norm(input, rm, rv, self._parameters["weight"], self._parameters["bias"],
        training, self.momentum, self.eps)
end
M.BatchNorm3d = BatchNorm3d

local SyncBatchNorm = newClass("SyncBatchNorm")
function SyncBatchNorm.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?, process_group: RuntimeValue?, group_size: number?): Module
    local self = newOf(SyncBatchNorm, "SyncBatchNorm")
    initNorm(self, num_features, eps, momentum, affine, if track_running_stats == nil then true else track_running_stats)
    self.process_group = process_group
    self.group_size = group_size
    return self
end
function SyncBatchNorm:forward(input: Tensor): Tensor
    assert(input.ndim >= 2 and input.ndim <= 5, "SyncBatchNorm expects 2-D to 5-D input")
    local training = self._training ~= false
    local rm = if self.track_running_stats then self._buffers["running_mean"] else nil
    local rv = if self.track_running_stats then self._buffers["running_var"] else nil
    return Functional.batch_norm(input, rm, rv, self._parameters["weight"], self._parameters["bias"],
        training, self.momentum, self.eps)
end
M.SyncBatchNorm = SyncBatchNorm

local InstanceNorm1d = newClass("InstanceNorm1d")
function InstanceNorm1d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    local self = newOf(InstanceNorm1d, "InstanceNorm1d")
    initNorm(self, num_features, eps, momentum, affine, track_running_stats == true)
    return self
end
function InstanceNorm1d:forward(input: Tensor): Tensor
    assert(input.ndim == 2 or input.ndim == 3, "InstanceNorm1d expects 2-D or 3-D input")
    local x = input
    local was2d = false
    if x.ndim == 2 then x = x:unsqueeze(1); was2d = true end
    local useStats = (self._training ~= false) or not self.track_running_stats
    local rm = if self.track_running_stats then self._buffers["running_mean"] else nil
    local rv = if self.track_running_stats then self._buffers["running_var"] else nil
    local out = Functional.instance_norm(x, rm, rv, self._parameters["weight"], self._parameters["bias"],
        useStats, if useStats then self.momentum else nil, self.eps)
    if was2d then out = out:squeeze(1) end
    return out
end
M.InstanceNorm1d = InstanceNorm1d

local InstanceNorm3d = newClass("InstanceNorm3d")
function InstanceNorm3d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): Module
    local self = newOf(InstanceNorm3d, "InstanceNorm3d")
    initNorm(self, num_features, eps, momentum, affine, track_running_stats == true)
    return self
end
function InstanceNorm3d:forward(input: Tensor): Tensor
    assert(input.ndim == 5, "InstanceNorm3d expects 5-D input [N,C,D,H,W]")
    local useStats = (self._training ~= false) or not self.track_running_stats
    local rm = if self.track_running_stats then self._buffers["running_mean"] else nil
    local rv = if self.track_running_stats then self._buffers["running_var"] else nil
    return Functional.instance_norm(input, rm, rv, self._parameters["weight"], self._parameters["bias"],
        useStats, if useStats then self.momentum else nil, self.eps)
end
M.InstanceNorm3d = InstanceNorm3d

local LocalResponseNorm = newClass("LocalResponseNorm")
function LocalResponseNorm.new(size: number, alpha: number?, beta: number?, k: number?): Module
    local self = newOf(LocalResponseNorm, "LocalResponseNorm")
    assert(type(size) == "number" and size >= 1 and size % 1 == 0, "LocalResponseNorm: size must be a positive integer")
    self.size = size
    self.alpha = if alpha == nil then 1e-4 else alpha
    self.beta = if beta == nil then 0.75 else beta
    self.k = if k == nil then 1.0 else k
    return self
end
function LocalResponseNorm:forward(input: Tensor): Tensor
    return Functional.local_response_norm(input, self.size, self.alpha, self.beta, self.k)
end
M.LocalResponseNorm = LocalResponseNorm

-- Pooling ---------------------------------------------------------------
local function makePoolClass(name: string, kind: string)
    local Cls = newClass(name)
    function Cls.new(kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, dilation: NumberOrTable?, return_indices: boolean?, ceil_mode: boolean?): Module
        local self = newOf(Cls, name)
        self.kernel_size = kernel_size
        self.output_size = kernel_size
        self.stride = stride
        self.padding = if padding == nil then 0 else padding
        self.dilation = if dilation == nil then 1 else dilation
        self.return_indices = return_indices == true
        self.ceil_mode = ceil_mode == true
        return self
    end
    function Cls:forward(input: Tensor): Tensor
        if self.return_indices then
            error(name .. ": return_indices=true is not supported", 2)
        end
        local dil = if self.dilation == 1 then nil else self.dilation
        if kind == "max1d" then
            return Functional.max_pool1d(input, self.kernel_size, self.stride, self.padding, dil, self.ceil_mode)
        elseif kind == "max3d" then
            return Functional.max_pool3d(input, self.kernel_size, self.stride, self.padding, dil, self.ceil_mode)
        elseif kind == "avg1d" then
            return Functional.avg_pool1d(input, self.kernel_size, self.stride, self.padding, self.ceil_mode, true)
        elseif kind == "avg3d" then
            return Functional.avg_pool3d(input, self.kernel_size, self.stride, self.padding, self.ceil_mode, true)
        elseif kind == "adapt1d" then
            return Functional.adaptive_avg_pool1d(input, self.output_size)
        elseif kind == "adapt3d" then
            return Functional.adaptive_avg_pool3d(input, self.output_size)
        end
        error(name .. ": unknown pool kind")
    end
    return Cls
end

M.MaxPool1d = makePoolClass("MaxPool1d", "max1d")
M.MaxPool3d = makePoolClass("MaxPool3d", "max3d")
M.AvgPool1d = makePoolClass("AvgPool1d", "avg1d")
M.AvgPool3d = makePoolClass("AvgPool3d", "avg3d")
M.AdaptiveAvgPool1d = makePoolClass("AdaptiveAvgPool1d", "adapt1d")
M.AdaptiveAvgPool3d = makePoolClass("AdaptiveAvgPool3d", "adapt3d")

local function makeUnpoolClass(name: string, dims: number)
    local Cls = newClass(name)
    function Cls.new(kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?): Module
        local self = newOf(Cls, name)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = if padding == nil then 0 else padding
        self.output_size = output_size
        return self
    end
    function Cls:forward(input: Tensor, indices: Tensor, output_size: NumberOrTable?): Tensor
        local os = output_size or self.output_size
        if dims == 1 then
            return Functional.max_unpool1d(input, indices, self.kernel_size, self.stride, self.padding, os)
        elseif dims == 2 then
            return Functional.max_unpool2d(input, indices, self.kernel_size, self.stride, self.padding, os)
        end
        return Functional.max_unpool3d(input, indices, self.kernel_size, self.stride, self.padding, os)
    end
    return Cls
end
M.MaxUnpool1d = makeUnpoolClass("MaxUnpool1d", 1)
M.MaxUnpool2d = makeUnpoolClass("MaxUnpool2d", 2)
M.MaxUnpool3d = makeUnpoolClass("MaxUnpool3d", 3)

local function makeLPPoolClass(name: string, dims: number)
    local Cls = newClass(name)
    function Cls.new(norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?): Module
        local self = newOf(Cls, name)
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride
        self.ceil_mode = ceil_mode == true
        return self
    end
    function Cls:forward(input: Tensor): Tensor
        if dims == 1 then
            return Functional.lp_pool1d(input, self.norm_type, self.kernel_size, self.stride, self.ceil_mode)
        elseif dims == 2 then
            return Functional.lp_pool2d(input, self.norm_type, self.kernel_size, self.stride, self.ceil_mode)
        end
        return Functional.lp_pool3d(input, self.norm_type, self.kernel_size, self.stride, self.ceil_mode)
    end
    return Cls
end
M.LPPool1d = makeLPPoolClass("LPPool1d", 1)
M.LPPool2d = makeLPPoolClass("LPPool2d", 2)
M.LPPool3d = makeLPPoolClass("LPPool3d", 3)

local function makeFractionalPoolClass(name: string, dims: number)
    local Cls = newClass(name)
    function Cls.new(kernel_size: NumberOrTable, output_size: NumberOrTable?, output_ratio: number?, return_indices: boolean?): Module
        local self = newOf(Cls, name)
        self.kernel_size = kernel_size
        self.output_size = output_size
        self.output_ratio = output_ratio
        self.return_indices = return_indices == true
        return self
    end
    function Cls:forward(input: Tensor): (Tensor, Tensor?)
        local fn = if dims == 2 then Functional.fractional_max_pool2d else Functional.fractional_max_pool3d
        local out, idx = fn(input, self.kernel_size, self.output_size, self.output_ratio, true)
        if self.return_indices then return out, idx end
        return out
    end
    return Cls
end
M.FractionalMaxPool2d = makeFractionalPoolClass("FractionalMaxPool2d", 2)
M.FractionalMaxPool3d = makeFractionalPoolClass("FractionalMaxPool3d", 3)

-- Padding / pixel / fold / upsample ------------------------------------
local function makeZeroPadClass(name: string, dims: number)
    local Cls = newClass(name)
    function Cls.new(padding: NumberOrTable): Module
        local self = newOf(Cls, name)
        if type(padding) == "number" then
            local p = table.create(2 * dims, padding)
            self.padding = p
        else
            assert(type(padding) == "table" and #padding == 2 * dims,
                name .. ": padding must be a number or a table of " .. (2 * dims) .. " entries")
            self.padding = padding
        end
        return self
    end
    function Cls:forward(input: Tensor): Tensor
        return Functional.pad(input, self.padding, "constant", 0)
    end
    return Cls
end
M.ZeroPad1d = makeZeroPadClass("ZeroPad1d", 1)
M.ZeroPad3d = makeZeroPadClass("ZeroPad3d", 3)

local PixelShuffle = newClass("PixelShuffle")
function PixelShuffle.new(upscale_factor: number): Module
    local self = newOf(PixelShuffle, "PixelShuffle")
    self.upscale_factor = upscale_factor
    return self
end
function PixelShuffle:forward(input: Tensor): Tensor
    return Functional.pixel_shuffle(input, self.upscale_factor)
end
M.PixelShuffle = PixelShuffle

local PixelUnshuffle = newClass("PixelUnshuffle")
function PixelUnshuffle.new(downscale_factor: number): Module
    local self = newOf(PixelUnshuffle, "PixelUnshuffle")
    self.downscale_factor = downscale_factor
    return self
end
function PixelUnshuffle:forward(input: Tensor): Tensor
    return Functional.pixel_unshuffle(input, self.downscale_factor)
end
M.PixelUnshuffle = PixelUnshuffle

local Unfold = newClass("Unfold")
function Unfold.new(kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?): Module
    local self = newOf(Unfold, "Unfold")
    self.kernel_size = kernel_size
    self.dilation = dilation
    self.padding = padding
    self.stride = stride
    return self
end
function Unfold:forward(input: Tensor): Tensor
    return Functional.unfold(input, self.kernel_size, self.dilation, self.padding, self.stride)
end
M.Unfold = Unfold

local Fold = newClass("Fold")
function Fold.new(output_size: NumberOrTable, kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?): Module
    local self = newOf(Fold, "Fold")
    self.output_size = output_size
    self.kernel_size = kernel_size
    self.dilation = dilation
    self.padding = padding
    self.stride = stride
    return self
end
function Fold:forward(input: Tensor): Tensor
    return Functional.fold(input, self.output_size, self.kernel_size, self.dilation, self.padding, self.stride)
end
M.Fold = Fold

local UpsamplingNearest2d = newClass("UpsamplingNearest2d")
function UpsamplingNearest2d.new(size: NumberOrTable?): Module
    local self = newOf(UpsamplingNearest2d, "UpsamplingNearest2d")
    self.size = size
    return self
end
function UpsamplingNearest2d:forward(input: Tensor): Tensor
    assert(self.size ~= nil, "UpsamplingNearest2d: size must be specified")
    return Functional.interpolate(input, self.size, nil, "nearest")
end
M.UpsamplingNearest2d = UpsamplingNearest2d

local UpsamplingBilinear2d = newClass("UpsamplingBilinear2d")
function UpsamplingBilinear2d.new(size: NumberOrTable?): Module
    local self = newOf(UpsamplingBilinear2d, "UpsamplingBilinear2d")
    self.size = size
    return self
end
function UpsamplingBilinear2d:forward(input: Tensor): Tensor
    assert(self.size ~= nil, "UpsamplingBilinear2d: size must be specified")
    return Functional.interpolate(input, self.size, nil, "bilinear", true)
end
M.UpsamplingBilinear2d = UpsamplingBilinear2d

return M
