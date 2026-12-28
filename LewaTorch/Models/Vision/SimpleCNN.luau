--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.SimpleCNN
--
-- Small conv net for square images: conv/relu/pool x2, then
-- flatten + two linear layers. img_size must be divisible by 4
-- (two stride-2 pools).
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Conv2d = require(script.Parent.Parent.Parent.Modules.Conv2d)
local ReLU = require(script.Parent.Parent.Parent.Modules.ReLU)
local Linear = require(script.Parent.Parent.Parent.Modules.Linear)
local Functional = require(script.Parent.Parent.Parent.NN.Functional)

local SimpleCNN = {}
SimpleCNN.__index = SimpleCNN
setmetatable(SimpleCNN, {__index = ModuleBase})

export type SimpleCNN = typeof(setmetatable({} :: {
    in_chans: number,
    img_size: number,
    num_classes: number,
    flat_features: number,
    conv1: Module,
    relu1: Module,
    conv2: Module,
    relu2: Module,
    fc1: Module,
    relu3: Module,
    fc2: Module,
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
},  SimpleCNN)) & Module

function SimpleCNN.new(in_chans: number, img_size: number, num_classes: number, hidden: number?): SimpleCNN
    assert(in_chans >= 1 and in_chans % 1 == 0, "SimpleCNN in_chans must be a positive integer")
    assert(img_size >= 4 and img_size % 4 == 0, "SimpleCNN img_size must be a multiple of 4")
    assert(num_classes >= 1 and num_classes % 1 == 0, "SimpleCNN num_classes must be a positive integer")
    local h = hidden or 64
    assert(h >= 1 and h % 1 == 0, "SimpleCNN hidden must be a positive integer")
    local self: SimpleCNN = setmetatable(ModuleBase.new("SimpleCNN"), SimpleCNN) :: SimpleCNN
    local side = img_size // 4
    ;self.in_chans = in_chans
    ;self.img_size = img_size
    ;self.num_classes = num_classes
    ;self.flat_features = 16 * side * side
    self:register_module("conv1", Conv2d.new(in_chans, 8, 3, 1, 1, true))
    self:register_module("relu1", ReLU.new())
    self:register_module("conv2", Conv2d.new(8, 16, 3, 1, 1, true))
    self:register_module("relu2", ReLU.new())
    self:register_module("fc1", Linear.new(16 * side * side, h, true))
    self:register_module("relu3", ReLU.new())
    self:register_module("fc2", Linear.new(h, num_classes, true))
    return self
end

function SimpleCNN:forward(input: Tensor): Tensor
    assert(input.ndim == 4, "SimpleCNN needs 4D [B,C,H,W] input")
    assert(input.shape[2] == self.in_chans, "SimpleCNN channel mismatch")
    assert(input.shape[3] == self.img_size and input.shape[4] == self.img_size, "SimpleCNN image size mismatch")
    local conv1: Module = self.conv1
    local relu1: Module = self.relu1
    local conv2: Module = self.conv2
    local relu2: Module = self.relu2
    local fc1: Module = self.fc1
    local relu3: Module = self.relu3
    local fc2: Module = self.fc2
    local h = Functional.max_pool2d(relu1:forward(conv1:forward(input)), 2, 2)
    h = Functional.max_pool2d(relu2:forward(conv2:forward(h)), 2, 2)
    h = relu3:forward(fc1:forward(h:flatten(2)))
    return fc2:forward(h)
end

SimpleCNN.__call = ModuleBase.__call

return SimpleCNN
