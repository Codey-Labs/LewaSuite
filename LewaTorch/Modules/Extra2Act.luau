--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra2Act  extra activation modules (merged into Modules.Extra2)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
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

local Softmin = newClass("Softmin")
function Softmin.new(dim: number?): Module
    local self = newOf(Softmin, "Softmin")
    self.dim = dim
    return self
end
function Softmin:forward(input: Tensor): Tensor
    return Functional.softmin(input, self.dim)
end
M.Softmin = Softmin

local Threshold = newClass("Threshold")
function Threshold.new(threshold: number, value: number): Module
    local self = newOf(Threshold, "Threshold")
    self.threshold = threshold
    self.value = value
    return self
end
function Threshold:forward(input: Tensor): Tensor
    return Functional.threshold(input, self.threshold, self.value)
end
M.Threshold = Threshold

local Hardshrink = newClass("Hardshrink")
function Hardshrink.new(lambd: number?): Module
    local self = newOf(Hardshrink, "Hardshrink")
    self.lambd = if lambd == nil then 0.5 else lambd
    return self
end
function Hardshrink:forward(input: Tensor): Tensor
    return Functional.hardshrink(input, self.lambd)
end
M.Hardshrink = Hardshrink

local Softshrink = newClass("Softshrink")
function Softshrink.new(lambd: number?): Module
    local self = newOf(Softshrink, "Softshrink")
    self.lambd = if lambd == nil then 0.5 else lambd
    return self
end
function Softshrink:forward(input: Tensor): Tensor
    return Functional.softshrink(input, self.lambd)
end
M.Softshrink = Softshrink

local Tanhshrink = newClass("Tanhshrink")
function Tanhshrink.new(): Module
    return newOf(Tanhshrink, "Tanhshrink")
end
function Tanhshrink:forward(input: Tensor): Tensor
    return Functional.tanhshrink(input)
end
M.Tanhshrink = Tanhshrink

local ReLU6 = newClass("ReLU6")
function ReLU6.new(inplace: boolean?): Module
    local self = newOf(ReLU6, "ReLU6")
    self.inplace = inplace == true
    return self
end
function ReLU6:forward(input: Tensor): Tensor
    return input:clamp(0, 6)
end
M.ReLU6 = ReLU6

local Softmax2d = newClass("Softmax2d")
function Softmax2d.new(): Module
    return newOf(Softmax2d, "Softmax2d")
end
function Softmax2d:forward(input: Tensor): Tensor
    return Functional.softmax(input, 2)
end
M.Softmax2d = Softmax2d

return M
