--!strict
--////////////////////////////////////////////////////////////////////
-- Modules.init  (aggregate)
--////////////////////////////////////////////////////////////////////

local Module = require(script.Parent.Module)
local Linear = require(script.Parent.Linear)
local Sequential = require(script.Parent.Sequential)
local Embedding = require(script.Parent.Embedding)
local ReLU = require(script.Parent.ReLU)
local Gelu = require(script.Parent.Gelu)
local Sigmoid = require(script.Parent.Sigmoid)
local Tanh = require(script.Parent.Tanh)
local SiLU = require(script.Parent.SiLU)
local LeakyReLU = require(script.Parent.LeakyReLU)
local ELU = require(script.Parent.ELU)
local Softplus = require(script.Parent.Softplus)
local Dropout = require(script.Parent.Dropout)
local LayerNorm = require(script.Parent.LayerNorm)
local RMSNorm = require(script.Parent.RMSNorm)
local Softmax = require(script.Parent.Softmax)
local Linear3d = require(script.Parent.Linear3d)
local MultiheadAttention = require(script.Parent.MultiheadAttention)
local TransformerEncoderLayer = require(script.Parent.TransformerEncoderLayer)
local GPTBlock = require(script.Parent.GPTBlock)
local Conv2d = require(script.Parent.Conv2d)
local LSTM = require(script.Parent.LSTM)
local ExtraModules = require(script.Parent.Extra)

local Modules = {
    Module = Module,
    Linear = Linear,
    Sequential = Sequential,
    Embedding = Embedding,
    ReLU = ReLU,
    Gelu = Gelu,
    Sigmoid = Sigmoid,
    Tanh = Tanh,
    SiLU = SiLU,
    LeakyReLU = LeakyReLU,
    ELU = ELU,
    Softplus = Softplus,
    Dropout = Dropout,
    LayerNorm = LayerNorm,
    RMSNorm = RMSNorm,
    Softmax = Softmax,
    Linear3d = Linear3d,
    MultiheadAttention = MultiheadAttention,
    TransformerEncoderLayer = TransformerEncoderLayer,
    GPTBlock = GPTBlock,
    Conv2d = Conv2d,
    LSTM = LSTM,
}

for name, cls in pairs(ExtraModules) do
    if Modules[name] == nil then
        Modules[name] = cls
    end
end

-- Task 800: loss / transformer / cell / pool / padding / lazy modules.
local ExtraModules2 = require(script.Parent.Extra2)
for name, cls in pairs(ExtraModules2) do
    if Modules[name] == nil then
        Modules[name] = cls
    end
end

return Modules
