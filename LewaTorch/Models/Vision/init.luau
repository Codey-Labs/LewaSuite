--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Vision.init  (aggregate)
--
-- Full-network constructors for image modeling.
--////////////////////////////////////////////////////////////////////

local ViT = require(script.Parent.ViT)
local SimpleCNN = require(script.Parent.SimpleCNN)
local ConvAutoencoder = require(script.Parent.ConvAutoencoder)

local Vision = {
    ViT = ViT,
    SimpleCNN = SimpleCNN,
    ConvAutoencoder = ConvAutoencoder,
}

return Vision
