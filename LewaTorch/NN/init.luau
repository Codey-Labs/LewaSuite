--!strict
--////////////////////////////////////////////////////////////////////
-- NN.init  public namespace aggregate
--
-- LewaTorch.NN.{Functional, Activations, Losses, Norm, Optimizers}.
-- Functional keeps the functions fitting no other category.
--////////////////////////////////////////////////////////////////////
local NN = {}
NN.Functional = require(script.Parent.Functional)
NN.Activations = require(script.Parent.Activations)
NN.Losses = require(script.Parent.Losses)
NN.Norm = require(script.Parent.Norm)
NN.Optimizers = require(script.Parent.Optimizers)
-- Merge torch.optim optimizer/scheduler extras into the single Optimizers table.
local ExtraOptimizers = require(script.Parent.ExtraOptimizers)
for name, fn in pairs(ExtraOptimizers) do
    if NN.Optimizers[name] == nil then
        NN.Optimizers[name] = fn
    end
end
local lr_scheduler = {}
for name, fn in pairs(NN.Optimizers) do
    if type(fn) == "function" and (string.find(name, "LR") ~= nil or name == "ReduceLROnPlateau" or name == "ChainedScheduler") then
        lr_scheduler[name] = fn
    end
end
NN.Optimizers.lr_scheduler = lr_scheduler
NN.init = require(script.Parent.Initializers)
NN.Metrics = require(script.Parent.Metrics)
NN.Checkpoint = require(script.Parent.Checkpoint)
NN.Image = require(script.Parent.Image)
NN.Einsum = require(script.Parent.Einsum)
NN.utils = require(script.Parent.Utils)
NN.swa_utils = require(script.Parent.SwaUtils)
NN.Optimizers.swa_utils = NN.swa_utils
for _, name in ipairs({ "multi_margin_loss", "soft_margin_loss", "multi_label_margin_loss", "triplet_margin_with_distance_loss" }) do
    if NN.Losses[name] == nil and NN.Functional[name] ~= nil then
        NN.Losses[name] = NN.Functional[name]
    end
end
return NN