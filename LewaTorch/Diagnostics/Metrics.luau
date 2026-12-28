--!strict
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Metrics  re-export of NN.Metrics (single implementation).
-- Kept so both `LewaTorch.Diagnostics.Metrics` and `LewaTorch.NN.Metrics` resolve.
--////////////////////////////////////////////////////////////////////
return require(script.Parent.Parent.NN.Metrics)
