--!strict
--////////////////////////////////////////////////////////////////////
-- Execution.Context
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type ExecutionContext = Types.ExecutionContext
local Enums = Types.Enums

local Context = {}

function Context.Default(): ExecutionContext
    return {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = Enums.AutogradMode.Enabled,
        device = Enums.Device.CPU,
        dtype = nil,
        Parallel = { Workers = 0 },
        cacheMode = Enums.CacheMode.Auto,
        cachePath = false,
    }
end

function Context.WithParallel(ctx: ExecutionContext, workers: number): ExecutionContext
    local copy = table.clone(ctx)
    copy.Parallel = { Workers = workers }
    return copy
end

return Context
