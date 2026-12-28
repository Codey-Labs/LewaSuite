--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Benchmark
--////////////////////////////////////////////////////////////////////
local Mod = {}
function Mod.Inspect(tensor) local Inspect = require(script.Parent.Inspect); return Inspect.Inspect(tensor) end
function Mod.Profile(fn) local Profile = require(script.Parent.Profile); return Profile.Profile(fn) end
function Mod.Benchmark(fn, iter) iter=iter or 100; local t0=os.clock(); for i=1,iter do fn() end; return (os.clock()-t0)/iter end
function Mod.Stats(fn, iter): {mean: number, best: number, worst: number}
    iter = iter or 30
    local total = 0
    local best = math.huge
    local worst = 0
    for i = 1, iter do
        local t0 = os.clock(); fn(); local dt = os.clock() - t0
        total += dt
        if dt < best then best = dt end
        if dt > worst then worst = dt end
    end
    return {mean = total / iter, best = best, worst = worst}
end
function Mod.Validate(tensor) local Validation = require(script.Parent.Validation); return Validation.Validate(tensor) end
return Mod
