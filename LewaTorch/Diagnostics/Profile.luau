--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Profile
--////////////////////////////////////////////////////////////////////
local Mod = {}
function Mod.Inspect(tensor) local Inspect = require(script.Parent.Inspect); return Inspect.Inspect(tensor) end
function Mod.Profile(fn) local t0=os.clock(); fn(); return os.clock()-t0 end
function Mod.Section(name: string, fn: () -> ()): number
    local t0 = os.clock()
    fn()
    return os.clock() - t0
end
function Mod.Benchmark(fn, iter) local Benchmark = require(script.Parent.Benchmark); return Benchmark.Benchmark(fn, iter) end
function Mod.Validate(tensor) local Validation = require(script.Parent.Validation); return Validation.Validate(tensor) end
return Mod
