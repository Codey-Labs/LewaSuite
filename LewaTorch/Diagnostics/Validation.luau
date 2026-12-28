--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Validation  tensor invariant checks
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local Mod = {}
function Mod.Inspect(tensor: Tensor): string local Inspect = require(script.Parent.Inspect); return Inspect.Inspect(tensor) end
function Mod.Profile(fn) local Profile = require(script.Parent.Profile); return Profile.Profile(fn) end
function Mod.Benchmark(fn, iter) local Benchmark = require(script.Parent.Benchmark); return Benchmark.Benchmark(fn, iter) end
function Mod.Validate(tensor: Tensor): (boolean, string?)
    local t: Tensor = tensor
    if t.shape == nil or t.strides == nil then return false, "missing shape/strides" end
    if #t.shape ~= #t.strides then return false, "shape/strides rank mismatch" end
    local n = 1
    for _, d in ipairs(t.shape) do
        if typeof(d) ~= "number" or d < 0 then return false, "bad dim" end
        n *= d
    end
    if t.numel ~= n then return false, "numel mismatch" end
    if t._version ~= nil and (typeof(t._version) ~= "number" or t._version < 0) then
        return false, "bad version"
    end
    return true
end
return Mod
