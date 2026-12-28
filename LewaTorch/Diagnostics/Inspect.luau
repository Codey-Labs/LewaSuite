--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Inspect
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local Mod = {}
function Mod.Inspect(tensor: Tensor): string
    local t: Tensor = tensor
    local shape = t.shape or {}
    local parts: {string} = {}
    for _, d in ipairs(shape) do table.insert(parts, tostring(d)) end
    local nbytes = 0
    pcall(function() nbytes = t:nbytes() end)
    local contig = "?"
    pcall(function() contig = tostring(t:is_contiguous()) end)
    return string.format(
        "Tensor[%s] dtype=%s device=%s numel=%s requires_grad=%s contiguous=%s version=%s nbytes=%s",
        table.concat(parts, "x"), tostring(t.dtype), tostring(t.device),
        tostring(t.numel), tostring(t.requires_grad), contig, tostring(t._version), tostring(nbytes))
end
function Mod.Profile(fn) local Profile = require(script.Parent.Profile); return Profile.Profile(fn) end
function Mod.Benchmark(fn, iter) local Benchmark = require(script.Parent.Benchmark); return Benchmark.Benchmark(fn, iter) end
function Mod.Validate(tensor) local Validation = require(script.Parent.Validation); return Validation.Validate(tensor) end
return Mod
