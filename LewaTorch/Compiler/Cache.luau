--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.Cache  compiled artifact cache (separate from PathCache)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local cache: {[string]: Types.CompiledKernel} = {}
local Cache = {}
function Cache.Get(key: string): Types.CompiledKernel?
    return cache[key]
end
function Cache.Set(key: string, value: Types.CompiledKernel)
    cache[key]=value
end
function Cache.Clear(): number
    local n = 0
    for _ in pairs(cache) do n += 1 end
    table.clear(cache)
    return n
end
return Cache
