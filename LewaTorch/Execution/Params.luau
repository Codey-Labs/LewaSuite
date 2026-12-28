--!strict
--////////////////////////////////////////////////////////////////////
-- Execution.Params  single source for op semantic parameters
--
-- Both the graph-capture hook (Router) and the Actor dispatcher read
-- execution contexts through here, so replay and remote execution agree
-- on what an op needs. Execution-environment fields (mode, device,
-- Parallel, caches) are deliberately excluded.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)

local Params = {}
local KEYS = {
    "dim", "keepdim", "stride", "padding", "kernel", "dilation",
    "groups", "outputPadding", "outputSize", "value", "rtol", "atol",
    "alpha", "beta", "offset", "k", "p", "blank",
    "minV", "maxV", "roundNd", "roundMode",
}
function Params.Extract(ctx: Types.ExecutionContext?): {[string]: number | boolean | string | {number}}
    local out: {[string]: number | boolean | string | {number}} = {}
    if ctx == nil then return out end
    for _, key in ipairs(KEYS) do
        local v = ctx[key]
        local tv = typeof(v)
        if tv == "number" or tv == "boolean" or tv == "string" then
            out[key] = v
        elseif tv == "table" then
            local copy: {number} = {}
            local ok = true
            for i, n in ipairs(v :: { Types.RuntimeValue }) do
                if typeof(n) ~= "number" then ok = false; break end
                copy[i] = n :: number
            end
            if ok then out[key] = copy end
        end
    end
    return out
end
return Params
