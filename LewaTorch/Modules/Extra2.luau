--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra2  aggregate for Extra2Loss / Extra2NormPool / Extra2Transformer
--////////////////////////////////////////////////////////////////////
local M = {}
local parts = {
    require(script.Parent.Extra2Loss),
    require(script.Parent.Extra2NormPool),
    require(script.Parent.Extra2Transformer),
    require(script.Parent.Extra2Act),
}
for _, part in ipairs(parts) do
    for name, cls in pairs(part) do
        if M[name] == nil then M[name] = cls end
    end
end
return M
