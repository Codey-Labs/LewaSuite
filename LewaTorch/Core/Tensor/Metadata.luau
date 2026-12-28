--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Metadata
--////////////////////////////////////////////////////////////////////
local Metadata = {}
function Metadata.CloneShape(shape) 
    local c=table.create(#shape)
    for i,v in ipairs(shape) do c[i]=v end
    return c
end
function Metadata.CloneStrides(strides)
    local c=table.create(#strides)
    for i,v in ipairs(strides) do c[i]=v end
    return c
end
return Metadata
