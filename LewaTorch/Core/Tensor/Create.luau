--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Create
--////////////////////////////////////////////////////////////////////
local Tensor = require(script.Parent.Tensor)
local Create = {}
function Create.New(shape, config) return Tensor.new(shape, config) end
function Create.Zeros(shape, config) 
    local t = Tensor.new(shape, config)
    t:zero_()
    return t
end
function Create.Ones(shape, config)
    local t = Tensor.new(shape, config)
    t:fill_(1)
    return t
end
function Create.Full(shape, value, config)
    local t = Tensor.new(shape, config)
    t:fill_(value)
    return t
end
return Create
