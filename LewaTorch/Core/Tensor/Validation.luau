--!strict
--////////////////////////////////////////////////////////////////////
-- Tensor.Validation
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local Shape = require(script.Parent.Shape)

local Validation = {}

function Validation.ValidateShape(shape: {number})
    Shape.Validate(shape)
end

function Validation.ValidateIndices(tensor: Types.Tensor, indices: {number})
    assert(type(indices)=="table", "indices must be table")
    assert(#indices == tensor.ndim, "indices ndim mismatch")
    for i,idx in ipairs(indices) do
        assert(type(idx)=="number", "index must be number")
        assert(idx >=1 and idx <= tensor.shape[i], ("Index %d out of bounds [1,%d] got %d"):format(i, tensor.shape[i], idx))
    end
end

function Validation.ValidateReshape(tensor: Types.Tensor, newShape: {number})
    local n = tensor.numel
    local prod=1
    local neg=-1
    local known=1
    for i,v in ipairs(newShape) do
        if v==-1 then assert(neg==-1, "only one -1"); neg=i else known*=v end
    end
    if neg~=-1 then
        assert(n % known==0, "reshape numel not divisible")
    else
        assert(prod==n or Shape.Numel(newShape)==n, "reshape numel mismatch")
    end
end

return Validation
