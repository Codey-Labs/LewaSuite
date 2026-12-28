--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Tensor.Index
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)

local Index = {}

function Index.Validate(tensor: Types.Tensor, indices: {number})
    local shape = tensor.shape
    assert(type(indices) == "table", "Indices must be a table of integers, got " .. type(indices))
    assert(#indices == #shape, "Indices dimensionality mismatch: expected "..#shape.." got "..#indices)
    for i,idx in ipairs(indices) do
        -- Task 669: a fractional index used to slip past these bounds checks and index a
        -- neighbour. It is almost always a caller's arithmetic bug, so name the value.
        if type(idx) ~= "number" then
            error(("Index must be an integer in dim %d: got %s (%s)"):format(i, tostring(idx), type(idx)), 2)
        end
        assert(idx == math.floor(idx), ("Index must be an integer in dim %d: got %s"):format(i, tostring(idx)))
        assert(idx >=1 and idx <= shape[i], ("Index out of bounds dim %d: %d not in [1,%d]"):format(i, idx, shape[i]))
    end
end

function Index.ElementOffset(tensor: Types.Tensor, indices: {number}): number
    -- returns element offset (0-based) honoring strides and tensor.offset
    local strides = tensor.strides
    local off=0
    for i=1,#indices do off += (indices[i]-1)*strides[i] end
    return off
end

function Index.LinearToOffset(tensor: Types.Tensor, linear: number): number
    -- linear is 0-based contiguous index, map to strided offset
    local shape = tensor.shape
    local strides = tensor.strides
    local nd=#shape
    if nd==0 then return 0 end
    -- compute contiguous strides for shape to decode linear
    local contStrides = {}
    contStrides[nd]=1
    for i=nd-1,1,-1 do contStrides[i]=contStrides[i+1]*shape[i+1] end
    local rem=linear
    local off=0
    for d=1,nd do
        local coord=math.floor(rem / contStrides[d])
        rem -= coord*contStrides[d]
        off += coord*strides[d]
    end
    return off
end

function Index.ByteOffset(tensor: Types.Tensor, indices: {number}, dtypeByteSize: number): number
    local elemOff = Index.ElementOffset(tensor, indices)
    return tensor.offset + elemOff * dtypeByteSize
end

return Index
