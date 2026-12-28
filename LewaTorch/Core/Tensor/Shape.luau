--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Tensor.Shape
--////////////////////////////////////////////////////////////////////

local Shape = {}

function Shape.Clone(s: {number}): {number}
    local c = table.create(#s)
    for i,v in ipairs(s) do c[i]=v end
    return c
end

function Shape.Validate(s: {number})
    assert(type(s)=="table", "Shape must be table")
    for i,v in ipairs(s) do
        assert(type(v)=="number" and v==math.floor(v), "Shape dimension must be integer at "..i)
        assert(v >= 0, "Shape dimension must be >=0 (empty tensors allowed) at "..i)
        -- zero allowed per user request; but if you want strictly positive, change to >0
    end
end

function Shape.Numel(s: {number}): number
    if #s == 0 then return 1 end
    local n=1
    for i=1,#s do n*=s[i] end
    return n
end

function Shape.Equals(a: {number}, b: {number}): boolean
    if #a ~= #b then return false end
    for i=1,#a do if a[i]~=b[i] then return false end end
    return true
end

function Shape.NormalizeDim(dim: number, ndim: number): number
    if dim < 0 then dim = ndim + dim + 1 end
    assert(dim >=1 and dim <= ndim, "Dimension out of range")
    return dim
end

function Shape.InferWildcard(shape: {number}, numel: number): {number}
    local out = Shape.Clone(shape)
    local known=1
    local negIdx=-1
    for i,v in ipairs(out) do
        if v==-1 then
            assert(negIdx==-1, "Only one -1 allowed")
            negIdx=i
        else
            known*=v
        end
    end
    if negIdx ~= -1 then
        assert(numel % known ==0, "Reshape infer: numel not divisible")
        out[negIdx]= numel // known
    else
        assert(Shape.Numel(out)==numel, "Reshape: numel mismatch")
    end
    return out
end

return Shape
