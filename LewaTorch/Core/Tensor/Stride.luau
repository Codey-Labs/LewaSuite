--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Tensor.Stride
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)

local Stride = {}

-- Task 686: 1-D and numel-1 contiguous tensors always have unit strides. Reuse one
-- frozen table per rank so Tensor.new allocates no stride table for those shapes;
-- frozen keeps callers from mutating a shared table (1-D/numel-1 views stay safe).
local UNIT_CACHE: { [number]: {number} } = {}
local function unitStrides(n: number): {number}
    local s = UNIT_CACHE[n]
    if s == nil then
        s = table.create(n, 1)
        table.freeze(s)
        UNIT_CACHE[n] = s
    end
    return s
end
function Stride.Unit(n: number): {number}
    return unitStrides(n)
end
function Stride.IsSharedUnit(s: {number}): boolean
    return UNIT_CACHE[#s] == s
end

function Stride.Contiguous(shape: {number}): {number}
    local n=#shape
    if n<=1 then return unitStrides(n) end
    local allOne = true
    for i=1,n do
        if shape[i] ~= 1 then allOne = false; break end
    end
    if allOne then return unitStrides(n) end
    local s=table.create(n,1)
    s[n]=1
    for i=n-1,1,-1 do s[i]=s[i+1]*shape[i+1] end
    return s
end

function Stride.Clone(s: {number}): {number}
    local c=table.create(#s)
    for i,v in ipairs(s) do c[i]=v end
    return c
end

function Stride.IsContiguous(shape: {number}, strides: {number}): boolean
    -- Task 356: a size-1 dim carries an arbitrary stride and is ignored (it never
    -- moves between elements), and an empty tensor (numel 0) is contiguous for any
    -- strides, like torch. Before this, a permuted {4,1,3} view with size-1 stride 3
    -- reported non-contiguous and every user paid a copy.
    for i=1,#shape do
        if shape[i]==0 then return true end
    end
    local expected=1
    for i=#shape,1,-1 do
        local size=shape[i]
        if size~=1 then
            if strides[i] ~= expected then return false end
            expected *= size
        end
    end
    return true
end

function Stride.FromShape(shape: {number}): {number}
    return Stride.Contiguous(shape)
end

-- Task 97: a strided-but-dense view (transpose, permute, squeeze of a contiguous tensor)
-- covers its whole byte range when the sorted (stride, shape) pairs match the contiguous
-- pattern and the product equals numel. Negative strides (as_strided views) are never dense.
-- Moved here from Tensor.luau so fill_, copy_ and the inplace ops share one owner.
function Stride.CoversWholeRange(t: Types.Tensor): boolean
    -- Task 356a: same owner rules as IsContiguous: an empty tensor is dense,
    -- and size-1 dims carry arbitrary strides and are skipped (so {2,4,1} with
    -- strides {4,1,4} agrees with IsContiguous). Negative strides are never dense.
    if t.numel == 0 then return true end
    local shape, strides = t.shape, t.strides
    local nd = #shape
    if nd == 0 then return true end
    local pairsList = {}
    for i = 1, nd do
        if strides[i] < 0 then return false end
        if shape[i] ~= 1 then
            pairsList[#pairsList + 1] = { strides[i], shape[i] }
        end
    end
    table.sort(pairsList, function(a, b) return a[1] < b[1] end)
    local acc = 1
    for i = 1, #pairsList do
        if pairsList[i][1] ~= acc then return false end
        acc *= pairsList[i][2]
    end
    return acc == t.numel
end

return Stride
