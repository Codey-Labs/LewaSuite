--!optimize 2
--////////////////////////////////////////////////////////////////////
-- RootExtra  more torch.* root functions (PyTorch 2.x gap sweep)
--
-- Index-valued inputs and outputs use LewaTorch's 1-based convention to match
-- scatter_add/index_add/gather/topk. Value results that are counts or
-- insertion positions (searchsorted, bucketize) use PyTorch's 0..N values.
-- Complex numbers are { real = Tensor, imag = Tensor } pair tables, the same
-- shape FFT uses, because LewaTorch has no complex dtype.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
local Enums = C.Enums
local D = Enums.DType
local DTypeDescriptor = require(script.Parent.Core.DType.Descriptor)
local Promote = C.Promote
local Types = C.Types
type Tensor = Types.Tensor
type ComplexTensor = Types.ComplexTensor
type TensorLike = Tensor | number
type DimArg = number | {number}
type TensorOptions = Types.TensorOptions
type GradientSpacingOptions = Types.GradientSpacingOptions
type UniqueOptions = Types.UniqueOptions
type SearchSortedOptions = Types.SearchSortedOptions
type ShapeInput = {number} | { {number} }
type MeshArg = Tensor | string | { indexing: string }
type CountOptions = { n: number?, dim: number?, prepend: Tensor?, append: Tensor? }
type NanAxisOptions = { dim: number?, keepdim: boolean? }
type CorrectionOptions = { unbiased: boolean?, correction: number?, keepdim: boolean? }
type ReduceOptions = { reduce: string? }
type AccumulateOptions = { accumulate: boolean? }
local static = {}

local function isPair(v: Tensor | ComplexTensor): boolean
    return type(v) == "table" and C.isTensor(v.real) and C.isTensor(v.imag)
end

local function pairOf(v: Tensor | ComplexTensor, name: string): (Tensor, Tensor)
    if isPair(v) then
        assert(#v.real.shape == #v.imag.shape, name .. ": real and imag shapes differ")
        for i = 1, #v.real.shape do
            assert(v.real.shape[i] == v.imag.shape[i], name .. ": real and imag shapes differ")
        end
        return v.real, v.imag
    end
    C.check(v, name)
    local dt = if v.dtype == D.Float64 then D.Float64 else D.Float32
    local z = C.fromFlat(table.clone(v.shape), table.create(v.numel, 0), dt)
    return v, z
end

local function asTensor(v: Tensor | number | {number}, name: string): Tensor
    if C.isTensor(v) then return v end
    if type(v) == "number" then return C.scalar(v) end
    if type(v) == "table" then return C.toTensor(v) end
    error(name .. ": expected a Tensor or number, got " .. typeof(v), 3)
end

local function numList(t: Tensor): {number}
    return C.flatTable(t)
end

local function makeIndex(shape: {number}, vals: {number}, outInt32: boolean?): Tensor
    return C.fromFlat(shape, vals, if outInt32 then D.Int32 else D.Int64)
end

local function makeBool(shape: {number}, vals: {number}): Tensor
    return C.fromFlat(shape, vals, D.Bool)
end

local function promote2(a: Tensor, b: Tensor): (Tensor, Tensor)
    if a.dtype == b.dtype then return a, b end
    local dt = Promote.Promote(a.dtype, b.dtype)
    return C.cast(a, dt), C.cast(b, dt)
end

local function coordFlat(coord: {number}, strides: {number}): number
    local f = 0
    for d = 1, #coord do f += (coord[d] - 1) * strides[d] end
    return f
end

-- Build a tensor from a per-line callback: for every line along `dim`,
-- collect the line values and the callback result, then write to output.
local function lineTransform(t: Tensor, dim: number, keepdim: boolean?, outCount: number,
        fn: (number, {number}, {number}) -> {number}): ({number}?, {number})
    local shape = t.shape
    local nd = #shape
    local size = shape[dim]
    local inVals = C.flatTable(t)
    local inSt = C.stridesOf(shape)
    local outShape = {}
    if keepdim then
        for d = 1, nd do outShape[d] = if d == dim then 1 else shape[d] end
    else
        for d = 1, nd do if d ~= dim then outShape[#outShape + 1] = shape[d] end end
    end
    local lines = C.prod(outShape) -- line count (outShape has 1 at dim when keepdim)
    local outSt = C.stridesOf(outShape)
    local results: {number} = {}
    local lineOut: {number} = {}
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        local coord = table.create(nd)
        local j = 1
        for d = 1, nd do
            if keepdim and d == dim then coord[d] = 1
            elseif not keepdim and d == dim then coord[d] = 1
            else coord[d] = oc[j]; j += 1 end
        end
        local vals = table.create(size)
        local indices = table.create(size)
        for k = 1, size do
            coord[dim] = k
            local f = coordFlat(coord, inSt)
            vals[k] = inVals[f + 1]
            indices[k] = f
        end
        local res = fn(size, vals, indices) -- one number per output slot for this line
        for k = 1, outCount do
            results[o * outCount + k] = res[k]
        end
    end
    return nil, results
end

local function lineReduce(t: Tensor, dim: number, keepdim: boolean?, fn: (number, {number}, {number}) -> number, outDType: Types.DType?): Tensor
    local shape = t.shape
    local nd = #shape
    local size = shape[dim]
    local inVals = C.flatTable(t)
    local inSt = C.stridesOf(shape)
    local outShape = {}
    if keepdim then
        for d = 1, nd do outShape[d] = if d == dim then 1 else shape[d] end
    else
        for d = 1, nd do if d ~= dim then outShape[#outShape + 1] = shape[d] end end
    end
    local lines = C.prod(outShape)
    local outSt = C.stridesOf(outShape)
    local results = table.create(lines)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        local coord = table.create(nd)
        local j = 1
        for d = 1, nd do
            if d == dim then coord[d] = 1
            else coord[d] = oc[j]; j += 1 end
        end
        local vals = table.create(size)
        local indices = table.create(size)
        for k = 1, size do
            coord[dim] = k
            local f = coordFlat(coord, inSt)
            vals[k] = inVals[f + 1]
            indices[k] = f
        end
        results[o + 1] = fn(size, vals, indices)
    end
    return C.fromFlat(outShape, results, outDType or t.dtype)
end

local function lineMulti(t: Tensor, dim: number, keepdim: boolean?, outCount: number,
        fn: (number, {number}, {number}) -> {number}): ({number}, {number}, {number}, number)
    -- fn returns { valueNumbers..., indexNumbers... } (values first, then indices)
    local shape = t.shape
    local nd = #shape
    local size = shape[dim]
    local inVals = C.flatTable(t)
    local inSt = C.stridesOf(shape)
    local outShape = {}
    if keepdim then
        for d = 1, nd do outShape[d] = if d == dim then 1 else shape[d] end
    else
        for d = 1, nd do if d ~= dim then outShape[#outShape + 1] = shape[d] end end
    end
    local lines = C.prod(outShape)
    local outSt = C.stridesOf(outShape)
    local valueOut = table.create(lines * outCount)
    local indexOut = table.create(lines * outCount)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        local coord = table.create(nd)
        local j = 1
        for d = 1, nd do
            if d == dim then coord[d] = 1
            else coord[d] = oc[j]; j += 1 end
        end
        local vals = table.create(size)
        for k = 1, size do
            coord[dim] = k
            vals[k] = inVals[coordFlat(coord, inSt) + 1]
        end
        local res = fn(size, vals, nil)
        for k = 1, outCount do
            valueOut[(o * outCount) + k] = res[k]
            indexOut[(o * outCount) + k] = res[outCount + k]
        end
    end
    return valueOut, indexOut, outShape, lines * outCount
end

local function dimOf(dim: number, ndim: number, name: string): number
    return C.dim(dim, ndim, name)
end

local function sliceKey(vals: {number}): string
    local parts = table.create(#vals)
    for i = 1, #vals do parts[i] = string.format("%.17g", vals[i]) end
    return table.concat(parts, ",")
end

local function compareLists(a: {number}, b: {number}): boolean
    for i = 1, math.min(#a, #b) do
        if a[i] ~= b[i] then return a[i] < b[i] end
    end
    return #a < #b
end

local function sliceExtract(t: Tensor, dim: number, k: number): {number}
    local vals = C.flatTable(t)
    local shape = t.shape
    local st = C.stridesOf(shape)
    local coord = table.create(#shape, 1)
    coord[dim] = k
    local outShape = {}
    for d = 1, #shape do if d ~= dim then outShape[#outShape + 1] = shape[d] end end
    local n = C.prod(outShape)
    local out = table.create(n)
    local outSt = C.stridesOf(outShape)
    for o = 0, n - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        local j = 1
        for d = 1, #shape do
            if d == dim then coord[d] = k else coord[d] = oc[j]; j += 1 end
        end
        out[o + 1] = vals[coordFlat(coord, st) + 1]
    end
    return out
end

--////////////////////////////////////////////////////////////////////
-- unique / unique_consecutive / nonzero / isin / searchsorted
--////////////////////////////////////////////////////////////////////

local function uniqueImpl(input: Tensor, consecutive: boolean, opts: UniqueOptions | boolean?, rInv: boolean?, rCnt: boolean?, dimArg: number?): (Tensor, Tensor?, Tensor?)
    local sorted = true
    local returnInverse, returnCounts, dim = rInv == true, rCnt == true, dimArg
    if type(opts) == "table" then
        if opts.sorted ~= nil then sorted = opts.sorted ~= false end
        if opts.return_inverse ~= nil then returnInverse = opts.return_inverse == true end
        if opts.return_counts ~= nil then returnCounts = opts.return_counts == true end
        if opts.dim ~= nil then dim = opts.dim end
    elseif opts ~= nil then
        sorted = opts ~= false
    end
    C.check(input, "unique")
    local out = { n = 1 }
    local function packResult(values, inverse, counts)
        out[1] = values
        if returnInverse then out.n += 1; out[out.n] = inverse end
        if returnCounts then out.n += 1; out[out.n] = counts end
        return table.unpack(out, 1, out.n)
    end
    if dim == nil then
        local vals = C.flatTable(input)
        local n = #vals
        local uniq: {number} = {}
        local counts: {number} = {}
        local posOf: { [number | string]: number } = {}
        local order: {number} = {} -- original index of each unique value
        if consecutive then
            local prevKey, prevPos = nil, nil
            for i = 1, n do
                local v = vals[i]
                local key: number | string = if v ~= v then "__nan__" else v
                if i > 1 and prevKey == key then
                    counts[prevPos] += 1
                    order[i] = prevPos
                else
                    uniq[#uniq + 1] = v
                    counts[#uniq] = 1
                    local p = #uniq
                    prevKey, prevPos = key, p
                    order[i] = p
                end
            end
        else
            for i = 1, n do
                local v = vals[i]
                local key: number | string = if v ~= v then "__nan__" else v
                local p = posOf[key]
                if p == nil then
                    p = #uniq + 1
                    posOf[key] = p
                    uniq[p] = v
                    counts[p] = 1
                else
                    counts[p] += 1
                end
                order[i] = p
            end
        end
        local nu = #uniq
        local remap = table.create(nu)
        for i = 1, nu do remap[i] = i end
        if sorted and not consecutive then
            table.sort(remap, function(a, b) return uniq[a] < uniq[b] end)
        end
        local invMap = {}
        local sortedVals = table.create(nu)
        local sortedCounts = table.create(nu)
        for newPos = 1, nu do
            local oldPos = remap[newPos]
            sortedVals[newPos] = uniq[oldPos]
            sortedCounts[newPos] = counts[oldPos]
            invMap[oldPos] = newPos
        end
        local invVals = table.create(n)
        for i = 1, n do invVals[i] = invMap[order[i]] end
        local values = C.fromFlat({ nu }, sortedVals, input.dtype)
        local inverse = makeIndex(input.shape, invVals)
        local countT = makeIndex({ nu }, sortedCounts)
        return packResult(values, inverse, countT)
    end
    -- dim path: unique slices along dim
    local d = dimOf(dim, input.ndim, "unique")
    local size = input.shape[d]
    local keys = table.create(size)
    local sliceVals = table.create(size)
    local counts = {}
    local uniqIds = {}
    local posOf = {}
    local orderMap = table.create(size)
    if consecutive then
        local prevKey, prevId = nil, nil
        for k = 1, size do
            local sv = sliceExtract(input, d, k)
            local key = sliceKey(sv)
            if k > 1 and prevKey == key then
                counts[prevId] += 1
                orderMap[k] = prevId
            else
                local id = #uniqIds + 1
                uniqIds[id] = { vals = sv, key = key }
                counts[id] = 1
                prevKey, prevId = key, id
                orderMap[k] = id
            end
        end
    else
        for k = 1, size do
            local sv = sliceExtract(input, d, k)
            local key = sliceKey(sv)
            local id = posOf[key]
            if id == nil then
                id = #uniqIds + 1
                posOf[key] = id
                uniqIds[id] = { vals = sv, key = key }
                counts[id] = 1
            else
                counts[id] += 1
            end
            orderMap[k] = id
        end
    end
    local nu = #uniqIds
    local remap = table.create(nu)
    for i = 1, nu do remap[i] = i end
    if sorted and not consecutive then
        table.sort(remap, function(a, b) return compareLists(uniqIds[a].vals, uniqIds[b].vals) end)
    end
    local invMap = {}
    for newPos = 1, nu do invMap[remap[newPos]] = newPos end
    local outShape = table.clone(input.shape)
    outShape[d] = nu
    local outNumel = C.prod(outShape)
    local outSt = C.stridesOf(outShape)
    local result = table.create(outNumel)
    for o = 0, outNumel - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        local k = oc[d]
        local sv = uniqIds[remap[k]].vals
        local idx = {}
        for dd = 1, #input.shape do idx[dd] = if dd == d then 1 else oc[dd] end
        -- pick sv element for coordinates without dim
        local o2 = 0
        local acc = 1
        for dd = #input.shape, 1, -1 do
            if dd ~= d then
                o2 += (oc[dd] - 1) * acc
                acc *= input.shape[dd]
            end
        end
        result[o + 1] = sv[o2 + 1]
    end
    local invVals = table.create(size)
    for k = 1, size do invVals[k] = invMap[orderMap[k]] end
    local sortedCounts = table.create(nu)
    for newPos = 1, nu do sortedCounts[newPos] = counts[remap[newPos]] end
    return packResult(C.fromFlat(outShape, result, input.dtype), makeIndex({ size }, invVals), makeIndex({ nu }, sortedCounts))
end

function static.unique(input: Tensor, opts: UniqueOptions | boolean?, returnInverse: boolean?, returnCounts: boolean?, dim: number?): (Tensor, Tensor?, Tensor?)
    return uniqueImpl(input, false, opts, returnInverse, returnCounts, dim)
end

function static.unique_consecutive(input: Tensor, returnInverse: boolean?, returnCounts: boolean?, dim: number?): (Tensor, Tensor?, Tensor?)
    return uniqueImpl(input, true, nil, returnInverse, returnCounts, dim)
end

function static.nonzero(input: Tensor, asTuple: boolean | { as_tuple: boolean }?): Tensor | {Tensor}
    C.check(input, "nonzero")
    local asT = asTuple == true or (type(asTuple) == "table" and asTuple.as_tuple == true)
    local vals = C.flatTable(input)
    local shape = input.shape
    local nd = #shape
    local effShape = if nd == 0 then { 1 } else shape
    local n = #vals
    local coords: {number} = {}
    if asT then
        local cols = {}
        for d = 1, #effShape do cols[d] = {} end
        for i = 1, n do
            if vals[i] ~= 0 then
                local c = C.coordOf(i - 1, effShape)
                for d = 1, #effShape do cols[d][#cols[d] + 1] = c[d] end
            end
        end
        for d = 1, #effShape do cols[d] = makeIndex({ #cols[d] }, cols[d]) end
        return cols
    end
    local count = 0
    for i = 1, n do
        if vals[i] ~= 0 then
            count += 1
            local c = C.coordOf(i - 1, effShape)
            for d = 1, #effShape do coords[#coords + 1] = c[d] end
        end
    end
    return makeIndex({ count, #effShape }, coords)
end

function static.argwhere(input: Tensor): Tensor
    return static.nonzero(input, false)
end

function static.isin(elements: Tensor, testElements: Tensor, assumeUnique: boolean | { invert: boolean }?, invert: boolean?): Tensor
    local el = asTensor(elements, "isin")
    local te = asTensor(testElements, "isin")
    local inv = invert == true or (type(assumeUnique) == "table" and assumeUnique.invert == true)
    if type(assumeUnique) == "table" and assumeUnique.invert ~= nil then inv = assumeUnique.invert == true end
    local testVals = C.flatTable(te)
    local set = {}
    for i = 1, #testVals do
        local v = testVals[i]
        if v == v then set[v] = true end
    end
    local vals = C.flatTable(el)
    local flags = table.create(#vals)
    for i = 1, #vals do
        local v = vals[i]
        local inn = v == v and set[v] == true
        if inv then inn = not inn end
        flags[i] = if inn then 1 else 0
    end
    return makeBool(el.shape, flags)
end

local function searchSorted1(seq: {number}, sorter: {number}?, v: number, right: boolean): number
    local lo, hi = 0, #seq
    while lo < hi do
        local mid = (lo + hi) // 2
        local a = if sorter ~= nil then seq[sorter[mid + 1]] else seq[mid + 1]
        local takeLeft
        if right then takeLeft = v < a else takeLeft = v <= a end
        if takeLeft then hi = mid else lo = mid + 1 end
    end
    return lo
end

function static.searchsorted(sortedSequence: Tensor, values: Tensor | number, opts: boolean | SearchSortedOptions?): Tensor
    local seq = asTensor(sortedSequence, "searchsorted")
    C.check(seq, "searchsorted")
    local right = false
    local outInt32 = false
    local sorter = nil
    if type(opts) == "boolean" then right = opts
    elseif type(opts) == "table" then
        if opts.right ~= nil then right = opts.right == true end
        if opts.side ~= nil then
            assert(opts.side == "left" or opts.side == "right", "searchsorted side must be 'left' or 'right'")
            right = opts.side == "right"
        end
        outInt32 = opts.out_int32 == true
        sorter = opts.sorter
    end
    assert(seq.ndim >= 1, "searchsorted: sorted_sequence must have at least one dimension")
    local nd = seq.ndim
    local N = seq.shape[nd]
    local batchShape = {}
    for d = 1, nd - 1 do batchShape[d] = seq.shape[d] end
    local batchSize = C.prod(batchShape)
    local seqVals = C.flatTable(seq)
    local sorterVals = nil
    if sorter ~= nil then
        local s = asTensor(sorter, "searchsorted")
        for d = 1, nd do assert(s.shape[d] == seq.shape[d], "searchsorted: sorter must have the same shape as sorted_sequence") end
        sorterVals = C.flatTable(s)
    end
    local vT = if type(values) == "number" then nil else asTensor(values, "searchsorted")
    local vVals = if vT ~= nil then C.flatTable(vT) else nil
    local vShape = if vT ~= nil then vT.shape else {}
    local outShape: {number}
    local perRow = 1 -- number of values per sequence row
    local scalarBroadcast = vT == nil or (vT.numel == 1 and seq.ndim > 1 and #vShape ~= #batchShape + 1)
    if nd == 1 then
        outShape = if vT ~= nil then table.clone(vShape) else {}
        perRow = if vT ~= nil then vT.numel else 1
    else
        if scalarBroadcast then
            outShape = table.clone(batchShape)
            perRow = 1
        else
            -- values shape starts with batchShape, optionally followed by value dims
            local okBatch = #vShape >= #batchShape
            if okBatch then
                for d = 1, #batchShape do
                    if vShape[d] ~= batchShape[d] then okBatch = false; break end
                end
            end
            assert(okBatch, string.format("searchsorted: values shape [%s] does not match sorted_sequence batch shape [%s]",
                table.concat(vShape, ","), table.concat(batchShape, ",")))
            outShape = table.clone(vShape)
            perRow = vT.numel // batchSize
        end
    end
    local out = table.create(C.prod(outShape))
    local seqSt = C.stridesOf(seq.shape)
    local function rowOf(b: number): number
        if nd == 1 then return 0 end
        return b * N
    end
    local function rowSeq(b: number): ({number}, {number}?)
        local base = rowOf(b) + 1
        local row = table.create(N)
        local srow = if sorterVals ~= nil then table.create(N) else nil
        for k = 1, N do
            row[k] = seqVals[base + k - 1]
            if srow ~= nil then srow[k] = sorterVals[base + k - 1] end
        end
        return row, srow
    end
    if nd == 1 then
        local row, srow = rowSeq(0)
        -- out was built with table.create(n) and no fill value, so #out is 0;
        -- iterate the known element count instead.
        for i = 1, C.prod(outShape) do
            local v = if vVals ~= nil then vVals[i] else values
            out[i] = searchSorted1(row, srow, v, right)
        end
    elseif scalarBroadcast then
        for b = 0, batchSize - 1 do
            local row, srow = rowSeq(b)
            local v = if vVals ~= nil then vVals[1] else values
            out[b + 1] = searchSorted1(row, srow, v, right)
        end
    else
        for b = 0, batchSize - 1 do
            local row, srow = rowSeq(b)
            local baseOut = b * perRow
            for i = 1, perRow do
                out[baseOut + i] = searchSorted1(row, srow, vVals[baseOut + i], right)
            end
        end
    end
    return makeIndex(outShape, out, outInt32)
end

function static.bucketize(input: Tensor, boundaries: Tensor, rightOrOpts: boolean | { right: boolean? }?): Tensor
    local inp = asTensor(input, "bucketize")
    local bounds = asTensor(boundaries, "bucketize")
    assert(bounds.ndim == 1, "bucketize: boundaries must be 1-D")
    local right = rightOrOpts == true
    local outInt32 = false
    if type(rightOrOpts) == "table" then
        if rightOrOpts.right ~= nil then right = rightOrOpts.right == true end
        if rightOrOpts.out_int32 ~= nil then outInt32 = rightOrOpts.out_int32 == true end
    end
    local b = C.flatTable(bounds)
    local vals = C.flatTable(inp)
    local out = table.create(#vals)
    for i = 1, #vals do out[i] = searchSorted1(b, nil, vals[i], right) end
    return makeIndex(inp.shape, out, outInt32)
end

function static.lexsort(keys: {Tensor}, dim: number?): Tensor
    assert(type(keys) == "table" and #keys >= 1, "lexsort: keys must be a non-empty table of tensors")
    local first = asTensor(keys[1], "lexsort")
    local d = if dim ~= nil then dimOf(dim, first.ndim, "lexsort") else first.ndim
    local shapes = first.shape
    for i = 2, #keys do
        local k = asTensor(keys[i], "lexsort")
        assert(k.ndim == first.ndim, "lexsort: all keys must have the same shape")
        for dd = 1, first.ndim do assert(k.shape[dd] == shapes[dd], "lexsort: all keys must have the same shape") end
        keys[i] = k
    end
    local size = shapes[d]
    local keyVals = {}
    for i = 1, #keys do keyVals[i] = C.flatTable(keys[i]) end
    local st = C.stridesOf(shapes)
    local outShape = {}
    if first.ndim == 0 then error("lexsort: keys must have at least one dimension") end
    for dd = 1, first.ndim do outShape[dd] = if dd == d then size else shapes[dd] end
    local lines = C.prod(shapes) // size
    -- iterate non-dim coordinates
    local outShapeNo = {}
    for dd = 1, first.ndim do if dd ~= d then outShapeNo[#outShapeNo + 1] = shapes[dd] end end
    local nst = C.stridesOf(outShapeNo)
    local result = table.create(C.prod(shapes))
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, nst)
        local coord = table.create(first.ndim)
        local j = 1
        for dd = 1, first.ndim do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        local idx = table.create(size)
        for k = 1, size do idx[k] = k end
        table.sort(idx, function(a, b)
            for ki = #keys, 1, -1 do
                local ca = table.clone(coord); ca[d] = a
                local cb = table.clone(coord); cb[d] = b
                local va = keyVals[ki][coordFlat(ca, st) + 1]
                local vb = keyVals[ki][coordFlat(cb, st) + 1]
                if va ~= vb then return va < vb end
            end
            return a < b
        end)
        for k = 1, size do
            local c2 = table.clone(coord); c2[d] = k
            result[coordFlat(c2, st) + 1] = idx[k]
        end
    end
    return makeIndex(shapes, result)
end

--////////////////////////////////////////////////////////////////////
-- mode / diff / gradient / cummax / cummin / logcumsumexp / histc
--////////////////////////////////////////////////////////////////////

function static.mode(input: Tensor, dim: DimArg?, keepdim: boolean?): (Tensor, Tensor)
    local t = asTensor(input, "mode")
    C.check(t, "mode")
    assert(t.ndim >= 1, "mode: input must have at least one dimension")
    local kd = false
    local dArg = dim
    if type(dim) == "table" then
        if dim.dim ~= nil then dArg = dim.dim end
        kd = dim.keepdim == true
    else
        kd = keepdim == true
    end
    local d = if dArg ~= nil then dimOf(dArg, t.ndim, "mode") else t.ndim
    local size = t.shape[d]
    local valueOut, indexOut, outShape = lineMulti(t, d, kd, 1, function(n, vals)
        local bestV, bestI = vals[1], 1
        for i = 2, n do
            if vals[i] > bestV then bestV, bestI = vals[i], i end
        end
        return { bestV, bestI }
    end)
    return C.fromFlat(outShape, valueOut, t.dtype), makeIndex(outShape, indexOut)
end

local function diffAlong(t: Tensor, dim: number): Tensor
    local size = t.shape[dim]
    local valueOut, outShape = nil, nil
    local shape = t.shape
    local inVals = C.flatTable(t)
    local inSt = C.stridesOf(shape)
    local outShapeNo = {}
    for d = 1, #shape do if d ~= dim then outShapeNo[#outShapeNo + 1] = shape[d] end end
    local lines = C.prod(outShapeNo)
    local nst = C.stridesOf(outShapeNo)
    local res = table.create(lines * (size - 1))
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, nst)
        local coord = table.create(#shape)
        local j = 1
        for d = 1, #shape do
            if d == dim then coord[d] = 1 else coord[d] = oc[j]; j += 1 end
        end
        local prev = nil
        for k = 1, size do
            coord[dim] = k
            local v = inVals[coordFlat(coord, inSt) + 1]
            if k > 1 then res[o * (size - 1) + k - 1] = v - prev end
            prev = v
        end
    end
    local outShape = table.clone(shape)
    outShape[dim] = size - 1
    return C.fromFlat(outShape, res, t.dtype)
end

function static.diff(input: Tensor, n: number | CountOptions?, dim: DimArg?, prepend: Tensor | number?, append: Tensor | number?): Tensor
    local t = asTensor(input, "diff")
    C.check(t, "diff")
    assert(t.ndim >= 1, "diff: input must have at least one dimension")
    local orders = 1
    local dArg, pre, app = dim, prepend, append
    if type(n) == "table" then
        orders = n.n or 1
        dArg = n.dim
        pre = n.prepend
        app = n.append
    elseif n ~= nil then
        assert(type(n) == "number" and n >= 0 and n % 1 == 0, "diff: n must be a non-negative integer")
        orders = n
    end
    local d = if dArg ~= nil then dimOf(dArg, t.ndim, "diff") else t.ndim
    local function extend(v: Tensor | number | {number}, isPrepend: boolean): Tensor
        local part = asTensor(v, "diff")
        -- build a slice along dim; scalar values broadcast only for 1-D or when other dims match
        local shape = table.clone(t.shape)
        shape[d] = 1
        local vals = C.flatTable(part)
        if part.numel == 1 then
            local filled = table.create(C.prod(shape), vals[1])
            return C.fromFlat(shape, filled, t.dtype)
        end
        for dd = 1, t.ndim do
            if dd ~= d then
                assert(part.ndim == t.ndim and part.shape[dd] == t.shape[dd],
                    "diff: prepend/append must match input shape except along dim")
            end
        end
        assert(part.shape[d] == 1, "diff: prepend/append must have size 1 along dim")
        local out = {}
        local st = C.stridesOf(t.shape)
        local pSt = C.stridesOf(part.shape)
        for o = 0, C.prod(shape) - 1 do
            local c = C.coordOf(o, shape)
            out[o + 1] = vals[coordFlat(c, pSt) + 1]
        end
        return C.fromFlat(shape, out, t.dtype)
    end
    if pre ~= nil then
        local p = extend(pre, true)
        t = p:cat({ t }, d)
    end
    if app ~= nil then
        local a = extend(app, false)
        t = t:cat({ a }, d)
    end
    assert(t.shape[d] >= orders, "diff: input size along dim must be at least n")
    for _ = 1, orders do t = diffAlong(t, d) end
    return t
end

local function gradientDim(t: Tensor, d: number, spacing: number | {number} | Tensor, edgeOrder: number): Tensor
    local size = t.shape[d]
    local inVals = C.flatTable(t)
    local shape = t.shape
    local inSt = C.stridesOf(shape)
    local outShapeNo = {}
    for dd = 1, #shape do if dd ~= d then outShapeNo[#outShapeNo + 1] = shape[dd] end end
    local lines = C.prod(outShapeNo)
    local nst = C.stridesOf(outShapeNo)
    local res = table.create(lines * size)
    local coord = table.create(#shape)
    local h = 1
    local coords = nil
    if C.isTensor(spacing) then
        local sv = C.flatTable(spacing)
        assert(#sv == size, "gradient: spacing tensor length must match the dimension size")
        coords = sv
        h = 1
    elseif type(spacing) == "table" then
        if #spacing == 1 then h = spacing[1]
        elseif #spacing == #shape then h = spacing[d]
        elseif #spacing == size then coords = spacing
        else h = spacing[d] or spacing[1] or 1 end
    else
        h = spacing or 1
    end
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, nst)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        local line = table.create(size)
        for k = 1, size do
            coord[d] = k
            line[k] = inVals[coordFlat(coord, inSt) + 1]
        end
        local outLine = table.create(size)
        if size == 1 then
            outLine[1] = 0
        elseif size == 2 then
            local denom = if coords ~= nil then coords[2] - coords[1] else h
            outLine[1] = (line[2] - line[1]) / denom
            outLine[2] = outLine[1]
        else
            assert(edgeOrder == 1 or edgeOrder == 2, "gradient: edge_order must be 1 or 2")
            for k = 1, size do
                if k == 1 then
                    if coords ~= nil then
                        if edgeOrder == 2 then
                            local x0, x1, x2 = coords[1], coords[2], coords[3]
                            local h0, h1 = x1 - x0, x2 - x1
                            outLine[k] = -(2 * h0 + h1) / (h0 * (h0 + h1)) * line[1]
                                + (h0 + h1) / (h0 * h1) * line[2]
                                - h0 / (h1 * (h0 + h1)) * line[3]
                        else
                            outLine[k] = (line[2] - line[1]) / (coords[2] - coords[1])
                        end
                    elseif edgeOrder == 2 then
                        outLine[k] = (-3 * line[1] + 4 * line[2] - line[3]) / (2 * h)
                    else
                        outLine[k] = (line[2] - line[1]) / h
                    end
                elseif k == size then
                    if coords ~= nil then
                        if edgeOrder == 2 then
                            local xn, xm1, xm2 = coords[size], coords[size - 1], coords[size - 2]
                            local h0, h1 = xm1 - xm2, xn - xm1
                            outLine[k] = h1 / (h0 * (h0 + h1)) * line[size - 2]
                                - (h0 + h1) / (h0 * h1) * line[size - 1]
                                + (2 * h1 + h0) / (h1 * (h0 + h1)) * line[size]
                        else
                            outLine[k] = (line[size] - line[size - 1]) / (coords[size] - coords[size - 1])
                        end
                    elseif edgeOrder == 2 then
                        outLine[k] = (3 * line[size] - 4 * line[size - 1] + line[size - 2]) / (2 * h)
                    else
                        outLine[k] = (line[size] - line[size - 1]) / h
                    end
                else
                    if coords ~= nil then
                        outLine[k] = (line[k + 1] - line[k - 1]) / (coords[k + 1] - coords[k - 1])
                    else
                        outLine[k] = (line[k + 1] - line[k - 1]) / (2 * h)
                    end
                end
            end
        end
        local base = o * size
        for k = 1, size do res[base + k] = outLine[k] end
    end
    local outShape = table.clone(shape)
    outShape[d] = size
    return C.fromFlat(outShape, res, t.dtype)
end

function static.gradient(input: Tensor, spacing: number | {number} | GradientSpacingOptions?, dim: DimArg?, edgeOrder: number?): Tensor | {Tensor}
    local t = asTensor(input, "gradient")
    C.check(t, "gradient")
    assert(t.ndim >= 1, "gradient: input must have at least one dimension")
    local sp, dArg, eo = spacing, dim, edgeOrder
    if type(spacing) == "table" and not C.isTensor(spacing) and (spacing.spacing ~= nil or spacing.dim ~= nil or spacing.edge_order ~= nil) then
        sp = spacing.spacing
        dArg = spacing.dim
        eo = spacing.edge_order
    end
    local edge = eo or 1
    assert(edge == 1 or edge == 2, "gradient: edge_order must be 1 or 2")
    local single = false
    local dims: {number} = {}
    if dArg == nil then
        if t.ndim == 1 then
            dims = { 1 }
            single = true
        else
            for d = 1, t.ndim do dims[d] = d end
        end
    elseif type(dArg) == "number" then
        dims = { dimOf(dArg, t.ndim, "gradient") }
        single = true
    else
        for i = 1, #dArg do dims[i] = dimOf(dArg[i], t.ndim, "gradient") end
    end
    local results = {}
    for i, d in ipairs(dims) do
        results[i] = gradientDim(t, d, sp or 1, edge)
    end
    if single then return results[1] end
    return results
end

local function cumExtreme(t: Tensor, d: number, isMax: boolean): (Tensor, Tensor)
    local shape = t.shape
    local size = shape[d]
    local vals = C.flatTable(t)
    local st = C.stridesOf(shape)
    local resV = table.create(t.numel)
    local resI = table.create(t.numel)
    local outShapeNo = {}
    for dd = 1, #shape do if dd ~= d then outShapeNo[#outShapeNo + 1] = shape[dd] end end
    local lines = C.prod(outShapeNo)
    local nst = C.stridesOf(outShapeNo)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, nst)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        local bestV, bestI = nil, 1
        for k = 1, size do
            coord[d] = k
            local idx = coordFlat(coord, st)
            local v = vals[idx + 1]
            if k == 1 or (if isMax then v > bestV else v < bestV) then
                bestV, bestI = v, k
            end
            resV[idx + 1] = bestV
            resI[idx + 1] = bestI
        end
    end
    return C.fromFlat(shape, resV, t.dtype), makeIndex(shape, resI)
end

function static.cummax(input: Tensor, dim: DimArg?): (Tensor, Tensor)
    local t = asTensor(input, "cummax")
    C.check(t, "cummax")
    assert(t.ndim >= 1, "cummax: input must have at least one dimension")
    local d = if dim ~= nil then dimOf(dim, t.ndim, "cummax") else t.ndim
    return cumExtreme(t, d, true)
end

function static.cummin(input: Tensor, dim: DimArg?): (Tensor, Tensor)
    local t = asTensor(input, "cummin")
    C.check(t, "cummin")
    assert(t.ndim >= 1, "cummin: input must have at least one dimension")
    local d = if dim ~= nil then dimOf(dim, t.ndim, "cummin") else t.ndim
    return cumExtreme(t, d, false)
end

function static.logcumsumexp(input: Tensor, dim: number?): Tensor
    local t = asTensor(input, "logcumsumexp")
    C.check(t, "logcumsumexp")
    assert(t.ndim >= 1, "logcumsumexp: input must have at least one dimension")
    local d = if dim ~= nil then dimOf(dim, t.ndim, "logcumsumexp") else t.ndim
    local shape = t.shape
    local size = shape[d]
    local vals = C.flatTable(t)
    local st = C.stridesOf(shape)
    local res = table.create(t.numel)
    local outShapeNo = {}
    for dd = 1, #shape do if dd ~= d then outShapeNo[#outShapeNo + 1] = shape[dd] end end
    local lines = C.prod(outShapeNo)
    local nst = C.stridesOf(outShapeNo)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, nst)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        local m = -math.huge
        local s = 0
        for k = 1, size do
            coord[d] = k
            local idx = coordFlat(coord, st)
            local x = vals[idx + 1]
            if x ~= -math.huge then
                if m == -math.huge then
                    m = x
                    s = 1
                elseif x > m then
                    s = s * math.exp(m - x) + 1
                    m = x
                else
                    s += math.exp(x - m)
                end
            end
            res[idx + 1] = if m == -math.huge then -math.huge else m + math.log(s)
        end
    end
    return C.fromFlat(shape, res, t.dtype)
end

function static.histc(input: Tensor, binsArg: number?, minArg: number?, maxArg: number?): Tensor
    local t = asTensor(input, "histc")
    C.check(t, "histc")
    local binsV, minV, maxV = binsArg, minArg, maxArg
    if type(binsArg) == "table" then
        binsV = binsArg.bins
        minV = binsArg.min
        maxV = binsArg.max
    end
    local bins = binsV or 100
    assert(type(bins) == "number" and bins >= 1 and bins % 1 == 0, "histc: bins must be a positive integer")
    local lo = minV or 0
    local hi = maxV or 0
    assert(type(lo) == "number" and type(hi) == "number", "histc: min and max must be numbers")
    local vals = C.flatTable(t)
    if lo == 0 and hi == 0 then
        local first = true
        for i = 1, #vals do
            local v = vals[i]
            if v == v then
                if first then lo, hi = v, v; first = false
                elseif v < lo then lo = v elseif v > hi then hi = v end
            end
        end
        if first then lo, hi = 0, 1 end
        if lo == hi then lo -= 0.5; hi += 0.5 end
    end
    assert(hi > lo, "histc: max must be greater than min")
    local width = (hi - lo) / bins
    local counts = table.create(bins, 0)
    for i = 1, #vals do
        local v = vals[i]
        if v == v and v >= lo and v <= hi then
            local b = math.floor((v - lo) / width) + 1
            if b > bins then b = bins end
            if b < 1 then b = 1 end
            counts[b] += 1
        end
    end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    return C.fromFlat({ bins }, counts, dt)
end

--////////////////////////////////////////////////////////////////////
-- NaN-aware reductions
--////////////////////////////////////////////////////////////////////

local function nanAxis(input: Tensor, dim: DimArg?, keepdim: boolean | NanAxisOptions?, name: string): (Tensor, number?, boolean)
    local t = asTensor(input, name)
    C.check(t, name)
    local dArg, kd = dim, keepdim == true
    if type(dim) == "table" then
        dArg = dim.dim
        kd = dim.keepdim == true
    end
    return t, dArg, kd
end

local function nanArgExtreme(input: Tensor, dim: DimArg?, keepdim: boolean?, isMax: boolean, name: string): Tensor
    local t, dArg, kd = nanAxis(input, dim, keepdim, name)
    local vals = C.flatTable(t)
    if dArg == nil then
        local bestV, bestI = nil, 0
        for i = 1, #vals do
            local v = vals[i]
            if v == v then
                if bestV == nil or (if isMax then v > bestV else v < bestV) then bestV, bestI = v, i end
            end
        end
        assert(bestI > 0, name .. ": all values are NaN")
        return makeIndex({}, { bestI })
    end
    assert(t.ndim >= 1, name .. ": input must have at least one dimension")
    local d = dimOf(dArg, t.ndim, name)
    local shape = t.shape
    local size = shape[d]
    local st = C.stridesOf(shape)
    local outShape = {}
    if kd then
        for dd = 1, #shape do outShape[dd] = if dd == d then 1 else shape[dd] end
    else
        for dd = 1, #shape do if dd ~= d then outShape[#outShape + 1] = shape[dd] end end
    end
    local lines = C.prod(outShape)
    local ost = C.stridesOf(outShape)
    local res = table.create(lines)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, ost)
        local j = 1
        for dd = 1, #shape do
            if kd and dd == d then coord[dd] = 1
            elseif not kd and dd == d then coord[dd] = 1
            else coord[dd] = oc[j]; j += 1 end
        end
        local bestV, bestI = nil, 0
        for k = 1, size do
            coord[d] = k
            local v = vals[coordFlat(coord, st) + 1]
            if v == v then
                if bestV == nil or (if isMax then v > bestV else v < bestV) then bestV, bestI = v, k end
            end
        end
        assert(bestI > 0, name .. ": all values are NaN along a reduction slice")
        res[o + 1] = bestI
    end
    return C.fromFlat(outShape, res, D.Int64)
end

function static.nanargmax(input: Tensor, dim: DimArg?, keepdim: boolean?): Tensor
    return nanArgExtreme(input, dim, keepdim, true, "nanargmax")
end

function static.nanargmin(input: Tensor, dim: DimArg?, keepdim: boolean?): Tensor
    return nanArgExtreme(input, dim, keepdim, false, "nanargmin")
end

local function nanStat(input: Tensor, dim: DimArg?, unbiased: boolean | number | CorrectionOptions?, keepdim: boolean?, wantStd: boolean, name: string): Tensor
    local t = asTensor(input, name)
    C.check(t, name)
    local dArg, unb, kd = dim, true, keepdim == true
    if type(dim) == "table" then
        dArg = dim.dim
        if dim.unbiased ~= nil then unb = dim.unbiased == true end
        if dim.correction ~= nil then unb = dim.correction end
        kd = dim.keepdim == true
    else
        if type(unbiased) == "table" then
            if unbiased.unbiased ~= nil then unb = unbiased.unbiased == true end
            if unbiased.correction ~= nil then unb = unbiased.correction end
            kd = unbiased.keepdim == true
        elseif unbiased ~= nil then
            unb = unbiased == true
        end
    end
    local ddof = if type(unb) == "number" then unb else (if unb then 1 else 0)
    local vals = C.flatTable(t)
    local function statOf(list: {number}): number
        local mean, count = 0, 0
        for i = 1, #list do
            local v = list[i]
            if v == v then mean += v; count += 1 end
        end
        if count == 0 then return math.huge * 0 end
        mean /= count
        if count - ddof <= 0 then return 0 / 0 end
        local acc = 0
        for i = 1, #list do
            local v = list[i]
            if v == v then acc += (v - mean) * (v - mean) end
        end
        local variance = acc / (count - ddof)
        return if wantStd then math.sqrt(variance) else variance
    end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    if dArg == nil then
        return C.fromFlat({}, { statOf(vals) }, dt)
    end
    assert(t.ndim >= 1, name .. ": input must have at least one dimension")
    local d = dimOf(dArg, t.ndim, name)
    local shape = t.shape
    local size = shape[d]
    local st = C.stridesOf(shape)
    local outShape = {}
    if kd then
        for dd = 1, #shape do outShape[dd] = if dd == d then 1 else shape[dd] end
    else
        for dd = 1, #shape do if dd ~= d then outShape[#outShape + 1] = shape[dd] end end
    end
    local lines = C.prod(outShape)
    local ost = C.stridesOf(outShape)
    local res = table.create(lines)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, ost)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1
            else coord[dd] = oc[j]; j += 1 end
        end
        local list = table.create(size)
        for k = 1, size do
            coord[d] = k
            list[k] = vals[coordFlat(coord, st) + 1]
        end
        res[o + 1] = statOf(list)
    end
    return C.fromFlat(outShape, res, dt)
end

function static.nanvar(input: Tensor, dim: DimArg?, unbiased: boolean | number | CorrectionOptions?, keepdim: boolean?): Tensor
    return nanStat(input, dim, unbiased, keepdim, false, "nanvar")
end

function static.nanstd(input: Tensor, dim: DimArg?, unbiased: boolean | number | CorrectionOptions?, keepdim: boolean?): Tensor
    return nanStat(input, dim, unbiased, keepdim, true, "nanstd")
end

local function nanValuesOf(list: {number}): {number}
    local out = {}
    for i = 1, #list do if list[i] == list[i] then out[#out + 1] = list[i] end end
    return out
end

function static.nanmedian(input: Tensor, dim: DimArg?, keepdim: boolean?): (Tensor, Tensor?)
    local t, dArg, kd = nanAxis(input, dim, keepdim, "nanmedian")
    local vals = C.flatTable(t)
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    if dArg == nil then
        local list = nanValuesOf(vals)
        if #list == 0 then return C.fromFlat({}, { 0 / 0 }, dt) end
        table.sort(list)
        local k = (#list + 1) // 2
        return C.fromFlat({}, { list[k] }, dt)
    end
    assert(t.ndim >= 1, "nanmedian: input must have at least one dimension")
    local d = dimOf(dArg, t.ndim, "nanmedian")
    local shape = t.shape
    local size = shape[d]
    local st = C.stridesOf(shape)
    local outShape = {}
    if kd then
        for dd = 1, #shape do outShape[dd] = if dd == d then 1 else shape[dd] end
    else
        for dd = 1, #shape do if dd ~= d then outShape[#outShape + 1] = shape[dd] end end
    end
    local lines = C.prod(outShape)
    local ost = C.stridesOf(outShape)
    local resV = table.create(lines)
    local resI = table.create(lines)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, ost)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1
            else coord[dd] = oc[j]; j += 1 end
        end
        local pairs = {}
        for k = 1, size do
            coord[d] = k
            local v = vals[coordFlat(coord, st) + 1]
            if v == v then pairs[#pairs + 1] = { v = v, i = k } end
        end
        if #pairs == 0 then
            resV[o + 1] = 0 / 0
            resI[o + 1] = 1
        else
            table.sort(pairs, function(a, b)
                if a.v ~= b.v then return a.v < b.v end
                return a.i < b.i
            end)
            local pick = pairs[(#pairs + 1) // 2]
            resV[o + 1] = pick.v
            resI[o + 1] = pick.i
        end
    end
    return C.fromFlat(outShape, resV, dt), makeIndex(outShape, resI)
end

local function quantileSorted(sorted: {number}, q: number): number
    local n = #sorted
    if n == 0 then return 0 / 0 end
    if q <= 0 then return sorted[1] end
    if q >= 1 then return sorted[n] end
    local pos = q * (n - 1)
    local lo = math.floor(pos)
    local frac = pos - lo
    local a = sorted[lo + 1]
    local b = sorted[math.min(lo + 2, n)]
    return a + frac * (b - a)
end

local function nanQuantileImpl(input: Tensor, q: number | Tensor | {number}, dim: DimArg?, keepdim: boolean?, name: string): Tensor
    local t = asTensor(input, name)
    C.check(t, name)
    local dArg, kd = dim, false
    if type(dim) == "table" then dArg, kd = dim.dim, dim.keepdim == true else kd = keepdim == true end
    local qVals: {number}
    local qShape: {number}? = nil
    if type(q) == "number" then
        assert(q >= 0 and q <= 1, name .. ": q must be in [0, 1]")
        qVals = { q }
    elseif C.isTensor(q) then
        qVals = C.flatTable(q)
        qShape = table.clone(q.shape)
    elseif type(q) == "table" then
        qVals = {}
        for i = 1, #q do qVals[i] = q[i] end
        qShape = { #qVals }
    else
        error(name .. ": q must be a number, Tensor or table of numbers")
    end
    for i = 1, #qVals do assert(qVals[i] >= 0 and qVals[i] <= 1, name .. ": q must be in [0, 1]") end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    local vals = C.flatTable(t)
    if dArg == nil then
        local sorted = nanValuesOf(vals)
        table.sort(sorted)
        local out = table.create(#qVals)
        for i = 1, #qVals do out[i] = quantileSorted(sorted, qVals[i]) end
        if qShape == nil then return C.fromFlat({}, out, dt) end
        return C.fromFlat(qShape, out, dt)
    end
    assert(t.ndim >= 1, name .. ": input must have at least one dimension")
    local d = dimOf(dArg, t.ndim, name)
    local shape = t.shape
    local size = shape[d]
    local st = C.stridesOf(shape)
    local outShapeNo: {number} = {}
    if kd then
        for dd = 1, #shape do outShapeNo[dd] = if dd == d then 1 else shape[dd] end
    else
        for dd = 1, #shape do if dd ~= d then outShapeNo[#outShapeNo + 1] = shape[dd] end end
    end
    local lines = C.prod(outShapeNo)
    local ost = C.stridesOf(outShapeNo)
    local coord = table.create(#shape)
    local perLine = table.create(lines)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, ost)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1
            else coord[dd] = oc[j]; j += 1 end
        end
        local list = table.create(size)
        for k = 1, size do
            coord[d] = k
            local v = vals[coordFlat(coord, st) + 1]
            if v == v then list[#list + 1] = v end
        end
        table.sort(list)
        perLine[o + 1] = list
    end
    if qShape == nil then
        local out = table.create(lines)
        for o = 1, lines do out[o] = quantileSorted(perLine[o], qVals[1]) end
        return C.fromFlat(outShapeNo, out, dt)
    end
    local outShape = {}
    for i = 1, #qShape do outShape[#outShape + 1] = qShape[i] end
    for i = 1, #outShapeNo do outShape[#outShape + 1] = outShapeNo[i] end
    local nq = #qVals
    local out = table.create(lines * nq)
    for q_i = 1, nq do
        for o = 1, lines do
            out[(q_i - 1) * lines + o] = quantileSorted(perLine[o], qVals[q_i])
        end
    end
    return C.fromFlat(outShape, out, dt)
end

function static.nanquantile(input: Tensor, q: number | Tensor | {number}, dim: DimArg?, keepdim: boolean?): Tensor
    return nanQuantileImpl(input, q, dim, keepdim, "nanquantile")
end

function static.quantile(input: Tensor, q: number | Tensor | {number}, dim: DimArg?, keepdim: boolean?): Tensor
    return nanQuantileImpl(input, q, dim, keepdim, "quantile")
end

--////////////////////////////////////////////////////////////////////
-- meshgrid / cartesian_prod / block_diag / combinations / broadcast
--////////////////////////////////////////////////////////////////////

function static.meshgrid(...: MeshArg): ...Tensor
    local args = table.pack(...)
    local n = args.n
    local indexing = "ij"
    if n >= 1 and type(args[n]) == "string" then
        indexing = args[n]; n -= 1
    elseif n >= 1 and type(args[n]) == "table" and not C.isTensor(args[n]) and args[n].indexing ~= nil then
        indexing = args[n].indexing; n -= 1
    end
    assert(indexing == "ij" or indexing == "xy", "meshgrid: indexing must be 'ij' or 'xy'")
    assert(n >= 1, "meshgrid: at least one tensor is required")
    assert(not (indexing == "xy" and n < 2), "meshgrid: indexing='xy' needs at least two tensors")
    local inputs = {}
    local dt = nil
    for i = 1, n do
        local t = asTensor(args[i], "meshgrid")
        C.check(t, "meshgrid")
        assert(t.ndim <= 1, "meshgrid: inputs must be 0-D or 1-D tensors")
        inputs[i] = t
        dt = if dt == nil then t.dtype else Promote.Promote(dt, t.dtype)
    end
    local sizes = table.create(n)
    for i = 1, n do sizes[i] = inputs[i].numel end
    local shape = table.create(n)
    for i = 1, n do shape[i] = sizes[i] end
    local axisOf = {}
    for i = 1, n do axisOf[i] = i end
    if indexing == "xy" then
        shape[1], shape[2] = sizes[2], sizes[1]
        axisOf[1], axisOf[2] = 2, 1
    end
    local out = {}
    for i = 1, n do
        local vals = numList(inputs[i])
        local axis = axisOf[i]
        local nOut = C.prod(shape)
        local res = table.create(nOut)
        local st = C.stridesOf(shape)
        for o = 0, nOut - 1 do
            local c = C.coordOf(o, shape, st)
            res[o + 1] = vals[c[axis]]
        end
        out[i] = C.fromFlat(shape, res, dt)
    end
    return table.unpack(out, 1, n)
end

function static.cartesian_prod(...: Tensor): Tensor
    local args = table.pack(...)
    assert(args.n >= 1, "cartesian_prod: at least one tensor is required")
    local inputs = {}
    local dt = nil
    for i = 1, args.n do
        local t = asTensor(args[i], "cartesian_prod")
        C.check(t, "cartesian_prod")
        inputs[i] = C.flatTable(t)
        dt = if dt == nil then t.dtype else Promote.Promote(dt, t.dtype)
    end
    local n = args.n
    local total = 1
    local sizes = table.create(n)
    for i = 1, n do sizes[i] = #inputs[i]; total *= sizes[i] end
    local out = table.create(total * n)
    for row = 0, total - 1 do
        local rem = row
        for col = n, 1, -1 do
            local digit = rem % sizes[col]
            rem = rem // sizes[col]
            out[row * n + col] = inputs[col][digit + 1]
        end
    end
    return C.fromFlat({ total, n }, out, dt)
end

function static.block_diag(...: Tensor): Tensor
    local args = table.pack(...)
    if args.n == 1 and type(args[1]) == "table" and not C.isTensor(args[1]) and C.isTensor(args[1][1]) then
        local inner = args[1]
        args = table.pack(table.unpack(inner, 1, #inner))
    end
    assert(args.n >= 1, "block_diag: at least one tensor is required")
    local blocks = {}
    local rows, cols = 0, 0
    local dt = nil
    for i = 1, args.n do
        local t = asTensor(args[i], "block_diag")
        C.check(t, "block_diag")
        local r, c
        if t.ndim == 0 then r, c = 1, 1
        elseif t.ndim == 1 then r, c = 1, t.shape[1]
        elseif t.ndim == 2 then r, c = t.shape[1], t.shape[2]
        else error("block_diag: tensors must be 0-D, 1-D or 2-D") end
        blocks[i] = { vals = C.flatTable(t), r = r, c = c }
        rows += r; cols += c
        dt = if dt == nil then t.dtype else Promote.Promote(dt, t.dtype)
    end
    local out = table.create(rows * cols, 0)
    local r0, c0 = 0, 0
    for i = 1, args.n do
        local b = blocks[i]
        for rr = 0, b.r - 1 do
            for cc = 0, b.c - 1 do
                out[(r0 + rr) * cols + (c0 + cc) + 1] = b.vals[rr * b.c + cc + 1]
            end
        end
        r0 += b.r; c0 += b.c
    end
    return C.fromFlat({ rows, cols }, out, dt)
end

function static.combinations(input: Tensor, r: number?, withReplacement: boolean | { with_replacement: boolean }?): Tensor
    local t = asTensor(input, "combinations")
    C.check(t, "combinations")
    assert(t.ndim <= 1, "combinations: input must be 1-D or 0-D")
    local vals = C.flatTable(t)
    local n = #vals
    local pick = r or 2
    assert(type(pick) == "number" and pick >= 0 and pick % 1 == 0, "combinations: r must be a non-negative integer")
    local rep = withReplacement == true
    if type(withReplacement) == "table" then rep = withReplacement.with_replacement == true end
    local rows = {}
    local cur = table.create(pick)
    local function rec(start: number, depth: number)
        if depth > pick then
            local row = table.create(pick)
            for i = 1, pick do row[i] = vals[cur[i]] end
            rows[#rows + 1] = row
            return
        end
        local from = if depth == 1 then 1 else (if rep then cur[depth - 1] else cur[depth - 1] + 1)
        for i = from, n do
            cur[depth] = i
            rec(i, depth + 1)
        end
    end
    if pick == 0 then
        -- PyTorch: r=0 yields a single empty combination of shape (1, 0)
        return C.fromFlat({ 1, 0 }, {}, t.dtype)
    end
    rec(1, 1)
    local flat = {}
    for i = 1, #rows do
        for j = 1, pick do flat[#flat + 1] = rows[i][j] end
    end
    return C.fromFlat({ #rows, pick }, flat, t.dtype)
end

function static.broadcast_shapes(...: ShapeInput): {number}
    local args = table.pack(...)
    local shapes = {}
    if args.n == 1 and type(args[1]) == "table" and type(args[1][1]) == "table" then
        shapes = args[1]
    else
        for i = 1, args.n do
            local sh = args[i]
            assert(type(sh) == "table", "broadcast_shapes: shapes must be tables of numbers")
            shapes[i] = sh
        end
    end
    assert(#shapes >= 1, "broadcast_shapes: at least one shape is required")
    local cur = {}
    for i = 1, #shapes[1] do cur[i] = shapes[1][i] end
    for i = 2, #shapes do cur = C.broadcastShape(cur, shapes[i]) end
    return cur
end

function static.broadcast_tensors(...: Tensor): ...Tensor
    local args = table.pack(...)
    assert(args.n >= 1, "broadcast_tensors: at least one tensor is required")
    local ts = {}
    local shape = nil
    for i = 1, args.n do
        local t = asTensor(args[i], "broadcast_tensors")
        C.check(t, "broadcast_tensors")
        ts[i] = t
        shape = if shape == nil then table.clone(t.shape) else C.broadcastShape(shape, t.shape)
    end
    for i = 1, args.n do ts[i] = C.expandTo(ts[i], shape) end
    return table.unpack(ts, 1, args.n)
end

function static.diagflat(input: Tensor, offset: number?): Tensor
    local t = asTensor(input, "diagflat")
    C.check(t, "diagflat")
    local vals = C.flatTable(t)
    local off = offset or 0
    assert(type(off) == "number" and off % 1 == 0, "diagflat: offset must be an integer")
    local n = #vals
    local size = n + math.abs(off)
    local out = table.create(size * size, 0)
    for i = 1, n do
        local r = if off >= 0 then i else i - off
        local c = if off >= 0 then i + off else i
        out[(r - 1) * size + c] = vals[i]
    end
    return C.fromFlat({ size, size }, out, t.dtype)
end

--////////////////////////////////////////////////////////////////////
-- trapz / trapezoid / heaviside / gcd / lcm
--////////////////////////////////////////////////////////////////////

local function trapzImpl(input: Tensor, x: Tensor | number | {number}?, dx: number?, dim: number?): Tensor
    local t = asTensor(input, "trapezoid")
    C.check(t, "trapezoid")
    assert(t.ndim >= 1, "trapezoid: input must have at least one dimension")
    local d = if dim ~= nil then dimOf(dim, t.ndim, "trapezoid") else t.ndim
    local shape = t.shape
    local size = shape[d]
    local vals = C.flatTable(t)
    local st = C.stridesOf(shape)
    local coordsX = nil
    if x ~= nil then
        local xt = asTensor(x, "trapezoid")
        C.check(xt, "trapezoid")
        assert(xt.ndim == 1 and xt.shape[1] == size, "trapezoid: x must be 1-D with the same length as input along dim")
        coordsX = C.flatTable(xt)
    end
    local step = dx or 1
    assert(type(step) == "number", "trapezoid: dx must be a number")
    local outShape = {}
    for dd = 1, #shape do if dd ~= d then outShape[#outShape + 1] = shape[dd] end end
    local lines = C.prod(outShape)
    local ost = C.stridesOf(outShape)
    local res = table.create(lines)
    local coord = table.create(#shape)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShape, ost)
        local j = 1
        for dd = 1, #shape do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        local acc = 0
        local prev = nil
        for k = 1, size do
            coord[d] = k
            local v = vals[coordFlat(coord, st) + 1]
            if k > 1 then
                local w = if coordsX ~= nil then coordsX[k] - coordsX[k - 1] else step
                acc += 0.5 * (prev + v) * w
            end
            prev = v
        end
        res[o + 1] = acc
    end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    return C.fromFlat(outShape, res, dt)
end

function static.trapezoid(input: Tensor, x: Tensor | number | {number}?, dx: number?, dim: number?): Tensor
    return trapzImpl(input, x, dx, dim)
end

static.trapz = static.trapezoid

function static.heaviside(input: Tensor, values: Tensor | number): Tensor
    local t = asTensor(input, "heaviside")
    C.check(t, "heaviside")
    local fn = function(x: number, v: number): number
        if x > 0 then return 1 end
        if x < 0 then return 0 end
        return v
    end
    if type(values) == "number" then
        return C.unary(t, function(x) return fn(x, values) end)
    end
    local v = asTensor(values, "heaviside")
    return C.binary(t, v, fn)
end

local function checkIntOperands(a: Tensor | number, b: Tensor | number, name: string): (Tensor, Tensor)
    local ta = asTensor(a, name)
    local tb = asTensor(b, name)
    assert(DTypeDescriptor.IsInteger(ta.dtype) and DTypeDescriptor.IsInteger(tb.dtype),
        name .. ": inputs must have integer dtype")
    return ta, tb
end

local function gcdScalar(a: number, b: number): number
    local x = math.abs(math.floor(a + 0.5))
    local y = math.abs(math.floor(b + 0.5))
    while y ~= 0 do
        local r = x % y
        x = y
        y = r
    end
    return x
end

function static.gcd(input: Tensor, other: Tensor, opts: TensorOptions?): Tensor
    local a, b = checkIntOperands(input, other, "gcd")
    return C.binary(a, b, gcdScalar)
end

function static.lcm(input: Tensor, other: Tensor, opts: TensorOptions?): Tensor
    local a, b = checkIntOperands(input, other, "lcm")
    return C.binary(a, b, function(x, y)
        local ix = math.abs(math.floor(x + 0.5))
        local iy = math.abs(math.floor(y + 0.5))
        if ix == 0 or iy == 0 then return 0 end
        local g = gcdScalar(ix, iy)
        return (ix // g) * iy
    end)
end

--////////////////////////////////////////////////////////////////////
-- frexp / ldexp / angle helpers / inf checks / complex pairs
--////////////////////////////////////////////////////////////////////

function static.frexp(input: Tensor): (Tensor, Tensor)
    local t = asTensor(input, "frexp")
    C.check(t, "frexp")
    local vals = C.flatTable(t)
    local mant = table.create(#vals)
    local exps = table.create(#vals)
    for i = 1, #vals do
        local x = vals[i]
        if x == 0 or x ~= x or x == math.huge or x == -math.huge then
            mant[i] = x
            exps[i] = 0
        else
            local e = 0
            local m = x
            while math.abs(m) >= 1 do m /= 2; e += 1 end
            while math.abs(m) > 0 and math.abs(m) < 0.5 do m *= 2; e -= 1 end
            mant[i] = m
            exps[i] = e
        end
    end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    return C.fromFlat(t.shape, mant, dt), C.fromFlat(t.shape, exps, D.Int32)
end

local function ldexpScalar(x: number, e: number): number
    if x == 0 or x ~= x or x == math.huge or x == -math.huge then return x end
    local ie = math.floor(e + 0.5)
    if ie > 1024 then return if x > 0 then math.huge else -math.huge end
    if ie < -1200 then return if x > 0 then 0 else -0.0 end
    if type(math.ldexp) == "function" then return math.ldexp(x, ie) end
    return x * (2 ^ ie)
end

function static.ldexp(input: Tensor, other: Tensor | number): Tensor
    local t = asTensor(input, "ldexp")
    C.check(t, "ldexp")
    if type(other) == "number" then
        return C.unary(t, function(x) return ldexpScalar(x, other) end)
    end
    local o = asTensor(other, "ldexp")
    return C.binary(t, o, function(x, e) return ldexpScalar(x, e) end)
end

function static.deg2rad(input: Tensor): Tensor
    local t = asTensor(input, "deg2rad")
    C.check(t, "deg2rad")
    return C.unary(t, function(x) return x * (math.pi / 180) end)
end

function static.rad2deg(input: Tensor): Tensor
    local t = asTensor(input, "rad2deg")
    C.check(t, "rad2deg")
    return C.unary(t, function(x) return x * (180 / math.pi) end)
end

function static.isposinf(input: Tensor): Tensor
    local t = asTensor(input, "isposinf")
    C.check(t, "isposinf")
    local vals = C.flatTable(t)
    local flags = table.create(#vals)
    for i = 1, #vals do flags[i] = if vals[i] == math.huge then 1 else 0 end
    return makeBool(t.shape, flags)
end

function static.isneginf(input: Tensor): Tensor
    local t = asTensor(input, "isneginf")
    C.check(t, "isneginf")
    local vals = C.flatTable(t)
    local flags = table.create(#vals)
    for i = 1, #vals do flags[i] = if vals[i] == -math.huge then 1 else 0 end
    return makeBool(t.shape, flags)
end

function static.isreal(input: Tensor | ComplexTensor): Tensor
    if isPair(input) then
        local _, imag = pairOf(input, "isreal")
        local vals = C.flatTable(imag)
        local flags = table.create(#vals)
        for i = 1, #vals do flags[i] = if vals[i] == 0 then 1 else 0 end
        return makeBool(imag.shape, flags)
    end
    local t = asTensor(input, "isreal")
    C.check(t, "isreal")
    local flags = table.create(t.numel, 1)
    return makeBool(t.shape, flags)
end

function static.real(input: Tensor | ComplexTensor): Tensor
    if isPair(input) then return input.real end
    local t = asTensor(input, "real")
    return t
end

function static.imag(input: Tensor | ComplexTensor): Tensor
    if isPair(input) then return input.imag end
    local t = asTensor(input, "imag")
    C.check(t, "imag")
    local dt = if t.dtype == D.Float64 then D.Float64 else D.Float32
    return C.fromFlat(table.clone(t.shape), table.create(t.numel, 0), dt)
end

function static.conj(input: Tensor | ComplexTensor): Tensor | ComplexTensor
    if isPair(input) then
        local re, im = pairOf(input, "conj")
        return { real = re, imag = im:neg() }
    end
    return asTensor(input, "conj")
end

function static.polar(absArg: Tensor, angleArg: Tensor): ComplexTensor
    local a = asTensor(absArg, "polar")
    local th = asTensor(angleArg, "polar")
    C.check(a, "polar"); C.check(th, "polar")
    return {
        real = C.binary(a, th, function(r, t) return r * math.cos(t) end),
        imag = C.binary(a, th, function(r, t) return r * math.sin(t) end),
    }
end

function static.angle(input: Tensor | ComplexTensor): Tensor
    if isPair(input) then
        local re, im = pairOf(input, "angle")
        return C.binary(im, re, function(y, x) return math.atan(y, x) end)
    end
    local t = asTensor(input, "angle")
    C.check(t, "angle")
    return C.unary(t, function(v) return if v < 0 then math.pi else 0 end)
end

function static.view_as_complex(input: Tensor): ComplexTensor
    local t = asTensor(input, "view_as_complex")
    C.check(t, "view_as_complex")
    assert(t.ndim >= 1 and t.shape[t.ndim] == 2, "view_as_complex: input must have last dimension of size 2")
    local shape = {}
    for d = 1, t.ndim - 1 do shape[d] = t.shape[d] end
    local vals = C.flatTable(t)
    local n = t.numel // 2
    local re = table.create(n)
    local im = table.create(n)
    for i = 1, n do
        re[i] = vals[2 * i - 1]
        im[i] = vals[2 * i]
    end
    local dt = if t.dtype == D.Float64 then D.Float64 else D.Float32
    return { real = C.fromFlat(shape, re, dt), imag = C.fromFlat(shape, im, dt) }
end

function static.view_as_real(input: ComplexTensor): Tensor
    local re, im = pairOf(input, "view_as_real")
    assert(#re.shape == #im.shape, "view_as_real: real and imag shapes differ")
    local shape = table.clone(re.shape)
    shape[#shape + 1] = 2
    local rv, iv = C.flatTable(re), C.flatTable(im)
    local vals = table.create(#rv * 2)
    for i = 1, #rv do
        vals[2 * i - 1] = rv[i]
        vals[2 * i] = iv[i]
    end
    local dt = if re.dtype == D.Float64 then D.Float64 else D.Float32
    return C.fromFlat(shape, vals, dt)
end

--////////////////////////////////////////////////////////////////////
-- poisson sampling
--////////////////////////////////////////////////////////////////////

function static.poisson(input: Tensor, generator: (() -> number)?): Tensor
    local t = asTensor(input, "poisson")
    C.check(t, "poisson")
    local vals = C.flatTable(t)
    local out = table.create(#vals)
    local function draw(lam: number): number
        if lam ~= lam or lam < 0 then error("poisson: rate must be non-negative") end
        if lam == 0 then return 0 end
        if lam < 30 then
            local L = math.exp(-lam)
            local k = 0
            local p = 1
            repeat
                k += 1
                p *= math.random()
            until p <= L
            return k - 1
        end
        local u1 = math.max(math.random(), 1e-12)
        local u2 = math.random()
        local z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        local k = math.floor(lam + math.sqrt(lam) * z + 0.5)
        if k < 0 then k = 0 end
        return k
    end
    for i = 1, #vals do out[i] = draw(vals[i]) end
    local dt = if DTypeDescriptor.IsFloating(t.dtype) then t.dtype else D.Float32
    return C.fromFlat(t.shape, out, dt)
end

--////////////////////////////////////////////////////////////////////
-- scatter (out-of-place) / index_put / index_copy / index_fill / masked_scatter
--////////////////////////////////////////////////////////////////////

local function copyFlat(vals: {number}): {number}
    return table.clone(vals)
end

function static.scatter(input: Tensor, dim: number, index: Tensor, srcOrValue: Tensor | number, reduceArg: string | ReduceOptions?): Tensor
    local t = asTensor(input, "scatter")
    C.check(t, "scatter")
    assert(t.ndim >= 1, "scatter: input must have at least one dimension")
    local d = dimOf(dim, t.ndim, "scatter")
    local idx = asTensor(index, "scatter")
    assert(idx.ndim == t.ndim, "scatter: index must have the same number of dimensions as input")
    local reduce = reduceArg
    if type(reduceArg) == "table" then reduce = reduceArg.reduce end
    local srcT, srcNum = nil, nil
    if type(srcOrValue) == "number" then srcNum = srcOrValue
    else
        srcT = asTensor(srcOrValue, "scatter")
        assert(srcT.ndim == idx.ndim, "scatter: src must have the same number of dimensions as index")
        for dd = 1, t.ndim do
            assert(srcT.shape[dd] >= idx.shape[dd], "scatter: src shape must be at least index shape")
        end
    end
    for dd = 1, t.ndim do
        if dd ~= d then assert(idx.shape[dd] <= t.shape[dd], "scatter: index out of bounds for dim " .. dd) end
    end
    local out = copyFlat(C.flatTable(t))
    local inSt = C.stridesOf(t.shape)
    local idxVals = C.flatTable(idx)
    local idxSt = C.stridesOf(idx.shape)
    local srcVals = if srcT ~= nil then C.flatTable(srcT) else nil
    local srcSt = if srcT ~= nil then C.stridesOf(srcT.shape) else nil
    local sums, counts = nil, nil
    if reduce == "mean" then
        sums = copyFlat(C.flatTable(t))
        counts = table.create(t.numel, 1)
    end
    for i = 0, idx.numel - 1 do
        local c = C.coordOf(i, idx.shape, idxSt)
        local target = idxVals[i + 1]
        assert(target == math.floor(target) and target >= 1 and target <= t.shape[d],
            "scatter: index value " .. tostring(target) .. " out of range 1.." .. tostring(t.shape[d]))
        local tc = table.clone(c)
        tc[d] = target
        local dst = coordFlat(tc, inSt) + 1
        local v = if srcT ~= nil then srcVals[coordFlat(c, srcSt) + 1] else srcNum
        if reduce == nil then
            out[dst] = v
        elseif reduce == "sum" then
            out[dst] += v
        elseif reduce == "multiply" then
            out[dst] *= v
        elseif reduce == "amax" then
            if v > out[dst] then out[dst] = v end
        elseif reduce == "amin" then
            if v < out[dst] then out[dst] = v end
        elseif reduce == "mean" then
            sums[dst] += v
            counts[dst] += 1
        else
            error("scatter: unknown reduce '" .. tostring(reduce) .. "'; expected sum, multiply, amax, amin or mean")
        end
    end
    if reduce == "mean" then
        for i = 1, #out do out[i] = sums[i] / counts[i] end
    end
    return C.fromFlat(t.shape, out, t.dtype)
end

local function sourceValues(source: Tensor | number, needed: number, name: string): {number}?
    if type(source) == "number" then return nil end
    local s = asTensor(source, name)
    local vals = C.flatTable(s)
    assert(#vals == needed, string.format("%s: values has %d elements, expected %d", name, #vals, needed))
    return vals
end

function static.index_put(input: Tensor, indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean | AccumulateOptions?): Tensor
    local t = asTensor(input, "index_put")
    C.check(t, "index_put")
    local acc = accumulate == true or (type(accumulate) == "table" and accumulate.accumulate == true)
    local out = copyFlat(C.flatTable(t))
    local st = C.stridesOf(t.shape)
    local scalarVal = if type(values) == "number" then values else nil
    if C.isTensor(indices) then
        local idx = asTensor(indices, "index_put")
        local idxVals = C.flatTable(idx)
        local n = #idxVals
        if t.ndim == 1 then
            local vals = nil
            if scalarVal == nil then vals = sourceValues(values, n, "index_put") end
            for k = 1, n do
                local pos = idxVals[k]
                assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[1], "index_put: index out of range")
                local v = if scalarVal ~= nil then scalarVal else vals[k]
                out[pos] = if acc then out[pos] + v else v
            end
            return C.fromFlat(t.shape, out, t.dtype)
        end
        local rowSize = t.numel // t.shape[1]
        local vals = nil
        if scalarVal == nil then vals = sourceValues(values, n * rowSize, "index_put") end
        for k = 1, n do
            local pos = idxVals[k]
            assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[1], "index_put: index out of range")
            local base = (pos - 1) * rowSize
            for j = 1, rowSize do
                local v = if scalarVal ~= nil then scalarVal else vals[(k - 1) * rowSize + j]
                out[base + j] = if acc then out[base + j] + v else v
            end
        end
        return C.fromFlat(t.shape, out, t.dtype)
    end
    assert(type(indices) == "table" and #indices >= 1, "index_put: indices must be a Tensor or a non-empty table of Tensors")
    local k = #indices
    assert(k <= t.ndim, "index_put: too many index tensors for input rank")
    local idxLists = {}
    local n = nil
    for i = 1, k do
        local idx = asTensor(indices[i], "index_put")
        local iv = C.flatTable(idx)
        assert(idx.ndim == 1, "index_put: each index tensor must be 1-D")
        if n == nil then n = #iv else assert(#iv == n, "index_put: all index tensors must have the same length") end
        idxLists[i] = iv
    end
    local tailShape = {}
    for dd = k + 1, t.ndim do tailShape[#tailShape + 1] = t.shape[dd] end
    local tailSize = C.prod(tailShape)
    local vals = nil
    if scalarVal == nil then vals = sourceValues(values, n * tailSize, "index_put") end
    local tailSt = C.stridesOf(tailShape)
    for i = 1, n do
        local coord = table.create(t.ndim)
        for dd = 1, k do
            local pos = idxLists[dd][i]
            assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[dd], "index_put: index out of range at dim " .. dd)
            coord[dd] = pos
        end
        for j = 0, tailSize - 1 do
            local tc = C.coordOf(j, tailShape, tailSt)
            for dd = 1, #tailShape do coord[k + dd] = tc[dd] end
            local dst = coordFlat(coord, st) + 1
            local v = if scalarVal ~= nil then scalarVal else vals[(i - 1) * tailSize + j + 1]
            out[dst] = if acc then out[dst] + v else v
        end
    end
    return C.fromFlat(t.shape, out, t.dtype)
end

function static.index_copy(input: Tensor, dim: number, index: Tensor, source: Tensor): Tensor
    local t = asTensor(input, "index_copy")
    C.check(t, "index_copy")
    assert(t.ndim >= 1, "index_copy: input must have at least one dimension")
    local d = dimOf(dim, t.ndim, "index_copy")
    local idx = asTensor(index, "index_copy")
    assert(idx.ndim == 1, "index_copy: index must be 1-D")
    local idxVals = C.flatTable(idx)
    local n = #idxVals
    local src = asTensor(source, "index_copy")
    assert(src.ndim == t.ndim, "index_copy: source must have the same number of dimensions as input")
    for dd = 1, t.ndim do
        local want = if dd == d then n else t.shape[dd]
        assert(src.shape[dd] == want, string.format("index_copy: source shape mismatch at dim %d (got %d, want %d)", dd, src.shape[dd], want))
    end
    local out = copyFlat(C.flatTable(t))
    local st, sst = C.stridesOf(t.shape), C.stridesOf(src.shape)
    local srcVals = C.flatTable(src)
    local outShapeNo = {}
    for dd = 1, t.ndim do if dd ~= d then outShapeNo[#outShapeNo + 1] = t.shape[dd] end end
    local lines = C.prod(outShapeNo)
    local ost = C.stridesOf(outShapeNo)
    local coord = table.create(t.ndim)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, ost)
        local j = 1
        for dd = 1, t.ndim do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        for kk = 1, n do
            local pos = idxVals[kk]
            assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[d], "index_copy: index out of range")
            coord[d] = kk
            local srcFlat = coordFlat(coord, sst) + 1
            coord[d] = pos
            out[coordFlat(coord, st) + 1] = srcVals[srcFlat]
        end
    end
    return C.fromFlat(t.shape, out, t.dtype)
end

function static.index_fill(input: Tensor, dim: number, index: Tensor, value: number | Tensor): Tensor
    local t = asTensor(input, "index_fill")
    C.check(t, "index_fill")
    assert(t.ndim >= 1, "index_fill: input must have at least one dimension")
    local d = dimOf(dim, t.ndim, "index_fill")
    local idx = asTensor(index, "index_fill")
    local idxVals = C.flatTable(idx)
    local fillVal = value
    if C.isTensor(value) then
        local vv = C.flatTable(value)
        assert(#vv == 1, "index_fill: value tensor must have one element")
        fillVal = vv[1]
    end
    assert(type(fillVal) == "number", "index_fill: value must be a number or one-element tensor")
    local out = copyFlat(C.flatTable(t))
    local st = C.stridesOf(t.shape)
    local outShapeNo = {}
    for dd = 1, t.ndim do if dd ~= d then outShapeNo[#outShapeNo + 1] = t.shape[dd] end end
    local lines = C.prod(outShapeNo)
    local ost = C.stridesOf(outShapeNo)
    local coord = table.create(t.ndim)
    for o = 0, lines - 1 do
        local oc = C.coordOf(o, outShapeNo, ost)
        local j = 1
        for dd = 1, t.ndim do
            if dd == d then coord[dd] = 1 else coord[dd] = oc[j]; j += 1 end
        end
        for kk = 1, #idxVals do
            local pos = idxVals[kk]
            assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[d], "index_fill: index out of range")
            coord[d] = pos
            out[coordFlat(coord, st) + 1] = fillVal
        end
    end
    return C.fromFlat(t.shape, out, t.dtype)
end

function static.masked_scatter(input: Tensor, mask: Tensor, source: Tensor): Tensor
    local t = asTensor(input, "masked_scatter")
    C.check(t, "masked_scatter")
    local m = asTensor(mask, "masked_scatter")
    assert(m.ndim == t.ndim, "masked_scatter: mask must have the same number of dimensions as input")
    for dd = 1, t.ndim do
        assert(m.shape[dd] == t.shape[dd] or m.shape[dd] == 1, "masked_scatter: mask must be broadcastable to input")
    end
    local src = asTensor(source, "masked_scatter")
    local srcVals = C.flatTable(src)
    local inVals = C.flatTable(t)
    local maskVals = C.flatTable(m)
    local st = C.stridesOf(t.shape)
    local mst = C.stridesOf(m.shape)
    local out = table.create(t.numel)
    local srcPos = 0
    local coord = table.create(t.ndim)
    for i = 0, t.numel - 1 do
        local c = C.coordOf(i, t.shape, st)
        for dd = 1, t.ndim do
            coord[dd] = if m.shape[dd] == 1 then 1 else c[dd]
        end
        local mv = maskVals[coordFlat(coord, mst) + 1]
        if mv ~= 0 then
            srcPos += 1
            assert(srcPos <= #srcVals, string.format("masked_scatter: source has %d elements but the mask selects more", #srcVals))
            out[i + 1] = srcVals[srcPos]
        else
            out[i + 1] = inVals[i + 1]
        end
    end
    return C.fromFlat(t.shape, out, t.dtype)
end

function static.take(input: Tensor, index: Tensor): Tensor
    local t = asTensor(input, "take")
    C.check(t, "take")
    local idx = asTensor(index, "take")
    local idxVals = C.flatTable(idx)
    local vals = C.flatTable(t)
    local out = table.create(#idxVals)
    for i = 1, #idxVals do
        local p = idxVals[i]
        assert(p == math.floor(p) and p >= 1 and p <= #vals, "take: index out of range 1.." .. tostring(#vals))
        out[i] = vals[p]
    end
    return C.fromFlat(idx.shape, out, t.dtype)
end

function static.take_along_dim(input: Tensor, indices: Tensor, dim: DimArg?): Tensor
    local t = asTensor(input, "take_along_dim")
    C.check(t, "take_along_dim")
    local idx = asTensor(indices, "take_along_dim")
    if dim == nil then
        local flatIn = C.flatTable(t)
        local idxVals = C.flatTable(idx)
        local out = table.create(#idxVals)
        for i = 1, #idxVals do
            local p = idxVals[i]
            assert(p == math.floor(p) and p >= 1 and p <= #flatIn, "take_along_dim: index out of range")
            out[i] = flatIn[p]
        end
        return C.fromFlat({ #idxVals }, out, t.dtype)
    end
    assert(t.ndim >= 1, "take_along_dim: input must have at least one dimension")
    local d = dimOf(dim, t.ndim, "take_along_dim")
    assert(idx.ndim == t.ndim, "take_along_dim: indices must have the same number of dimensions as input")
    local outShape = table.create(t.ndim)
    for dd = 1, t.ndim do
        local a, b = t.shape[dd], idx.shape[dd]
        assert(a == b or a == 1 or b == 1, "take_along_dim: input and indices shapes must broadcast")
        outShape[dd] = math.max(a, b)
    end
    local inVals = C.flatTable(t)
    local idxVals = C.flatTable(idx)
    local inSt, idxSt, outSt = C.stridesOf(t.shape), C.stridesOf(idx.shape), C.stridesOf(outShape)
    local out = table.create(C.prod(outShape))
    local inCoord = table.create(t.ndim)
    local idxCoord = table.create(t.ndim)
    for o = 0, C.prod(outShape) - 1 do
        local oc = C.coordOf(o, outShape, outSt)
        for dd = 1, t.ndim do
            idxCoord[dd] = if idx.shape[dd] == 1 then 1 else oc[dd]
            inCoord[dd] = if t.shape[dd] == 1 then 1 else oc[dd]
        end
        local pos = idxVals[coordFlat(idxCoord, idxSt) + 1]
        assert(pos == math.floor(pos) and pos >= 1 and pos <= t.shape[d], "take_along_dim: index out of range")
        inCoord[d] = pos
        out[o + 1] = inVals[coordFlat(inCoord, inSt) + 1]
    end
    return C.fromFlat(outShape, out, t.dtype)
end

function static.as_strided(input: Tensor, size: {number}, stride: {number}, storageOffset: number?): Tensor
    local t = asTensor(input, "as_strided")
    C.check(t, "as_strided")
    assert(type(size) == "table" and type(stride) == "table", "as_strided: size and stride must be tables")
    assert(#size == #stride, "as_strided: size and stride must have the same length")
    return t:as_strided(size, stride, storageOffset)
end

function static.fliplr(input: Tensor): Tensor
    local t = asTensor(input, "fliplr")
    C.check(t, "fliplr")
    assert(t.ndim >= 2, "fliplr: input must have at least 2 dimensions")
    return t:flip({ 2 })
end

function static.flipud(input: Tensor): Tensor
    local t = asTensor(input, "flipud")
    C.check(t, "flipud")
    assert(t.ndim >= 1, "flipud: input must have at least one dimension")
    return t:flip({ 1 })
end

function static.unflatten(input: Tensor, dim: number, sizes: number | {number}): Tensor
    local t = asTensor(input, "unflatten")
    C.check(t, "unflatten")
    assert(t.ndim >= 1, "unflatten: input must have at least one dimension")
    local d = dimOf(dim, t.ndim, "unflatten")
    local dimSize = t.shape[d]
    local newSizes = {}
    if type(sizes) == "number" then
        assert(sizes >= 1 and sizes % 1 == 0 and dimSize % sizes == 0, "unflatten: size must divide the dimension size")
        newSizes = { dimSize // sizes, sizes }
    elseif type(sizes) == "table" then
        local prod = 1
        for i = 1, #sizes do
            assert(type(sizes[i]) == "number" and sizes[i] >= 1 and sizes[i] % 1 == 0, "unflatten: sizes must be positive integers")
            newSizes[i] = sizes[i]
            prod *= sizes[i]
        end
        assert(prod == dimSize, string.format("unflatten: sizes product %d does not match dim size %d", prod, dimSize))
    else
        error("unflatten: sizes must be a number or a table of numbers")
    end
    local newShape = {}
    for dd = 1, t.ndim do
        if dd == d then
            for i = 1, #newSizes do newShape[#newShape + 1] = newSizes[i] end
        else
            newShape[#newShape + 1] = t.shape[dd]
        end
    end
    return t:reshape(newShape)
end

return static
