--!strict
-- LewaTorch.Testing  torch.testing-compatible assertions
local C = require(script.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor

export type TestValue = number | boolean | string | Tensor | {TestValue} | {[string]: TestValue}
export type AssertCloseOptions = {
    rtol: number?,
    atol: number?,
    equal_nan: boolean?,
    check_dtype: boolean?,
    msg: string?,
}
export type AssertEqualOptions = { msg: string? }

local M = {}

local function show(v: number): string
    if v ~= v then return "nan" end
    return tostring(v)
end

local function closeEnough(a: number, e: number, rtol: number, atol: number, equalNan: boolean): boolean
    if a ~= a and e ~= e then return equalNan end
    if a == e then return true end
    if a ~= a or e ~= e then return false end
    if a == math.huge or a == -math.huge or e == math.huge or e == -math.huge then return false end
    return math.abs(a - e) <= atol + rtol * math.abs(e)
end

function M.assert_close(actual: Tensor | number, expected: Tensor | number, opts: AssertCloseOptions?): boolean
    local o = opts or {}
    assert(type(o) == "table", "assert_close: opts must be a table")
    local rtol = if o.rtol == nil then 1.3e-6 else o.rtol
    local atol = if o.atol == nil then 1e-5 else o.atol
    assert(type(rtol) == "number" and rtol >= 0, "assert_close: rtol must be a non-negative number")
    assert(type(atol) == "number" and atol >= 0, "assert_close: atol must be a non-negative number")
    local equalNan = o.equal_nan == true
    local checkDtype = if o.check_dtype == nil then true else o.check_dtype
    local msg = if o.msg ~= nil then tostring(o.msg) .. ": " else ""
    if type(actual) == "number" and type(expected) == "number" then
        if not closeEnough(actual, expected, rtol, atol, equalNan) then
            error(string.format("%svalues are not close: actual=%s expected=%s (rtol=%g atol=%g)",
                msg, show(actual), show(expected), rtol, atol), 0)
        end
        return true
    end
    assert(C.isTensor(actual) and C.isTensor(expected),
        "assert_close: expected two Tensors (or two numbers), got " .. type(actual) .. " and " .. type(expected))
    local aT = actual :: Tensor
    local eT = expected :: Tensor
    if checkDtype then
        assert(aT.dtype == eT.dtype,
            msg .. "dtype mismatch: actual=" .. tostring(aT.dtype) .. " expected=" .. tostring(eT.dtype))
    end
    assert(#aT.shape == #eT.shape,
        string.format("%sshape mismatch: actual=[%s] expected=[%s]",
            msg, table.concat(aT.shape, "x"), table.concat(eT.shape, "x")))
    for d = 1, #aT.shape do
        assert(aT.shape[d] == eT.shape[d],
            string.format("%sshape mismatch: actual=[%s] expected=[%s]",
                msg, table.concat(aT.shape, "x"), table.concat(eT.shape, "x")))
    end
    local av = aT:to_table()
    local ev = eT:to_table()
    assert(#av == #ev, "assert_close: element count mismatch")
    local mismatches = 0
    local first = nil
    local maxDiff = 0
    for i = 1, #av do
        local a, e = av[i], ev[i]
        if not closeEnough(a, e, rtol, atol, equalNan) then
            mismatches += 1
            if first == nil then first = { i = i, a = a, e = e } end
        end
        if a == a and e == e and a ~= math.huge and a ~= -math.huge and e ~= math.huge and e ~= -math.huge then
            local d = math.abs(a - e)
            if d > maxDiff then maxDiff = d end
        end
    end
    if mismatches > 0 then
        error(string.format(
            "%sTensor values are not close: %d of %d elements differ; first at flat index %d: actual=%s expected=%s (rtol=%g atol=%g max diff=%g)",
            msg, mismatches, #av, first.i, show(first.a), show(first.e), rtol, atol, maxDiff), 0)
    end
    return true
end

function M.assert_equal(actual: TestValue, expected: TestValue, opts: AssertEqualOptions?): boolean
    local o = opts or {}
    local msg = if o.msg ~= nil then tostring(o.msg) .. ": " else ""
    if C.isTensor(actual) or C.isTensor(expected) then
        assert(C.isTensor(actual) and C.isTensor(expected), msg .. "one value is a Tensor and the other is not")
        local aT = actual :: Tensor
        local eT = expected :: Tensor
        assert(aT.dtype == eT.dtype,
            msg .. "dtype mismatch: actual=" .. tostring(aT.dtype) .. " expected=" .. tostring(eT.dtype))
        assert(#aT.shape == #eT.shape,
            string.format("%sshape mismatch: actual=[%s] expected=[%s]",
                msg, table.concat(aT.shape, "x"), table.concat(eT.shape, "x")))
        for d = 1, #aT.shape do
            assert(aT.shape[d] == eT.shape[d],
                string.format("%sshape mismatch: actual=[%s] expected=[%s]",
                    msg, table.concat(aT.shape, "x"), table.concat(eT.shape, "x")))
        end
        local av = aT:to_table()
        local ev = eT:to_table()
        for i = 1, #av do
            local a, e = av[i], ev[i]
            local bothNan = (a ~= a) and (e ~= e)
            if not bothNan and a ~= e then
                error(string.format("%sTensor values differ at flat index %d: actual=%s expected=%s",
                    msg, i, show(a), show(e)), 0)
            end
        end
        return true
    end
    if type(actual) == "number" and type(expected) == "number" then
        local bothNan = (actual ~= actual) and (expected ~= expected)
        assert(bothNan or actual == expected,
            msg .. "values differ: " .. show(actual) .. " vs " .. show(expected))
        return true
    end
    assert(actual == expected, msg .. "values differ: " .. tostring(actual) .. " vs " .. tostring(expected))
    return true
end

return M
