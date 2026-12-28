--!optimize 2
--////////////////////////////////////////////////////////////////////
-- VerificationAPI  pins for the PyTorch-compatibility surface
--
-- Split (task 196a) into VerificationAPIPart1/2/3 so no single Source
-- approaches Roblox's 200,000-byte cap. Hook order and all pin labels
-- are unchanged; M.Run runs the parts in the original order.
--////////////////////////////////////////////////////////////////////
local TypesMod = require(script.Parent.Types)
local M = {}

function M.Run(kit: { [string]: Types.RuntimeValue }): number
    local SC = require(script.Parent)
    local Tensor = require(script.Parent.Core.Tensor.Tensor)
    local Types = require(script.Parent.Types)
    local C = require(script.Parent.ExtraCommon)
    local flat = C.flatTable
    local function mk(shape: {number}, values: {number}): Types.RuntimeValue
        return C.fromFlat(shape, values, Types.Enums.DType.Float32)
    end
    local function allClose(t: Types.RuntimeValue, want: {number}, tol: number?): boolean
        local got = flat(t)
        if #got ~= #want then return false end
        local tt = tol or 1e-4
        for i = 1, #got do
            if math.abs(got[i] - want[i]) > tt * (1 + math.max(math.abs(got[i]), math.abs(want[i]))) then return false end
        end
        return true
    end
    local function approx(a: number, b: number, tol: number?): boolean
        local t = tol or 1e-4
        return math.abs(a - b) <= t * (1 + math.max(math.abs(a), math.abs(b)))
    end
    SC.seed(424242)
    local ctx = {
        SC = SC, Tensor = Tensor, Types = Types, C = C, flat = flat,
        mk = mk, allClose = allClose, approx = approx,
    }
    local total = 0
    total += require(script.Parent.VerificationAPIPart1).Run(kit, ctx)
    total += require(script.Parent.VerificationAPIPart2).Run(kit, ctx)
    total += require(script.Parent.VerificationAPIPart3).Run(kit, ctx)
    return total
end

return M
