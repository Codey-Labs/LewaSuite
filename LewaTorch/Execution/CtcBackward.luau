--!strict
--!optimize 2
-- Task 622: ctc backward. The alpha/beta recursions are order-dependent, so nothing here can be reordered or vectorised - what can go
-- is the per-lookup cost. Every inner iteration used to call lp:get({t, n, y[ss]}) (a table allocation plus bounds checks per call) and
-- the score tables were nested Lua tables (one allocation per timestep). Now the log-probs are read flat once and alpha/beta are flat
-- arrays, which turns the innermost work into integer arithmetic. The scatter into d goes through Store.accumulator.
local Types = require(script.Parent.Parent.Types)
local Store = require(script.Parent.Parent.Kernels.Store)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)

local M = {}

local function logaddexp(a: number, b: number): number
    if a == -math.huge then return b end
    if b == -math.huge then return a end
    local m = if a > b then a else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))
end

function M.run(lp: Types.Tensor, targets: Types.Tensor, inLens: Types.Tensor, tarLens: Types.Tensor, blank: number, grad: Types.Tensor): Types.Tensor
    local T, N, C = lp.shape[1], lp.shape[2], lp.shape[3]
    local NEG = -math.huge

    -- Flat logical view of the log-probs; falls back to a copy if the tensor is not f32-contiguous.
    local lpFlat
    local ok = pcall(function() lpFlat = Store.readFlat(lp) end)
    if not ok or lpFlat == nil then
        lpFlat = table.create(T * N * C)
        for t = 1, T do for n = 1, N do for c = 1, C do
            lpFlat[((t - 1) * N + (n - 1)) * C + c] = lp:get({ t, n, c })
        end end end
    end

    local function num(v: Types.RuntimeValue): number
        if typeof(v) == "number" then return v end
        local t = v :: Types.Int64Value
        if t.lo ~= nil then return t.lo end
        error("ctc backward: non-numeric")
    end

    local d = Tensor.new({ T, N, C }, { dtype = lp.dtype }); d:zero_()
    local acc = Store.accumulator(d)

    local y: { number } = table.create(64)
    for n = 1, N do
        local gn = grad:get({ n })
        if gn ~= 0 then
            local Tn = num(inLens:get({ n }))
            local Sn = num(tarLens:get({ n }))
            table.clear(y)
            for i = 1, Sn do
                y[#y + 1] = blank
                y[#y + 1] = num(targets:get({ n, i }))
            end
            y[#y + 1] = blank
            local L2 = #y

            local alpha = table.create(Tn * L2, NEG)
            local function lpAt(t: number, c: number): number
                return lpFlat[((t - 1) * N + (n - 1)) * C + c]
            end
            local function aIdx(t: number, ss: number): number return (t - 1) * L2 + ss end
            alpha[aIdx(1, 1)] = lpAt(1, y[1])
            if L2 > 1 then alpha[aIdx(1, 2)] = lpAt(1, y[2]) end
            for t = 2, Tn do
                local row = (t - 1) * L2
                local prev = (t - 2) * L2
                for ss = 1, L2 do
                    local best = alpha[prev + ss]
                    if ss > 1 then best = logaddexp(best, alpha[prev + ss - 1]) end
                    if ss > 2 and y[ss] ~= blank and y[ss] ~= y[ss - 2] then
                        best = logaddexp(best, alpha[prev + ss - 2])
                    end
                    alpha[row + ss] = lpAt(t, y[ss]) + best
                end
            end
            local total = alpha[aIdx(Tn, L2)]
            if L2 > 1 then total = logaddexp(total, alpha[aIdx(Tn, L2 - 1)]) end

            local beta = table.create(Tn * L2, NEG)
            -- Valid final states only (last blank / last label); other mass belongs to alignments that can never complete the target.
            beta[aIdx(Tn, L2)] = 0
            if L2 > 1 then beta[aIdx(Tn, L2 - 1)] = 0 end
            for t = Tn - 1, 1, -1 do
                local row = (t - 1) * L2
                local nxt = t * L2
                for ss = 1, L2 do
                    local best = beta[nxt + ss] + lpAt(t + 1, y[ss])
                    if ss + 1 <= L2 then best = logaddexp(best, beta[nxt + ss + 1] + lpAt(t + 1, y[ss + 1])) end
                    if ss + 2 <= L2 and y[ss + 2] ~= blank and y[ss + 2] ~= y[ss] then
                        best = logaddexp(best, beta[nxt + ss + 2] + lpAt(t + 1, y[ss + 2]))
                    end
                    beta[row + ss] = best
                end
            end

            -- Post per (t, c): sum exp(alpha + beta - total) over the states carrying that label. Several states can share a label
            -- (repeated targets), so this aggregates before the single write per (t, c).
            local base = (n - 1) * C
            local per: { [number]: number } = {}
            local seen: { number } = table.create(L2)
            for t = 1, Tn do
                table.clear(per)
                local nseen = 0
                local row = (t - 1) * L2
                for ss = 1, L2 do
                    local post = math.exp(alpha[row + ss] + beta[row + ss] - total)
                    local cc = y[ss]
                    if per[cc] == nil then
                        per[cc] = post
                        nseen += 1
                        seen[nseen] = cc
                    else
                        per[cc] += post
                    end
                end
                local rowBase = ((t - 1) * N) * C + base
                for k = 1, nseen do
                    local cc = seen[k]
                    Store.accumAdd(acc, rowBase + cc, -gn * (per[cc] :: number))
                end
            end
        end
    end
    Store.accumFlush(acc)
    return d
end

return M
