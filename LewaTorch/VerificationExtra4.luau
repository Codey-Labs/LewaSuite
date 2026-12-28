--!strict
--!optimize 2
-- Tasks 604+: fourth pin group; new pins land here when VerificationExtra3 fills.
local TypesMod = require(script.Parent.Types)
type TensorT = TypesMod.Tensor
type KernelTable = TypesMod.KernelNumberTable
local M = {}
local DT = require(script.Parent.Types).Enums.DType
local F32, F64, I64 = DT.Float32, DT.Float64, DT.Int64

-- Task 331a: raised from 174000 for the module-level custom kernel handle cache.
local SOURCE_BUDGET = 177000

local function checkSourceBudget(len: number)
    assert(
        len <= SOURCE_BUDGET,
        string.format('VerificationExtra4 source budget exceeded: %d > %d', len, SOURCE_BUDGET)
    )
end
M.checkSourceBudget = checkSourceBudget

-- Task 633: comparison pins must see non-constant data; two all-zero tensors compare equal everywhere.
-- Both the 626 and 627 probes failed exactly that way.
function M.spread(t: TensorT): number
    local lo, hi = math.huge, -math.huge
    for _, v in ipairs(t:to_table()) do
        if v < lo then lo = v end
        if v > hi then hi = v end
    end
    return if hi == -math.huge then 0 else hi - lo
end

-- Task 331a: custom kernels reject a duplicate name, so cache each handle for the
-- module's lifetime. A second Verification.Run() in the same clone reuses them.
type CustomKernelFn = (TypesMod.Tensor, ...(TypesMod.Tensor | TypesMod.KernelParams)) -> ...TypesMod.Tensor
local customKernelCache: { [string]: CustomKernelFn } = {}
local function registerCached(S, key, spec)
    local cached = customKernelCache[key]
    if cached ~= nil then return cached end
    local made = S.RegisterKernel(spec)
    customKernelCache[key] = made :: CustomKernelFn
    return made :: CustomKernelFn
end

function M.Run(kit: { [string]: TypesMod.RuntimeValue }): number
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail)
    end

    -- Task 604: these checks prove the module is reachable, its budget guard is installed, and expect reaches the shared counters.
    do
        local selfModule = script.Parent and script.Parent:FindFirstChild('VerificationExtra4')
        check(selfModule == script, 'VerificationExtra4 is reachable from the harness', '')
        check(type(M.checkSourceBudget) == 'function', 'VerificationExtra4 has a source budget guard', '')
        check(count == 2, 'VerificationExtra4 counts its own assertions before the harness sees them', tostring(count))
    end

    -- Task 622: ctc backward pinned against an independent recurrence and a finite difference through the real forward; the
    -- alpha/beta recursions are order-dependent and the score tables/prob lookups are flat arrays.
    do
        local SC = require(script.Parent)
        local F = require(script.Parent.NN.Functional)
        local Router = require(script.Parent.Execution.Router)
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        SC.seed(622)
        local T, N, C, blank = 3, 2, 3, 1
        local tg = Tensor.new({ N, 2 })
        tg:set_({ 1, 1 }, 2); tg:set_({ 1, 2 }, 3); tg:set_({ 2, 1 }, 3); tg:set_({ 2, 2 }, 0)
        local il = Tensor.new({ N }); il:set_({ 1 }, 3); il:set_({ 2 }, 3)
        local tl = Tensor.new({ N }); tl:set_({ 1 }, 2); tl:set_({ 2 }, 1)
        local R = Tensor.new({ N }); R:fill_(1)
        local function ctcLoss(a: TensorT): TensorT
            return (Router.Execute("ctc", { a, tg, il, tl }, { blank = blank }) * R):sum()
        end
        local lp = F.log_softmax(SC.randn({ T, N, C }))
        lp:requires_grad_(true)
        local l1 = ctcLoss(lp)
        l1:backward()
        local g = lp.grad:clone()

        local function logaddexp(a: number, b: number): number
            if a == -math.huge then return b end
            if b == -math.huge then return a end
            local m = if a > b then a else b
            return m + math.log(math.exp(a - m) + math.exp(b - m))
        end
        local worst = 0
        for n = 1, N do
            local Tn = 3
            local labels = if n == 1 then { 2, 3 } else { 3 }
            local y = {}
            for i = 1, #labels do table.insert(y, blank); table.insert(y, labels[i]) end
            table.insert(y, blank)
            local L2 = #y
            local alpha = table.create(Tn)
            for t = 1, Tn do alpha[t] = table.create(L2, -math.huge) end
            alpha[1][1] = lp:get({ 1, n, y[1] })
            alpha[1][2] = lp:get({ 1, n, y[2] })
            for t = 2, Tn do for ss = 1, L2 do
                local best = alpha[t - 1][ss]
                if ss > 1 then best = logaddexp(best, alpha[t - 1][ss - 1]) end
                if ss > 2 and y[ss] ~= blank and y[ss] ~= y[ss - 2] then best = logaddexp(best, alpha[t - 1][ss - 2]) end
                alpha[t][ss] = lp:get({ t, n, y[ss] }) + best
            end end
            local total = alpha[Tn][L2]
            if L2 > 1 then total = logaddexp(total, alpha[Tn][L2 - 1]) end
            local beta = table.create(Tn)
            for t = 1, Tn do beta[t] = table.create(L2, -math.huge) end
            beta[Tn][L2] = 0
            if L2 > 1 then beta[Tn][L2 - 1] = 0 end
            for t = Tn - 1, 1, -1 do for ss = 1, L2 do
                local best = beta[t + 1][ss] + lp:get({ t + 1, n, y[ss] })
                if ss + 1 <= L2 then best = logaddexp(best, beta[t + 1][ss + 1] + lp:get({ t + 1, n, y[ss + 1] })) end
                if ss + 2 <= L2 and y[ss + 2] ~= blank and y[ss + 2] ~= y[ss] then
                    best = logaddexp(best, beta[t + 1][ss + 2] + lp:get({ t + 1, n, y[ss + 2] }))
                end
                beta[t][ss] = best
            end end
            for t = 1, Tn do
                local per = {}
                for ss = 1, L2 do
                    local post = math.exp(alpha[t][ss] + beta[t][ss] - total)
                    per[y[ss]] = (per[y[ss]] or 0) + post
                end
                for cc, pv in pairs(per) do
                    worst = math.max(worst, math.abs(g:get({ t, n, cc }) - (-pv)))
                end
            end
        end
        check(worst < 1e-6, 'ctc backward matches the recurrence written out independently', tostring(worst))

        local eps = 1e-3
        local fdWorst = 0
        for t = 1, T do for n = 1, N do for c = 2, C do
            local orig = lp:get({ t, n, c })
            lp:set_({ t, n, c }, orig + eps)
            local plus = ctcLoss(lp):item()
            lp:set_({ t, n, c }, orig - eps)
            local minus = ctcLoss(lp):item()
            lp:set_({ t, n, c }, orig)
            fdWorst = math.max(fdWorst, math.abs((plus - minus) / (2 * eps) - g:get({ t, n, c })))
        end end end
        check(fdWorst < 1e-3, 'ctc backward agrees with a finite difference through the real forward', tostring(fdWorst))
    end

    -- Task 626: the two conv fast paths share their eligibility test and operand reads instead of each carrying a copy. The pin is
    -- structural on purpose - the numbers are covered by the 623 pin - because the failure mode being guarded is drift: one path
    -- gaining a condition the other lacks, which is exactly what 628 exists to catch across pairs.
    do
        local conv = script.Parent.Kernels.Convolution.Source
        local function occurrences(needle: string): number
            local n, at = 0, 1
            while true do
                local q = string.find(conv, needle, at, true)
                if not q then return n end
                n += 1
                at = q + 1
            end
        end
        -- Three call sites since 631 gave makeTransposeKernel a fast path too: conv2d, conv3d, and the 2-D/3-D transpose pair that
        -- shares one execute function. The count is exact so that a fourth path cannot appear without this check being revisited.
        check(occurrences('Fast.eligible') == 3, 'every conv fast path asks ConvFast for eligibility', tostring(occurrences('Fast.eligible')))
        check(occurrences('Fast.readOperands') == 3, 'every conv fast path reads its operands through ConvFast', tostring(occurrences('Fast.readOperands')))
        check(occurrences('GetSpans') == 0, 'no conv fast path reads spans inline any more', tostring(occurrences('GetSpans')))
        check(occurrences('readFlat') == 0, 'the span reads live in ConvFast.readOperands, not at either call site', tostring(occurrences('readFlat')))

        local Fast = require(script.Parent.Execution.ConvFast)
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        local Enums = require(script.Parent.Types).Enums
        local f32x = Tensor.new({ 2, 2 }, { dtype = Enums.DType.Float32 })
        check(Fast.eligible(f32x, f32x, f32x, 4, 4) == true, 'ConvFast accepts contiguous f32 operands', '')
        -- Task 646 admitted Float64 to this path, so the negative control is now a dtype that is still outside the admitted set.
        local reduced = Tensor.new({ 2, 2 }, { dtype = Enums.DType.Float16 })
        check(Fast.eligible(reduced, f32x, f32x, 4, 4) == false, 'ConvFast refuses a dtype outside the admitted set (Float16)', '')
        local widened = Tensor.new({ 2, 2 }, { dtype = Enums.DType.Float64 })
        check(Fast.eligible(widened, widened, widened, 4, 4) == true, 'ConvFast admits contiguous f64 operands', '')
        check(Fast.eligible(f32x, f32x, f32x, 0, 4) == false, 'ConvFast refuses an empty operand', '')
        -- non-contiguity is checked structurally rather than through a strided tensor: the argument order of a transpose is a detail
        -- of this library's API, while the property being guarded is that all three operands are still tested.
        local fast = script.Parent.Execution.ConvFast.Source
        local guards = 0
        local at = 1
        while true do
            local q = string.find(fast, 'IsContiguous', at, true)
            if not q then break end
            guards += 1
            at = q + 1
        end
        check(guards == 3, 'ConvFast still checks contiguity for input, weight and output', tostring(guards))
    end

    -- Task 628: neighbouring ops must take the same path class. Measure it behaviourally by instrumenting `get` (fast paths read flat
    -- tables and never call it); a source heuristic would have to re-recognise every kernel shape. `knownGaps` is self-cleaning: an entry
    -- must still be a gap, so fixing one without deleting its entry fails here.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        SC.seed(628)

        -- Task 637: the signal is `ConvFast.readOperands`, which the fast branch calls and nothing else does. 628 counted
        -- `Tensor.get` calls instead, and every op read zero - including a Float64 conv that cannot take the f32 path at all - so the
        -- sweep classified everything `flat` and every pair agreed. It could not fail.
        local Fast = require(script.Parent.Execution.ConvFast)
        local Enums = require(script.Parent.Types).Enums

        local function fastPathCalls(args, op, ctx)
            local eligible, operands = 0, 0
            local oe, orp = Fast.eligible, Fast.readOperands
            Fast.eligible = function(...) eligible += 1 return oe(...) end
            Fast.readOperands = function(...) operands += 1 return orp(...) end
            local ok, err = pcall(Router.Execute, op, args, ctx or {})
            Fast.eligible, Fast.readOperands = oe, orp
            assert(ok, 'the sweep could not run ' .. op .. ': ' .. tostring(err))
            return eligible, operands
        end

        local function kind(operands: number): string
            return if operands > 0 then 'flat' else 'element'
        end

        local builders = {
            { 'conv2d', function()
                return { Tensor.new({ 1, 2, 6, 6 }), Tensor.new({ 3, 2, 3, 3 }) }, { stride = { 1, 1 }, padding = { 0, 0 }, dilation = { 1, 1 } }
            end },
            { 'conv3d', function()
                return { Tensor.new({ 1, 2, 4, 4, 4 }), Tensor.new({ 3, 2, 2, 2, 2 }) }, { stride = { 1, 1, 1 }, padding = { 0, 0, 0 }, dilation = { 1, 1, 1 } }
            end },
            { 'conv_transpose2d', function()
                return { Tensor.new({ 1, 2, 4, 4 }), Tensor.new({ 2, 3, 3, 3 }) }, { stride = { 1, 1 }, padding = { 0, 0 } }
            end },
            { 'conv_transpose3d', function()
                return { Tensor.new({ 1, 2, 3, 3, 3 }), Tensor.new({ 2, 3, 2, 2, 2 }) }, { stride = { 1, 1, 1 }, padding = { 0, 0, 0 } }
            end },
        }

        local classes, eligibleSeen = {}, {}
        for _, b in ipairs(builders) do
            local op = b[1]
            local built = { b[2]() }
            local e, o = fastPathCalls(built[1], op, built[2])
            classes[op] = kind(o)
            eligibleSeen[op] = e
        end

        -- Task 637's mandatory positive control. An instrument that cannot see the difference between the two paths passes every
        -- pair check vacuously, which is exactly what 628 did. It used to get its zero from Float64, which 646 moved onto the fast
        -- path; the zero now comes from a LEWATORCHD f64 weight, which `eligible` still refuses because non-contiguity is independent of
        -- dtype - so the counter is still shown able to read zero without depending on a dtype policy that changed.
        local f64x = Tensor.new({ 1, 2, 6, 6 }, { dtype = Enums.DType.Float64 })
        local f64w = Tensor.new({ 3, 2, 3, 3 }, { dtype = Enums.DType.Float64 })
        local f64wT = f64w:transpose(3, 4)
        check(f64x.dtype == Enums.DType.Float64 and not f64wT:is_contiguous(),
            'the control is a contiguous f64 input with a strided f64 weight', '')
        local _, ctrlOperands = fastPathCalls({ f64x, f64wT }, 'conv2d', { stride = { 1, 1 }, padding = { 0, 0 } })
        check(ctrlOperands == 0, 'the sweep instrument can read zero: a strided weight keeps conv2d off the fast path',
            tostring(ctrlOperands))
        local f64t = Tensor.new({ 1, 2, 4, 4 }, { dtype = Enums.DType.Float64 })
        local f64tw = Tensor.new({ 2, 3, 3, 3 }, { dtype = Enums.DType.Float64 })
        local f64twT = f64tw:transpose(3, 4)
        local _, ctrlOperandsT = fastPathCalls({ f64t, f64twT }, 'conv_transpose2d', { stride = { 1, 1 }, padding = { 0, 0 } })
        check(ctrlOperandsT == 0, 'the control also covers conv_transpose2d', tostring(ctrlOperandsT))

        local pairsToCheck = {
            { 'conv2d', 'conv3d' }, { 'conv_transpose2d', 'conv_transpose3d' },
        }
        local knownGaps: { [string]: string } = {}

        for _, pr in ipairs(pairsToCheck) do
            local a, b = pr[1], pr[2]
            check(classes[a] ~= nil and classes[b] ~= nil, 'both siblings of ' .. a .. '/' .. b .. ' ran', '')
            local gapKey = a .. '/' .. b
            local agree = classes[a] == classes[b]
            if knownGaps[gapKey] ~= nil then
                check(not agree, 'known gap ' .. gapKey .. ' is still a gap (delete its entry when fixed)', classes[a] .. ' vs ' .. classes[b])
            else
                check(agree, gapKey .. ' take the same path class', classes[a] .. ' vs ' .. classes[b])
                check(classes[a] == 'flat', gapKey .. ' both take the fast path, not merely the same path', classes[a])
                check(eligibleSeen[a] > 0 and eligibleSeen[b] > 0, gapKey .. ' both evaluate the eligibility gate', '')
            end
        end

        -- Task 634: agreement alone is not enough. A gate that is too strict - one that requires stride 1, or padding 0, or
        -- dilation 1 - keeps BOTH siblings on the generic path, so the pair check above passes while the optimisation is silently
        -- lost for every non-trivial configuration. Each conv op therefore has to reach the fast path for the shapes people actually
        -- use, not just for the 3x3 stride-1 case the builders happen to construct.
        local function expectFlat(label, op, args, ctx)
            local _, operands = fastPathCalls(args, op, ctx)
            check(operands > 0, label .. ' still takes the fast path', tostring(operands))
        end
        expectFlat('conv2d stride 2', 'conv2d', { Tensor.new({ 1, 2, 7, 7 }), Tensor.new({ 3, 2, 3, 3 }) },
            { stride = { 2, 2 }, padding = { 0, 0 } })
        expectFlat('conv2d padding 1', 'conv2d', { Tensor.new({ 1, 2, 7, 7 }), Tensor.new({ 3, 2, 3, 3 }) },
            { stride = { 1, 1 }, padding = { 1, 1 } })
        expectFlat('conv2d stride 2 and padding 1', 'conv2d', { Tensor.new({ 1, 2, 7, 7 }), Tensor.new({ 3, 2, 3, 3 }) },
            { stride = { 2, 2 }, padding = { 1, 1 } })
        expectFlat('conv2d dilation 2', 'conv2d', { Tensor.new({ 1, 2, 7, 7 }), Tensor.new({ 3, 2, 3, 3 }) },
            { stride = { 1, 1 }, padding = { 1, 1 }, dilation = { 2, 2 } })
        expectFlat('conv3d stride 2 and padding 1', 'conv3d', { Tensor.new({ 1, 2, 5, 5, 5 }), Tensor.new({ 3, 2, 2, 2, 2 }) },
            { stride = { 2, 2, 2 }, padding = { 1, 1, 1 } })
        expectFlat('conv3d dilation 2', 'conv3d', { Tensor.new({ 1, 2, 5, 5, 5 }), Tensor.new({ 3, 2, 2, 2, 2 }) },
            { stride = { 1, 1, 1 }, padding = { 0, 0, 0 }, dilation = { 2, 2, 2 } })
        expectFlat('conv_transpose2d stride 2', 'conv_transpose2d', { Tensor.new({ 1, 2, 4, 4 }), Tensor.new({ 2, 3, 3, 3 }) },
            { stride = { 2, 2 }, padding = { 0, 0 } })
        expectFlat('conv_transpose2d stride 2 and padding 1', 'conv_transpose2d', { Tensor.new({ 1, 2, 4, 4 }), Tensor.new({ 2, 3, 3, 3 }) },
            { stride = { 2, 2 }, padding = { 1, 1 } })
        expectFlat('conv_transpose2d dilation 2', 'conv_transpose2d', { Tensor.new({ 1, 2, 4, 4 }), Tensor.new({ 2, 3, 3, 3 }) },
            { stride = { 1, 1 }, padding = { 1, 1 }, dilation = { 2, 2 } })
        expectFlat('conv_transpose3d stride 2 and padding 1', 'conv_transpose3d', { Tensor.new({ 1, 2, 3, 3, 3 }), Tensor.new({ 2, 3, 2, 2, 2 }) },
            { stride = { 2, 2, 2 }, padding = { 1, 1, 1 } })

        -- The pooling families have one implementation each, so they are asserted to be symmetric in the only sense available:
        -- neither sibling reaches the conv fast path. They are NOT covered by a behavioural flat/element signal - their forward has
        -- no fast module to count - and the next task that gives pooling a fast path must extend this instrument rather than assume
        -- these pairs are covered.
        for _, op in ipairs({ 'max_pool2d', 'max_pool3d', 'avg_pool2d', 'avg_pool3d', 'adaptive_avg_pool2d', 'adaptive_avg_pool3d' }) do
            local threeD = string.find(op, '3d', 1, true) ~= nil
            local adaptive = string.find(op, 'adaptive', 1, true) ~= nil
            local x = if threeD then Tensor.new({ 1, 2, 4, 4, 4 }) else Tensor.new({ 1, 2, 6, 6 })
            local ctx
            if adaptive then
                ctx = if threeD then { outputSize = { 2, 2, 2 } } else { outputSize = { 3, 3 } }
            else
                ctx = if threeD then { kernel = { 2, 2, 2 }, stride = { 2, 2, 2 }, padding = { 0, 0, 0 } }
                    else { kernel = { 2, 2 }, stride = { 2, 2 }, padding = { 0, 0 } }
            end
            local _, ops = fastPathCalls({ x }, op, ctx)
            check(ops == 0, op .. ' has no conv fast path (single implementation)', tostring(ops))
        end
    end

    -- Task 630: 3-D pooling backwards scatter through Store.accumulator like 618's 2-D siblings. Check avg by finite difference
    -- through the real forward, and max by its gradient landing exactly once (piecewise constant, so FD at a tie would mislead).
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        SC.seed(630)
        local kernel, stride, padding = { 2, 2, 2 }, { 1, 1, 1 }, { 0, 0, 0 }
        local shape = { 1, 1, 3, 3, 3 }

        local xa = SC.randn(shape)
        xa:requires_grad_(true)
        local outA = Router.Execute("avg_pool3d", { xa }, { kernel = kernel, stride = stride, padding = padding })
        local R = SC.randn(outA.shape)
        local lA = (outA * R):sum()
        lA:backward()
        local gA = xa.grad:to_table()
        local eps = 1e-3
        local worst = 0
        local flat = xa:to_table()
        for i = 1, 27 do
            local d = ((i - 1) // 9) + 1
            local h = (((i - 1) % 9) // 3) + 1
            local w = ((i - 1) % 3) + 1
            local xp, xm = xa:clone(), xa:clone()
            xp:set_({ 1, 1, d, h, w }, flat[i] + eps)
            xm:set_({ 1, 1, d, h, w }, flat[i] - eps)
            local a = ((Router.Execute("avg_pool3d", { xp }, { kernel = kernel, stride = stride, padding = padding }) * R):sum()):item()
            local b = ((Router.Execute("avg_pool3d", { xm }, { kernel = kernel, stride = stride, padding = padding }) * R):sum()):item()
            worst = math.max(worst, math.abs((a - b) / (2 * eps) - gA[i]))
        end
        check(worst < 1e-3, 'avg_pool3d backward matches a finite difference through the real forward', tostring(worst))

        local xm2 = SC.randn(shape)
        xm2:requires_grad_(true)
        local outM = Router.Execute("max_pool3d", { xm2 }, { kernel = kernel, stride = stride, padding = padding })
        local R2 = SC.randn(outM.shape)
        local lM = (outM * R2):sum()
        lM:backward()
        local sumGrad, sumR = 0, 0
        for _, v in ipairs(xm2.grad:to_table()) do sumGrad += v end
        for _, v in ipairs(R2:to_table()) do sumR += v end
        check(math.abs(sumGrad - sumR) < 1e-4, 'max_pool3d backward routes every gradient exactly once (sum preserved)', tostring(sumGrad) .. ' vs ' .. tostring(sumR))

        local nonZero = 0
        for _, v in ipairs(xm2.grad:to_table()) do if v ~= 0 then nonZero += 1 end end
        check(nonZero > 0 and nonZero <= xm2.numel, 'max_pool3d backward produced a sparse routing', tostring(nonZero) .. ' of ' .. tostring(xm2.numel))
    end

    -- Task 633: the constructor footgun and the spread guard. The error is the fix - silent zeros are what made two pins lie - so it is
    -- pinned from the inside: a positional data table must raise, while every recognised form must still work.
    do
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        local SC = require(script.Parent)
        local okData = pcall(function() return Tensor.new({ 2, 2 }, { 1, 2, 3, 4 }) end)
        check(not okData, 'Tensor.new refuses a positional data table instead of zero-filling', '')
        local okCfg = pcall(function() return Tensor.new({ 2, 2 }, { dtype = Tensor.dtype or nil }) end)
        check(okCfg, 'Tensor.new still accepts a config table', '')
        local plain = Tensor.new({ 2, 2 })
        check(M.spread(plain) == 0, 'the spread guard reports zero for an all-zero tensor', tostring(M.spread(plain)))
        local rnd = SC.randn({ 4, 4 })
        check(M.spread(rnd) > 0, 'the spread guard reports non-zero for random data', tostring(M.spread(rnd)))
    end

    -- Task 174gi/174ad: every constructor parameter has one job. `requires_grad` is a boolean or nil,
    -- `dtype` is an Enums.DType value or a dtype name in the dtype slot; a dtype in the requires_grad slot raises.
    do
        local SC = require(script.Parent)
        local D = require(script.Parent.Types).Enums.DType

        local ones32 = SC.ones({ 2, 2 }, nil, D.Int32)
        check(ones32.dtype == D.Int32, 'ones honours an Enums.DType value in the dtype slot', tostring(ones32.dtype))
        check(ones32:get({ 1, 1 }) == 1, 'ones still fills with 1', tostring(ones32:get({ 1, 1 })))
        local onesRg = SC.ones({ 2, 2 }, true)
        check(onesRg.dtype == D.Float32 and onesRg.requires_grad == true, 'a boolean second argument means requires_grad', tostring(onesRg.requires_grad))
        check(not pcall(function() return SC.ones({ 2, 2 }, 'int32') end), 'a dtype string in the requires_grad slot raises', '')
        local onesName = SC.ones({ 2, 2 }, nil, 'int32')
        check(onesName.dtype == D.Int32, 'a dtype name in the dtype slot resolves to the enum', tostring(onesName.dtype))
        check(not pcall(function() return SC.ones({ 2, 2 }, D.Int32) end), 'a dtype value in the requires_grad slot raises', '')

        local full32 = SC.full({ 2, 2 }, 3, nil, D.Int32)
        check(full32.dtype == D.Int32 and full32:get({ 1, 2 }) == 3, 'full honours a dtype value', tostring(full32.dtype))

        local okR, r64 = pcall(function() return SC.randn({ 8, 8 }, nil, nil, nil, D.Float64) end)
        check(okR, 'randn takes a dtype in the fifth slot', tostring(r64))
        if okR then
            check(r64.dtype == D.Float64, 'randn produced Float64', tostring(r64.dtype))
            check(M.spread(r64) > 0, 'randn float64 produced non-constant data, not zeros', tostring(M.spread(r64)))
        end
        local okRand, rand64 = pcall(function() return SC.rand({ 8, 8 }, nil, nil, nil, D.Float64) end)
        check(okRand and rand64.dtype == D.Float64, 'rand takes a dtype in the fifth slot', tostring(okRand and rand64.dtype or rand64))

        -- the numeric forms are unchanged, which is what every existing caller uses
        local lo, hi = math.huge, -math.huge
        for _, v in ipairs(SC.rand({ 32, 32 }, 2, 3):to_table()) do lo = math.min(lo, v) hi = math.max(hi, v) end
        check(lo >= 2 and hi <= 3 and hi > lo, 'rand(shape, min, max) still honours both bounds', tostring(lo) .. '..' .. tostring(hi))
        local mean = 0
        local sample = SC.randn({ 64, 64 }, 5, 0.25):to_table()
        for _, v in ipairs(sample) do mean += v end
        mean /= #sample
        check(math.abs(mean - 5) < 0.2, 'randn(shape, mean, std) still centres on the mean', tostring(mean))
    end

    -- Task 631: conv_transpose fast path compared with the generic fallback on the same data (f32 takes fast, Float64 takes generic),
    -- not against itself. Multi-channel on purpose: with C_in == 1 a weight-offset bug is
    -- invisible, which is the mistake that cost two sessions in 617/619.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(631)
        local function rd(t) local v = {} for _, x in ipairs(t:to_table()) do v[#v + 1] = x end return v end
        local function worstBetween(a, b)
            local w = 0
            for i = 1, math.max(#a, #b) do w = math.max(w, math.abs((a[i] or 0) - (b[i] or 0))) end
            return w
        end

        -- The reference is the scatter definition of transposed convolution - every input cell splats into the output - computed here
        -- from the same f32 tensors the kernel reads. Comparing against the generic fallback was tried first and was wrong: it needs
        -- non-f32 operands, and building those as fresh random tensors compares two different problems.
        local function ref2d(x, w, b, stride, pad, dil)
            local N, C_in, H, W = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
            local C_out, KH, KW = w.shape[2], w.shape[3], w.shape[4]
            local Ho = (H - 1) * stride[1] - 2 * pad[1] + dil[1] * (KH - 1) + 1
            local Wo = (W - 1) * stride[2] - 2 * pad[2] + dil[2] * (KW - 1) + 1
            local out = table.create(N * C_out * Ho * Wo, 0)
            for n = 1, N do for co = 1, C_out do
                local base = ((n - 1) * C_out + co - 1) * Ho * Wo
                local bv = if b ~= nil then b:get({ co }) else 0
                for i = 1, Ho * Wo do out[base + i] = bv end
            end end
            for n = 1, N do for ci = 1, C_in do for ih = 1, H do for iw = 1, W do
                local xv = x:get({ n, ci, ih, iw })
                if xv ~= 0 then
                    for co = 1, C_out do
                        local base = ((n - 1) * C_out + co - 1) * Ho * Wo
                        for kh = 1, KH do
                            local oh = (ih - 1) * stride[1] - pad[1] + (kh - 1) * dil[1]
                            if oh >= 0 and oh < Ho then
                                for kw = 1, KW do
                                    local ow = (iw - 1) * stride[2] - pad[2] + (kw - 1) * dil[2]
                                    if ow >= 0 and ow < Wo then
                                        out[base + oh * Wo + ow + 1] += xv * w:get({ ci, co, kh, kw })
                                    end
                                end
                            end
                        end
                    end
                end
            end end end end
            return out
        end

        local x = SC.randn({ 2, 2, 5, 6 })
        local w = SC.randn({ 2, 3, 3, 3 })
        local b = SC.randn({ 3 })
        check(M.spread(x) > 0.01, 'the transpose pin uses non-constant input', tostring(M.spread(x)))
        for _, cfg in ipairs({
            { { 1, 1 }, { 0, 0 }, { 1, 1 }, b },
            { { 2, 2 }, { 0, 0 }, { 1, 1 }, nil },
            { { 2, 3 }, { 1, 1 }, { 1, 1 }, b },
            { { 1, 1 }, { 1, 1 }, { 2, 2 }, nil },
        }) do
            local ctx = { stride = cfg[1], padding = cfg[2], dilation = cfg[3] }
            local got = rd(Router.Execute("conv_transpose2d", { x, w, cfg[4] }, ctx))
            local want = ref2d(x, w, cfg[4], cfg[1], cfg[2], cfg[3])
            local d = worstBetween(got, want)
            check(d < 1e-5, string.format('conv_transpose2d matches the scatter definition (stride %d,%d pad %d,%d dil %d,%d)',
                cfg[1][1], cfg[1][2], cfg[2][1], cfg[2][2], cfg[3][1], cfg[3][2]), tostring(d))
        end

        -- 3-D, two input and two output channels: with C_in == 1 a weight-offset bug is invisible
        local x3 = SC.randn({ 1, 2, 3, 4, 5 })
        local w3 = SC.randn({ 2, 2, 2, 2, 2 })
        local ctx3 = { stride = { 2, 1, 2 }, padding = { 1, 0, 1 } }
        local got3 = rd(Router.Execute("conv_transpose3d", { x3, w3, nil }, ctx3))
        -- dims from the same formula the kernel uses, rather than restated by hand (restating them was wrong the first time)
        local st, pd, dl = ctx3.stride, ctx3.padding, { 1, 1, 1 }
        local N3, C_in3, D3, H3, W3 = 1, 2, 3, 4, 5
        local C_out3, KD3, KH3, KW3 = 2, 2, 2, 2
        local Do3 = (D3 - 1) * st[1] - 2 * pd[1] + dl[1] * (KD3 - 1) + 1
        local Ho3 = (H3 - 1) * st[2] - 2 * pd[2] + dl[2] * (KH3 - 1) + 1
        local Wo3 = (W3 - 1) * st[3] - 2 * pd[3] + dl[3] * (KW3 - 1) + 1
        local want3 = table.create(N3 * C_out3 * Do3 * Ho3 * Wo3, 0)
        for ci = 1, C_in3 do for idd = 1, D3 do for ih = 1, H3 do for iw = 1, W3 do
            local xv = x3:get({ 1, ci, idd, ih, iw })
            if xv ~= 0 then
                for co = 1, C_out3 do
                    local base = (co - 1) * Do3 * Ho3 * Wo3
                    for kd = 1, KD3 do
                        local od = (idd - 1) * st[1] - pd[1] + (kd - 1) * dl[1]
                        if od >= 0 and od < Do3 then
                            for kh = 1, KH3 do
                                local oh = (ih - 1) * st[2] - pd[2] + (kh - 1) * dl[2]
                                if oh >= 0 and oh < Ho3 then
                                    for kw = 1, KW3 do
                                        local ow = (iw - 1) * st[3] - pd[3] + (kw - 1) * dl[3]
                                        if ow >= 0 and ow < Wo3 then
                                            want3[base + (od * Ho3 + oh) * Wo3 + ow + 1] += xv * w3:get({ ci, co, kd, kh, kw })
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end end end end
        local d3 = worstBetween(got3, want3)
        check(d3 < 1e-5, 'conv_transpose3d matches the scatter definition', tostring(d3) .. ' n=' .. tostring(#got3) .. '/' .. tostring(#want3))
    end

    -- Task 639: dilated convolutions train. Forward has accepted dilation for a while and both backwards refused it with an assert,
    -- which meant a model that ran happily in inference raised the moment anyone called backward - the gap nobody hits in a forward
    -- test. dInput and dWeight are both checked against the gather definition of the operation, in doubles, on small shapes.
    do
        local SC = require(script.Parent)
        local F = require(script.Parent.NN.Functional)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(639)
        local function rd(t) local v = {} for _, q in ipairs(t:to_table()) do v[#v + 1] = q end return v end

        -- conv2d, dilation 2, padding 1 (stride 1): every tap reachable, so both grads are exercised
        local x = SC.randn({ 1, 2, 5, 6 })
        local w = SC.randn({ 2, 2, 2, 2 })
        local st, pd, dl = { 1, 1 }, { 1, 1 }, { 2, 2 }
        local xg = x:clone(); xg.requires_grad = true
        local wg = w:clone(); wg.requires_grad = true
        local o = F.conv2d(xg, wg, nil, st, pd, dl)
        local H_out, W_out = o.shape[3], o.shape[4]
        o:sum():backward()
        local gdx, gdw = rd(xg.grad), rd(wg.grad)

        local worstX = 0
        for ci = 0, 1 do for ih = 0, 4 do for iw = 0, 5 do
            local acc = 0
            for co = 0, 1 do for kh = 0, 1 do
                local numH = ih + pd[1] - kh * dl[1]
                if numH % st[1] == 0 then
                    local oh = numH // st[1]
                    if oh >= 0 and oh < H_out then
                        for kw = 0, 1 do
                            local numW = iw + pd[2] - kw * dl[2]
                            if numW % st[2] == 0 then
                                local ow = numW // st[2]
                                if ow >= 0 and ow < W_out then
                                    acc += w:get({ co + 1, ci + 1, kh + 1, kw + 1 })
                                end
                            end
                        end
                    end
                end
            end end
            worstX = math.max(worstX, math.abs(acc - (gdx[ci * 30 + ih * 6 + iw + 1] or 0)))
        end end end
        check(worstX < 1e-5, 'conv2d backward is a dilated gather for dInput', tostring(worstX))

        local worstW = 0
        for co = 0, 1 do for ci = 0, 1 do for kh = 0, 1 do for kw = 0, 1 do
            local acc = 0
            for oh = 0, H_out - 1 do for ow = 0, W_out - 1 do
                local ih = oh * st[1] - pd[1] + kh * dl[1]
                local iw = ow * st[2] - pd[2] + kw * dl[2]
                if ih >= 0 and ih < 5 and iw >= 0 and iw < 6 then
                    acc += x:get({ 1, ci + 1, ih + 1, iw + 1 })
                end
            end end
            local idx = ((co * 2 + ci) * 2 + kh) * 2 + kw + 1
            worstW = math.max(worstW, math.abs(acc - (gdw[idx] or 0)))
        end end end end
        check(worstW < 1e-5, 'conv2d backward is a dilated correlation for dWeight', tostring(worstW))

        -- conv3d, dilation 2, padding 1: dInput only, plus a run of dWeight so a silent NaN would show up
        local x3 = SC.randn({ 1, 1, 4, 4, 4 })
        local w3 = SC.randn({ 1, 1, 2, 2, 2 })
        local x3g = x3:clone(); x3g.requires_grad = true
        local w3g = w3:clone(); w3g.requires_grad = true
        local o3 = F.conv3d(x3g, w3g, nil, { 1, 1, 1 }, { 1, 1, 1 }, { 2, 2, 2 })
        local Do, Ho, Wo = o3.shape[3], o3.shape[4], o3.shape[5]
        o3:sum():backward()
        local g3 = rd(x3g.grad)
        local worst3 = 0
        for id = 0, 3 do for ih = 0, 3 do for iw = 0, 3 do
            local acc = 0
            for kd = 0, 1 do
                local numD = id + 1 - kd * 2
                if numD % 1 == 0 then
                    local od = numD // 1
                    if od >= 0 and od < Do then
                        for kh = 0, 1 do
                            local numH = ih + 1 - kh * 2
                            local oh = numH
                            if oh >= 0 and oh < Ho then
                                for kw = 0, 1 do
                                    local numW = iw + 1 - kw * 2
                                    local ow = numW
                                    if ow >= 0 and ow < Wo then
                                        acc += w3:get({ 1, 1, kd + 1, kh + 1, kw + 1 })
                                    end
                                end
                            end
                        end
                    end
                end
            end
            worst3 = math.max(worst3, math.abs(acc - (g3[(id * 4 + ih) * 4 + iw + 1] or 0)))
        end end end
        check(worst3 < 1e-5, 'conv3d backward is a dilated gather for dInput', tostring(worst3))
        local dW3 = rd(w3g.grad)
        local sum3 = 0
        for i = 1, #dW3 do sum3 += math.abs(dW3[i]) end
        check(sum3 > 0, 'conv3d dilated dWeight is populated and finite', tostring(sum3))

        -- and the removal itself: a future edit must not reintroduce a dilation refusal without this failing
        local src = script.Parent.Execution.Router.Source
        check(string.find(src, 'backward with dilation not supported', 1, true) == nil,
            'no conv backward refuses dilation any more', '')
    end

    -- Task 174gi/174ad: each constructor slot has one job and dtype accepts an enum or a dtype name.
    do
        local SC = require(script.Parent)
        local TT = require(script.Parent.Core.Tensor.Tensor)
        local f64, i32 = F64, DT.Int32
        local function is64(t) return t.dtype == f64 end
        local function is32(t) return t.dtype == i32 end

        check(is64(SC.zeros({ 2 }, nil, f64)), 'zeros takes requires_grad then dtype', tostring(SC.zeros({ 2 }).dtype))
        check(is32(SC.ones({ 2 }, nil, i32)), 'ones takes requires_grad then dtype', tostring(SC.ones({ 2 }).dtype))
        check(is64(SC.full({ 2 }, 3, nil, f64)), 'full takes requires_grad then dtype', tostring(SC.full({ 2 }, 3).dtype))
        check(SC.zeros({ 2 }, true).requires_grad and SC.ones({ 2 }, true).requires_grad,
            'requires_grad is its own boolean slot', '')

        check(is64(SC.rand({ 4 }, nil, nil, nil, f64)), 'rand takes requires_grad then dtype', tostring(SC.rand({ 4 }).dtype))
        check(is64(SC.randn({ 4 }, nil, nil, nil, f64)), 'randn takes requires_grad then dtype', tostring(SC.randn({ 4 }).dtype))
        check(is64(SC.tensor({ 1, 2 }, { 2 }, nil, f64)), 'tensor takes requires_grad then dtype', tostring(SC.tensor({ 1, 2 }).dtype))
        check(is64(SC.arange(0, 3, 1, nil, f64)) and is64(SC.linspace(0, 1, 3, nil, f64)), 'arange and linspace take requires_grad then dtype', '')
        check(is64(SC.eye(2, nil, f64)) and is64(SC.randint(0, 5, { 4 }, nil, f64)), 'eye and randint take requires_grad then dtype', '')
        local rgT = SC.zeros({ 2 }, true, f64)
        check(rgT.requires_grad and is64(rgT), 'requires_grad and dtype work together', tostring(rgT.dtype))

        -- and the ones that must stay loud: accepting then discarding is the bug this whole family is about
        check(not pcall(function() return SC.zeros({ 2 }, 5) end), 'a number is not a requires_grad flag', '')
        check(not pcall(function() return SC.ones({ 2 }, { 1 }) end), 'a table is not a requires_grad flag', '')
        check(is64(SC.zeros({ 2 }, nil, 'float64')), 'zeros accepts a dtype name', '')
        check(is32(SC.full({ 2 }, 3, nil, 'int32')), 'full accepts a dtype name', '')
        check(not pcall(function() return SC.zeros({ 2 }, nil, 5) end), 'a number is not a dtype', '')
        check(not pcall(function() return TT.new({ 2 }, 'float64') end), 'Tensor.new rejects a dtype as the second argument', '')
        check(not pcall(function() return TT.new({ 2 }, f64) end), 'Tensor.new rejects a bare dtype value too', '')
        check(TT.new({ 2 }, { dtype = f64 }).dtype == f64, 'Tensor.new still takes a config table', '')
    end

    -- Task 641: stride 1 with no padding takes the interior branch - every tap in range, so the three-phase bounds split is
    -- skipped entirely. That is the branch almost every training run hits, and a shape comparison cannot see it: this checks values
    -- against a plain-Lua convolution, on both the interior case (pad 0) and the border case (pad 1, where hLo/hHi bite).
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local x = SC.randn({ 1, 1, 5, 5 })
        local w = SC.randn({ 1, 1, 3, 3 })
        local xv, wv = x:to_table(), w:to_table()
        local function refConv(pad)
            local out = {}
            local n = 0
            for oh = 1, 5 + 2 * pad - 2 do
                for ow = 1, 5 + 2 * pad - 2 do
                    local sum = 0
                    for kh = 0, 2 do
                        for kw = 0, 2 do
                            local ih = oh - 1 - pad + kh
                            local iw = ow - 1 - pad + kw
                            if ih >= 0 and ih < 5 and iw >= 0 and iw < 5 then
                                sum += xv[ih * 5 + iw + 1] * wv[kh * 3 + kw + 1]
                            end
                        end
                    end
                    n += 1
                    out[n] = sum
                end
            end
            return out
        end
        for _, pad in ipairs({ 0, 1 }) do
            local got = F.conv2d(x, w, SC.zeros({ 1 }), 1, pad):to_table()
            local want = refConv(pad)
            local worst = 0
            for i = 1, #want do worst = math.max(worst, math.abs(got[i] - want[i])) end
            check(#got == #want and worst < 1e-5,
                string.format('conv2d stride 1 pad %d matches a plain-Lua reference (worst %.2e)', pad, worst), '')
        end
        -- and the branch must still be the one taken: with padding the split is, without it the interior path is
        local src = script.Parent.Kernels.Convolution.Source
        check(string.find(src, 'if interior then', 1, true) ~= nil and string.find(src, 'elseif hHi < hLo then', 1, true) ~= nil,
            'the interior branch and the bounds split both still exist', '')
    end

    -- Task 632: the backward sweep. 628 counts ConvFast.readOperands, which only a forward fast branch calls, so it reads zero during
    -- every backward - an instrument that cannot see the thing it is measuring. Instrumenting Store's read/accum entry points instead
    -- shows why: a conv backward performs the SAME reads for Float32 and for Float64 (measured: 5/5/5 and the same accumAdd count at
    -- both dtypes). Backward has one implementation, not a fast and a slow one, so no call count can classify it as "flat" or
    -- "element" - the classification 632 set out to build does not exist for backward, and a check that pretended otherwise would be
    -- the 628 mistake a second time.
    -- What is true and worth pinning: backward goes through Store (not through :get per element) for both conv ranks and all four
    -- pooling twins, and the forward control still distinguishes the two forward paths. Costs were measured rather than assumed:
    -- conv3d backward is 3.65x conv2d per output element against a tap ratio of 3, and pool3d is ~1.7x pool2d against 2, so the ranks
    -- are consistent; nothing here is a sibling gap.
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local Store = require(script.Parent.Kernels.Store)
        local Fast = require(script.Parent.Execution.ConvFast)
        local probes = { 'readFlat', 'readFlatInto', 'readRangeInto', 'accumAdd', 'storeFlat' }
        local counts, origs = {}, {}
        for _, n in ipairs(probes) do
            local f = Store[n]
            if type(f) == 'function' then
                origs[n] = f
                counts[n] = 0
                Store[n] = function(...) counts[n] += 1 return f(...) end
            end
        end
        local function storeTotal()
            local t = 0
            for _, n in ipairs(probes) do t += (counts[n] or 0) end
            return t
        end
        local function reset() for _, n in ipairs(probes) do counts[n] = 0 end end
        local fastBefore = Fast.readOperands
        local fastCount = 0
        Fast.readOperands = function(...) fastCount += 1 return fastBefore(...) end

        local function conv2(dt)
            local x = SC.randn({ 1, 2, 8, 8 }, nil, nil, nil, dt)
            local w = SC.randn({ 3, 2, 3, 3 }, nil, nil, nil, dt)
            local b = SC.randn({ 3 }, nil, nil, nil, dt)
            x.requires_grad, w.requires_grad, b.requires_grad = true, true, true
            return F.conv2d(x, w, b)
        end
        reset() fastCount = 0
        local y32 = conv2(nil)
        local fwdFast32, fwdStore32 = fastCount, storeTotal()
        reset() fastCount = 0
        local y64 = conv2(F64)
        local fwdFast64 = fastCount
        reset()
        y64:sum():backward()
        local bwdStore64 = storeTotal()
        reset()
        y32:sum():backward()
        local bwdStore32 = storeTotal()

        -- Task 646: f64 now takes the same forward fast path as f32, so this asserts both are fast rather than one being slow. The
        -- "counter can read zero" property lives in the sweep-instrument control above, which uses a strided operand instead of a dtype.
        check(fwdFast32 > 0 and fwdFast64 > 0, 'both dtypes take the conv2d forward fast path (task 646)',
            string.format('f32 %d, f64 %d', fwdFast32, fwdFast64))
        check(bwdStore32 > 0 and bwdStore64 > 0, 'conv2d backward reads through Store at both dtypes',
            string.format('f32 %d, f64 %d', bwdStore32, bwdStore64))
        -- the counter must also be able to read zero, or "backward reads through Store" is a check that cannot fail: an elementwise
        -- backward does not touch Store at all, and it has to come out at 0 alongside conv's non-zero.
        reset()
        local addOk = pcall(function()
            local a = SC.randn({ 1, 2, 8, 8 })
            local c = SC.randn({ 1, 2, 8, 8 })
            a.requires_grad, c.requires_grad = true, true
            (a + c):sum():backward()
        end)
        check(addOk and storeTotal() == 0, 'an elementwise backward reads Store zero times (the control)',
            tostring(storeTotal()))
        check(bwdStore32 == bwdStore64, 'conv2d backward has one implementation, so its read count cannot classify it',
            string.format('%d vs %d', bwdStore32, bwdStore64))

        local ok3 = pcall(function()
            local x = SC.randn({ 1, 2, 5, 6, 6 })
            local w = SC.randn({ 2, 2, 2, 2, 2 })
            local b = SC.randn({ 2 })
            x.requires_grad, w.requires_grad, b.requires_grad = true, true, true
            reset()
            F.conv3d(x, w, b):sum():backward()
        end)
        check(ok3 and storeTotal() > 0, 'conv3d backward reads through Store', '')

        for _, spec in ipairs({ { 'max_pool2d', false }, { 'avg_pool2d', false }, { 'max_pool3d', true }, { 'avg_pool3d', true } }) do
            local name, is3 = spec[1], spec[2]
            local okP = pcall(function()
                local x = if is3 then SC.randn({ 1, 2, 4, 8, 8 }) else SC.randn({ 1, 2, 8, 8 })
                x.requires_grad = true
                reset()
                F[name](x, 2):sum():backward()
            end)
            check(okP and storeTotal() > 0, name .. ' backward reads through Store', '')
        end

        Fast.readOperands = fastBefore
        for _, n in ipairs(probes) do if origs[n] then Store[n] = origs[n] end end
    end

    -- Task 615: kron and pdist read their operands through the public to_table while every other fast kernel went through Store, so
    -- they paid a public-API round trip per op and were invisible to the span counter. Deriving the same read through
    -- Store.readFlat put them on one path (and cdist's p != 2 branch, which had the same defect inside the same kernel) and it was not
    -- free: kron -26%, cdist p=2 -49%, cdist p=1 -66%, pdist -4.5%, values unchanged. This pins the property - spanned reads reach the
    -- span primitive - with an op that must NOT, so a counter reading zero everywhere cannot pass.
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local Store = require(script.Parent.Kernels.Store)
        local probes = { 'readFlat', 'readFlatInto', 'readRangeInto' }
        local counts, origs = {}, {}
        for _, n in ipairs(probes) do
            local f = Store[n]
            assert(type(f) == 'function', 'Store.' .. n .. ' missing')
            origs[n] = f
            counts[n] = 0
            Store[n] = function(...) counts[n] += 1 return f(...) end
        end
        local function total()
            local t = 0
            for _, n in ipairs(probes) do t += counts[n] end
            return t
        end
        local function reset() for _, n in ipairs(probes) do counts[n] = 0 end end
        local function spans(f, label)
            reset()
            local ok = pcall(f)
            local n = total()
            reset()
            return ok, n, label
        end

        local a = SC.tensor({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
        local b = SC.tensor({ { 1, 0 }, { 0, 1 } })
        local x = SC.tensor({ { 0, 0 }, { 1, 0 }, { 0, 2 }, { 1, 2 } })
        local y = SC.tensor({ { 0, 0 }, { 2, 0 } })

        local okK, nK = spans(function() F.kron(a, b) end, 'kron')
        check(okK and nK > 0, 'kron reads its operands through Store spans', tostring(nK))
        local okP, nP = spans(function() F.pdist(x) end, 'pdist')
        check(okP and nP > 0, 'pdist reads its operand through Store spans', tostring(nP))
        local okC1, nC1 = spans(function() F.cdist(x, y, 1) end, 'cdist p=1')
        check(okC1 and nC1 > 0, 'cdist p=1 reads through Store spans', tostring(nC1))
        local okC2, nC2 = spans(function() F.cdist(x, y, 2) end, 'cdist p=2')
        check(okC2 and nC2 > 0, 'cdist p=2 reads through Store spans', tostring(nC2))

        -- the control: an elementwise op never touches Store, so the counter must be able to read zero. (cross was the first choice and
        -- is NOT a control - it reads 6 spans, which is how this check failed the first time it ran.)
        local okR, nR = spans(function() F.relu(SC.tensor({ { -1, 2 }, { 3, -4 } })) end, 'relu')
        check(okR and nR == 0, 'an elementwise op reads zero spans, so the counter is not stuck at zero', tostring(nR))

        -- values, not just counts
        -- indexed, so no assumption about the flat order: kron[a i1 i2][b j1 j2] = a[i1][i2] * b[j1][j2]
        local kv = F.kron(a, b)
        local av, bv = a:to_table(), b:to_table()
        local kOk = kv.shape[1] == 6 and kv.shape[2] == 4
        for i1 = 0, 2 do
            for i2 = 0, 1 do
                for j1 = 0, 1 do
                    for j2 = 0, 1 do
                        local got = kv:get({ i1 * 2 + j1 + 1, i2 * 2 + j2 + 1 })
                        local wantV = av[i1 * 2 + i2 + 1] * bv[j1 * 2 + j2 + 1]
                        if math.abs(got - wantV) > 1e-6 then kOk = false end
                    end
                end
            end
        end
        check(kOk, 'kron matches its definition at every index', '')
        local pv = F.pdist(x):to_table()
        check(math.abs(pv[1] - 1.0) < 1e-6 and math.abs(pv[2] - 2.0) < 1e-6,
            'pdist agrees with the definition on a hand-checkable pair', string.format('%.4f %.4f', pv[1], pv[2]))

        for _, n in ipairs(probes) do Store[n] = origs[n] end
    end

    -- Task 593: the cdist/pdist/flip/kron pins all lived on small fixtures. These run the same definitions at a size where the GEMM
    -- form, the prefix-offset table and the flat writers are actually exercised, sample pairs rather than every pair so the suite stays
    -- fast, and - the point of the task - feed a narrowed operand through flip and kron to prove the flat read follows logical order.
    -- (Writing this found two mistakes of mine, both in the test: pdist's pair order is row-major, not the triangular column order, and
    -- flip takes a dims *table*.)
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local N, M = 48, 16
        local a = SC.randn({ N, M })
        local b = SC.randn({ N, M })
        local at, bt = a:to_table(), b:to_table()
        local function brute(i, j, pw)
            local ai, bj = (i - 1) * M, (j - 1) * M
            local acc = 0
            if pw == 2 then
                for k = 1, M do local d = at[ai + k] - bt[bj + k] acc += d * d end
                return math.sqrt(acc)
            end
            for k = 1, M do acc += math.abs(at[ai + k] - bt[bj + k]) ^ pw end
            return acc ^ (1 / pw)
        end
        for _, pw in ipairs({ 2, 1, 3 }) do
            local got = F.cdist(a, b, pw)
            local worst = 0
            for n = 1, 6 do
                local i = ((n * 7) % N) + 1
                local j = ((n * 11) % N) + 1
                worst = math.max(worst, math.abs(got:get({ i, j }) - brute(i, j, pw)))
            end
            check(worst < 1e-4, string.format('cdist %dx%d p=%d matches brute force on sampled pairs', N, M, pw),
                string.format('worst %.2e', worst))
        end

        local pd = F.pdist(a):to_table()
        check(#pd == N * (N - 1) // 2, 'pdist returns one distance per pair', tostring(#pd))
        local worstP = 0
        for n = 1, 6 do
            local i = ((n * 7) % (N - 1)) + 1
            local j = i + 1
            local base = (i - 1) * (N - 1) - ((i - 1) * (i - 2)) // 2
            local ai, bj = (i - 1) * M, (j - 1) * M
            local acc = 0
            for k = 1, M do local d = at[ai + k] - at[bj + k] acc += d * d end
            worstP = math.max(worstP, math.abs(pd[base + (j - i)] - math.sqrt(acc)))
        end
        check(worstP < 1e-4, 'pdist matches brute force at the row-major pair offset', string.format('worst %.2e', worstP))

        local grid = SC.tensor((function()
            local t = {}
            for i = 1, 8 do
                local row = {}
                for j = 1, 6 do row[j] = i * 10 + j end
                t[i] = row
            end
            return t
        end)())
        local narrowed = grid:transpose(1, 2):transpose(1, 2)
        local flipWorst = 0
        local flipped = grid:flip({ 2 })
        for i = 1, 8 do
            for j = 1, 6 do
                flipWorst = math.max(flipWorst, math.abs(flipped:get({ i, j }) - (i * 10 + (7 - j))))
            end
        end
        check(flipWorst < 1e-6, 'flip({2}) matches its definition on an 8x6 grid', string.format('worst %.2e', flipWorst))
        local fn, fc = narrowed:flip({ 1 }), grid:flip({ 1 })
        local fw = 0
        for i = 1, 8 do
            for j = 1, 6 do fw = math.max(fw, math.abs(fn:get({ i, j }) - fc:get({ i, j }))) end
        end
        check(fw < 1e-6, 'flip of a narrowed operand equals flip of its contiguous copy', string.format('worst %.2e', fw))

        local kb = SC.eye(3)
        local k1, k2 = F.kron(narrowed, kb), F.kron(grid, kb)
        local kw = 0
        for i = 1, 24 do
            for j = 1, 18 do kw = math.max(kw, math.abs(k1:get({ i, j }) - k2:get({ i, j }))) end
        end
        check(kw < 1e-6, 'kron of a narrowed operand equals kron of its contiguous copy', string.format('worst %.2e', kw))
    end

    -- Task 612: Verification.Bench() prints five timings and asserts nothing (the numbers live in LEWATORCH.md), so this only pins that
    -- it exists and is callable; the suite has no timing gate.
    do
        local V = require(script.Parent.Verification)
        check(type(V.Bench) == 'function', 'Verification.Bench exists for opt-in timing', type(V.Bench))
        check(type(V.Run) == 'function', 'Verification.Run is still a function', '')
    end

    -- Task 624: the 3-D pooling backwards, which 630 converted to the same accumulator scatter their 2-D twins got in 618. Each
    -- variant needs the check its mathematics allows: avg is smooth, so a finite difference is valid; max is piecewise constant, so a
    -- finite difference is meaningless and the defining property is that the whole gradient lands on the window argmax. Measured before
    -- pinning: avg 1.44e-06 against a finite difference over all 64 cells of a 4x4x4, max 0 violations over 8 windows with the gradient
    -- total conserved, and the stride-2/pad-1 variant conserving too.
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local D, H, W = 4, 4, 4
        local x = SC.randn({ 1, 1, D, H, W })
        local g = SC.randn({ 1, 1, 2, 2, 2 })
        local function lossOf(t)
            local yt, gt = F.avg_pool3d(t, 2):to_table(), g:to_table()
            local acc = 0
            for i = 1, #yt do acc += yt[i] * gt[i] end
            return acc
        end
        local xg = x:clone()
        xg.requires_grad = true
        F.avg_pool3d(xg, 2):backward(g)
        local analytic = xg.grad:to_table()
        local eps = 1e-2
        local worst = 0
        for _, cell in ipairs({ { 1, 1, 1 }, { 2, 3, 4 }, { 4, 4, 4 }, { 3, 1, 2 }, { 1, 4, 1 } }) do
            local d, h, w = cell[1], cell[2], cell[3]
            local base = x:get({ 1, 1, d, h, w })
            local p, m = x:clone(), x:clone()
            p:set_({ 1, 1, d, h, w }, base + eps)
            m:set_({ 1, 1, d, h, w }, base - eps)
            local numeric = (lossOf(p) - lossOf(m)) / (2 * eps)
            local flat = (d - 1) * H * W + (h - 1) * W + w
            worst = math.max(worst, math.abs(numeric - analytic[flat]))
        end
        check(worst < 1e-3, 'avg_pool3d backward matches a finite difference', string.format('worst %.2e', worst))

        local xm = SC.randn({ 1, 1, D, H, W })
        xm.requires_grad = true
        local ym = F.max_pool3d(xm, 2)
        local gm = SC.randn({ 1, 1, 2, 2, 2 })
        ym:backward(gm)
        local giv, xv = xm.grad:to_table(), xm:to_table()
        local violations = 0
        for od = 1, 2 do
            for oh = 1, 2 do
                for ow = 1, 2 do
                    local bestV, bestAt = -math.huge, 0
                    for kd = 1, 2 do
                        for kh = 1, 2 do
                            for kw = 1, 2 do
                                local id, ih, iw = (od - 1) * 2 + kd, (oh - 1) * 2 + kh, (ow - 1) * 2 + kw
                                local at = (id - 1) * H * W + (ih - 1) * W + iw
                                if xv[at] > bestV then bestV = xv[at] bestAt = at end
                            end
                        end
                    end
                    local want = gm:get({ 1, 1, od, oh, ow })
                    if math.abs(giv[bestAt] - want) > 1e-5 then violations += 1 end
                end
            end
        end
        check(violations == 0, 'max_pool3d backward puts the whole gradient on the window argmax', tostring(violations))
        local totGi, totG = 0, 0
        for _, v in ipairs(giv) do totGi += v end
        for _, v in ipairs(gm:to_table()) do totG += v end
        check(math.abs(totGi - totG) < 1e-5, 'max_pool3d backward conserves the gradient total when windows tile',
            string.format('%.6f vs %.6f', totGi, totG))

        local xs = SC.randn({ 1, 1, 5, 5, 5 })
        xs.requires_grad = true
        local ys = F.max_pool3d(xs, 2, 2, 1)
        local gs = SC.randn(ys.shape)
        ys:backward(gs)
        local t1, t2 = 0, 0
        for _, v in ipairs(xs.grad:to_table()) do t1 += v end
        for _, v in ipairs(gs:to_table()) do t2 += v end
        check(math.abs(t1 - t2) < 1e-5, 'max_pool3d backward conserves the total with stride 2 and padding 1',
            string.format('%.6f vs %.6f', t1, t2))
    end

    -- Task 643: conv3d got the interior specialisation that 641 gave conv2d - every tap in range, so the three-phase bounds split is
    -- skipped and the tap loop runs with constant bounds. Same shape of check as 641's: values against a plain-Lua convolution, on the
    -- interior case (pad 0) and the border case (pad 1), so neither branch can be wrong without this failing. Measured: 41.1 -> 36.9
    -- ns/MAC on a 1x4x8x10x10 input with a 4x4x3x3x3 kernel.
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local D = 4
        local x = SC.randn({ 1, 1, D, D, D })
        local w = SC.randn({ 1, 1, 3, 3, 3 })
        local xv, wv = x:to_table(), w:to_table()
        local function at(d, h, ww) return (d - 1) * D * D + (h - 1) * D + ww end
        local function refConv3(pad)
            local out = {}
            local side = D + 2 * pad - 2
            local n = 0
            for od = 1, side do
                for oh = 1, side do
                    for ow = 1, side do
                        local sum = 0
                        for kd = 1, 3 do
                            local id = od - pad + kd - 1
                            if id >= 1 and id <= D then
                                for kh = 1, 3 do
                                    local ih = oh - pad + kh - 1
                                    if ih >= 1 and ih <= D then
                                        for kw = 1, 3 do
                                            local iw = ow - pad + kw - 1
                                            if iw >= 1 and iw <= D then
                                                sum += xv[at(id, ih, iw)] * wv[(kd - 1) * 9 + (kh - 1) * 3 + kw]
                                            end
                                        end
                                    end
                                end
                            end
                        end
                        n += 1
                        out[n] = sum
                    end
                end
            end
            return out
        end
        for _, pad in ipairs({ 0, 1 }) do
            local got = F.conv3d(x, w, SC.zeros({ 1 }), 1, pad):to_table()
            local want = refConv3(pad)
            local worst = 0
            for i = 1, math.min(#got, #want) do worst = math.max(worst, math.abs(got[i] - want[i])) end
            check(#got == #want and worst < 1e-5,
                string.format('conv3d stride 1 pad %d matches a plain-Lua reference (worst %.2e)', pad, worst), '')
        end
    end

    -- Task 590: Ops.Resample, pinned by hand-computed fixtures on a 2x2 source before anything dispatchable was allowed to exist.
    -- nearest 2x is the index arithmetic (each cell twice), nearest 0.5x is the single top-left cell, bilinear 2x is the 4x4 that blends
    -- 0/0.25/0.75/1 across each axis with align_corners = false, and bilinear 0.5x is the mean of all four cells. The identity case guards
    -- the plan at outSize == inSize, where both the nearest and the bilinear path must return the input unchanged.
    do
        local SC = require(script.Parent)
        local R = require(script.Parent.Ops.Resample)
        local src = SC.tensor({ { { { 1, 2 }, { 3, 4 } } } })
        local function worst(got, want)
            local w = 0
            for i = 1, #want do w = math.max(w, math.abs((got[i] or 0) - want[i])) end
            return w
        end
        local n2 = R.nearest(src, 4, 4):to_table()
        check(#n2 == 16 and worst(n2, { 1,1,2,2, 1,1,2,2, 3,3,4,4, 3,3,4,4 }) == 0,
            'nearest 2x on [[1,2],[3,4]] repeats each cell 2x2', '')
        local n05 = R.nearest(src, 1, 1):to_table()
        check(#n05 == 1 and n05[1] == 1, 'nearest 0.5x on [[1,2],[3,4]] takes the top-left cell', '')
        local b2 = R.bilinear(src, 4, 4):to_table()
        check(#b2 == 16 and worst(b2, { 1,1.25,1.75,2, 1.5,1.75,2.25,2.5, 2.5,2.75,3.25,3.5, 3,3.25,3.75,4 }) < 1e-6,
            'bilinear 2x blends 0/0.25/0.75/1 (align_corners = false)', '')
        local b05 = R.bilinear(src, 1, 1):to_table()
        check(#b05 == 1 and math.abs(b05[1] - 2.5) < 1e-6, 'bilinear 0.5x on [[1,2],[3,4]] is the mean 2.5', '')
        local id = R.bilinear(src, 2, 2):to_table()
        check(worst(id, { 1, 2, 3, 4 }) == 0, 'bilinear at the same size is the identity', '')
        local mc = R.bilinear(SC.tensor({ { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } }), 4, 4)
        check(mc.shape[2] == 2 and mc.shape[3] == 4 and mc.shape[4] == 4
            and math.abs(mc:get({ 1, 2, 1, 1 }) - 5) < 1e-6 and math.abs(mc:get({ 1, 2, 4, 4 }) - 8) < 1e-6,
            'bilinear keeps channels apart (2 channels, corners 5 and 8)', '')
    end

    -- Task 591: Tensor:to(dtype), the non-mutating cast. Tolerances are stated rather than felt:
    --  - widening f32 -> f64 must be EXACT (every f32 value is a f64 value), so 0 tolerance;
    --  - narrowing f64 -> f32 cannot be exact, and the bound is eps32/2 = 2^-24 = 5.96e-8 relative (eps32 = 2^-23 is the gap between
    --    1 and the next f32). The true worst case of round-to-nearest is u/(1+u) with u = 2^-25, i.e. 2.9802324e-8, so the bound is loose
    --    by 2x and the pin asserts <= rather than < ;
    --  - f32 -> f64 -> f32 must be exact again: widening then narrowing loses nothing if the widening was lossless;
    --  - cdist in f64 must agree with the double-precision reference exactly on this fixture, where f32 does not, which is the payoff.
    do
        local SC = require(script.Parent)
        local E = SC.Enums.DType
        local T = require(script.Parent.Core.Tensor.Tensor)

        local a = SC.tensor({ { 1.5, -2 }, { 0.25, 3 } })
        local g = a:to(E.Float64)
        local av, gv = a:to_table(), g:to_table()
        local w = 0
        for i = 1, 4 do w = math.max(w, math.abs(av[i] - gv[i])) end
        check(g.dtype == E.Float64 and not rawequal(a, g) and g.shape[1] == 2 and g.shape[2] == 2 and w == 0,
            'to: f32 -> f64 returns a NEW tensor of the new dtype with identical values', '')
        g[1] = 99
        check(a:to_table()[1] == 1.5 and g:to_table()[1] == 99,
            'to: writing the copy leaves the source storage alone (no aliasing)', '')

        local h = T.new({ 3 }, { dtype = E.Float64 })
        h[1] = 1 + 2^-40
        h[2] = 0.1
        h[3] = 1 / 3
        check(h.dtype == E.Float64, 'to: the f64 fixture really is f64 before narrowing', '')
        local hv = h:to_table()
        local f32 = h:to(E.Float32)
        local bv = f32:to(E.Float64):to_table()
        local worst = 0
        for i = 1, 3 do worst = math.max(worst, math.abs(hv[i] - bv[i]) / math.abs(hv[i])) end
        check(worst <= 2^-24,
            string.format('to: f64 -> f32 loses at most eps32/2 = %.3e relative (worst %.3e = %.2fx the 2^-25 worst case)', worst, 2^-24, worst / 2^-25), tostring(worst))
        local back = f32:to(E.Float64):to(E.Float32):to_table()
        local fv = f32:to_table()
        check(back[1] == fv[1] and back[2] == fv[2] and back[3] == fv[3],
            'to: f32 -> f64 -> f32 is exact (widening is lossless)', '')

        local m = SC.tensor({ { 1, 2, 3 }, { 4, 5, 6 } }):transpose(1, 2)
        local mt, mc = m:to_table(), m:to(E.Float64):to_table()
        local nw = 0
        for i = 1, #mt do nw = math.max(nw, math.abs(mt[i] - mc[i])) end
        local mg = m:to(E.Float64)
        check(nw == 0 and mg.shape[1] == 3 and mg.shape[2] == 2,
            'to: a strided source casts in logical order and keeps the logical shape', '')

        local okWide, errWide = pcall(function() return a:to(E.Int128) end)
        check(not okWide and tostring(errWide):find('16-byte', 1, true) ~= nil,
            'to: refuses a dtype storage cannot hold, naming the reason', tostring(errWide))
        -- 685/694: to() used to reject the dtype names the factories accept ('float64'). It now resolves
        -- through DType.Descriptor like they do, so the pin is that both spellings agree and a real non-dtype is refused.
        local castLong = a:to('float64')
        check(castLong.dtype == E.Float64 and castLong.numel == a.numel,
            'to: accepts a dtype name, the same spelling the factories take', '')
        local castAlias = a:to('f64')
        check(castAlias.dtype == E.Float64 and castAlias:to_table()[1] == castLong:to_table()[1],
            "to: accepts the short alias 'f64' and produces the same values", '')
        local castEnum = a:to(E.Float64)
        check(castEnum.dtype == E.Float64 and castEnum:to_table()[1] == castAlias:to_table()[1],
            'to: the enum and the name spellings agree', '')
        local okJunk = pcall(function() return a:to({}) end)
        check(not okJunk, 'to: refuses a non-dtype argument', '')
        local okUnknown, errUnknown = pcall(function() return a:to('nope') end)
        check(not okUnknown and tostring(errUnknown):find("unknown dtype 'nope'", 1, true) ~= nil,
            'to: an unknown name is refused by name', tostring(errUnknown))
        check(tostring(errUnknown):find('int64', 1, true) ~= nil,
            'to: the unknown-name error lists the names it accepts', '')
        local byName = T.new({ 2 }, { dtype = 'f64' })
        check(byName.dtype == E.Float64, 'Tensor.new: a config dtype may be a name, not only an enum', '')
        local okNil = pcall(function() return a:to() end)
        check(not okNil, 'to: refuses a missing argument', '')

        local N, M, Dm = 6, 6, 7
        local seed = 12345
        local xT, yT = T.new({ N, Dm }), T.new({ M, Dm })
        for i = 1, N * Dm do
            seed = (seed * 1103515245 + 12345) % 2147483648
            xT[i] = seed / 2147483648 * 2 - 1
        end
        for i = 1, M * Dm do
            seed = (seed * 1103515245 + 12345) % 2147483648
            yT[i] = seed / 2147483648 * 2 - 1
        end
        local xv, yv = xT:to_table(), yT:to_table()
        local ref = {}
        for i = 1, N do
            for j = 1, M do
                local s = 0
                for d = 1, Dm do
                    local diff = xv[(i - 1) * Dm + d] - yv[(j - 1) * Dm + d]
                    s += diff * diff
                end
                ref[(i - 1) * M + j] = math.sqrt(s)
            end
        end
        local r32 = xT:cdist(yT, 2)
        local r64 = xT:to(E.Float64):cdist(yT:to(E.Float64), 2)
        local c32, c64 = r32:to_table(), r64:to_table()
        local w32, w64 = 0, 0
        for i = 1, N * M do
            w32 = math.max(w32, math.abs(c32[i] - ref[i]))
            w64 = math.max(w64, math.abs(c64[i] - ref[i]))
        end
        check(r64.dtype == E.Float64 and w64 == 0,
            string.format('to: cdist in f64 is exact against the double reference (worst %.3e)', w64), '')
        check(r32.dtype == E.Float32 and w32 > 0 and w32 < 1e-6,
            string.format('to: and f32 is measurably worse on the same fixture (%.3e) - the comparison discriminates', w32), '')
    end

    -- Task 644: conv2d in a second dtype against a double reference - the point is WHICH answer the error is.
    --  - inputs carry 53 bits (sin generator); multiples of 2^-30 would make every short double sum exact, so reordering changes nothing;
    --  - conv2d f64 is bit-identical to a forward-order double reference; REVERSED order moves it by ~8e-16;
    --  - conv2d f32 lands at 6e-8 relative - eps32/2 - inside 10% of the sum bound: rounding, not a wrong index or dropped term.
    do
        local SC = require(script.Parent)
        local E = SC.Enums.DType
        local T = require(script.Parent.Core.Tensor.Tensor)
        local F = SC.NN.Functional
        local n = 0
        local function rnd()
            n += 1
            return (math.sin(n * 12.9898 + 78.233) * 43758.5453) % 1 * 2 - 1
        end
        local N, Cin, H, W, Cout, KH, KW = 1, 2, 6, 6, 3, 3, 3
        local Ho, Wo = H - KH + 1, W - KW + 1
        local x = T.new({ N, Cin, H, W }, { dtype = E.Float64 })
        local w = T.new({ Cout, Cin, KH, KW }, { dtype = E.Float64 })
        for i = 1, x.numel do x[i] = rnd() end
        for i = 1, w.numel do w[i] = rnd() end
        local xv, wv = x:to_table(), w:to_table()
        local got64 = F.conv2d(x, w, T.new({ Cout }, { dtype = E.Float64 }), 1, 0)
        local got32 = F.conv2d(x:to(E.Float32), w:to(E.Float32), T.new({ Cout }, { dtype = E.Float32 }), 1, 0)
        check(got64.dtype == E.Float64 and got32.dtype == E.Float32, 'conv2d: f64 and f32 inputs come back in their own dtypes', '')
        local a64, a32 = got64:to_table(), got32:to_table()
        local same, rev, mag, absMax = 0, 0, 0, 0
        local i = 0
        for co = 1, Cout do
            for oh = 1, Ho do
                for ow = 1, Wo do
                    local terms, absSum = {}, 0
                    for ci = 1, Cin do
                        for kh = 1, KH do
                            for kw = 1, KW do
                                local xval = xv[((ci - 1) * H + (oh + kh - 2)) * W + (ow + kw - 1)]
                                local wval = wv[(((co - 1) * Cin + (ci - 1)) * KH + (kh - 1)) * KW + kw]
                                terms[#terms + 1] = xval * wval
                                absSum += math.abs(xval * wval)
                            end
                        end
                    end
                    local sFwd, sRev = 0, 0
                    for t = 1, #terms do sFwd += terms[t] end
                    for t = #terms, 1, -1 do sRev += terms[t] end
                    i += 1
                    same = math.max(same, math.abs(a64[i] - sFwd))
                    rev = math.max(rev, math.abs(a64[i] - sRev))
                    mag = math.max(mag, math.abs(sFwd))
                    absMax = math.max(absMax, absSum)
                end
            end
        end
        check(same == 0,
            string.format('conv2d f64 is bit-identical to a forward-order double reference (worst %.3e over %d outputs)', same, i), tostring(same))
        check(rev > 0,
            string.format('and reordering the same terms moves the answer (%.3e), so the zero above is order identity, not exact maths', rev), tostring(rev))
        local w32, wrel = 0, 0
        for k = 1, i do
            w32 = math.max(w32, math.abs(a32[k] - a64[k]))
            wrel = math.max(wrel, w32 / mag)
        end
        local bound32 = 18 * 2^-24 * absMax
        check(w32 > 0 and w32 < 0.10 * bound32,
            string.format('conv2d f32 is %.3e off (%.2f%% of the 18-term eps32 bound %.3e) - rounding, not an error', w32, 100 * w32 / bound32, bound32), tostring(w32))

        -- conv3d, on the same principle but only the two cheap statements
        local D3, H3c, W3c, K3 = 5, 5, 5, 2
        local x3 = T.new({ 1, 1, D3, H3c, W3c }, { dtype = E.Float64 })
        local w3 = T.new({ 1, 1, K3, K3, K3 }, { dtype = E.Float64 })
        for k = 1, x3.numel do x3[k] = rnd() end
        for k = 1, w3.numel do w3[k] = rnd() end
        local x3v, w3v = x3:to_table(), w3:to_table()
        local Do, Ho3, Wo3 = D3 - K3 + 1, H3c - K3 + 1, W3c - K3 + 1
        local b3 = F.conv3d(x3, w3, T.new({ 1 }, { dtype = E.Float64 }), 1, 0):to_table()
        local b3f = F.conv3d(x3:to(E.Float32), w3:to(E.Float32), T.new({ 1 }, { dtype = E.Float32 }), 1, 0):to_table()
        local d64, d32, m3 = 0, 0, 0
        local j = 0
        for od = 1, Do do
            for oh = 1, Ho3 do
                for ow = 1, Wo3 do
                    local sum = 0
                    for kd = 1, K3 do
                        for kh = 1, K3 do
                            for kw = 1, K3 do
                                sum += x3v[((((od + kd - 2) * H3c) + (oh + kh - 2)) * W3c) + (ow + kw - 1)] * w3v[((kd - 1) * K3 + (kh - 1)) * K3 + kw]
                            end
                        end
                    end
                    j += 1
                    d64 = math.max(d64, math.abs(b3[j] - sum))
                    d32 = math.max(d32, math.abs(b3f[j] - sum))
                    m3 = math.max(m3, math.abs(sum))
                end
            end
        end
        check(d64 == 0, string.format('conv3d f64 is bit-identical to the double reference (worst %.3e, %d outputs)', d64, j), '')
        check(d32 > 0 and d32 / m3 < 2^-23,
            string.format('conv3d f32 is %.3e off (%.2e of the magnitude) - inside one eps32, so rounding', d32, d32 / m3), '')

        -- reducers: sum is PAIRWISE in the storage dtype, so a fixture of equal terms can hide the difference entirely.
        local pair = T.new({ 4097 }, { dtype = E.Float64 })
        pair[1] = 1.0
        for k = 2, 4097 do pair[k] = 2^-25 end
        local exactPair = 1 + 4096 * 2^-25
        local s64 = (pair:sum()):item()
        local s32 = (pair:to(E.Float32):sum()):item()
        check(math.abs(s64 - exactPair) == 0 and math.abs(s32 - exactPair) == 0,
            'sum: 1 + 4096*2^-25 is exact in BOTH dtypes - pairwise grouping combines the small terms first', '')
        local three = T.new({ 3 }, { dtype = E.Float32 })
        three[1] = 1.0
        three[2] = 2^-25
        three[3] = 2^-25
        check((three:sum()):item() == 1.0,
            'sum: but [1, 2^-25, 2^-25] collapses to 1.0 in f32 - the small terms round away when there is no group to build', '')
        local vv = T.new({ 3 }, { dtype = E.Float64 })
        vv[1], vv[2], vv[3] = 0.1, 0.2, 0.3
        local vg = (vv:var()):item()
        check(math.abs(vg - 0.02 / 3) < 1e-15 and math.abs(vg - 0.01) > 1e-3,
            string.format('var is POPULATION variance (0.02/3 = %.6f), not sample (0.01)', vg), tostring(vg))
    end

    -- Task 645: conv backward against central differences in f64 (an f32 loss has a ~5.96e-2 rounding floor at h=1e-6; f64 resolves
    -- to 1e-13 at h=1e-2). Each gradient uses its OWN tensor; an earlier shared selection compared weight differences with x.grad.
    do
        local SC = require(script.Parent)
        local E = SC.Enums.DType
        local T = require(script.Parent.Core.Tensor.Tensor)
        local F = SC.NN.Functional
        local n = 0
        local function rnd()
            n += 1
            return (math.sin(n * 12.9898 + 78.233) * 43758.5453) % 1 * 2 - 1
        end
        local N, Cin, H, W, Cout, KH, KW = 1, 2, 4, 4, 2, 2, 2
        local Ho, Wo = H - KH + 1, W - KW + 1
        local xv, wv, bv, gv = {}, {}, {}, {}
        for i = 1, N * Cin * H * W do xv[i] = rnd() end
        for i = 1, Cout * Cin * KH * KW do wv[i] = rnd() end
        for i = 1, Cout do bv[i] = rnd() end
        for i = 1, N * Cout * Ho * Wo do gv[i] = rnd() end

        local function f64T(shape, vals)
            local t = T.new(shape, { dtype = E.Float64 })
            for i = 1, #vals do t[i] = vals[i] end
            return t
        end
        local function loss(xs, ws, dtype)
            local x = f64T({ N, Cin, H, W }, xs)
            local w = f64T({ Cout, Cin, KH, KW }, ws)
            local b = f64T({ Cout }, bv)
            if dtype then
                x, w, b = x:to(dtype), w:to(dtype), b:to(dtype)
            end
            local yt = F.conv2d(x, w, b, 1, 0):to_table()
            local sum = 0
            for j = 1, #gv do sum += yt[j] * gv[j] end
            return sum
        end
        local function gradsOf(dtype)
            local x = f64T({ N, Cin, H, W }, xv)
            local w = f64T({ Cout, Cin, KH, KW }, wv)
            local b = f64T({ Cout }, bv)
            if dtype then
                x, w, b = x:to(dtype), w:to(dtype), b:to(dtype)
            end
            x.requires_grad, w.requires_grad = true, true
            local g = f64T({ N, Cout, Ho, Wo }, gv)
            if dtype then g = g:to(dtype) end
            F.conv2d(x, w, b, 1, 0):backward(g)
            return x.grad:to_table(), w.grad:to_table()
        end
        local function fdWorst(dtype, h, which)
            local gx, gw = gradsOf(dtype)
            local grad = if which == 'x' then gx else gw
            local base = if which == 'x' then xv else wv
            local worst = 0
            for i = 1, #base do
                local xsP, xsM = { table.unpack(xv) }, { table.unpack(xv) }
                local wsP, wsM = { table.unpack(wv) }, { table.unpack(wv) }
                if which == 'x' then
                    xsP[i], xsM[i] = xv[i] + h, xv[i] - h
                else
                    wsP[i], wsM[i] = wv[i] + h, wv[i] - h
                end
                local fd = (loss(xsP, wsP, dtype) - loss(xsM, wsM, dtype)) / (2 * h)
                worst = math.max(worst, math.abs(fd - grad[i]))
            end
            return worst
        end

        local fix = fdWorst(nil, 1e-2, 'x')
        local fw = fdWorst(nil, 1e-2, 'w')
        check(fix < 1e-12 and fw < 1e-12,
            string.format('conv2d backward in f64 matches central differences: dInput %.2e, dWeight %.2e', fix, fw),
            tostring(fix) .. '/' .. tostring(fw))

        local d64 = fdWorst(nil, 1e-6, 'x')
        local d32 = fdWorst(E.Float32, 1e-6, 'x')
        local predicted = 2^-24 / 1e-6
        check(d64 < 1e-9, string.format('at h = 1e-6 f64 still resolves %.2e', d64), tostring(d64))
        check(d32 > d64 * 1e5 and d32 > 0.5 * predicted and d32 < 3 * predicted,
            string.format('f32 reads %.2e there - within 2x of eps32/h = %.2e, so that gap is the method rounding, not the gradient', d32, predicted),
            tostring(d32))

        local D, Hd, Wd, K = 4, 4, 4, 2
        local av, w3v, g3v = {}, {}, {}
        for i = 1, D * Hd * Wd do av[i] = rnd() end
        for i = 1, K * K * K do w3v[i] = rnd() end
        local Do, Ho3, Wo3 = D - K + 1, Hd - K + 1, Wd - K + 1
        for i = 1, Do * Ho3 * Wo3 do g3v[i] = rnd() end
        local function loss3(xs)
            local x = f64T({ 1, 1, D, Hd, Wd }, xs)
            local w = f64T({ 1, 1, K, K, K }, w3v)
            local b = f64T({ 1 }, { 0 })
            local yt = F.conv3d(x, w, b, 1, 0):to_table()
            local sum = 0
            for j = 1, #g3v do sum += yt[j] * g3v[j] end
            return sum
        end
        local x3 = f64T({ 1, 1, D, Hd, Wd }, av)
        local w3 = f64T({ 1, 1, K, K, K }, w3v)
        x3.requires_grad = true
        F.conv3d(x3, w3, f64T({ 1 }, { 0 }), 1, 0):backward(f64T({ 1, 1, Do, Ho3, Wo3 }, g3v))
        local g3a = x3.grad:to_table()
        local w3c = 0
        for i = 1, #av do
            local xp, xm = { table.unpack(av) }, { table.unpack(av) }
            xp[i], xm[i] = av[i] + 1e-2, av[i] - 1e-2
            w3c = math.max(w3c, math.abs((loss3(xp) - loss3(xm)) / 2e-2 - g3a[i]))
        end
        check(w3c < 1e-12, string.format('conv3d backward in f64 matches central differences: dInput %.2e', w3c), tostring(w3c))
    end

    do
        -- 695: gather failed with a bare "index out of range", naming neither the axis nor the legal span.
        -- The pin is the message itself, plus proof that the last legal index still resolves.
        local SCg = require(script.Parent)
        local Eg = SCg.Enums.DType
        local Tg = require(script.Parent.Core.Tensor.Tensor)
        local gs = Tg.new({ 3, 4 }, { dtype = Eg.Float32 })
        local gidx = Tg.new({ 3, 1 }, { dtype = Eg.Int64 })
        for r = 1, 3 do gidx:set_({ r, 1 }, 1) end
        gidx:set_({ 2, 1 }, 9)
        local okG, errG = pcall(function() return gs:gather(2, gidx) end)
        local gmsg = tostring(errG)
        check(not okG, 'gather: an out-of-range index still raises', gmsg)
        check(gmsg:find('index 9', 1, true) ~= nil, 'gather: the error names the value', gmsg)
        check(gmsg:find('dim 2', 1, true) ~= nil, 'gather: the error names the axis', gmsg)
        check(gmsg:find('valid 1..4', 1, true) ~= nil, 'gather: the error names the legal range', gmsg)
        gidx:set_({ 2, 1 }, 4)
        check(gs:gather(2, gidx).numel == 3, 'gather: the last legal index still resolves', '')
    end

    do
        -- 693: the fused pass now reads the whole target with one span walk instead of one `get` per row
        -- (2.85 us each, 182 us of a 285 us call at 64x10). The pin is that the fast path and the element-wise
        -- path still agree bit for bit, on both the 2-D and the [B,T,C] sequence shape.
        local SCp = require(script.Parent)
        local Ep = SCp.Enums.DType
        local Tp = require(script.Parent.Core.Tensor.Tensor)
        local Fp = SCp.NN.Functional
        local classes = 6
        local l2 = Tp.new({ 8, classes }, { dtype = Ep.Float32 })
        for i2 = 1, 8 * classes do l2[i2] = ((i2 * 37) % 101) / 23 - 2 end
        local t2 = Tp.new({ 8 }, { dtype = Ep.Int64 })
        for r = 1, 8 do t2:set_({ r }, (r * 5) % classes + 1) end
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        local fast2 = (Fp.cross_entropy(l2, t2)):item()
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local slow2 = (Fp.cross_entropy(l2, t2)):item()
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        check(math.abs(fast2 - slow2) == 0,
            'cross_entropy: the bulk-target pass and the element-wise pass agree exactly (2-D)', tostring(fast2 - slow2))
        local l3 = Tp.new({ 2, 3, classes }, { dtype = Ep.Float32 })
        for i3 = 1, 2 * 3 * classes do l3[i3] = ((i3 * 53) % 97) / 19 - 2 end
        local t3 = Tp.new({ 2, 3 }, { dtype = Ep.Int64 })
        for b = 1, 2 do
            for s = 1, 3 do t3:set_({ b, s }, (b + s) % classes + 1) end
        end
        local fast3 = (Fp.cross_entropy(l3, t3)):item()
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local slow3 = (Fp.cross_entropy(l3, t3)):item()
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        check(math.abs(fast3 - slow3) == 0,
            'cross_entropy: the bulk-target pass and the element-wise pass agree exactly ([B,T,C])', tostring(fast3 - slow3))
    end


    do
        -- 696: a dtype/device-only override is memoized on (dtype, device) and shares one frozen table. The pin
        -- is that a repeat is the same table, a mutation fails loudly, SetGlobal clears the memo, and the
        -- override still beats the global.
        local SCc = require(script.Parent)
        local Ec = SCc.Enums.DType
        local Cc = require(script.Parent.Core.Config.Config)
        local a1 = Cc.Resolve({ dtype = Ec.Float64 }, nil)
        local a2 = Cc.Resolve({ dtype = Ec.Float64 }, nil)
        check(a1 == a2, 'Config.Resolve: a repeated dtype override returns the same table', '')
        check(a1.dtype == Ec.Float64, 'Config.Resolve: the dtype override survives the memo', tostring(a1.dtype))
        local okMut = pcall(function() a1.dtype = Ec.Float32 end)
        check(not okMut, 'Config.Resolve: the shared result is frozen', '')
        local g0 = Cc.GetGlobal()
        local viaDevice1 = Cc.Resolve({ device = g0.DefaultDevice }, nil)
        Cc.SetGlobal({ DefaultDType = Ec.Float64 })
        local viaDevice2 = Cc.Resolve({ device = g0.DefaultDevice }, nil)
        Cc.SetGlobal({ DefaultDType = g0.DefaultDType })
        check(viaDevice1 ~= viaDevice2 and viaDevice2.dtype == Ec.Float64,
            'Config.Resolve: SetGlobal invalidates the override memo', tostring(viaDevice2.dtype))
        check(Cc.Resolve({ dtype = Ec.Float32 }, { dtype = Ec.Float64 }).dtype == Ec.Float64,
            'Config.Resolve: the operation override still beats the tensor override', '')
        check(Cc.Resolve({ Parallel = { Workers = 3 } }, nil).Parallel.Workers == 3,
            'Config.Resolve: a Parallel override still takes the merge path', '')
    end

    do
        -- 697: index_select raises the same shape of message gather does (695): the value, the axis and the range.
        local SCs = require(script.Parent)
        local Ts = require(script.Parent.Core.Tensor.Tensor)
        local xs = Ts.new({ 3, 4 }, { dtype = SCs.Enums.DType.Float32 })
        local ix = Ts.new({ 2 }, { dtype = SCs.Enums.DType.Int64 })
        ix:set_({ 1 }, 0)
        ix:set_({ 2 }, 2)
        local okL, errL = pcall(function() return xs:index_select(2, ix) end)
        local mL = tostring(errL)
        check(not okL and mL:find('index 0', 1, true) ~= nil and mL:find('dim 2', 1, true) ~= nil
            and mL:find('valid 1..4', 1, true) ~= nil,
            'index_select: an index of 0 names the value, the axis and the range', mL)
        ix:set_({ 1 }, 5)
        local _, errH = pcall(function() return xs:index_select(2, ix) end)
        local mH = tostring(errH)
        check(mH:find('index 5', 1, true) ~= nil and mH:find('valid 1..4', 1, true) ~= nil,
            'index_select: an index past the end names the value and the range', mH)
        ix:set_({ 1 }, 4)
        local sel = xs:index_select(2, ix)
        check(sel.shape[1] == 3 and sel.shape[2] == 2, 'index_select: the last legal index still selects',
            tostring(sel.shape[1]) .. 'x' .. tostring(sel.shape[2]))
    end

    do
        -- 685 follow-up: the earlier "both dtypes agree" proof was VOID. It read `Enums.Float64` instead of
        -- `Enums.DType.Float64`, which is nil, so both sides silently took the default and agreed on it.
        -- These pins compare in the direction that fails: two different dtypes must resolve to different
        -- descriptors, and each entry point must give the dtype that was asked for.
        local SCd = require(script.Parent)
        local Ed = SCd.Enums.DType
        local Td = require(script.Parent.Core.Tensor.Tensor)
        check(Ed.Float64 ~= nil and Ed.Float32 ~= nil, 'dtype proof: Enums.DType has the float entries', '')
        local z64 = SCd.zeros({ 2 }, nil, Ed.Float64)
        local z32 = SCd.zeros({ 2 }, nil, Ed.Float32)
        check(z64.dtype ~= z32.dtype, 'dtype proof: zeros f64 and f32 resolve to different dtypes',
            tostring(z64.dtype) .. ' vs ' .. tostring(z32.dtype))
        check(z64.dtype == Ed.Float64 and z32.dtype == Ed.Float32,
            'dtype proof: zeros resolves f64 to Float64 and f32 to Float32',
            tostring(z64.dtype) .. ' / ' .. tostring(z32.dtype))
        local ez64 = SCd.zeros({ 2 }, true, Ed.Float64)
        local ez32 = SCd.zeros({ 2 }, true, Ed.Float32)
        check(ez64.dtype == Ed.Float64 and ez32.dtype == Ed.Float32 and ez64.requires_grad and ez32.requires_grad,
            'dtype proof: requires_grad and dtype work together on zeros',
            tostring(ez64.dtype) .. ' / ' .. tostring(ez32.dtype))
        local n64 = Td.new({ 2 }, { dtype = 'f64' })
        local n32 = Td.new({ 2 }, { dtype = 'f32' })
        check(n64.dtype ~= n32.dtype and n64.dtype == Ed.Float64,
            'dtype proof: Tensor.new f64 and f32 differ and f64 is Float64',
            tostring(n64.dtype) .. ' vs ' .. tostring(n32.dtype))
        local ne64 = Td.new({ 2 }, { dtype = Ed.Float64 })
        local ne32 = Td.new({ 2 }, { dtype = Ed.Float32 })
        check(ne64.dtype ~= ne32.dtype and ne64.dtype == Ed.Float64,
            'dtype proof: Tensor.new accepts the enum and keeps it',
            tostring(ne64.dtype) .. ' vs ' .. tostring(ne32.dtype))
        local c64 = (Td.new({ 2 })):to('f64')
        local c32 = (Td.new({ 2 })):to('f32')
        check(c64.dtype ~= c32.dtype and c64.dtype == Ed.Float64,
            'dtype proof: to() f64 and f32 differ and f64 is Float64',
            tostring(c64.dtype) .. ' vs ' .. tostring(c32.dtype))
        local ce64 = (Td.new({ 2 })):to(Ed.Float64)
        check(ce64.dtype == Ed.Float64, 'dtype proof: to() accepts the enum', tostring(ce64.dtype))
        local okBad, errBad = pcall(function() return SCd.zeros({ 2 }, nil, 'float128') end)
        check(not okBad, 'dtype proof: a dtype string is rejected, not defaulted', tostring(errBad):sub(1, 60))
        -- A dot call passes the dtype as self and leaves dtype nil: that used to report a nil dtype, so the
        -- guard must name the call shape instead.
        local okDot, errDot = pcall(function() return Td.new({ 2 }).to('f64') end)
        check(not okDot and tostring(errDot):find('colon', 1, true) ~= nil,
            'to(): a dot call names the call shape, not a nil dtype', tostring(errDot):sub(1, 100))
    end


    do
        -- 698: nll_loss's fused row select read the target with one target:get per row. It now reads the target
        -- once, so the pin is exact parity against the per-row loop (the __lewaTorchNLLLossPerRow switch) on 2-D,
        -- 3-D and a wide class axis, and the same refusal for a class index past the end.
        local SCn = require(script.Parent)
        local Fnn = SCn.NN.Functional
        local I64n = SCn.Enums.DType.Int64
        local function nllPair(rows, classes)
            local x = SCn.randn({ rows, classes })
            local tg = SCn.zeros({ rows }, nil, I64n)
            for r = 1, rows do tg:set_({ r }, ((r * 7) % classes) + 1) end
            _G.__lewaTorchNLLLossPerRow = nil
            local fast = Fnn.nll_loss(x, tg):item()
            _G.__lewaTorchNLLLossPerRow = true
            local slow = Fnn.nll_loss(x, tg):item()
            _G.__lewaTorchNLLLossPerRow = nil
            return fast, slow
        end
        local f1, s1 = nllPair(8, 5)
        check(f1 == s1, 'nll_loss: the flat-target pass and the per-row pass agree (8x5)', tostring(f1 - s1))
        local f2, s2 = nllPair(64, 10)
        check(f2 == s2, 'nll_loss: the flat-target pass and the per-row pass agree (64x10)', tostring(f2 - s2))
        local f3, s3 = nllPair(64, 1000)
        check(f3 == s3, 'nll_loss: a wide class axis keeps exact parity (64x1000)', tostring(f3 - s3))
        local x3 = SCn.randn({ 2, 4, 6 })
        local t3 = SCn.zeros({ 2, 4 }, nil, I64n)
        for i = 1, 2 do for j = 1, 4 do t3:set_({ i, j }, ((i + j) % 6) + 1) end end
        _G.__lewaTorchNLLLossPerRow = nil
        local fa = Fnn.nll_loss(x3, t3):item()
        _G.__lewaTorchNLLLossPerRow = true
        local sa = Fnn.nll_loss(x3, t3):item()
        _G.__lewaTorchNLLLossPerRow = nil
        check(fa == sa, 'nll_loss: the flat-target pass agrees on a [2,4,6] input', tostring(fa - sa))
        local bad = SCn.zeros({ 4, 5 })
        local bt = SCn.zeros({ 4 }, nil, I64n)
        for r = 1, 4 do bt:set_({ r }, 1) end
        bt:set_({ 2 }, 9)
        local okBadN, errBadN = pcall(function() return Fnn.nll_loss(bad, bt) end)
        check(not okBadN and tostring(errBadN):find('index 9 out of range', 1, true) ~= nil,
            'nll_loss: a class index past the end still refuses through gather', tostring(errBadN):sub(1, 80))
    end

    do
        -- 701/705: nll_loss backward writes selected slots through one span walk instead of per-row target:get/g:set_.
        -- Parity alone cannot tell the span path from the fallback, so each case also requires its counter to move.
        local SCb = require(script.Parent)
        local Fb = SCb.NN.Functional
        local I64b = SCb.Enums.DType.Int64
        local function nllBackward(rows, classes, threeD, tag)
            local x, tg
            if threeD then
                x = SCb.randn({ rows, 2, classes })
                tg = SCb.zeros({ rows, 2 }, nil, I64b)
                for i = 1, rows do
                    for j = 1, 2 do tg:set_({ i, j }, ((i + j) % classes) + 1) end
                end
            else
                x = SCb.randn({ rows, classes })
                tg = SCb.zeros({ rows }, nil, I64b)
                for r = 1, rows do tg:set_({ r }, ((r * 3) % classes) + 1) end
            end
            _G.__lewaTorchNLLLossPerRow = nil
            local before = rawget(_G, '__lewaTorchNLLSpanWrites') or 0
            local xf = x:clone(); xf.requires_grad = true
            local lf = Fb.nll_loss(xf, tg)
            lf:backward(SCb.ones(lf.shape))
            local spanWrites = (rawget(_G, '__lewaTorchNLLSpanWrites') or 0) - before
            local gf = xf.grad:clone()
            local vf = lf:item()
            _G.__lewaTorchNLLLossPerRow = true
            local xs = x:clone(); xs.requires_grad = true
            local ls = Fb.nll_loss(xs, tg)
            ls:backward(SCb.ones(ls.shape))
            local gs = xs.grad:clone()
            local vs = ls:item()
            _G.__lewaTorchNLLLossPerRow = nil
            local d = gf - gs
            local diff = (d * d):sum():item()
            check(vf == vs and diff == 0 and spanWrites > 0,
                '701: nll_loss backward span path matches per-row fallback and ran (' .. tag .. ')',
                tostring(vf - vs) .. '/' .. tostring(diff) .. '/' .. tostring(spanWrites))
        end
        nllBackward(8, 5, false, '8x5')
        nllBackward(64, 10, false, '64x10')
        nllBackward(32, 7, true, '[32,2,7]')
        _G.__lewaTorchNLLLossPerRow = nil
    end

    -- Task 174du: chunked direct GEMM writer parity and kill switch on an output past one 256 KB span.
    do
        local SCg = require(script.Parent)
        SCg.seed(17490)
        local M, N, K = 257, 256, 5
        local a = SCg.randn({ M, K })
        local b = SCg.randn({ K, N })
        local bBase = SCg.randn({ N, K })
        local aBase = SCg.randn({ K, M })
        local function maxAbs(x, y)
            local xt, yt = x:to_table(), y:to_table()
            local worst = 0
            for i = 1, #xt do
                local d = math.abs(xt[i] - yt[i])
                if d > worst then worst = d end
            end
            return worst
        end
        rawset(_G, '__lewaTorchGemmStats', nil)
        local outNN = a:matmul(b)
        local stNN = rawget(_G, '__lewaTorchGemmStats') or {}
        check((stNN.chunkRows or 0) >= 1 and (stNN.directRows or 0) >= 1,
            'gemm chunk writer: NN 257x5 @ 5x256 over two spans takes the chunk path',
            tostring(stNN.chunkRows) .. '/' .. tostring(stNN.directRows))
        rawset(_G, '__lewaTorchGemmStats', nil)
        local outNT = a:matmul(bBase:transpose(1, 2))
        local stNT = rawget(_G, '__lewaTorchGemmStats') or {}
        check((stNT.chunkRows or 0) >= 1, 'gemm chunk writer: NT 257x5 @ 5x256 over two spans takes the chunk path',
            tostring(stNT.chunkRows))
        rawset(_G, '__lewaTorchGemmStats', nil)
        local outTN = aBase:transpose(1, 2):matmul(b)
        local stTN = rawget(_G, '__lewaTorchGemmStats') or {}
        check((stTN.chunkRows or 0) >= 1, 'gemm chunk writer: TN 257x5 @ 5x256 over two spans takes the chunk path',
            tostring(stTN.chunkRows))
        rawset(_G, '__lewaTorchGemmChunkSlow', true)
        rawset(_G, '__lewaTorchGemmStats', nil)
        local slowNN = a:matmul(b)
        local slowNT = a:matmul(bBase:transpose(1, 2))
        local slowTN = aBase:transpose(1, 2):matmul(b)
        local stSlow = rawget(_G, '__lewaTorchGemmStats') or {}
        rawset(_G, '__lewaTorchGemmChunkSlow', nil)
        check((stSlow.chunkRows or 0) == 0 and (stSlow.tableRows or 0) >= 1,
            'gemm chunk writer: the kill switch falls back to the table path',
            tostring(stSlow.chunkRows) .. '/' .. tostring(stSlow.tableRows))
        local d = math.max(maxAbs(outNN, slowNN), maxAbs(outNT, slowNT), maxAbs(outTN, slowTN))
        check(d <= 1e-5, 'gemm chunk writer: NN/NT/TN outputs match the table path', string.format('%.3e', d))
    end

    -- Task 174ed/174ee: addmm on a multi-span output takes the chunk writer too; parity against the
    -- table path for a broadcast bias, a full self, alpha/beta, and a Linear forward + backward.
    do
        local SCa = require(script.Parent)
        SCa.seed(17491)
        local M, K, N = 257, 5, 256
        local a = SCa.randn({ M, K })
        local b = SCa.randn({ K, N })
        local bias = SCa.randn({ N })
        local rowSelf = bias:reshape({ 1, N }):expand({ M, N })
        local fullSelf = SCa.randn({ M, N })
        local function maxAbs2(x, y)
            local xt, yt = x:to_table(), y:to_table()
            local worst = 0
            for i = 1, #xt do
                local dd = math.abs(xt[i] - yt[i])
                if dd > worst then worst = dd end
            end
            return worst
        end
        local function pair(self, alpha, beta)
            rawset(_G, '__lewaTorchGemmStats', nil)
            rawset(_G, '__lewaTorchGemmChunkSlow', nil)
            local fast = self:addmm(a, b, alpha, beta)
            local st = rawget(_G, '__lewaTorchGemmStats') or {}
            rawset(_G, '__lewaTorchGemmChunkSlow', true)
            local slow = self:addmm(a, b, alpha, beta)
            rawset(_G, '__lewaTorchGemmChunkSlow', nil)
            return maxAbs2(fast, slow), fast.numel, (st.chunkRows or 0)
        end
        local dr, nr, cr = pair(rowSelf, 1, 1)
        check(dr == 0 and nr == M * N and cr >= 1, '174ed: addmm row-broadcast bias takes chunk path and matches table path', tostring(dr) .. '/' .. tostring(cr))
        local da, na, ca = pair(rowSelf, 0.5, 2)
        check(da == 0 and na == M * N and ca >= 1, '174ed: addmm alpha/beta takes chunk path and matches table path', tostring(da) .. '/' .. tostring(ca))
        local df, nf, cf = pair(fullSelf, 2, 0.25)
        check(df == 0 and nf == M * N and cf >= 1, '174ed: addmm full self takes chunk path and matches table path', tostring(df) .. '/' .. tostring(cf))
        local Linear = require(script.Parent.Modules.Linear)
        local lin = Linear.new(17, 4096, true)
        local x = SCa.randn({ 64, 17 })
        rawset(_G, '__lewaTorchGemmChunkSlow', nil)
        local lf = lin:forward(x)
        rawset(_G, '__lewaTorchGemmChunkSlow', true)
        local ls = lin:forward(x)
        rawset(_G, '__lewaTorchGemmChunkSlow', nil)
        check(lf.numel == 64 * 4096 and maxAbs2(lf, ls) == 0,
            '174ed: Linear forward over a 1 MB output matches the table path', tostring(lf.numel))
        local w = lin._parameters['weight']
        rawset(_G, '__lewaTorchGemmChunkSlow', nil)
        local gf = lin:forward(x):sum()
        gf:backward()
        local gfw = w.grad:clone()
        lin:zero_grad()
        rawset(_G, '__lewaTorchGemmChunkSlow', true)
        local gs = lin:forward(x):sum()
        gs:backward()
        local gsw = w.grad:clone()
        rawset(_G, '__lewaTorchGemmChunkSlow', nil)
        check(gfw.numel == 17 * 4096 and maxAbs2(gfw, gsw) == 0,
            '174ed: Linear backward through the addmm chunk path matches the table path', tostring(gfw.numel))
    end

    -- Task 174di: release_grad refuses a grad whose storage is shared with a view, frees a
    -- lone grad down to refcount 0, and the pool reuses that large buffer zero-filled.
    do
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        local w: TensorT = Tensor.new({ 2, 2 })
        check(w._storageHandle:GetRefCount() == 1, '174di: a fresh tensor owns one storage handle', tostring(w._storageHandle:GetRefCount()))
        local g = Tensor.new({ 2, 2 })
        g:fill_(3)
        w.grad = g
        local view = g:transpose(1, 2)
        local okRef, errRef = pcall(function() return w:release_grad() end)
        check(not okRef and tostring(errRef):find('still referenced', 1, true) ~= nil,
            '174di: release_grad refuses while a grad view shares its storage', tostring(errRef):sub(1, 100))
        check(w.grad == g and w.grad ~= nil, '174di: a refused release keeps the grad attached', '')
        view:destroy()
        local released = w:release_grad()
        check(released == true and w.grad == nil, '174di: release_grad frees a lone grad', tostring(released))
        local big: TensorT = Tensor.new({ 512, 512 })
        big:fill_(7)
        local oldStorage = big._storageHandle.storage
        big:destroy()
        local fresh: TensorT = Tensor.new({ 512, 512 })
        check(rawequal(fresh._storageHandle.storage, oldStorage) == true,
            '174di: a destroyed 1 MB tensor returns its storage to the pool for reuse', '')
        check(fresh:get({ 1, 1 }) == 0, '174di: a pooled buffer is zero-filled before reuse', tostring(fresh:get({ 1, 1 })))
        fresh:destroy()
        -- Task 174ed: the pool cutoff is 64 KB, so the sub-1 MB per-step buffers reuse too.
        local Allocator = require(script.Parent.Core.Storage.Allocator)
        local mid: TensorT = Tensor.new({ 400, 400 })
        mid:fill_(5)
        local midStorage = mid._storageHandle.storage
        mid:destroy()
        local midFresh: TensorT = Tensor.new({ 400, 400 })
        check(rawequal(midFresh._storageHandle.storage, midStorage) == true,
            '174ed: a 640 KB tensor returns its storage to the pool for reuse', '')
        check(midFresh:get({ 1, 1 }) == 0, '174ed: a pooled 640 KB buffer is zero-filled before reuse', tostring(midFresh:get({ 1, 1 })))
        midFresh:destroy()
        local before = Allocator.PoolStats().entries
        local tiny: TensorT = Tensor.new({ 64, 64 })
        tiny:destroy()
        local after = Allocator.PoolStats().entries
        check(after == before, '174ed: a 16 KB tensor below the 64 KB cutoff stays out of the pool', tostring(before) .. '->' .. tostring(after))
    end

    -- Tasks 174ee/174ef: deterministic graph release and steady parameter handles across steps.
    do
        local Te = require(script.Parent.Core.Tensor.Tensor)
        local Line = require(script.Parent.Modules.Linear)
        local Opt = require(script.Parent.NN.Optimizers)
        local xe: TensorT = Te.new({ 1 })
        xe:set_({ 1 }, 3)
        xe.requires_grad = true
        local ye = xe:mul(xe):sum()
        ye:backward()
        check(xe.grad ~= nil and math.abs(xe.grad:item() - 6) < 1e-5,
            '174ee: first backward still reaches the leaf', tostring(xe.grad and xe.grad:item()))
        check(ye._backward == nil and ye._children == nil,
            '174ee: graph release clears closures and child edges', tostring(ye._backward) .. '/' .. tostring(ye._children))
        local okSecond, errSecond = pcall(function() ye:backward() end)
        check(not okSecond and tostring(errSecond):find('freed', 1, true) ~= nil,
            '174ee: a second backward names the freed graph', tostring(errSecond))
        local zr: TensorT = Te.new({ 1 })
        zr:set_({ 1 }, 4)
        zr.requires_grad = true
        local yr = zr:mul(zr):sum()
        local okR1 = pcall(function() yr:backward({ retain_graph = true }) end)
        local okR2 = pcall(function() yr:backward({ retain_graph = true }) end)
        check(okR1 and okR2 and zr.grad ~= nil and math.abs(zr.grad:item() - 16) < 1e-5,
            '174ee: retain_graph allows repeated backward and accumulates',
            tostring(okR1) .. '/' .. tostring(okR2) .. '/' .. tostring(zr.grad and zr.grad:item()))
        local zl: TensorT = Te.new({ 1 })
        zl:set_({ 1 }, 2)
        zl.requires_grad = true
        local okL1 = pcall(function() zl:backward() end)
        local okL2 = pcall(function() zl:backward() end)
        check(okL1 and okL2 and zl.grad ~= nil and math.abs(zl.grad:item() - 2) < 1e-5,
            '174ee: repeated backward on a leaf still accumulates',
            tostring(okL1) .. '/' .. tostring(okL2) .. '/' .. tostring(zl.grad and zl.grad:item()))

        local li = Line.new(4, 3, true)
        local lw = li._parameters['weight']
        local lb = li._parameters['bias']
        local wrc0 = lw._storageHandle:GetRefCount()
        local brc0 = lb._storageHandle:GetRefCount()
        local inpt = Te.new({ 2, 4 })
        inpt.requires_grad = true
        for _ = 1, 3 do
            local loss = li:forward(inpt):sum()
            loss:backward()
            li:zero_grad()
        end
        check(lw.grad == nil and lw._storageHandle:GetRefCount() == wrc0,
            '174ef: weight handle stays at its initial refcount across steps',
            tostring(wrc0) .. ' -> ' .. tostring(lw._storageHandle:GetRefCount()))
        check(lb.grad == nil and lb._storageHandle:GetRefCount() == brc0,
            '174ef: bias handle stays at its initial refcount across steps',
            tostring(brc0) .. ' -> ' .. tostring(lb._storageHandle:GetRefCount()))

        local buf = Te.new({ 4, 3 })
        buf:fill_(5)
        lw.grad = buf
        li:zero_grad(true, false)
        check(lw.grad == buf and lw.grad:get({ 1, 1 }) == 0,
            '100: Module:zero_grad(true, false) zeroes in place', '')
        li:zero_grad()
        check(lw.grad == nil, '100: Module:zero_grad default drops the gradient', tostring(lw.grad))
        li:forward(inpt):sum():backward()
        local opt = Opt.SGD({ lw }, { lr = 0.1 })
        opt:zero_grad()
        check(lw.grad == nil, '100: Optimizer:zero_grad default drops the gradient', tostring(lw.grad))
        local buf2 = Te.new({ 4, 3 })
        buf2:fill_(5)
        lw.grad = buf2
        opt:zero_grad(false)
        check(lw.grad == buf2 and lw.grad:get({ 1, 1 }) == 0,
            '100: Optimizer:zero_grad(false) zeroes in place', '')

        -- Audit fix: a frozen weight's transpose temp must survive until backward and release after.
        local lf = Line.new(4, 3, true)
        local fw = lf._parameters['weight']
        local fb = lf._parameters['bias']
        fw.requires_grad = false
        local fwrc0 = fw._storageHandle:GetRefCount()
        local xf = Te.new({ 2, 4 }); xf:fill_(1); xf.requires_grad = true
        local okF = pcall(function() lf:forward(xf):sum():backward() end)
        local col0 = 0
        for r = 1, 3 do col0 += fw:get({ r, 1 }) end
        check(okF and xf.grad ~= nil and math.abs(xf.grad:get({ 1, 1 }) - col0) < 1e-4,
            '174ef: frozen-weight Linear backward runs with weight^T', tostring(okF) .. '/' .. tostring(xf.grad and xf.grad:get({ 1, 1 })))
        check(fb.grad ~= nil and fw._storageHandle:GetRefCount() == fwrc0,
            '174ef: frozen weight rc returns to initial after backward', tostring(fwrc0) .. '->' .. tostring(fw._storageHandle:GetRefCount()))

        -- Audit fix: create_graph backward keeps its temp operands for a second backward.
        local xm = Te.new({ 2, 2 }); xm:set_({ 1, 1 }, 1); xm:set_({ 1, 2 }, 2); xm:set_({ 2, 1 }, 3); xm:set_({ 2, 2 }, 4); xm.requires_grad = true
        local wm = Te.new({ 2, 2 }); wm:set_({ 1, 1 }, 1); wm:set_({ 1, 2 }, 2); wm:set_({ 2, 1 }, 3); wm:set_({ 2, 2 }, 4); wm.requires_grad = true
        local okM1 = pcall(function() xm:matmul(wm):sum():backward({ create_graph = true }) end)
        xm.grad = nil
        local okM2, errM2 = pcall(function() wm.grad:sum():backward() end)
        check(okM1 and okM2 and xm.grad ~= nil and math.abs(xm.grad:get({ 1, 1 }) - 2) < 1e-4,
            '174ee: create_graph matmul second backward', tostring(okM1) .. '/' .. tostring(okM2) .. ' ' .. tostring(errM2):sub(1, 70) .. '/' .. tostring(xm.grad and xm.grad:get({ 1, 1 })))
        local xa = Te.new({ 2, 2 }); xa:set_({ 1, 1 }, 1); xa:set_({ 1, 2 }, 2); xa:set_({ 2, 1 }, 3); xa:set_({ 2, 2 }, 4); xa.requires_grad = true
        local wa = Te.new({ 2, 2 }); wa:set_({ 1, 1 }, 1); wa:set_({ 1, 2 }, 2); wa:set_({ 2, 1 }, 3); wa:set_({ 2, 2 }, 4); wa.requires_grad = true
        local sa = Te.new({ 2, 2 }); sa:zero_()
        local okA1 = pcall(function() sa:addmm(xa, wa):sum():backward({ create_graph = true }) end)
        xa.grad = nil
        local okA2, errA2 = pcall(function() wa.grad:sum():backward() end)
        check(okA1 and okA2 and xa.grad ~= nil and math.abs(xa.grad:get({ 1, 1 }) - 2) < 1e-4,
            '174ee: create_graph addmm second backward', tostring(okA1) .. '/' .. tostring(okA2) .. ' ' .. tostring(errA2):sub(1, 70) .. '/' .. tostring(xa.grad and xa.grad:get({ 1, 1 })))

        -- Audit fix: default zero_grad detaches the reference without destroying held aliases.
        local pa = Te.new({ 2 }); pa:fill_(3); pa.requires_grad = true
        pa:sum():backward()
        local held = pa.grad
        local heldSum = held:sum():item()
        pa:zero_grad()
        check(pa.grad == nil and held:sum():item() == heldSum and held:get({ 1 }) == 1,
            '100: zero_grad keeps caller-held grad alias alive', tostring(pa.grad) .. '/' .. tostring(held:sum():item()))
        local p1 = Te.new({ 2 }); local p2 = Te.new({ 2 }); local shared = Te.new({ 2 }); shared:fill_(7)
        p1.grad = shared; p2.grad = shared
        p1:zero_grad()
        check(p1.grad == nil and p2.grad == shared and shared:get({ 1 }) == 7,
            '100: zero_grad keeps a shared grad alive', tostring(p2.grad and p2.grad:get({ 1 })))
    end

    -- Trained model zoo: preset configs, exact parameter counts, byte tokenizer,
    -- and the compact int8rows pack format (base64 chunks + FNV-1a u32 payload hash).
    do
        local Models = require(script.Parent).Models
        local Zoo = Models.Zoo
        local ByteTokenizer = Models.ByteTokenizer
        check(Zoo ~= nil and ByteTokenizer ~= nil, 'zoo: Models exports Zoo and ByteTokenizer', '')
        check(#Zoo.AllNames() == 30, 'zoo: 6 families x 5 sizes = 30 pack names', tostring(#Zoo.AllNames()))
        check(Zoo.PackName('nanogpt', '500K') == 'nanogpt-toy-500K', 'zoo: nanogpt pack name keeps the requested spelling', Zoo.PackName('nanogpt', '500K'))
        check(Zoo.PackName('cnn', '10M') == 'simplecnn-toy-10M', 'zoo: cnn aliases simplecnn', Zoo.PackName('cnn', '10M'))
        local expectNano = { ['500K'] = 462336, ['1M'] = 988416, ['3M'] = 2977240, ['5M'] = 5078768, ['10M'] = 9720320 }
        local expectBert = { ['500K'] = 462464, ['1M'] = 988608, ['3M'] = 2977520, ['5M'] = 5079136, ['10M'] = 9720832 }
        local expectLstm = { ['500K'] = 490912, ['1M'] = 990528, ['3M'] = 2957632, ['5M'] = 4918272, ['10M'] = 9752832 }
        local expectVit = { ['500K'] = 466602, ['1M'] = 943050, ['3M'] = 2800090, ['5M'] = 4962250, ['10M'] = 9699658 }
        local expectCnn = { ['500K'] = 503233, ['1M'] = 1005208, ['3M'] = 3033808, ['5M'] = 5052058, ['10M'] = 10102858 }
        local expectAe = { ['500K'] = 496373, ['1M'] = 997393, ['3M'] = 2967953, ['5M'] = 4930969, ['10M'] = 9982985 }
        local expect = { nanogpt = expectNano, bert = expectBert, lstmlm = expectLstm, vit = expectVit, simplecnn = expectCnn, convae = expectAe }
        local allOk = true
        for _, fam in ipairs({ 'nanogpt', 'bert', 'lstmlm', 'vit', 'simplecnn', 'convae' }) do
            for _, size in ipairs(Zoo.Sizes) do
                local cfg = Zoo.Get(fam, size)
                local got = Zoo.ParamCount(fam, cfg)
                if got ~= expect[fam][size] then allOk = false end
                if fam == 'nanogpt' or fam == 'bert' then
                    if cfg.n_embd % cfg.n_head ~= 0 then allOk = false end
                elseif fam == 'vit' then
                    if cfg.embed_dim % cfg.nhead ~= 0 or cfg.img_size % cfg.patch_size ~= 0 then allOk = false end
                end
            end
        end
        check(allOk, 'zoo: every preset matches its exact parameter count and shape rule', '')
        -- Formula vs constructors: the convae and tiny constructs are cheap.
        local ConvAE = require(script.Parent.Models.Vision.ConvAutoencoder)
        local a = ConvAE.new(1, 4, 2, 2)
        local ac = 0
        for _, p in ipairs(a:parameters()) do ac += p.numel end
        check(ac == Zoo.ParamCount('convae', { in_chans = 1, img_size = 4, width1 = 2, width2 = 2 }),
            'zoo: convae ParamCount matches the real constructor', tostring(ac))
        -- Byte tokenizer round trip.
        local enc = ByteTokenizer.Encode('Hi!')
        check(enc.shape[1] == 1 and enc.shape[2] == 3 and enc:get({ 1, 1 }) == 73,
            'byte tokenizer: bytes map to 1-based ids', tostring(enc:get({ 1, 1 })))
        check(ByteTokenizer.Decode(enc) == 'Hi!', 'byte tokenizer: decode round-trips', ByteTokenizer.Decode(enc))
        -- int8rows pack round trip on a tiny real model.
        local P = Models.Pretrained
        local base = ConvAE.new(1, 4, 2, 2)
        local sd = base:state_dict()
        local names: { { name: string, tensor: TensorT } } = {}
        local seenT: { [TensorT]: boolean } = {}
        for k, t in pairs(sd) do
            if not seenT[t] then
                seenT[t] = true
                table.insert(names, { name = k, tensor = t })
            end
        end
        table.sort(names, function(x, y) return x.name < y.name end)
        local bytes: { number } = {}
        local function putF32(v)
            local b = buffer.create(4)
            buffer.writef32(b, 0, v)
            for i = 0, 3 do table.insert(bytes, buffer.readu8(b, i)) end
        end
        local function putI8(v)
            table.insert(bytes, if v < 0 then v + 256 else v)
        end
        local tensors: { { name: string, shape: { number } } } = {}
        local scalesByTensor: { [string]: { number } } = {}
        for _, item in ipairs(names) do
            local t = item.tensor
            local sh: { number } = {}
            for i = 1, #t.shape do sh[i] = t.shape[i] end
            table.insert(tensors, { name = item.name, shape = sh })
            local flat = t:reshape({ t.numel }):to_table()
            local rows = if #sh <= 1 then 1 else sh[1]
            local rowLen = t.numel // rows
            local sc: { number } = {}
            for r = 0, rows - 1 do
                local m = 0
                for j = 1, rowLen do
                    local v = math.abs(flat[r * rowLen + j])
                    if v > m then m = v end
                end
                local s = m / 127
                sc[r + 1] = s
                putF32(s)
            end
            scalesByTensor[item.name] = sc
            for r = 0, rows - 1 do
                local s = sc[r + 1]
                for j = 1, rowLen do
                    local q = if s == 0 then 0 else math.floor(flat[r * rowLen + j] / s + 0.5)
                    if q < -127 then q = -127 elseif q > 127 then q = 127 end
                    putI8(q)
                end
            end
        end
        local function b64Chars(data: { number }, from: number, to: number): string
            local alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
            local out: { string } = {}
            for i = from, to, 3 do
                local b0 = data[i] or 0
                local b1 = data[i + 1] or 0
                local b2 = data[i + 2] or 0
                local v = b0 * 65536 + b1 * 256 + b2
                out[#out + 1] = alpha:sub((v // 262144) % 64 + 1, (v // 262144) % 64 + 1)
                out[#out + 1] = alpha:sub((v // 4096) % 64 + 1, (v // 4096) % 64 + 1)
                out[#out + 1] = alpha:sub((v // 64) % 64 + 1, (v // 64) % 64 + 1)
                out[#out + 1] = alpha:sub(v % 64 + 1, v % 64 + 1)
            end
            return table.concat(out)
        end
        local totalBytes = #bytes
        local pad = (3 - (totalBytes % 3)) % 3
        for _ = 1, pad do table.insert(bytes, 0) end
        local full = b64Chars(bytes, 1, #bytes)
        if pad > 0 then full = full:sub(1, #full - pad) .. string.rep('=', pad) end
        local cut = math.max(4, (math.floor(#full / 8) * 4))
        local chunks = { full:sub(1, cut), full:sub(cut + 1) }
        local h = 2166136261
        local function step(v: number)
            h = bit32.bxor(h, v)
            local lo = h % 65536
            local hi = (h - lo) / 65536
            h = (((lo * 16777619) % 4294967296) + (((hi * 16777619) % 65536) * 65536)) % 4294967296
        end
        local nWords = totalBytes // 4
        for w = 0, nWords - 1 do
            local b0 = bytes[w * 4 + 1]
            local b1 = bytes[w * 4 + 2]
            local b2 = bytes[w * 4 + 3]
            local b3 = bytes[w * 4 + 4]
            step(b0 + b1 * 256 + b2 * 65536 + b3 * 16777216)
        end
        for i = nWords * 4 + 1, totalBytes do step(bytes[i]) end
        local spec = {
            kind = 'convae', config = { in_chans = 1, img_size = 4, width1 = 2, width2 = 2 },
            quant = 'int8rows', hash = string.format('fnv1a32:%08x', h),
            tensors = tensors, chunks = chunks,
        }
        P.Register('mini-q', spec)
        local loaded = P.Load('mini-q')
        local lsd = loaded:state_dict()
        local maxErr = 0
        for _, item in ipairs(names) do
            local got = lsd[item.name]
            local want = item.tensor
            local gv = got:reshape({ got.numel }):to_table()
            local wv = want:reshape({ want.numel }):to_table()
            local sc = scalesByTensor[item.name]
            local rowLen = want.numel // #sc
            for i = 1, want.numel do
                local s = sc[math.floor((i - 1) / rowLen) + 1]
                local d = math.abs(gv[i] - wv[i])
                if d > s * 0.51 + 1e-6 and d > maxErr then maxErr = d end
            end
        end
        check(maxErr == 0, 'pretrained int8rows: loaded weights match the source within quantization error', tostring(maxErr))
        local bad = { kind = spec.kind, config = spec.config, quant = spec.quant, tensors = spec.tensors, chunks = spec.chunks, hash = 'fnv1a:00000000' }
        P.Register('mini-q-bad', bad)
        check(not pcall(function() return P.Load('mini-q-bad') end), 'pretrained int8rows: a tampered payload hash is refused', '')
        P.Unregister('mini-q')
        P.Unregister('mini-q-bad')
    end

    -- Task 174ep: prelu accepts broadcast weights and ctc_loss accepts length vectors and 1-D targets.
    do
        local S = require(script.Parent)
        local A = S.NN.Activations
        local L = S.NN.Losses
        local function vals(t: TensorT): { number } return t:to_table() end
        local pv = vals(A.prelu(S.tensor({ -2, -1, 0, 1, 2 }), S.tensor({ 0.25 })))
        check(#pv == 5 and math.abs(pv[1] + 0.5) < 1e-6 and math.abs(pv[2] + 0.25) < 1e-6 and pv[3] == 0 and pv[4] == 1 and pv[5] == 2,
            'prelu broadcasts a one-element weight', table.concat(pv, ','))
        local p2 = vals(A.prelu(S.tensor({ { -2, -1 }, { 1, 2 } }), S.tensor({ 0.25, 0.5 })))
        check(#p2 == 4 and math.abs(p2[1] + 0.5) < 1e-6 and math.abs(p2[2] + 0.5) < 1e-6 and p2[3] == 1 and p2[4] == 2,
            'prelu broadcasts a per-column weight', table.concat(p2, ','))
        local p3 = vals(A.prelu(S.tensor({ { { -2, 1 }, { 1, -2 } } }), S.tensor({ 0.25, 0.5 })))
        check(#p3 == 4 and math.abs(p3[1] + 0.5) < 1e-6 and p3[2] == 1 and p3[3] == 1 and math.abs(p3[4] + 1) < 1e-6,
            'prelu applies a 1-D weight on the channel dim of a 3-D input', table.concat(p3, ','))
        local px = S.tensor({ -2, -1, 1, 2 }, nil, true)
        local pw = S.tensor({ 0.25 }, nil, true)
        A.prelu(px, pw):sum():backward()
        local gx, gw = vals(px.grad), vals(pw.grad)
        check(gx[1] == 0.25 and gx[2] == 0.25 and gx[3] == 1 and gx[4] == 1, 'prelu broadcast grad reaches input', table.concat(gx, ','))
        check(#gw == 1 and math.abs(gw[1] + 3) < 1e-6, 'prelu broadcast grad sums into the weight', table.concat(gw, ','))
        local lpT = { { { -0.1, -2.4 } }, { { -2.4, -0.1 } } }
        local tg = S.tensor({ { 2 } })
        local base = L.ctc_loss(S.tensor(lpT), tg, S.tensor({ 2 }), S.tensor({ 1 }), 1, 'none'):to_table()
        local col = L.ctc_loss(S.tensor(lpT), tg, S.tensor({ { 2 } }), S.tensor({ { 1 } }), 1, 'none'):to_table()
        check(math.abs(col[1] - base[1]) < 1e-7, 'ctc_loss accepts [N,1] length vectors', tostring(col[1]) .. ' vs ' .. tostring(base[1]))
        local oneD = L.ctc_loss(S.tensor(lpT), S.tensor({ 2 }), S.tensor({ 2 }), S.tensor({ 1 }), 1, 'none'):to_table()
        check(math.abs(oneD[1] - base[1]) < 1e-7, 'ctc_loss accepts 1-D targets for one sequence', tostring(oneD[1]))
        local lp2 = S.tensor({ { { -0.1, -2.4 }, { -0.1, -2.4 } }, { { -2.4, -0.1 }, { -2.4, -0.1 } } })
        local twoD = L.ctc_loss(lp2, S.tensor({ { 2 }, { 2 } }), S.tensor({ 2, 2 }), S.tensor({ 1, 1 }), 1, 'none'):to_table()
        local concat = L.ctc_loss(lp2, S.tensor({ 2, 2 }), S.tensor({ 2, 2 }), S.tensor({ 1, 1 }), 1, 'none'):to_table()
        check(#twoD == 2 and math.abs(twoD[1] - twoD[2]) < 1e-7 and math.abs(concat[1] - twoD[1]) < 1e-7 and math.abs(concat[2] - twoD[2]) < 1e-7,
            'ctc_loss splits 1-D concatenated targets by target_lengths', table.concat(concat, ','))
        local okBind, errBind = pcall(function()
            local bad = S.tensor({ { { 0.1, 0.9, 0.0, 0.0 }, { 0.1, 0.1, 0.8, 0.0 }, { 0.1, 0.1, 0.1, 0.7 } } })
            return L.ctc_loss(bad, S.tensor({ { 2, 3, 4 } }), S.tensor({ 3 }), S.tensor({ 1, 3, 1 }))
        end)
        local msg = tostring(errBind)
        check(not okBind and string.find(msg, 'input_lengths must have 3 value', 1, true) ~= nil and string.find(msg, '[T,N,C]', 1, true) ~= nil,
            'ctc_loss names the batch-size mismatch and the [T,N,C] order', msg:sub(1, 120))
        local okRange, errRange = pcall(function()
            return L.ctc_loss(S.tensor({ { { -0.1, -0.9 } }, { { -0.9, -0.1 } } }), S.tensor({ { 2 } }), S.tensor({ 5 }), S.tensor({ 1 }))
        end)
        check(not okRange and string.find(tostring(errRange), 'input_lengths[1] must be an integer in 1..2', 1, true) ~= nil,
            'ctc_loss refuses an out-of-range input length', tostring(errRange):sub(1, 120))
        local okRed, errRed = pcall(function()
            return L.ctc_loss(S.tensor(lpT), tg, S.tensor({ 2 }), S.tensor({ 1 }), 1, 'bogus')
        end)
        check(not okRed and string.find(tostring(errRed), "reduction must be 'none', 'sum', or 'mean'", 1, true) ~= nil,
            'ctc_loss refuses an unknown reduction', tostring(errRed):sub(1, 120))
    end

    -- 174fb: custom kernels return their forward output tables as tensors.
    do
        local S = require(script.Parent)
        local function near(a, b, tol) return math.abs(a - b) <= (tol or 1e-5) end
        local function sig(v) return 1 / (1 + math.exp(-v)) end
        local function sw(v) return v * sig(v) end
        local swish = registerCached(S, "custom_swish", {
            name = "custom_swish", inputs = 1, outputs = 1,
            forward = function(ctx)
                local x, out = ctx.input(1), ctx.output(1)
                for i = ctx.start, ctx.finish - 1 do
                    local v = x[i]
                    out[i] = v / (1 + math.exp(-v))
                end
                return out
            end,
            backward = function(ctx)
                local x, g, out = ctx.input(1), ctx.input(2), ctx.output(1)
                for i = ctx.start, ctx.finish - 1 do
                    local v = x[i]
                    local s = 1 / (1 + math.exp(-v))
                    out[i] = g[i] * (s + v * s * (1 - s))
                end
                return out
            end,
        })
        local x = S.tensor({ -1, 0, 2 }, nil, true)
        local y = swish(x)
        local yv = y:to_table()
        check(#yv == 3 and near(yv[1], sw(-1)) and yv[2] == 0 and near(yv[3], sw(2)),
            'custom kernel forward runs the number loop', table.concat(yv, ','))
        y:sum():backward()
        local gv = x.grad:to_table()
        local okg = true
        for i, v in ipairs({ -1, 0, 2 }) do
            local s = sig(v)
            okg = okg and near(gv[i], s + v * s * (1 - s), 1e-4)
        end
        check(okg, 'custom backward fills x.grad', table.concat(gv, ','))
        local tv = swish(S.tensor({ { 1, 2 }, { 3, 4 } }):t()):to_table()
        check(#tv == 4 and near(tv[1], sw(1)) and near(tv[2], sw(3)) and near(tv[3], sw(2)) and near(tv[4], sw(4)),
            'strided input reads in logical order', table.concat(tv, ','))
        local total = registerCached(S, "custom_total", {
            name = "custom_total", inputs = 1, shape = function() return { 1 } end, params = { k = 2 },
            forward = function(ctx)
                local x, out = ctx.input(1), ctx.output(1)
                local n = ctx.inputShapes[1][1]
                local acc = 0
                for i = 0, n - 1 do acc += x[i] * ctx.params.k end
                out[0] = acc
                return out
            end,
        })
        local xs = S.tensor({ 1, 2, 3 }, nil, true)
        local ts = total(xs)
        check(#ts.shape == 1 and ts.shape[1] == 1 and near(ts:item(), 12) and not ts.requires_grad,
            'shape/params/no-backward make no grad edge', tostring(ts:item()))
        check(near(total(xs, { k = 10 }):item(), 60), 'call params override defaults', '')
        local noG = S.with_no_grad(function() return swish(xs) end)
        check(not noG.requires_grad, 'with_no_grad skips the edge', '')
        local function has(e, s) return string.find(tostring(e), s, 1, true) ~= nil end
        local okColl, errColl = pcall(S.RegisterKernel, { name = "sin", inputs = 1, forward = function() return {} end })
        check(not okColl and has(errColl, "already a built-in"), 'RegisterKernel refuses a built-in name', tostring(errColl):sub(1, 80))
        local okBadD, errBadD = pcall(function() return S.RegisterKernel({ name = "badD", inputs = 1, dtype = "bogus", forward = function() return {} end }) end)
        check(not okBadD and has(errBadD, "RegisterKernel badD: unknown dtype 'bogus'") and has(errBadD, "VerificationExtra4"), 'RegisterKernel bad dtype names caller line', tostring(errBadD):sub(1, 100))
        local okArg = pcall(function() return (swish :: () -> TensorT)() end)
        local okZero, errZero = pcall(S.RegisterKernel, { name = "c0", inputs = 1, outputs = 0, forward = function() return {} end })
        check(not okZero and has(errZero, "positive integer"), 'registers reject bad outputs', tostring(errZero):sub(1, 80))
        local bad = registerCached(S, "custom_bad", { name = "custom_bad", inputs = 1, forward = function(ctx) return ctx.output(1) end })
        local okMiss, errMiss = pcall(function() return bad(S.tensor({ 1 })) end)
        check(not okArg and not okMiss and has(errMiss, "did not write output index 0"), 'checks arg count and unwritten output', tostring(errMiss):sub(1, 100))
        local short = registerCached(S, "cs", { name = "cs", inputs = 1, outputs = 2, forward = function(ctx) return ctx.output(1) end })
        local okShort, errShort = pcall(function() return short(S.tensor({ 1 })) end)
        local extra = registerCached(S, "ce", { name = "ce", inputs = 1, outputs = 2, forward = function(ctx) return ctx.output(1), ctx.output(1), ctx.output(1) end })
        local okExtra, errExtra = pcall(function() return extra(S.tensor({ 1 })) end)
        local nt = registerCached(S, "cn", { name = "cn", inputs = 1, forward = function() return (5 :: KernelTable) end })
        local okTbl, errTbl = pcall(function() return nt(S.tensor({ 1 })) end)
        check(not okShort and has(errShort, "forward must return 2 output table(s), got 1")
            and not okExtra and has(errExtra, "set outputs = 3") and not okTbl and has(errTbl, "must be a number table"),
            'forward returns one table per output', tostring(errShort):sub(1, 80))
        local bw1 = registerCached(S, "bw1", { name = "bw1", inputs = 2, forward = function(c) local o=c.output(1); o[0]=1; return o end, backward = function(c) return c.output(1) end })
        local okB1, errB1 = pcall(function() bw1(S.tensor({1},nil,true), S.tensor({1},nil,true)):sum():backward() end)
        local bw2 = registerCached(S, "bw2", { name = "bw2", inputs = 1, forward = function(c) local o=c.output(1); o[0]=1; return o end, backward = function() return (5 :: KernelTable) end })
        local okB2, errB2 = pcall(function() bw2(S.tensor({1},nil,true)):sum():backward() end)
        check(not okB1 and has(errB1, "backward must return 2 gradient table(s), got 1") and not okB2 and has(errB2, "backward gradient 1 must be a number table"), 'backward returns gradient tables', '')
        local am = registerCached(S, "custom_am", { name = "custom_am", inputs = 2, outputs = 2,
            forward = function(c)
                local x,y,a,b=c.input(1),c.input(2),c.output(1),c.output(2)
                for i=c.start,c.finish-1 do a[i]=x[i]+y[i]; b[i]=x[i]*y[i] end
                return a, b
            end,
            backward = function(c)
                local x,y,g,k=c.input(1),c.input(2),c.input(3),c.outputIndex
                local u,v=c.output(1),c.output(2)
                for i=c.start,c.finish-1 do
                    if k==1 then u[i]=g[i]; v[i]=g[i]
                    else u[i]=g[i]*y[i]; v[i]=g[i]*x[i] end
                end
                return u, v
            end })
        local ax,ay=S.tensor({1,2},nil,true),S.tensor({3,4},nil,true)
        local o1,o2=am(ax,ay)
        check(o1:to_table()[2]==6 and o2:to_table()[2]==8, 'multi returns unpacked outputs', '')
        o1:sum():add(o2:sum():mul(2)):backward()
        local gx,gy=ax.grad:to_table(),ay.grad:to_table()
        check(near(gx[1],7) and near(gx[2],9) and near(gy[1],3) and near(gy[2],5), 'multi bwd fills inputs', '')
        local ng1,ng2 = S.with_no_grad(function() return am(ax,ay) end)
        check(not ng1.requires_grad and not ng2.requires_grad, 'no_grad multi ok', '')
        local cachedAgain = registerCached(S, "custom_swish", { name = "custom_swish", inputs = 1, forward = function(c) local o=c.output(1); o[0]=1; return o end })
        check(cachedAgain == swish, '331a: custom kernel handles are cached for a second Run', '')
    end

    local function near(a, b, tol) return math.abs(a - b) <= (tol or 1e-5) end
    -- Sweep regression: f32 broadcast must not treat a [B,1] column as a shared N-vector.
    do
        local S = require(script.Parent)
        local xb = S.tensor({ 1.5, 1.5, 1.5, 1.5 }, { 2, 2 }, nil, F32); xb.requires_grad = true
        local ab = S.tensor({ 1.2, 1.6 }, { 2, 1 }, nil, F32); ab.requires_grad = true
        local bb = S.tensor({ 1.4, 1.8 }, { 1, 2 }, nil, F32); bb.requires_grad = true
        local wb = S.tensor({ 1, 2, 3, 4 }, { 2, 2 }, nil, F32)
        local yb = xb:mul(ab):mul(bb)
        check(near(yb:get({ 1, 1 }), 2.52) and near(yb:get({ 1, 2 }), 3.24) and near(yb:get({ 2, 1 }), 3.36) and near(yb:get({ 2, 2 }), 4.32),
            'f32 broadcast forward column/trailing', '')
        yb:mul(wb):sum():backward()
        check(near(xb.grad:get({ 1, 1 }), 1.68) and near(xb.grad:get({ 1, 2 }), 4.32) and near(xb.grad:get({ 2, 1 }), 6.72) and near(xb.grad:get({ 2, 2 }), 11.52),
            'f32 broadcast backward', '')
        check(near(ab.grad:get({ 1, 1 }), 7.5) and near(ab.grad:get({ 2, 1 }), 17.1) and near(bb.grad:get({ 1, 1 }), 9) and near(bb.grad:get({ 1, 2 }), 13.2),
            'f32 broadcast rhs grads', '')
    end

    -- Sweep regression: cumprod backward is per line along dim and stays correct at zero.
    do
        local S = require(script.Parent)
        local xc = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, nil, F64); xc.requires_grad = true
        xc:cumprod(2):sum():backward()
        check(near(xc.grad:get({ 1, 1 }), 9) and near(xc.grad:get({ 1, 2 }), 4) and near(xc.grad:get({ 1, 3 }), 2)
            and near(xc.grad:get({ 2, 1 }), 36) and near(xc.grad:get({ 2, 2 }), 28) and near(xc.grad:get({ 2, 3 }), 20),
            'cumprod backward per line along dim', '')
        local xz = S.tensor({ 2, 0, 3 }, { 3 }, nil, F64); xz.requires_grad = true
        xz:cumprod(1):sum():backward()
        check(near(xz.grad:get({ 1 }), 1) and near(xz.grad:get({ 2 }), 8) and near(xz.grad:get({ 3 }), 0),
            'cumprod backward handles a zero element', '')
    end

    -- Sweep regression: std of a singleton/constant slice is 0 and must not give NaN grads.
    do
        local S = require(script.Parent)
        local xs = S.tensor({ 1, 2, 3 }, { 1, 3 }, nil, F64); xs.requires_grad = true
        xs:std(1):sum():backward()
        check(near(xs.grad:get({ 1, 1 }), 0) and near(xs.grad:get({ 1, 2 }), 0) and near(xs.grad:get({ 1, 3 }), 0),
            'std singleton gradient is zero, not NaN', '')
    end

    -- Sweep regression: 1D Linear and out_features=1 bias addmm.
    do
        local S = require(script.Parent)
        local Lin = require(script.Parent.Modules.Linear)
        local y1 = Lin.new(2, 3, true):forward(S.tensor({ 0.5, -0.25 }, { 2 }, nil, F32))
        check(y1.numel == 3 and y1.shape[1] == 3, '1D Linear forward', '')
        local y2 = Lin.new(2, 1, true):forward(S.tensor({ 0.5, -0.25, 0.3, 0.4 }, { 2, 2 }, nil, F32))
        check(y2.numel == 2 and y2.shape[2] == 1, 'Linear out_features=1 bias forward', tostring(y2.shape[1]) .. 'x' .. tostring(y2.shape[2]))
        local xt = S.tensor({ 0.5, -0.2, 0.3, 0.7 }, { 2, 2 }, nil, F32):t()
        local im = S.tensor({ 1, 0, 0, 1 }, { 2, 2 }, nil, F32)
        local ya = xt:addmm(im, im)
        check(near(ya:get({ 1, 2 }), 0.3, 1e-4) and near(ya:get({ 2, 1 }), -0.2, 1e-4), 'addmm transpose self', '')
    end

    -- Task 104: PyTorch-style t[i] (1-based) selects the dim-1 slice as a view; 1D gives a 0D scalar.
    -- round(ndigits, mode) supports six tie rules and defaults to half-to-even (banker's).
    do
        local S = require(script.Parent)
        local T = require(script.Parent.Core.Tensor.Tensor)
        local RM = S.Enums.RoundMode
        local v = S.tensor({ 10, 20, 30 })
        local v1 = v[1]
        check(T.is_tensor(v1) and #v1.shape == 0 and v1.numel == 1 and v1:item() == 10,
            't[1] on a 1D tensor is a 0D scalar tensor', tostring(#v1.shape) .. 'd item=' .. tostring(v1:item()))
        check(v[3]:item() == 30, 't[3] selects the third element (1-based)', tostring(v[3]:item()))
        local negV = S.tensor({ 10, 20, 30 })
        local negLast = negV[-1]
        check(T.is_tensor(negLast) and #negLast.shape == 0 and negLast.numel == 1 and negLast:item() == 30,
            't[-1] on a 1D tensor is a 0D scalar view of the last element', tostring(negLast:item()))
        check(negV[-3]:item() == 10 and negV[-2]:item() == 20,
            'negative indices count back from the end (t[-shape[1]] is the first element)', '')
        negLast:fill_(88)
        check(negV:get({ 3 }) == 88 and negV:get({ 1 }) == 10,
            'modifying t[-1] modifies the last source element', '')
        local okNegO, errNegO = pcall(function() return negV[-4] end)
        check(not okNegO and tostring(errNegO):find('out of range', 1, true) ~= nil,
            't[-shape[1]-1] on a 3-element tensor raises', tostring(errNegO))
        local okNegF, errNegF = pcall(function() return negV[-1.5] end)
        check(not okNegF and tostring(errNegF):find('out of range', 1, true) ~= nil,
            'a negative fractional index raises', tostring(errNegF))
        local emptyT = T.new({ 0 })
        local okEmpty, errEmpty = pcall(function() return emptyT[1] end)
        check(not okEmpty and tostring(errEmpty):find('size is 0', 1, true) ~= nil,
            'indexing an empty dim 1 raises a clear size-0 error', tostring(errEmpty))
        local okEmptyNeg, errEmptyNeg = pcall(function() return emptyT[-1] end)
        check(not okEmptyNeg and tostring(errEmptyNeg):find('size is 0', 1, true) ~= nil,
            'negative indexing an empty dim 1 raises a clear size-0 error', tostring(errEmptyNeg))
        v[2] = 99
        check(v:to_table()[2] == 99 and v:get({ 2 }) == 99, 't[i] = v writes the 1D element', '')
        v1:fill_(77)
        check(v:to_table()[1] == 77, 'modifying t[1] modifies the source tensor (view)', '')
        local ok0, err0 = pcall(function() return v[0] end)
        check(not ok0 and tostring(err0):find('out of range', 1, true) ~= nil, 't[0] raises (Luau indexing is 1-based)', tostring(err0))
        local okB, errB = pcall(function() return v[4] end)
        check(not okB and tostring(errB):find('out of range', 1, true) ~= nil, 't[4] on a 3-element tensor raises', tostring(errB))
        local okF, errF = pcall(function() return v[1.5] end)
        check(not okF and tostring(errF):find('out of range', 1, true) ~= nil, 'a fractional index raises', tostring(errF))

        local m = S.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
        local r1, r2 = m[1], m[2]
        check(#r1.shape == 1 and r1.shape[1] == 3 and r1:to_table()[1] == 1 and r1:to_table()[3] == 3,
            't[1] on a 2D tensor returns the first row as a 1D view', tostring(r1.shape[1]))
        check(r2:to_table()[1] == 4 and r2:to_table()[3] == 6, 't[2] returns the second row', '')
        local negRow = m[-1]
        check(#negRow.shape == 1 and negRow.shape[1] == 3 and negRow:to_table()[1] == 4 and negRow:to_table()[3] == 6,
            't[-1] on a 2D tensor returns the last row as a 1D view', '')
        check(negRow[-1]:item() == 6, 'chained t[-1][-1] gives the last scalar', tostring(negRow[-1]:item()))
        check(#r1[2].shape == 0 and r1[2]:item() == 2, 'chained t[1][2] gives the scalar at (1,2)', tostring(r1[2]:item()))
        m[2]:fill_(9)
        check(m:get({ 2, 1 }) == 9 and m:get({ 2, 2 }) == 9 and m:get({ 2, 3 }) == 9 and m:get({ 1, 1 }) == 1,
            'filling the t[2] view fills the whole second row', '')
        m[1]:copy_(S.tensor({ 7, 8, 9 }))
        check(m:get({ 1, 1 }) == 7 and m:get({ 1, 2 }) == 8 and m:get({ 1, 3 }) == 9,
            'copying into the t[1] view replaces that row', '')
        local fm = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        fm[3] = 7
        check(fm:get({ 1, 3 }) == 7 and fm:get({ 2, 1 }) == 4,
            't[i] = scalar keeps the 1-based flat row-major write (task 86)', '')
        local negFlat = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        negFlat[-1] = 7
        check(negFlat:get({ 2, 3 }) == 7 and negFlat:get({ 1, 1 }) == 1,
            't[-1] = scalar writes the last flat element (task 86)', '')
        local okNegFlat, errNegFlat = pcall(function() negFlat[-7] = 1 end)
        check(not okNegFlat and tostring(errNegFlat):find('flat index', 1, true) ~= nil,
            't[-numel-1] = 1 raises with a flat index error', tostring(errNegFlat))

        local data3 = {}
        for i = 1, 24 do data3[i] = i end
        local a3 = S.tensor(data3, { 2, 3, 4 })
        local b1, b2 = a3[1], a3[2]
        check(#b1.shape == 2 and b1.shape[1] == 3 and b1.shape[2] == 4 and b1:to_table()[1] == 1 and b1:to_table()[12] == 12,
            't[1] on a 3D tensor drops dim 1', '')
        check(b2:to_table()[1] == 13 and b2:to_table()[12] == 24, 't[2] on a 3D tensor selects the second batch item', '')
        local negBatch = a3[-1]
        check(#negBatch.shape == 2 and negBatch.shape[1] == 3 and negBatch.shape[2] == 4
                and negBatch:to_table()[1] == 13 and negBatch:to_table()[12] == 24,
            't[-1] on a 3D tensor selects the last batch item', '')
        b2:set_({ 2, 3 }, 99)
        check(a3:get({ 2, 2, 3 }) == 99, 'a 3D slice view shares storage with the source', '')
        local okA, errA = pcall(function() return m[3] end)
        check(not okA and tostring(errA):find('out of range', 1, true) ~= nil, 't[3] on a 2-row tensor raises', tostring(errA))
        local okANeg, errANeg = pcall(function() return m[-3] end)
        check(not okANeg and tostring(errANeg):find('out of range', 1, true) ~= nil,
            't[-shape[1]-1] on a 2-row tensor raises', tostring(errANeg))
        local okAs, errAs = pcall(function() fm[7] = 1 end)
        check(not okAs and tostring(errAs):find('flat index', 1, true) ~= nil, 't[7] = 1 on a 6-element tensor raises', tostring(errAs))
        m[{ 1, 2 }] = 5
        check(m:get({ 1, 1 }) == 5 and m:get({ 1, 3 }) == 5 and m:get({ 2, 1 }) == 5 and m:get({ 2, 3 }) == 5,
            'm[{1,2}] = 5 writes rows 1 through 2', '')
        local s0 = T.new({})
        s0:fill_(7)
        local ok0d, err0d = pcall(function() return s0[1] end)
        check(not ok0d and tostring(err0d):find('0-dim', 1, true) ~= nil, 'indexing a 0D tensor raises', tostring(err0d))
        local ok0dNeg, err0dNeg = pcall(function() return s0[-1] end)
        check(not ok0dNeg and tostring(err0dNeg):find('0-dim', 1, true) ~= nil,
            'negative indexing a 0D tensor raises', tostring(err0dNeg))

        local xr = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, nil, F64)
        xr.requires_grad = true
        xr[2]:sum():backward()
        local xg = xr.grad:to_table()
        check(xg[1] == 0 and xg[2] == 0 and xg[3] == 0 and xg[4] == 1 and xg[5] == 1 and xg[6] == 1,
            'backward through t[2] puts ones in that row and zeros elsewhere', '')
        local negX = S.tensor({ 10, 20, 30 }, { 3 }, nil, F64)
        negX.requires_grad = true
        negX[-1]:mul(2):backward()
        local negXg = negX.grad:to_table()
        check(negXg[1] == 0 and negXg[2] == 0 and negXg[3] == 2,
            'backward through t[-1] scatters into the last element', '')

        local function eq(a, b)
            if #a ~= #b then return false end
            for i = 1, #a do if a[i] ~= b[i] then return false end end
            return true
        end
        local ties = S.tensor({ 2.5, 3.5, -2.5, -3.5 })
        check(eq(ties:round():to_table(), { 2, 4, -2, -4 }), "round defaults to banker's (half to even)", '')
        local cases = {
            { RM.HalfUp, { 3, 4, -2, -3 } },
            { RM.HalfAwayFromZero, { 3, 4, -3, -4 } },
            { RM.HalfDown, { 2, 3, -3, -4 } },
            { RM.HalfTowardZero, { 2, 3, -2, -3 } },
            { RM.HalfToEven, { 2, 4, -2, -4 } },
            { RM.HalfToOdd, { 3, 3, -3, -3 } },
        }
        local modeOk = true
        for i = 1, #cases do
            if not eq(ties:round(0, cases[i][1]):to_table(), cases[i][2]) then modeOk = false end
        end
        check(modeOk, 'all six tie modes match the requested table', '')
        local non = S.tensor({ 2.4, 2.6, -2.4, -2.6 })
        local nonOk = true
        for i = 1, #cases do
            if not eq(non:round(0, cases[i][1]):to_table(), { 2, 3, -2, -3 }) then nonOk = false end
        end
        check(nonOk, 'non-tie values ignore the tie rule', '')
        local dpos = S.tensor({ 1.125, 1.375, -1.125, -1.375 }, { 4 }, nil, F64)
        check(eq(dpos:round(2):to_table(), { 1.12, 1.38, -1.12, -1.38 }), 'round(2) rounds to two decimal places with banker ties', '')
        local dneg = S.tensor({ 125, 135, -125, -135, 124, 136 }, { 6 }, nil, F64)
        check(eq(dneg:round(-1):to_table(), { 120, 140, -120, -140, 120, 140 }), 'round(-1) rounds to tens with banker ties', '')
        local dup = S.tensor({ 1.25, -1.25 }, { 2 }, nil, F64)
        check(eq(dup:round(1, RM.HalfUp):to_table(), { 1.3, -1.2 }), 'ndigits and round mode combine', '')
        check(eq(dup:round(1, RM.HalfAwayFromZero):to_table(), { 1.3, -1.3 }), 'half away from zero scales with ndigits', '')
        local fin = S.tensor({ 0.5, 1.5, 2.5, -2.5 }, { 4 }, nil, F32)
        check(eq(fin:round():to_table(), { 0, 2, 2, -2 }), 'f32 round uses banker ties', '')
        local infT = S.tensor({ math.huge, -math.huge, 0 / 0 }, { 3 }, nil, F64)
        local infV = infT:round(2, RM.HalfUp):to_table()
        check(infV[1] == math.huge and infV[2] == -math.huge and infV[3] ~= infV[3], 'round keeps inf and NaN', '')
        local okNd, errNd = pcall(function() return ties:round(1.5) end)
        check(not okNd and tostring(errNd):find('ndigits', 1, true) ~= nil, 'round refuses non-integer ndigits', tostring(errNd))
        local okRm, errRm = pcall(function() return ties:round(0, 'half_up') end)
        check(not okRm and tostring(errRm):find('rounding mode', 1, true) ~= nil, 'round refuses an unknown round mode', tostring(errRm))

        -- Task 104 audit fixes: a 0D slice stays 0D through scalar ops and reductions,
        -- non-leading select stays a single shared-storage view, 0D backward terminates,
        -- and compiled graphs key on round parameters.
        local s0v = S.tensor({ 10, 20, 30 }, { 3 }, nil, F64)
        local s0 = s0v[1]
        local s0add = s0:add(5)
        local s0mul = s0:mul(2)
        local s0sum = s0:sum()
        check(#s0add.shape == 0 and s0add:item() == 15 and #s0mul.shape == 0 and s0mul:item() == 20,
            '0D scalar stays 0D through scalar add and mul', tostring(#s0add.shape) .. '/' .. tostring(#s0mul.shape))
        check(#s0sum.shape == 0 and s0sum:item() == 10, '0D sum stays a 0D scalar', tostring(#s0sum.shape))
        local xb = S.tensor({ 10, 20, 30 }, { 3 }, nil, F64)
        xb.requires_grad = true
        xb[2]:mul(2):backward()
        check(eq(xb.grad:to_table(), { 0, 2, 0 }), '0D t[2]:mul(2):backward() terminates with [0,2,0]', '')
        local xsb = S.tensor({ 4, 5, 6 }, { 3 }, nil, F64)
        xsb.requires_grad = true
        xsb[2]:sum():backward()
        check(eq(xsb.grad:to_table(), { 0, 1, 0 }), '0D t[2]:sum():backward() terminates with [0,1,0]', '')
        local xeb = S.tensor({ 3 }, { 1 }, nil, F64)
        xeb.requires_grad = true
        xeb[1]:expand({ 2 }):sum():backward()
        check(eq(xeb.grad:to_table(), { 2 }), '0D expand backward sums back to a scalar', '')

        local sm = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, nil, F64)
        local hv = sm._storageHandle:GetRefCount()
        local col = sm:select(2, 2)
        local hvView = sm._storageHandle:GetRefCount()
        check(#col.shape == 1 and col.shape[1] == 2 and col:to_table()[1] == 2 and col:to_table()[2] == 5,
            'select(2,2) returns the second column view', '')
        col:set_({ 1 }, 20)
        check(sm:get({ 1, 2 }) == 20, 'select dim-2 view shares storage with its source', '')
        col:destroy()
        check(hvView == hv + 1 and sm._storageHandle:GetRefCount() == hv,
            'select creates one view handle and destroy releases it', '')
        local sc = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, nil, F64)
        sc.requires_grad = true
        sc:select(2, 2):sum():backward()
        check(eq(sc.grad:to_table(), { 0, 1, 0, 0, 1, 0 }), 'select(dim 2) backward scatters into the column', '')

        local gUp = S.Graph(function(x) return x:round(0, RM.HalfUp) end)
        local gDown = S.Graph(function(x) return x:round(0, RM.HalfDown) end)
        local gin = S.tensor({ 2.5, 3.5, -2.5, -3.5 }, { 4 }, nil, F64)
        local upOut, downOut = gUp(gin):to_table(), gDown(gin):to_table()
        check(eq(upOut, { 3, 4, -2, -3 }) and eq(downOut, { 2, 3, -3, -4 }),
            'two Graphs with different round params use distinct compiled artifacts', '')
        local okWide, errWide = pcall(function() return S.tensor({ 1, 2 }, { 2 }, nil, I64):round() end)
        check(not okWide and tostring(errWide):find('floating', 1, true) ~= nil,
            'round rejects non-floating dtypes (int64) cleanly', tostring(errWide))
    end

    do
        local SC = require(script.Parent)
        local T = require(script.Parent.Core.Tensor.Tensor)
        local a = T.new({ 2, 2 }); a:fill_(2); a:compile()
        local b = T.new({ 2, 2 }); b:fill_(3); b:compile()
        local compiled = a:mul(b):add(a):sum()
        local prevIds, prevBuilder = rawget(_G, '__LewaTorchTensorIds'), rawget(_G, '__LewaTorchCaptureBuilder')
        rawset(_G, '__LewaTorchTensorIds', { a = true, b = true, c = true })
        rawset(_G, '__LewaTorchCaptureBuilder', { pending = true })
        local Prof = require(script.Parent.Utils.Debug.Profiler)
        Prof.Start(); Prof.Record('trimPin', 1, 1); Prof.Stop()
        local Cache = require(script.Parent.Compiler.Cache)
        Cache.Set('trimPin', {})
        local trim = SC.debug.trimMemory()
        local droppedCount = trim.droppedTensors
        local idsGone = rawget(_G, '__LewaTorchTensorIds') == nil
        local builderGone = rawget(_G, '__LewaTorchCaptureBuilder') == nil
        rawset(_G, '__LewaTorchTensorIds', prevIds)
        rawset(_G, '__LewaTorchCaptureBuilder', prevBuilder)
        local ws = require(script.Parent.Parallel.WorkerPool).Stats()
        check(type(trim) == 'table' and type(trim.beforeKB) == 'number' and type(trim.afterKB) == 'number'
            and type(trim.droppedKernels) == 'number' and type(trim.droppedTensors) == 'number'
            and type(trim.droppedPlans) == 'number' and type(trim.droppedProfiles) == 'number'
            and type(trim.droppedCompiled) == 'number' and type(trim.droppedWorkers) == 'number'
            and type(trim.droppedChecks) == 'number' and trim.droppedProfiles == 1 and trim.droppedCapture == 1
            and trim.droppedCompiled >= 1 and Cache.Get('trimPin') == nil and trim.droppedKernels >= 3
            and ws.workers == 0 and ws.tasksRun == 0,
            'trimMemory returns numeric fields and clears caches', tostring(trim.droppedKernels)..'/'..tostring(trim.droppedCompiled))
        check(droppedCount == 3 and idsGone and builderGone,
            'trimMemory drops planted tables', tostring(droppedCount))
        check(compiled:item() == 32, 'compiled chain value', tostring(compiled:item()))
        local prod = a:mul(b)
        local mat = prod:matmul(prod)
        check(mat:get({ 1, 1 }) == 72 and mat:get({ 2, 2 }) == 72,
            'ops after trim', '')
    end

    do
        local SC3=require(script.Parent); local O3=SC3.NN.Optimizers; local T3=require(script.Parent.Core.Tensor.Tensor)
        local function mk(v) local t=T3.new({1},{dtype=F64}); t:set_({1},v); return t end
        local p1=mk(1); local g1=mk(1); p1.grad=g1
        local os=O3.SGD({p1},{lr=0.1,momentum=0.9,nesterov=true})
        os:step(); local v1=p1:get({1}); os:step(); local v2=p1:get({1})
        check(math.abs(v1-0.81)<1e-12 and math.abs(v2-0.539)<1e-12,'183: SGD nesterov two-step numbers (0.81, 0.539)',tostring(v1)..'/'..tostring(v2))
        local okN1,eN1=pcall(function() return O3.SGD({mk(1)},{lr=0.1,nesterov=true}) end)
        local okN2=pcall(function() return O3.SGD({mk(1)},{lr=0.1,momentum=0.9,nesterov='yes'}) end)
        local okLr,eLr=pcall(function() return O3.SGD({mk(1)},{lr=function() return 0.1 end}) end)
        check(not okN1 and tostring(eN1):find('nesterov needs momentum',1,true)~=nil and not okN2 and not okLr and tostring(eLr):find('lr > 0 (a number)',1,true)~=nil,'183: nesterov validation and callable lr refusal',tostring(eN1):sub(1,40)..'|'..tostring(eLr):sub(1,40))
        local p2=mk(1); local g2=mk(1); p2.grad=g2
        local os2=O3.SGD({p2},{lr=0.1,momentum=0.9,weight_decay=0.1,nesterov=true})
        os2:step(); os2:step(); local savedS=os2:state_dict(); local at2=p2:get({1})
        os2:step(); local refS=p2:get({1}); local r2=mk(at2)
        local wrongS=O3.SGD({r2},{lr=0.5,momentum=0.1,weight_decay=0,nesterov=false})
        wrongS:load_state_dict(savedS); r2.grad=g2; wrongS:step()
        check(math.abs(wrongS:get_lr()-0.1)<1e-12 and math.abs(r2:get({1})-refS)<1e-12,'183: SGD state restores lr/momentum/wd/nesterov',tostring(r2:get({1}))..'/'..tostring(refS))
        local pa=mk(1); local ga=mk(0.5); pa.grad=ga
        local oaW=O3.AdamW({pa},{lr=0.01,betas={0.8,0.99},eps=1e-6,weight_decay=0.05})
        oaW:step(); oaW:step(); local savedA=oaW:state_dict(); local at2a=pa:get({1})
        oaW:step(); local refA=pa:get({1}); local ra=mk(at2a)
        local wrongA=O3.AdamW({ra},{lr=0.1,betas={0.9,0.999},eps=1e-8,weight_decay=0})
        wrongA:load_state_dict(savedA); ra.grad=ga; wrongA:step()
        check(math.abs(wrongA:get_lr()-0.01)<1e-12 and math.abs(ra:get({1})-refA)<1e-12,'183: AdamW state restores lr/betas/eps/wd/moments',tostring(ra:get({1}))..'/'..tostring(refA))
    end

    require(script.Parent.VerificationExtra5).Run(kit)
    require(script.Parent.VerificationExtra6).Run(kit)
    checkSourceBudget(#script.Source)
    return count
end

return M
