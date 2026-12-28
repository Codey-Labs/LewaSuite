--!strict
--!optimize 2
-- Task 202: histogram pins (span-reader parity with the old per-element reference).
local TypesMod = require(script.Parent.Types)
local M = {}
M.SOURCE_BUDGET = 190000
type EWKernelFn = (TypesMod.Tensor, ...(TypesMod.Tensor | TypesMod.KernelParams)) -> ...TypesMod.Tensor
local ewSplitKernel: EWKernelFn? = nil
local ewBadKernel: EWKernelFn? = nil
local ewBadListKernel: EWKernelFn? = nil

function M.Run(kit: { [string]: TypesMod.RuntimeValue }): number
    require(script.Parent.VerificationMeta).checkBudget("VerificationExtra5", #script.Source, M.SOURCE_BUDGET)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local sequenceRng = kit.sequenceRng :: (number, number?) -> (() -> number)
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail or "")
    end
    local SC = require(script.Parent)
    local Metrics = require(script.Parent.NN.Metrics)
    local function mk(shape: { number }, vals: { number }): TypesMod.RuntimeValue
        return SC.tensor(vals, shape)
    end
    local function refHist(values: TypesMod.RuntimeValue, bins: number, lo: number?, hi: number?): { number }
        local n = values.numel
        local flat = values:flatten()
        local mn, mx = math.huge, -math.huge
        if lo == nil or hi == nil then
            for i = 1, n do
                local v = flat:get({ i })
                if v < mn then mn = v end
                if v > mx then mx = v end
            end
            lo = lo or mn
            hi = hi or mx
        end
        local width = ((hi :: number) - (lo :: number)) / bins
        local tally = table.create(bins, 0)
        for i = 1, n do
            local v = flat:get({ i })
            local idx
            if width == 0 then
                idx = 1
            else
                idx = math.floor((v - (lo :: number)) / width) + 1
                if idx < 1 then idx = 1 end
                if idx > bins then idx = bins end
            end
            tally[idx] += 1
        end
        return tally
    end
    local function same(a: { number }, b: { number }): boolean
        if #a ~= #b then return false end
        for i = 1, #a do if a[i] ~= b[i] then return false end end
        return true
    end
    local function tableOf(t: TypesMod.RuntimeValue): { number }
        local f = t:flatten()
        local out = table.create(t.numel)
        for i = 1, t.numel do out[i] = f:get({ i }) end
        return out
    end
    local n = 4096
    local vals = table.create(n)
    for i = 1, n do vals[i] = ((i * 1103515245 + 12345) % 10007) / 10007 * 6 - 3 end
    local x = mk({ n }, vals)
    local h = Metrics.histogram(x, 16)
    check(same(tableOf(h), refHist(x, 16)), '202: histogram 4096 random values bit-identical to per-element reference', tostring(h:sum():item()))
    local hc = Metrics.histogram(x, 8, -2, 2)
    check(same(tableOf(hc), refHist(x, 8, -2, 2)), '202: explicit min/max bounds bit-identical to reference', '')
    local m, k = 17, 23
    local mv = table.create(m * k)
    for i = 1, m * k do mv[i] = ((i * 7919) % 97) / 16 - 3 end
    local m2 = mk({ m, k }, mv)
    local tr = m2:t()
    local ht = Metrics.histogram(tr, 8)
    check(same(tableOf(ht), refHist(tr, 8)), '202: non-contiguous transposed input matches reference', '')
    local cv = table.create(512, 3.5)
    local hz = Metrics.histogram(mk({ 512 }, cv), 5)
    local hzT = tableOf(hz)
    check(hzT[1] == 512 and hzT[2] == 0 and hzT[3] == 0 and hzT[4] == 0 and hzT[5] == 0, '202: constant input puts every value in bin 1', '')
    local he = Metrics.histogram(mk({ 0 }, {}), 4)
    check(same(tableOf(he), { 0, 0, 0, 0 }), '202: empty histogram returns zero bins', '')
    -- Task 203: quantiles (nearest-rank, no interpolation) and sparsity.
    local x100vals = table.create(100)
    for i = 1, 100 do x100vals[i] = i end
    local x100 = mk({ 100 }, x100vals)
    local qq = Metrics.quantiles(x100, { 0.5, 0.9 })
    check(type(qq) == 'table' and #qq == 2 and qq[1] == 50 and qq[2] == 90, '203: quantiles 1..100 at 0.5/0.9 are 50/90', tostring(qq[1]) .. ',' .. tostring(qq[2]))
    check(Metrics.quantiles(x100, 0.5) == 50 and Metrics.quantiles(x100, 0) == 1 and Metrics.quantiles(x100, 1) == 100, '203: scalar quantile and 0/1 endpoints', '')
    local x4 = mk({ 4 }, { 4, 1, 3, 2 })
    local q4 = Metrics.quantiles(x4, { 0.25, 0.5, 0.75 })
    check(q4[1] == 1 and q4[2] == 2 and q4[3] == 3, '203: nearest-rank rule uses ceil(p*n) with no interpolation', tostring(q4[1]) .. ',' .. tostring(q4[2]) .. ',' .. tostring(q4[3]))
    local dm = require(script.Parent.Diagnostics.Metrics)
    check(dm.quantiles(x100, 0.9) == 90 and dm.sparsity(mk({ 4 }, { 1, 0, 2, 0 })) == 0.5, '203: Diagnostics.Metrics re-exports both helpers', '')
    local sp = Metrics.sparsity(mk({ 4 }, { 0, 0, 1, 0 }))
    check(sp == 0.75, '203: sparsity of 3 zeros out of 4 is 0.75', tostring(sp))
    local sm = mk({ 2, 2 }, { 0, 0, 0, 1 })
    check(Metrics.sparsity(sm:t()) == 0.75 and Metrics.sparsity(mk({ 0 }, {})) == 0, '203: sparsity handles transposed and empty tensors', '')
    local qtr = Metrics.quantiles(mk({ 2, 2 }, { 1, 2, 3, 4 }):t(), 0.5)
    check(qtr == 2, '203: quantiles handles non-contiguous input', tostring(qtr))
    local okQ1 = pcall(function() return Metrics.quantiles(x4, 1.1) end)
    local okQ2 = pcall(function() return Metrics.quantiles(mk({ 0 }, {}), 0.5) end)
    local okQ3 = pcall(function() return Metrics.quantiles(x4, '0.5') end)
    check(not okQ1 and not okQ2 and not okQ3, '203: quantiles refuses out-of-range p, empty input and non-number ps', '')
    local gq = mk({ 3 }, { 9, 3, 6 })
    gq.requires_grad = true
    check(Metrics.quantiles(gq, 0.5) == 6 and Metrics.sparsity(gq) == 0, '203: helpers return plain values on a grad-tracking input', '')
    -- Task 204: Diagnostics.Watch per-step records and compact epoch summary.
    local Watch = require(script.Parent.Diagnostics.Watch)
    Watch.reset()
    local loss1 = mk({ 2 }, { 1, 3 })
    local loss2 = mk({ 2 }, { 2, 4 })
    local act = mk({ 2, 2 }, { 0, 1, 2, 0 })
    local r1 = Watch.watch('loss', loss1)
    local ra = Watch.watch('act', act)
    local lr = Watch.records('loss')
    check(#lr == 1 and lr[1].step == 1 and lr[1].count == 2 and #lr[1].hist == 8, '204a: open step records one compact record with its histogram', tostring(#lr))
    table.remove(lr)
    check(#Watch.records('loss') == 1, '204a: records returns a copy, not the live accumulator', '')
    check(type(SC.Diagnostics) == 'table' and SC.Diagnostics.watch == Watch.watch and SC.Diagnostics.Metrics == Metrics, '204: root LewaTorch.Diagnostics exposes watch and Metrics', '')
    check(#Watch.records('act') == 1 and r1.mean == 2 and ra.sparsity == 0.5, '204: records snapshot mean and sparsity', tostring(r1.mean))
    local c1 = Watch.watch('combo', loss1, { bins = 4 })
    local c2 = Watch.watch('combo', loss2, { bins = 4 })
    check(c1.count == 2 and c2.count == 4 and c2.mean == 2.5 and c2.min == 1 and c2.max == 4 and #c2.hist == 4,
        '204a: multiple watches in one step combine into one record', tostring(c2.mean))
    Watch.step()
    check(#Watch.records('loss') == 0 and Watch.stats().steps == 1 and Watch.stats().current == 0,
        '204a: step boundary closes the current accumulators', tostring(Watch.stats().steps))
    local r2 = Watch.watch('loss', loss2, { bins = 4 })
    check(r2.step == 2 and r2.mean == 3, '204a: the next step starts a fresh record', tostring(r2.step))
    check(r1.tensor == nil and r1.hist ~= nil, '204: records hold compact stats, not the input tensor', '')
    loss1:fill_(99)
    check(r1.mean == 2 and r1.max == 3, '204: mutating the input after watch does not change the record', tostring(r1.mean))
    local printed = nil
    Watch.setPrinter(function(text: string) printed = text end)
    local rep = Watch.summary('ep1')
    Watch.setPrinter(nil)
    check(printed == rep, '204: summary prints the exact report through the printer', '')
    check(rep:find('[watch ep1] loss steps=2 n=4 mean=2.5 min=1 max=4', 1, true) ~= nil, '204: summary aggregates loss across steps', rep)
    check(rep:find('act steps=1 n=4', 1, true) ~= nil and rep:find('combo steps=1 n=4 mean=2.5', 1, true) ~= nil and rep:find('lastHist=[', 1, true) ~= nil, '204: summary prints one compact line per name with last histogram', rep)
    check(#Watch.records('loss') == 0 and #Watch.records('act') == 0, '204: summary clears the epoch accumulators', '')
    check(Watch.summary('ep2'):find('no records', 1, true) ~= nil, '204: empty epoch summary is explicit', '')
    local okW1 = pcall(function() return Watch.watch('', loss2) end)
    local okW2 = pcall(function() return Watch.watch('x', {}) end)
    local okW3 = pcall(function() return Watch.watch('x', loss2, { bins = 0 }) end)
    local okW4 = pcall(function()
        Watch.reset()
        Watch.watch('x', loss2)
        Watch.watch('x', loss2, { bins = 4 })
        return true
    end)
    check(not okW1 and not okW2 and not okW3, '204: watch refuses empty name, non-tensor and bad bins', '')
    check(not okW4, '204a: bins cannot change for a name within one step', '')
    Watch.reset()
    local streamLoss = mk({ 2 }, { 1, 3 })
    for _ = 1, 10000 do
        Watch.watch('loss', streamLoss)
        Watch.step()
    end
    local st = Watch.stats()
    Watch.watch('loss', streamLoss)
    local st2 = Watch.stats()
    check(st.names == 1 and st.steps == 10000 and st.current == 0 and st.histCells == 8
        and st2.histCells <= 16, '204a: accumulator memory stays O(names*bins) over 10k steps', string.format('cells=%d->%d', st.histCells, st2.histCells))
    local longRep = Watch.summary('long')
    check(longRep:find('[watch long] loss steps=10001 n=20002 mean=2 min=1 max=3', 1, true) ~= nil,
        '204a: streamed summary keeps the epoch totals over 10k steps', longRep)

    do
        local RNG = require(script.Parent.Core.RNG)
        local Checkpoint = require(script.Parent.NN.Checkpoint)
        local Dropout = require(script.Parent.Modules.Dropout)
        local p1 = require(script.Parent.VerificationAPIPart1)
        local p2 = require(script.Parent.VerificationAPIPart2)
        local p3 = require(script.Parent.VerificationAPIPart3)
        local bOk = p1.SOURCE_BUDGET == 190000 and p2.SOURCE_BUDGET == 190000 and p3.SOURCE_BUDGET == 190000
            and M.SOURCE_BUDGET == 190000 and #script.Source <= M.SOURCE_BUDGET
        check(bOk, '196b: API parts and Extra5 carry source budgets below 200k', tostring(#script.Source))
        local baseVals = { 1, -2, 3, -4, 5, -6, 7, -8, 2, -3, 4, -5, 6, -7, 8, -9 }
        local function mkX(): TypesMod.RuntimeValue
            local t = SC.tensor(baseVals, { 4, 4 })
            t.requires_grad = true
            return t
        end
        local function run(cp: boolean, seed: number, scramble: boolean?): (TypesMod.RuntimeValue, TypesMod.RuntimeValue)
            SC.manual_seed(seed)
            local x = mkX()
            local drop = Dropout.new(0.5)
            local seg = function(t: TypesMod.RuntimeValue): TypesMod.RuntimeValue return drop:forward(t) end
            local out = if cp then Checkpoint.checkpoint(seg, x) else seg(x)
            if scramble then RNG.seed(seed + 777) end
            out:sum():backward()
            return x.grad, out
        end
        local function md(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            local af, bf = a:flatten(), b:flatten()
            assert(af.numel == bf.numel, '208 size mismatch')
            local m = 0
            for i = 1, af.numel do m = math.max(m, math.abs(af:get({ i }) - bf:get({ i }))) end
            return m
        end
        local gPlain, oPlain = run(false, 2088)
        local statePlain = RNG.get_state()
        local gCp, oCp = run(true, 2088)
        local stateCp = RNG.get_state()
        check(md(gCp, gPlain) == 0 and md(oCp, oPlain) == 0,
            '208: checkpointed Dropout p=0.5 output and grads equal non-checkpointed to 0.0 at fixed seed',
            string.format('gradDiff=%.2e outDiff=%.2e', md(gCp, gPlain), md(oCp, oPlain)))
        local gScr, _ = run(true, 2088, true)
        check(md(gScr, gPlain) == 0,
            '208: RNG state restored around recompute even when outer RNG is reseeded between forward and backward',
            string.format('gradDiff=%.2e', md(gScr, gPlain)))
        local gMismatch, _ = run(false, 2089)
        local mismatch = md(gMismatch, gPlain)
        check(mismatch > 0.5, '208: deliberately mismatched seed produces different Dropout grads (negative control)', tostring(mismatch))
        check(stateCp == statePlain, '208: checkpoint backward leaves the outer RNG stream at the post-forward state', tostring(stateCp) .. ' vs ' .. tostring(statePlain))
        local function seededOut(xin: TypesMod.RuntimeValue): TypesMod.RuntimeValue
            SC.manual_seed(2088)
            return Dropout.new(0.5):forward(xin)
        end
        local fdMax = 0
        local gCf = gCp:flatten()
        local hfd = 1e-2
        for i = 1, 16 do
            local vp = table.clone(baseVals); vp[i] += hfd
            local vm = table.clone(baseVals); vm[i] -= hfd
            local fp = seededOut(SC.tensor(vp, { 4, 4 })):sum():item()
            local fm = seededOut(SC.tensor(vm, { 4, 4 })):sum():item()
            local err = math.abs((fp - fm) / (2 * hfd) - gCf:get({ i }))
            if err > fdMax then fdMax = err end
        end
        check(fdMax < 1e-3, '208: checkpoint Dropout gradient matches central finite differences at fixed seed', string.format('maxerr=%.2e', fdMax))
        local okBad, errBad = pcall(function() return Checkpoint.checkpoint(42, mkX()) end)
        check(not okBad and tostring(errBad):find('expected a function or an object with forward', 1, true) ~= nil,
            '211a: checkpoint(42, x) gives the documented segment error', tostring(errBad):sub(1, 100))
    end
    do
        local Checkpoint = require(script.Parent.NN.Checkpoint)
        local function mk1(vals: { number }, req: boolean?): TypesMod.RuntimeValue
            local t = SC.tensor(vals, { #vals })
            if req ~= false then t.requires_grad = true end
            return t
        end
        local function md(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            assert(a ~= nil and b ~= nil, '209 missing grad')
            local af, bf = a:flatten(), b:flatten()
            assert(af.numel == bf.numel, '209 shape mismatch')
            local m = 0
            for i = 1, af.numel do m = math.max(m, math.abs(af:get({ i }) - bf:get({ i }))) end
            return m
        end
        local q0 = { 1, 2, 3, 4 }
        local k0 = { 0.5, -1, 2, 1.5 }
        local v0 = { -1, 2, -3, 4 }
        local w0 = { 1.5, -2, 0.5, 3 }
        local wT = SC.tensor(w0, { 4 })
        local seg = function(q: TypesMod.RuntimeValue, k: TypesMod.RuntimeValue, v: TypesMod.RuntimeValue): TypesMod.RuntimeValue return q:mul(k):add(v) end
        local q, k, v = mk1(q0), mk1(k0), mk1(v0)
        local plain = seg(q, k, v)
        local plainOut = plain:clone()
        plain:mul(wT):sum():backward()
        local gqP, gkP, gvP = q.grad, k.grad, v.grad
        local q2, k2, v2 = mk1(q0), mk1(k0), mk1(v0)
        local cp = Checkpoint.checkpoint(seg, q2, k2, v2)
        local outDiff = md(cp, plainOut)
        local structOk = cp._op == 'checkpoint' and #cp._children == 3
            and cp._children[1] == q2 and cp._children[2] == k2 and cp._children[3] == v2
        cp:mul(wT):sum():backward()
        local dq, dk, dv = md(q2.grad, gqP), md(k2.grad, gkP), md(v2.grad, gvP)
        check(outDiff == 0 and structOk and dq == 0 and dk == 0 and dv == 0,
            '209: 3-input checkpoint matches plain path to 0.0 on output and all three input grads',
            string.format('out=%.2e dq=%.2e dk=%.2e dv=%.2e', outDiff, dq, dk, dv))
        local q3, k3, v3 = mk1(q0), mk1(k0), mk1(v0)
        local cpList = Checkpoint.checkpoint(seg, { q3, k3, v3 })
        cpList:mul(wT):sum():backward()
        local lq, lk, lv = md(q3.grad, gqP), md(k3.grad, gkP), md(v3.grad, gvP)
        check(lq == 0 and lk == 0 and lv == 0,
            '209: list-form checkpoint(seg, {q,k,v}) matches plain grads to 0.0',
            string.format('dq=%.2e dk=%.2e dv=%.2e', lq, lk, lv))
        local function f(qv: { number }, kv: { number }, vv: { number }): number
            local s = 0
            for i = 1, 4 do s += (qv[i] * kv[i] + vv[i]) * w0[i] end
            return s
        end
        local h = 1e-2
        local fdMax = 0
        for i = 1, 4 do
            local a = table.clone(q0); a[i] += h
            local b = table.clone(q0); b[i] -= h
            fdMax = math.max(fdMax, math.abs((f(a, k0, v0) - f(b, k0, v0)) / (2 * h) - q2.grad:get({ i })))
            local c = table.clone(k0); c[i] += h
            local d = table.clone(k0); d[i] -= h
            fdMax = math.max(fdMax, math.abs((f(q0, c, v0) - f(q0, d, v0)) / (2 * h) - k2.grad:get({ i })))
            local e = table.clone(v0); e[i] += h
            local g = table.clone(v0); g[i] -= h
            fdMax = math.max(fdMax, math.abs((f(q0, k0, e) - f(q0, k0, g)) / (2 * h) - v2.grad:get({ i })))
        end
        check(fdMax < 1e-4, '209: all three checkpoint input grads match central finite differences', string.format('maxerr=%.2e', fdMax))
        local q4, k4, v4 = mk1(q0), mk1(k0, false), mk1(v0)
        local cpMix = Checkpoint.checkpoint(seg, { q4, k4, v4 })
        cpMix:mul(wT):sum():backward()
        check(md(q4.grad, gqP) == 0 and md(v4.grad, gvP) == 0 and k4.grad == nil,
            '209: mixed inputs return nil grad for the no-grad entry and exact grads for the others', '')
        local ok1, e1 = pcall(function() return Checkpoint.checkpoint(seg, { q4, 3, v4 }) end)
        local ok2, e2 = pcall(function() return Checkpoint.checkpoint(seg, q4, 'bad', v4) end)
        check(not ok1 and not ok2 and tostring(e1):find('not a Tensor', 1, true) ~= nil and tostring(e2):find('not a Tensor', 1, true) ~= nil,
            '209: non-tensor list or vararg entry raises', tostring(e1):sub(1, 80) .. ' | ' .. tostring(e2):sub(1, 80))
    end
    do
        local NanoGPT = require(script.Parent.Models.Language.NanoGPT)
        local Config = require(script.Parent.Core.Config.Config)
        local function mkIds(seed: number): TypesMod.RuntimeValue
            local t = SC.zeros({ 2, 4 }, nil, 'int64')
            local f = t:reshape({ 8 })
            for i = 1, 8 do f:set_({ i }, ((i * 3 + seed) % 16) + 1) end
            return t
        end
        local idx, tgt = mkIds(1), mkIds(5)
        local NG = NanoGPT.new(16, 4, 2, 2, 8, 0)
        local NG1 = NanoGPT.new(16, 4, 2, 2, 8, 0, nil, 1)
        local NG0 = NanoGPT.new(16, 4, 2, 2, 8, 0, nil, 0)
        local okCfg, errCfg = pcall(function() return NanoGPT.new(16, 4, 2, 2, 8, 0, nil, -1) end)
        check(NG.checkpoint_every == 2 and NG1.checkpoint_every == 1 and NG0.checkpoint_every == 0
            and not okCfg and tostring(errCfg):find('checkpointEvery', 1, true) ~= nil,
            '210: NanoGPT checkpoint_every defaults to 2, is configurable (1, 0), and negative is refused',
            tostring(NG.checkpoint_every) .. ',' .. tostring(NG1.checkpoint_every) .. ',' .. tostring(NG0.checkpoint_every))
        local function md210(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            assert(a ~= nil and b ~= nil and a.numel == b.numel, '210 grad missing/size')
            local af, bf = a:flatten(), b:flatten()
            local m = 0
            for i = 1, af.numel do m = math.max(m, math.abs(af:get({ i }) - bf:get({ i }))) end
            return m
        end
        local function runStep(k: number): (number, TypesMod.RuntimeValue, { [string]: TypesMod.RuntimeValue }, TypesMod.RuntimeValue)
            NG.checkpoint_every = k
            NG:zero_grad()
            SC.manual_seed(4242)
            local out = NG:forward(idx, tgt)
            local lossVal = out.loss:item()
            local logits = out.logits:clone()
            out.loss:backward()
            local grads157: { [string]: TypesMod.RuntimeValue } = {}
            for name, p in pairs(NG:named_parameters()) do
                grads157[name] = p.grad:clone()
            end
            return lossVal, logits, grads157, out
        end
        local lossPlain, logitsPlain, gradsPlain = runStep(0)
        local lossCp, logitsCp, gradsCp = runStep(2)
        local logitDiff = md210(logitsCp, logitsPlain)
        local gradMax = 0
        local gCount = 0
        for name, g0 in pairs(gradsPlain) do
            local g2 = gradsCp[name]
            assert(g2 ~= nil, '210 missing grad ' .. name)
            gradMax = math.max(gradMax, md210(g2, g0))
            gCount += 1
        end
        check(lossPlain == lossCp and logitDiff == 0 and gradMax == 0 and gCount > 10,
            '210: 2-block NanoGPT default checkpointing matches non-checkpointed loss, logits and every parameter grad to 0.0',
            string.format('loss=%.8f/%.8f logits=%.2e gradMax=%.2e params=%d', lossPlain, lossCp, logitDiff, gradMax, gCount))
        local params = NG:named_parameters()
        local paramNames = { 'block1.linear1.weight', 'block2.linear1.weight', 'ln_f.weight' }
        local function coordsOf(p: TypesMod.RuntimeValue): { number }
            local c = {}
            for d = 1, p.ndim do c[d] = 1 end
            return c
        end
        local function lossAt(): number
            return Config.DoWithGrad(false, function()
                local out = NG:forward(idx, tgt)
                return out.loss:item()
            end)
        end
        local fd210 = 0
        local h210 = 5e-2
        for _, pname in ipairs(paramNames) do
            local p = params[pname]
            assert(p ~= nil and p.grad ~= nil, '210 param missing ' .. pname)
            local c = coordsOf(p)
            local orig = p:get(c)
            p:set_(c, orig + h210)
            local fp = lossAt()
            p:set_(c, orig - h210)
            local fm = lossAt()
            p:set_(c, orig)
            local fd = (fp - fm) / (2 * h210)
            local analytic = p.grad:get(c)
            fd210 = math.max(fd210, math.abs(fd - analytic))
        end
        check(fd210 < 5e-3, '210: checkpointed NanoGPT parameter grads match central finite differences',
            string.format('maxerr=%.2e', fd210))
    end
    do
        local Mods = SC.Modules
        local Optim = require(script.Parent.NN.Optimizers)
        local Config = require(script.Parent.Core.Config.Config)
        local bn = Mods.BatchNorm1d.new(2, 1e-5, 0.5)
        local x = SC.tensor({ 1, 5, 2, 7, 3, 9, 4, 11 }, { 4, 2 })
        local y = bn:forward(x)
        local rm = bn._buffers["running_mean"]
        local rv = bn._buffers["running_var"]
        local nbt = bn._buffers["num_batches_tracked"]
        local expMean1, expMean2 = 1.25, 4.0
        local expVar1 = 0.5 * 1 + 0.5 * (5 / 3)
        local expVar2 = 0.5 * 1 + 0.5 * (20 / 3)
        local outExp = (1 - 2.5) / math.sqrt(1.25 + 1e-5)
        check(math.abs(rm:get({ 1 }) - expMean1) < 1e-4 and math.abs(rm:get({ 2 }) - expMean2) < 1e-4
            and math.abs(rv:get({ 1 }) - expVar1) < 1e-4 and math.abs(rv:get({ 2 }) - expVar2) < 1e-4
            and math.abs(nbt:item() - 1) < 1e-6 and math.abs(y:get({ 1, 1 }) - outExp) < 1e-4,
            '212: BatchNorm1d running mean/var update matches hand-computed batch mean and unbiased var at momentum 0.5',
            string.format('rm=%.5f,%.5f rv=%.5f,%.5f nbt=%.0f out=%.5f', rm:get({ 1 }), rm:get({ 2 }), rv:get({ 1 }), rv:get({ 2 }), nbt:item(), y:get({ 1, 1 })))
        local bn2 = Mods.BatchNorm1d.new(2, 1e-5, 0.1)
        bn2:eval()
        bn2._buffers["running_mean"]:copy_(SC.tensor({ 10, -2 }, { 2 }))
        bn2._buffers["running_var"]:copy_(SC.tensor({ 4, 9 }, { 2 }))
        local xe = SC.tensor({ 1, 100, 2, 101, 3, 102, 4, 103 }, { 4, 2 })
        local ye = bn2:forward(xe)
        local e11 = (1 - 10) / math.sqrt(4 + 1e-5)
        local e12 = (100 + 2) / math.sqrt(9 + 1e-5)
        local e41 = (4 - 10) / math.sqrt(4 + 1e-5)
        local trackedEval = bn2._buffers["num_batches_tracked"]:item()
        bn2:train()
        local yt = bn2:forward(xe)
        local trainExp = (1 - 2.5) / math.sqrt(1.25 + 1e-5)
        local rmAfter = bn2._buffers["running_mean"]:get({ 1 })
        check(math.abs(ye:get({ 1, 1 }) - e11) < 1e-4 and math.abs(ye:get({ 1, 2 }) - e12) < 1e-4
            and math.abs(ye:get({ 4, 1 }) - e41) < 1e-4 and trackedEval == 0
            and math.abs(yt:get({ 1, 1 }) - trainExp) < 1e-4
            and math.abs(rmAfter - (0.9 * 10 + 0.1 * 2.5)) < 1e-4,
            '212: eval() uses stored running stats without updating them; train() switches back to batch stats and updates momentum',
            string.format('eval=%.5f,%.5f tracked=%.0f train=%.5f rmAfter=%.5f', ye:get({ 1, 1 }), ye:get({ 1, 2 }), trackedEval, yt:get({ 1, 1 }), rmAfter))
        local bnF = Mods.BatchNorm2d.new(1, 1e-5, 0.1)
        bnF._parameters["weight"]:fill_(1.3)
        bnF._parameters["bias"]:fill_(-0.4)
        local baseX = { 1, 2, 3, 4, 5, 6, 7, 8 }
        local wv = { 1, -1, 2, 0.5, -0.5, 1.5, 0.25, -2 }
        local wt = SC.tensor(wv, { 2, 1, 2, 2 })
        local xf = SC.tensor(baseX, { 2, 1, 2, 2 })
        xf.requires_grad = true
        bnF:forward(xf):mul(wt):sum():backward()
        local gFlat = xf.grad:flatten()
        local function fdLoss(xv: { number }): number
            return Config.DoWithGrad(false, function()
                return bnF:forward(SC.tensor(xv, { 2, 1, 2, 2 })):mul(wt):sum():item()
            end)
        end
        local hF = 1e-2
        local fdErr = 0
        for i = 1, 8 do
            local a = table.clone(baseX); a[i] += hF
            local b = table.clone(baseX); b[i] -= hF
            local fd = (fdLoss(a) - fdLoss(b)) / (2 * hF)
            fdErr = math.max(fdErr, math.abs(fd - gFlat:get({ i })))
        end
        local wp = bnF._parameters["weight"]
        local bp = bnF._parameters["bias"]
        local wo, bo = wp:get({ 1 }), bp:get({ 1 })
        local function fdWB(which: string, delta: number): number
            if which == 'w' then wp:fill_(wo + delta) else bp:fill_(bo + delta) end
            local r = Config.DoWithGrad(false, function()
                return bnF:forward(SC.tensor(baseX, { 2, 1, 2, 2 })):mul(wt):sum():item()
            end)
            if which == 'w' then wp:fill_(wo) else bp:fill_(bo) end
            return r
        end
        local fdW = (fdWB('w', hF) - fdWB('w', -hF)) / (2 * hF)
        local fdB = (fdWB('b', hF) - fdWB('b', -hF)) / (2 * hF)
        fdErr = math.max(fdErr, math.abs(fdW - wp.grad:get({ 1 })), math.abs(fdB - bp.grad:get({ 1 })))
        check(fdErr < 5e-3, '212: BatchNorm2d input, weight and bias grads match central finite differences',
            string.format('maxerr=%.2e', fdErr))
        local model = Mods.Sequential.new({
            Mods.Conv2d.new(1, 2, 2),
            Mods.BatchNorm2d.new(2),
            Mods.ReLU.new(),
            Mods.Flatten.new(2),
            Mods.Linear.new(18, 1),
        })
        local xc = SC.tensor({ 1, -2, 3, -4, 2, -3, 4, -5, 0.5, 1.5, -1, 2, 3, -2, 1, -0.5 }, { 2, 1, 4, 4 })
        local opt = Optim.SGD(model:parameters(), { lr = 0.05, momentum = 0.5 })
        local firstLoss = nil
        local lastLoss = nil
        for stepI = 1, 8 do
            model:zero_grad()
            local o = model:forward(xc)
            local loss = o:pow(2):mean()
            lastLoss = loss:item()
            if stepI == 1 then firstLoss = lastLoss end
            loss:backward()
            opt:step()
        end
        local bnConv = model._modules["2"]
        check(firstLoss ~= nil and lastLoss ~= nil and lastLoss < firstLoss
            and bnConv._buffers["num_batches_tracked"]:item() == 8,
            '212: Conv2d + BatchNorm2d sequential model trains (loss falls, batch counter tracks 8 steps)',
            string.format('loss %.6f -> %.6f nbt=%.0f', firstLoss or -1, lastLoss or -1, bnConv._buffers["num_batches_tracked"]:item()))
    end
    do
        local MaxMinBackward = require(script.Parent.Core.Tensor.Op.MaxMinBackward)
        local function mkb(shape: { number }, vals: { number }, dtype: string?): TypesMod.RuntimeValue
            return SC.tensor(vals, shape, nil, dtype)
        end
        local function gradRun(xvals: { number }, shape: { number }, opName: string, dim: number, useRef: boolean, dtype: string?): (TypesMod.RuntimeValue, TypesMod.RuntimeValue)
            local inp
            if dtype ~= nil then inp = mkb(shape, xvals, dtype) else inp = SC.tensor(xvals, shape) end
            inp.requires_grad = true
            local prevRef = rawget(_G, '__lewaTorchMaxBwdGeneralRef')
            if useRef then rawset(_G, '__lewaTorchMaxBwdGeneralRef', true) else rawset(_G, '__lewaTorchMaxBwdGeneralRef', nil) end
            local ok, err = pcall(function()
                local out
                if opName == 'max' then out = inp:max(dim) else out = inp:min(dim) end
                out:sum():backward()
            end)
            rawset(_G, '__lewaTorchMaxBwdGeneralRef', prevRef)
            if not ok then error(err) end
            local g = inp.grad
            local vals = {}
            local f = g:flatten()
            for i = 1, f.numel do vals[i] = f:get({ i }) end
            return g, vals
        end
        local function eqVals(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            local af, bf = a:flatten(), b:flatten()
            if af.numel ~= bf.numel then return false end
            for i = 1, af.numel do
                if af:get({ i }) ~= bf:get({ i }) then return false end
            end
            return true
        end
        local x23 = { 1, 5, 2, 7, 3, 6 }
        local gMax1, vMax1 = gradRun(x23, { 2, 3 }, 'max', 1, false)
        local gMin1, vMin1 = gradRun(x23, { 2, 3 }, 'min', 1, false)
        local xMax1 = { 0, 1, 0, 1, 0, 1 }
        local xMin1 = { 1, 0, 1, 0, 1, 0 }
        local okMax1 = #vMax1 == 6
        for i = 1, 6 do okMax1 = okMax1 and vMax1[i] == xMax1[i] end
        local okMin1 = #vMin1 == 6
        for i = 1, 6 do okMin1 = okMin1 and vMin1[i] == xMin1[i] end
        local _, rMax1 = gradRun(x23, { 2, 3 }, 'max', 1, true)
        local _, rMin1 = gradRun(x23, { 2, 3 }, 'min', 1, true)
        local okRef1 = true
        for i = 1, 6 do okRef1 = okRef1 and rMax1[i] == vMax1[i] and rMin1[i] == vMin1[i] end
        check(okMax1 and okMin1 and okRef1,
            '213: {2,3} dim1 max/min grads match the hand scatter and the flattened reference exactly',
            table.concat(vMax1, ',') .. ' | ' .. table.concat(vMin1, ','))
        local x345 = {}
        for i = 1, 60 do x345[i] = ((i * 7) % 19) - 9 end
        local gMax2, vMax2 = gradRun(x345, { 3, 4, 5 }, 'max', 2, false)
        local gMin2, vMin2 = gradRun(x345, { 3, 4, 5 }, 'min', 2, false)
        local _, rMax2 = gradRun(x345, { 3, 4, 5 }, 'max', 2, true)
        local _, rMin2 = gradRun(x345, { 3, 4, 5 }, 'min', 2, true)
        local ok2 = true
        for i = 1, 60 do ok2 = ok2 and rMax2[i] == vMax2[i] and rMin2[i] == vMin2[i] end
        local ctrBefore = rawget(_G, '__lewaTorchMaxBwdGeneral') or 0
        local gMaxC, vMaxC = gradRun(x345, { 3, 4, 5 }, 'max', 2, false)
        local gMinC, vMinC = gradRun(x345, { 3, 4, 5 }, 'min', 2, false)
        local ctrAfter = rawget(_G, '__lewaTorchMaxBwdGeneral') or 0
        check(ok2, '213: {3,4,5} dim2 max/min span grads match the flattened reference exactly',
            string.format('maxSum=%.1f minSum=%.1f', gMax2:sum():item(), gMin2:sum():item()))
        check(ctrAfter - ctrBefore == 2 and gMaxC ~= nil and gMinC ~= nil,
            '215: both max and min general dim2 layouts route through the one shared helper and increment __lewaTorchMaxBwdGeneral',
            string.format('delta=%d', ctrAfter - ctrBefore))
        local baseT = { 1, 9, 2, 8, 7, 3, 4, 6, 5, 0, 11, 10 }
        local function gradTransposed(opName: string, useRef: boolean): TypesMod.RuntimeValue
            local base = SC.tensor(baseT, { 3, 4 })
            base.requires_grad = true
            local xt = base:transpose(1, 2)
            local prevRef = rawget(_G, '__lewaTorchMaxBwdGeneralRef')
            if useRef then rawset(_G, '__lewaTorchMaxBwdGeneralRef', true) else rawset(_G, '__lewaTorchMaxBwdGeneralRef', nil) end
            local ok, err = pcall(function()
                local out
                if opName == 'max' then out = xt:max(2) else out = xt:min(2) end
                out:sum():backward()
            end)
            rawset(_G, '__lewaTorchMaxBwdGeneralRef', prevRef)
            if not ok then error(err) end
            return base.grad
        end
        local gtMaxS = gradTransposed('max', false)
        local gtMaxR = gradTransposed('max', true)
        local gtMinS = gradTransposed('min', false)
        local gtMinR = gradTransposed('min', true)
        check(eqVals(gtMaxS, gtMaxR) and eqVals(gtMinS, gtMinR),
            '213: transposed input max/min span grads match the flattened reference exactly', '')
        local _, vF64 = gradRun(x23, { 2, 3 }, 'max', 1, false, 'float64')
        local okF64 = true
        for i = 1, 6 do okF64 = okF64 and vF64[i] == xMax1[i] end
        check(okF64, '213: non-f32 (float64) general max scatter matches the hand reference', table.concat(vF64, ','))
    end
    do
        local Functional = require(script.Parent.NN.Functional)
        local function valsNear(t: TypesMod.RuntimeValue, want: { number }, tol: number): boolean
            if t == nil then return false end
            local f = t:flatten()
            if f.numel ~= #want then return false end
            for i = 1, #want do
                if math.abs(f:get({ i }) - want[i]) > tol then return false end
            end
            return true
        end
        local xp = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 1, 3, 3 })
        local yt = Functional.avg_pool2d(xp, 2, 2, 1, nil, true)
        local yf = Functional.avg_pool2d(xp, 2, 2, 1, nil, false)
        check(valsNear(yt, { 0.25, 1.25, 2.75, 7 }, 1e-6) and valsNear(yf, { 1, 2.5, 5.5, 7 }, 1e-6),
            '218: padded avg_pool2d count_include_pad=true/false match hand-computed 3x3->2x2 windows',
            string.format('true0=%.4f false0=%.4f false3=%.4f', yt:get({ 1, 1, 1, 1 }), yf:get({ 1, 1, 1, 1 }), yf:get({ 1, 1, 2, 2 })))
        local xg = xp:clone(); xg.requires_grad = true
        Functional.avg_pool2d(xg, 2, 2, 1, nil, false):sum():backward()
        check(valsNear(xg.grad, { 1, 0.5, 0.5, 0.5, 0.25, 0.25, 0.5, 0.25, 0.25 }, 1e-5),
            '218: padded avg_pool2d count_include_pad=false backward uses in-bounds divisor per window',
            '')
        local xt = xp:clone(); xt.requires_grad = true
        Functional.avg_pool2d(xt, 2, 2, 1, nil, true):sum():backward()
        check(valsNear(xt.grad, { 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 }, 1e-5),
            '218: padded avg_pool2d count_include_pad=true backward divides by full kernel area',
            '')
        local ones = table.create(27, 1)
        local x3 = SC.tensor(ones, { 1, 1, 3, 3, 3 })
        local y3f = Functional.avg_pool3d(x3, 2, 2, 1, nil, false)
        local y3t = Functional.avg_pool3d(x3, 2, 2, 1, nil, true)
        local o3 = y3f:flatten()
        local ok3 = true
        for i = 1, o3.numel do
            if math.abs(o3:get({ i }) - 1) > 1e-6 then ok3 = false end
        end
        check(ok3 and math.abs(y3t:get({ 1, 1, 1, 1, 1 }) - 0.125) < 1e-6,
            '218: padded avg_pool3d count_include_pad=false returns 1.0 everywhere; true corner is 1/8',
            string.format('cornerTrue=%.4f', y3t:get({ 1, 1, 1, 1, 1 })))
        local x3g = x3:clone(); x3g.requires_grad = true
        Functional.avg_pool3d(x3g, 2, 2, 1, nil, false):sum():backward()
        check(math.abs(x3g.grad:sum():item() - 8) < 1e-5
            and math.abs(x3g.grad:get({ 1, 1, 1, 1, 1 }) - 1) < 1e-5
            and math.abs(x3g.grad:get({ 1, 1, 2, 2, 2 }) - 0.125) < 1e-5,
            '218: padded avg_pool3d count_include_pad=false backward scatter matches hand counts',
            string.format('sum=%.4f corner=%.4f center=%.4f', x3g.grad:sum():item(), x3g.grad:get({ 1, 1, 1, 1, 1 }), x3g.grad:get({ 1, 1, 2, 2, 2 })))
        local tie = SC.tensor({ 5, 5, 1, 1 }, { 1, 1, 2, 2 }); tie.requires_grad = true
        Functional.max_pool2d(tie, 2):sum():backward()
        check(valsNear(tie.grad, { 1, 0, 0, 0 }, 1e-6), '219: max_pool2d tie picks first maximum and routes grad to [1,0,0,0]', '')
        local padm = SC.tensor({ 1, 3, 2, 4 }, { 1, 1, 2, 2 }); padm.requires_grad = true
        local pm = Functional.max_pool2d(padm, 2, 2, 1)
        pm:sum():backward()
        check(valsNear(pm, { 1, 3, 2, 4 }, 1e-6) and valsNear(padm.grad, { 1, 1, 1, 1 }, 1e-6),
            '219: padded 2x2 max_pool2d forward and backward match the hand case', '')
        local p1 = SC.tensor({ 2, 3, 4, 5 }, { 2, 2 }); p1.requires_grad = true
        local q1 = p1:prod(1); q1:sum():backward()
        local g1 = p1.grad
        check(valsNear(q1, { 8, 15 }, 1e-6) and valsNear(g1, { 4, 5, 2, 3 }, 1e-6),
            '219: prod(1) value [8,15] and grad [4,5,2,3]', '')
        local p2 = SC.tensor({ 2, 3, 4, 5 }, { 2, 2 }); p2.requires_grad = true
        p2:prod(2):sum():backward()
        check(valsNear(p2.grad, { 3, 2, 5, 4 }, 1e-6), '219: prod(2) grad [3,2,5,4]', '')
        local pz = SC.tensor({ 0, 3, 1, 1 }, { 2, 2 }); pz.requires_grad = true
        pz:prod(1):sum():backward()
        check(valsNear(pz.grad, { 1, 1, 0, 3 }, 1e-6), '219: prod(1) single-zero grad [1,1,0,3]', '')
        local pf = SC.tensor({ 2, 3, 4, 5 }, { 2, 2 }); pf.requires_grad = true
        local qf = pf:prod(); qf:sum():backward()
        check(math.abs(qf:item() - 120) < 1e-6 and valsNear(pf.grad, { 60, 40, 30, 24 }, 1e-6),
            '219: full prod()=120 and grad [60,40,30,24]', '')
    end
    do
        local Functional = require(script.Parent.NN.Functional)
        local function valsEq(t: TypesMod.RuntimeValue, want: { number }): boolean
            if t == nil then return false end
            local f = t:flatten()
            if f.numel ~= #want then return false end
            for i = 1, #want do
                if math.abs(f:get({ i }) - want[i]) > 1e-6 then return false end
            end
            return true
        end
        local xp = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }); xp.requires_grad = true
        local yp = Functional.pad(xp, { 1, 1, 1, 1 }, "constant", 9)
        local wantY = { 9, 9, 9, 9, 9, 1, 2, 9, 9, 3, 4, 9, 9, 9, 9, 9 }
        local mask = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }, { 1, 1, 4, 4 })
        local okBw, errBw = pcall(function() yp:mul(mask):sum():backward() end)
        check(#yp.shape == 4 and yp.shape[3] == 4 and yp.shape[4] == 4 and valsEq(yp, wantY)
            and yp.requires_grad and yp._op ~= nil and okBw and valsEq(xp.grad, { 6, 7, 10, 11 }),
            '223: constant 2x2->4x4 pad output and cropped incoming grad match hand values',
            (if okBw then ('grad=' .. tostring(xp.grad)) else tostring(errBw)))
        local modes = { "replicate", "reflect", "circular" }
        local allRaise = true
        local xm = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }); xm.requires_grad = true
        for _, mode in ipairs(modes) do
            local okPad = pcall(function() return Functional.pad(xm, { 1, 1, 1, 1 }, mode) end)
            if okPad then allRaise = false end
        end
        check(allRaise, '223: non-constant pad modes still raise on a grad-tracking input', '')
        local xfd = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }, nil, "float64"); xfd.requires_grad = true
        Functional.pad(xfd, { 1, 1, 1, 1 }, "constant", 9):pow(2):sum():backward()
        local function padLoss(vals: { number }): number
            return Functional.pad(SC.tensor(vals, { 1, 1, 2, 2 }, nil, "float64"), { 1, 1, 1, 1 }, "constant", 9):pow(2):sum():item()
        end
        local hfd = 1e-3
        local fdMax = 0
        for i = 1, 4 do
            local vp = { 1, 2, 3, 4 }; local vm = { 1, 2, 3, 4 }
            vp[i] += hfd; vm[i] -= hfd
            local fd = (padLoss(vp) - padLoss(vm)) / (2 * hfd)
            fdMax = math.max(fdMax, math.abs(fd - xfd.grad:get({ 1, 1, 1 + (i - 1) // 2, 1 + (i - 1) % 2 })))
        end
        check(fdMax < 1e-4, '223: constant pad gradient matches central finite differences', string.format('fdMax=%.2e', fdMax))
        local xd = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        local yd = Functional.pad(xd, { 1, 1, 1, 1 }, "constant", 9)
        check(valsEq(yd, wantY), '223: detached constant pad still materializes the same 4x4 output', '')
    end
    do
        local Functional = require(script.Parent.NN.Functional)
        local function maxDiff(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            local af, bf = a:flatten(), b:flatten()
            local m = 0
            for i = 1, af.numel do m = math.max(m, math.abs(af:get({ i }) - bf:get({ i }))) end
            return m
        end
        local function runGrad(xVals: { number }, xShape: { number }, wVals: { number }, wShape: { number }, stride: TypesMod.RuntimeValue, padding: TypesMod.RuntimeValue, dilation: TypesMod.RuntimeValue, outPad: TypesMod.RuntimeValue, useRef: boolean, dtype: string?): (TypesMod.RuntimeValue, TypesMod.RuntimeValue)
            local x; local w
            if dtype ~= nil then
                x = SC.tensor(xVals, xShape, nil, dtype); w = SC.tensor(wVals, wShape, nil, dtype)
            else
                x = SC.tensor(xVals, xShape); w = SC.tensor(wVals, wShape)
            end
            x.requires_grad = true; w.requires_grad = true
            local prev = rawget(_G, "__lewaTorchConvTransposeBwdRef")
            if useRef then rawset(_G, "__lewaTorchConvTransposeBwdRef", true) else rawset(_G, "__lewaTorchConvTransposeBwdRef", nil) end
            local ok, err = pcall(function()
                local y
                if #xShape == 4 then
                    y = Functional.conv_transpose2d(x, w, nil, stride, padding, outPad, 1, dilation)
                else
                    y = Functional.conv_transpose3d(x, w, nil, stride, padding, outPad, 1, dilation)
                end
                y:sum():backward()
            end)
            rawset(_G, "__lewaTorchConvTransposeBwdRef", prev)
            if not ok then error(err) end
            return x.grad, w.grad
        end
        local x2 = { 1, 2, 3, 4, 5, 6, 7, 8 }
        local w2 = { 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5, 0.2, 0.3, -0.4, 0.6 }
        local cases = {
            { "2d s1 p0", { 1, 1, 2, 4 }, x2, { 1, 1, 2, 6 }, w2, 1, 0, 1, 0 },
            { "2d s1 p1", { 1, 1, 2, 4 }, x2, { 1, 1, 2, 6 }, w2, 1, 1, 1, 0 },
            { "2d s2", { 1, 1, 2, 2 }, { 1, 2, 3, 4 }, { 1, 1, 2, 2 }, { 1, -0.5, 2, 0.25 }, 2, 0, 1, 0 },
            { "2d s3", { 1, 1, 2, 2 }, { 1, 2, 3, 4 }, { 1, 1, 2, 2 }, { 1, -0.5, 2, 0.25 }, 3, 0, 1, 0 },
            { "2d 3x2", { 1, 1, 2, 2 }, { 1, 2, 3, 4 }, { 1, 1, 3, 2 }, { 1, 2, -1, 0.5, 0.25, -0.75 }, 1, 0, 1, 0 },
            { "3d s1", { 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 2, 2 }, { 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5 }, 1, 0, 1, 0 },
            { "3d s2 p1", { 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 2, 2 }, { 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5 }, 2, 1, 1, 0 },
        }
        local xb, wb = {}, {}
        for i = 1, 16 do xb[i] = ((i * 7) % 11 - 5) / 4 end
        for i = 1, 24 do wb[i] = ((i * 5) % 13 - 6) / 3 end
        table.insert(cases, { "2d N2 Cin2 Cout3 dil2", { 2, 2, 2, 2 }, xb, { 2, 3, 2, 2 }, wb, 2, 1, 2, 0 })
        local parityOk = true
        local worstParity = 0
        for _, c in ipairs(cases) do
            local dxN, dwN = runGrad(c[3], c[2], c[5], c[4], c[6], c[7], c[8], c[9], false, nil)
            local dxR, dwR = runGrad(c[3], c[2], c[5], c[4], c[6], c[7], c[8], c[9], true, nil)
            local d = math.max(maxDiff(dxN, dxR), maxDiff(dwN, dwR))
            worstParity = math.max(worstParity, d)
            if d ~= 0 then parityOk = false end
        end
        check(parityOk, '224: span conv_transpose backward matches get/set reference exactly on eight 2D/3D cases',
            string.format('worstDiff=%.2e', worstParity))
        -- 224 finite differences (float64, weighted linear loss) for 2-D and 3-D
        local maskVals2 = {}
        for i = 1, 4 do maskVals2[i] = (i % 5) - 2 end
        local function fd2(vals: { number }, isWeight: boolean): number
            local x = SC.tensor(vals, { 1, 1, 2, 2 }, nil, "float64")
            local w = SC.tensor({ 1, 0.5, -1, 2 }, { 1, 1, 2, 2 }, nil, "float64")
            if isWeight then x = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }, nil, "float64"); w = SC.tensor(vals, { 1, 1, 2, 2 }, nil, "float64") end
            local y = Functional.conv_transpose2d(x, w, nil, 2, 1, 0, 1, 1)
            local m = SC.tensor(maskVals2, { 1, 1, 2, 2 }, nil, "float64")
            return y:mul(m):sum():item()
        end
        local xf = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }, nil, "float64"); xf.requires_grad = true
        local wf = SC.tensor({ 1, 0.5, -1, 2 }, { 1, 1, 2, 2 }, nil, "float64"); wf.requires_grad = true
        Functional.conv_transpose2d(xf, wf, nil, 2, 1, 0, 1, 1):mul(SC.tensor(maskVals2, { 1, 1, 2, 2 }, nil, "float64")):sum():backward()
        local dxfd, dwfd = xf.grad, wf.grad
        local h = 1e-5
        local fdErr = 0
        for i = 1, 4 do
            local vp = { 1, 2, 3, 4 }; local vm = { 1, 2, 3, 4 }
            vp[i] += h; vm[i] -= h
            fdErr = math.max(fdErr, math.abs((fd2(vp, false) - fd2(vm, false)) / (2 * h) - dxfd:get({ 1, 1, 1 + (i - 1) // 2, 1 + (i - 1) % 2 })))
            local wp = { 1, 0.5, -1, 2 }; local wm = { 1, 0.5, -1, 2 }
            wp[i] += h; wm[i] -= h
            fdErr = math.max(fdErr, math.abs((fd2(wp, true) - fd2(wm, true)) / (2 * h) - dwfd:get({ 1, 1, 1 + (i - 1) // 2, 1 + (i - 1) % 2 })))
        end
        check(fdErr < 1e-5, '224: conv_transpose2d dx/dw match central finite differences (float64)', string.format('fdErr=%.2e', fdErr))
        local function fd3(vals: { number }, isWeight: boolean): number
            local x = SC.tensor(vals, { 1, 1, 2, 2, 2 }, nil, "float64")
            local w = SC.tensor({ 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5 }, { 1, 1, 2, 2, 2 }, nil, "float64")
            if isWeight then x = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 2, 2 }, nil, "float64"); w = SC.tensor(vals, { 1, 1, 2, 2, 2 }, nil, "float64") end
            return Functional.conv_transpose3d(x, w, nil, 1, 0, 0, 1, 1):pow(2):sum():item()
        end
        local x3f = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 2, 2 }, nil, "float64"); x3f.requires_grad = true
        local w3f = SC.tensor({ 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5 }, { 1, 1, 2, 2, 2 }, nil, "float64"); w3f.requires_grad = true
        Functional.conv_transpose3d(x3f, w3f, nil, 1, 0, 0, 1, 1):pow(2):sum():backward()
        local dx3fd, dw3fd = x3f.grad, w3f.grad
        local fd3Err = 0
        local x3v = { 1, 2, 3, 4, 5, 6, 7, 8 }
        local w3v = { 1, -0.5, 2, 0.25, 0.75, -1, 0.5, 1.5 }
        for i = 1, 8 do
            local xp = table.clone(x3v); local xm = table.clone(x3v)
            xp[i] += h; xm[i] -= h
            local d1 = 1 + (i - 1) // 4
            local h1 = 1 + ((i - 1) % 4) // 2
            local w1 = 1 + (i - 1) % 2
            fd3Err = math.max(fd3Err, math.abs((fd3(xp, false) - fd3(xm, false)) / (2 * h) - dx3fd:get({ 1, 1, d1, h1, w1 })))
            local wp = table.clone(w3v); local wm = table.clone(w3v)
            wp[i] += h; wm[i] -= h
            fd3Err = math.max(fd3Err, math.abs((fd3(wp, true) - fd3(wm, true)) / (2 * h) - dw3fd:get({ 1, 1, d1, h1, w1 })))
        end
        check(fd3Err < 1e-5, '224: conv_transpose3d dx/dw match central finite differences (float64)', string.format('fd3Err=%.2e', fd3Err))
        -- 225 outputPadding = 1 hand case
        local xp = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }); xp.requires_grad = true
        local wp = SC.tensor({ 1, 0.5, -1, 2 }, { 1, 1, 2, 2 }); wp.requires_grad = true
        local yp = Functional.conv_transpose2d(xp, wp, nil, 2, 0, 1, 1, 1)
        local want = { 1, 0.5, 2, 1, 0, -1, 2, -2, 4, 0, 3, 1.5, 4, 2, 0, -3, 6, -4, 8, 0, 0, 0, 0, 0, 0 }
        local yf = yp:flatten()
        local wantOk = yf.numel == 25
        for i = 1, 25 do if math.abs(yf:get({ i }) - want[i]) > 1e-5 then wantOk = false end end
        yp:sum():backward()
        local dx25 = xp.grad
        local dw25 = wp.grad
        local ok25 = true
        for i = 1, 4 do
            ok25 = ok25 and math.abs(dx25:flatten():get({ i }) - 2.5) < 1e-5 and math.abs(dw25:flatten():get({ i }) - 10) < 1e-5
        end
        -- trailing row/col carry no gradient: nonzero upstream there must leave dx/dw unchanged
        local xp2 = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 }); xp2.requires_grad = true
        local wp2 = SC.tensor({ 1, 0.5, -1, 2 }, { 1, 1, 2, 2 }); wp2.requires_grad = true
        local yp2 = Functional.conv_transpose2d(xp2, wp2, nil, 2, 0, 1, 1, 1)
        local mvals = {}
        for r = 1, 5 do for c = 1, 5 do mvals[(r - 1) * 5 + c] = if r == 5 or c == 5 then 99 else 0 end end
        local m25 = SC.tensor(mvals, { 1, 1, 5, 5 })
        yp2:mul(m25):sum():backward()
        local zero25 = SC.tensor({ 0, 0, 0, 0 }, { 1, 1, 2, 2 })
        local trailOk = maxDiff(xp2.grad, zero25) == 0 and maxDiff(wp2.grad, zero25) == 0
        check(#yp.shape == 4 and yp.shape[3] == 5 and yp.shape[4] == 5 and wantOk and ok25 and trailOk,
            '225: outputPadding=1 dims 5x5, hand forward/backward (dx 2.5, dw 10), trailing grad ignored for dx and dw',
            string.format('shape=%dx%d want=%s dxOk=%s trail=%s', yp.shape[3], yp.shape[4], tostring(wantOk), tostring(ok25), tostring(trailOk)))
    end
    -- Task 228: SpanIO refactor pins — four span users keep identical fast/slow output and
    -- the differentiable ops match central finite differences in float64.
    do
        local function tmax(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            local af, bf = a:flatten(), b:flatten()
            local m = 0
            for i = 1, af.numel do m = math.max(m, math.abs(af:get({ i }) - bf:get({ i }))) end
            return m
        end
        local function fastSlow(flag: string, fn: () -> TypesMod.RuntimeValue): TypesMod.RuntimeValue
            rawset(_G, flag, true)
            local okS, slow = pcall(fn)
            rawset(_G, flag, nil)
            local okF, fast = pcall(fn)
            if not okS or not okF then return nil end
            return tmax(slow, fast)
        end
        local z23 = function() return SC.tensor({ 0, 0, 0, 0, 0, 0 }, { 2, 3 }) end
        local sIdx = SC.tensor({ 1, 2, 1, 3, 1, 2 }, { 2, 3 })
        local sSrc = SC.tensor({ 0.5, 1.5, -0.25, 2, 0.75, -1 }, { 2, 3 })
        local saD = fastSlow("__lewaTorchScatterAddSlow", function() return z23():scatter_add(2, sIdx, sSrc) end)
        local iIdx = SC.tensor({ 1, 3 }, { 2 })
        local iSrc = SC.tensor({ 1.5, -2, 0.5, 3 }, { 2, 2 })
        local iaD = fastSlow("__lewaTorchIndexAddSlow", function() return z23():index_add(2, iIdx, iSrc) end)
        local bcD = fastSlow("__lewaTorchBincountSlow", function() return SC.tensor({ 0, 1, 1, 3, 3 }, { 5 }):bincount(5) end)
        local riD = fastSlow("__lewaTorchRepeatInterleaveSlow", function() return SC.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):repeat_interleave(2, 2) end)
        check(saD == 0 and iaD == 0 and bcD == 0 and riD == 0,
            '228: SpanIO users keep bit-identical fast/slow outputs (scatter_add, index_add, bincount, repeat_interleave)',
            string.format('diffs=%s,%s,%s,%s', tostring(saD), tostring(iaD), tostring(bcD), tostring(riD)))
        local h = 1e-5
        local mask6 = SC.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, nil, "float64")
        -- scatter_add gradients vs finite differences
        local xv = { 0, 0, 0, 0, 0, 0 }
        local sv = { 0.5, 1.5, -0.25, 2, 0.75, -1 }
        local function saLoss(xx: { number }, ss: { number }): number
            local x = SC.tensor(xx, { 2, 3 }, nil, "float64")
            local s2 = SC.tensor(ss, { 2, 3 }, nil, "float64")
            return x:scatter_add(2, sIdx, s2):mul(mask6):sum():item()
        end
        local xf = SC.tensor(xv, { 2, 3 }, nil, "float64"); xf.requires_grad = true
        local sf = SC.tensor(sv, { 2, 3 }, nil, "float64"); sf.requires_grad = true
        xf:scatter_add(2, sIdx, sf):mul(mask6):sum():backward()
        local saErr = 0
        for i = 1, 6 do
            local xp = table.clone(xv); local xm = table.clone(xv); xp[i] += h; xm[i] -= h
            local fd = (saLoss(xp, sv) - saLoss(xm, sv)) / (2 * h)
            saErr = math.max(saErr, math.abs(fd - xf.grad:flatten():get({ i })))
            local sp = table.clone(sv); local sm = table.clone(sv); sp[i] += h; sm[i] -= h
            fd = (saLoss(xv, sp) - saLoss(xv, sm)) / (2 * h)
            saErr = math.max(saErr, math.abs(fd - sf.grad:flatten():get({ i })))
        end
        check(saErr < 1e-5, '228: scatter_add input/src gradients match central finite differences', string.format('err=%.2e', saErr))
        -- index_add gradients vs finite differences
        local ixv = { 0, 0, 0, 0, 0, 0 }
        local isv = { 1.5, -2, 0.5, 3 }
        local function iaLoss(xx: { number }, ss: { number }): number
            local x = SC.tensor(xx, { 2, 3 }, nil, "float64")
            local s2 = SC.tensor(ss, { 2, 2 }, nil, "float64")
            return x:index_add(2, iIdx, s2):mul(mask6):sum():item()
        end
        local xfi = SC.tensor(ixv, { 2, 3 }, nil, "float64"); xfi.requires_grad = true
        local sfi = SC.tensor(isv, { 2, 2 }, nil, "float64"); sfi.requires_grad = true
        xfi:index_add(2, iIdx, sfi):mul(mask6):sum():backward()
        local iaErr = 0
        for i = 1, 6 do
            local xp = table.clone(ixv); local xm = table.clone(ixv); xp[i] += h; xm[i] -= h
            local fd = (iaLoss(xp, isv) - iaLoss(xm, isv)) / (2 * h)
            iaErr = math.max(iaErr, math.abs(fd - xfi.grad:flatten():get({ i })))
        end
        for i = 1, 4 do
            local sp = table.clone(isv); local sm = table.clone(isv); sp[i] += h; sm[i] -= h
            local fd = (iaLoss(ixv, sp) - iaLoss(ixv, sm)) / (2 * h)
            iaErr = math.max(iaErr, math.abs(fd - sfi.grad:flatten():get({ i })))
        end
        check(iaErr < 1e-5, '228: index_add input/src gradients match central finite differences', string.format('err=%.2e', iaErr))
        -- repeat_interleave gradients vs finite differences
        local rv = { 1, 2, 3, 4, 5, 6 }
        local rm = SC.tensor({ 1, -1, 2, 0.5, -2, 3, 1.5, -0.5, 2, -3, 0.25, 1 }, { 2, 6 }, nil, "float64")
        local function riLoss(vv: { number }): number
            local x = SC.tensor(vv, { 2, 3 }, nil, "float64")
            return x:repeat_interleave(2, 2):mul(rm):sum():item()
        end
        local rfi = SC.tensor(rv, { 2, 3 }, nil, "float64"); rfi.requires_grad = true
        rfi:repeat_interleave(2, 2):mul(rm):sum():backward()
        local riErr = 0
        for i = 1, 6 do
            local xp = table.clone(rv); local xm = table.clone(rv); xp[i] += h; xm[i] -= h
            local fd = (riLoss(xp) - riLoss(xm)) / (2 * h)
            riErr = math.max(riErr, math.abs(fd - rfi.grad:flatten():get({ i })))
        end
        check(riErr < 1e-5, '228: repeat_interleave gradients match central finite differences', string.format('err=%.2e', riErr))
    end
    -- Task 229: bincount Int64 fast path, weighted histograms and root wrapper.
    do
        local Enums = require(script.Parent.Types).Enums
        local function valsOf(t: TypesMod.RuntimeValue): { number }
            local f = t:flatten()
            local out = table.create(t.numel)
            for i = 1, t.numel do out[i] = f:get({ i }) end
            return out
        end
        local function sameVals(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            if a.numel ~= b.numel then return false end
            local af, bf = a:flatten(), b:flatten()
            for i = 1, a.numel do if af:get({ i }) ~= bf:get({ i }) then return false end end
            return true
        end
        local iv = { 0, 1, 1, 3, 3 }
        local xi = SC.tensor(iv, { 5 }, nil, "int64")
        local xf = SC.tensor(iv, { 5 })
        local h0 = rawget(_G, "__lewaTorchBincountFast") or 0
        local ci = xi:bincount(5)
        local hitI = (rawget(_G, "__lewaTorchBincountFast") or 0) - h0
        local cf = xf:bincount(5)
        local want = { 1, 2, 0, 2, 0 }
        local okC = #valsOf(ci) == 5
        for i = 1, 5 do if ci:get({ i }) ~= want[i] then okC = false end end
        check(okC and sameVals(ci, cf) and hitI > 0,
            '229: Int64 input counts bit-identical to f32 input and takes the fast path',
            string.format('hit=%d ci=%s', hitI, table.concat(valsOf(ci), ',')))
        local ci8 = SC.tensor({ 2, 0, 2 }, { 3 }, nil, "int64"):bincount(8)
        local ok8 = ci8.numel == 8 and ci8:get({ 1 }) == 1 and ci8:get({ 3 }) == 2
        for i = 1, 8 do if i ~= 1 and i ~= 3 and ci8:get({ i }) ~= 0 then ok8 = false end end
        local negOk = pcall(function() return SC.tensor({ -1, 0 }, { 2 }, nil, "int64"):bincount() end)
        check(ok8 and not negOk, '229: Int64 bincount respects minlength and rejects negative values', '')
        local wts = SC.tensor({ 0.5, 1.5, -2, 4 }, { 4 }, nil, "float64")
        local wx = SC.tensor({ 0, 1, 1, 3 }, { 4 })
        local wo = wx:bincount(5, wts)
        local wantW = { 0.5, -0.5, 0, 4, 0 }
        local okW = wo.numel == 5 and wo.dtype == Enums.DType.Float64
        for i = 1, 5 do if math.abs(wo:get({ i }) - wantW[i]) > 1e-12 then okW = false end end
        rawset(_G, "__lewaTorchBincountSlow", true)
        local okSlowCall, wSlow = pcall(function() return SC.tensor({ 0, 1, 1, 3 }, { 4 }):bincount(5, wts) end)
        rawset(_G, "__lewaTorchBincountSlow", nil)
        check(okW and okSlowCall and sameVals(wo, wSlow),
            '229: weighted Float64 histogram exact and fast-vs-slow identical',
            string.format('vals=%s', table.concat(valsOf(wo), ',')))
        local wf32 = SC.tensor({ 0, 0, 0, 3 }, { 4 })
        local wc = SC.tensor({ 1e8, 1, -1e8, 0.5 }, { 4 })
        local wfast = wf32:bincount(4, wc)
        rawset(_G, "__lewaTorchBincountSlow", true)
        local okWF, wslow = pcall(function() return SC.tensor({ 0, 0, 0, 3 }, { 4 }):bincount(4, wc) end)
        rawset(_G, "__lewaTorchBincountSlow", nil)
        local wnBase = SC.tensor({ 0.5, 99, 1.5, 99, -2, 99, 4, 99 }, { 4, 2 })
        local wn = wnBase:select(2, 1)
        local wnon = wx:bincount(5, wn)
        check(okWF and sameVals(wfast, wslow) and sameVals(wnon, wo),
            '229: Float32 weighted rounding and non-contiguous weights match the slow/contiguous paths',
            string.format('f32=%s', table.concat(valsOf(wfast), ',')))
        local rootW = SC.bincount(wx, wts, 5)
        local badW = pcall(function() return SC.tensor({ 0, 1, 1 }, { 3 }):bincount(nil, SC.tensor({ 1, 2 }, { 2 })) end)
        check(sameVals(rootW, wo) and not badW,
            '229: root bincount(input, weights, minlength) maps to the weighted method; wrong weight shape raises', '')
        local wgrad = SC.tensor({ 0.5, 1.5, -2, 4 }, { 4 }, nil, "float64")
        wgrad.requires_grad = true
        local wng = wx:bincount(nil, wgrad)
        check(wng.requires_grad ~= true,
            '229: weighted bincount stays non-differentiable (bincount has no gradient by design)', '')
        local okEx, errEx = pcall(function() return wx:bincount(5, nil, 99) end)
        local okRootEx, errRootEx = pcall(function() return SC.bincount(wx, nil, 5, 99) end)
        local exMsg = "extra arguments are not accepted"
        check(not okEx and not okRootEx and tostring(errEx):find(exMsg, 1, true) ~= nil
            and tostring(errRootEx):find(exMsg, 1, true) ~= nil,
            '229: extra bincount arguments are rejected with the documented error',
            tostring(errEx) .. ' | ' .. tostring(errRootEx))
    end
    -- Task 232: SpanEligibility shared geometry and its guard.
    do
        local SE = require(script.Parent.Core.Tensor.Op.SpanEligibility)
        local g1 = SE.Forward({ 2, 3, 4 }, { 2, 2, 3 }, 2)
        local ok1 = g1 ~= nil and g1.mid == 3 and g1.inner == 4 and g1.idxInner == 3 and g1.idLen == 2 and g1.midInner == 12
        local g2 = SE.Forward({ 2, 3, 4 }, { 2, 2, 4 }, 2)
        local ok2 = g2 ~= nil and g2.idxInner == 4 and g2.inner == 4
        local gPartial = SE.Forward({ 2, 3, 4 }, { 2, 2, 1 }, 2)
        local gBad = SE.Forward({ 2, 3, 2 }, { 2, 3, 3 }, 2)
        local gNdim = SE.Forward({ 2, 3, 4 }, { 2, 4 }, 2)
        check(ok1 and ok2 and gPartial ~= nil and gPartial.idxInner == 1 and gBad == nil and gNdim == nil,
            '232: SpanEligibility derives geometry and rejects unmappable index trailing extents',
            string.format('g1=%s g2=%s bad=%s ndim=%s', tostring(ok1), tostring(ok2), tostring(gBad), tostring(gNdim)))
    end
    -- Task 237: cdist/pdist finite-difference gradients on two-point sets (p=2).
    do
        local m2 = SC.tensor({ 1, -2, 0.5, 3 }, { 2, 2 }, nil, "float64")
        local av = { 1, 2, 4, 6 }
        local bv = { 0, 0, 3, 5 }
        local function cdLoss(aa: { number }, bb: { number }): number
            local a = SC.tensor(aa, { 2, 2 }, nil, "float64")
            local b = SC.tensor(bb, { 2, 2 }, nil, "float64")
            return a:cdist(b):mul(m2):sum():item()
        end
        local a = SC.tensor(av, { 2, 2 }, nil, "float64"); a.requires_grad = true
        local b = SC.tensor(bv, { 2, 2 }, nil, "float64"); b.requires_grad = true
        a:cdist(b):mul(m2):sum():backward()
        local h = 1e-5
        local cdErr = 0
        for i = 1, 4 do
            local ap = table.clone(av); local am = table.clone(av); ap[i] += h; am[i] -= h
            local fd = (cdLoss(ap, bv) - cdLoss(am, bv)) / (2 * h)
            cdErr = math.max(cdErr, math.abs(fd - a.grad:flatten():get({ i })))
            local bp = table.clone(bv); local bm = table.clone(bv); bp[i] += h; bm[i] -= h
            fd = (cdLoss(av, bp) - cdLoss(av, bm)) / (2 * h)
            cdErr = math.max(cdErr, math.abs(fd - b.grad:flatten():get({ i })))
        end
        local xv = { 0, 0, 3, 4, 6, 0 }
        local m3 = SC.tensor({ 1, -2, 3 }, { 3 }, nil, "float64")
        local function pdLoss(xx: { number }): number
            local x = SC.tensor(xx, { 3, 2 }, nil, "float64")
            return x:pdist():mul(m3):sum():item()
        end
        local x = SC.tensor(xv, { 3, 2 }, nil, "float64"); x.requires_grad = true
        x:pdist():mul(m3):sum():backward()
        local pdErr = 0
        for i = 1, 6 do
            local xp = table.clone(xv); local xm = table.clone(xv); xp[i] += h; xm[i] -= h
            local fd = (pdLoss(xp) - pdLoss(xm)) / (2 * h)
            pdErr = math.max(pdErr, math.abs(fd - x.grad:flatten():get({ i })))
        end
        check(cdErr < 1e-5 and pdErr < 1e-5,
            '237: cdist/pdist p=2 gradients match central finite differences',
            string.format('cdErr=%.2e pdErr=%.2e', cdErr, pdErr))
    end
    -- Task 238: where backward selects one branch only and requires a Bool condition.
    do
        local Enums = require(script.Parent.Types).Enums
        local cond = SC.tensor({ 1, 0, 1, 0 }, { 2, 2 }, nil, Enums.DType.Bool)
        local xv = { 1, 2, 3, 4 }
        local yv = { -1, -2, -3, -4 }
        local mask = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 }, nil, "float64")
        local function wLoss(xx: { number }, yy: { number }): number
            local x = SC.tensor(xx, { 2, 2 }, nil, "float64")
            local y = SC.tensor(yy, { 2, 2 }, nil, "float64")
            return x:where(cond, y):mul(mask):sum():item()
        end
        local x = SC.tensor(xv, { 2, 2 }, nil, "float64"); x.requires_grad = true
        local y = SC.tensor(yv, { 2, 2 }, nil, "float64"); y.requires_grad = true
        x:where(cond, y):mul(mask):sum():backward()
        local h = 1e-5
        local wErr = 0
        for i = 1, 4 do
            local xp = table.clone(xv); local xm = table.clone(xv); xp[i] += h; xm[i] -= h
            local fd = (wLoss(xp, yv) - wLoss(xm, yv)) / (2 * h)
            wErr = math.max(wErr, math.abs(fd - x.grad:flatten():get({ i })))
            local yp = table.clone(yv); local ym = table.clone(yv); yp[i] += h; ym[i] -= h
            fd = (wLoss(xv, yp) - wLoss(xv, ym)) / (2 * h)
            wErr = math.max(wErr, math.abs(fd - y.grad:flatten():get({ i })))
        end
        local nonBool = pcall(function()
            return SC.tensor(xv, { 2, 2 }):where(SC.tensor({ 1, 0, 1, 0 }, { 2, 2 }), SC.tensor(yv, { 2, 2 }))
        end)
        local gx, gy = x.grad:flatten(), y.grad:flatten()
        local selOk = gx:get({ 1 }) == 1 and gx:get({ 2 }) == 0 and gx:get({ 3 }) == 3 and gx:get({ 4 }) == 0
            and gy:get({ 1 }) == 0 and gy:get({ 2 }) == 2 and gy:get({ 3 }) == 0 and gy:get({ 4 }) == 4
        check(wErr < 1e-5 and selOk and not nonBool,
            '238: where gradient flows only to the selected branch and rejects a non-Bool condition',
            string.format('wErr=%.2e sel=%s nonBool=%s', wErr, tostring(selOk), tostring(nonBool)))
    end
    -- Task 240: public ctc_loss gradient finite difference on a tiny two-label sequence (blank 1, labels 2 and 3).
    do
        local F = require(script.Parent.NN.Functional)
        local scores = SC.tensor({
            0.20, -0.40, 0.50,
            -0.30, 0.10, 0.60,
            0.40, -0.20, 0.30,
            0.10, 0.50, -0.60,
        }, { 4, 1, 3 }, nil, "float64")
        local lp = F.log_softmax(scores, 3)
        lp.requires_grad = true
        local tg = SC.tensor({ 2, 3 }, { 1, 2 })
        local il = SC.tensor({ 4 }, { 1 })
        local tl = SC.tensor({ 2 }, { 1 })
        local out = SC.ctc_loss(lp, tg, il, tl, 1, "none")
        local loss = SC.ctc_loss(lp, tg, il, tl, 1, "sum")
        loss:backward()
        local g = lp.grad
        local h = 1e-5
        local fdErr, gsum = 0, 0
        for t = 1, 4 do
            for c = 1, 3 do
                local orig = lp:get({ t, 1, c })
                lp:set_({ t, 1, c }, orig + h)
                local plus = SC.ctc_loss(lp, tg, il, tl, 1, "sum"):item()
                lp:set_({ t, 1, c }, orig - h)
                local minus = SC.ctc_loss(lp, tg, il, tl, 1, "sum"):item()
                lp:set_({ t, 1, c }, orig)
                local gi = g:get({ t, 1, c })
                fdErr = math.max(fdErr, math.abs((plus - minus) / (2 * h) - gi))
                gsum += gi
            end
        end
        local okShape = g.shape[1] == 4 and g.shape[2] == 1 and g.shape[3] == 3
        -- Shifting every class log-prob at one timestep by s scales every alignment by e^s, so the loss falls by s:
        -- the class-axis gradient sums to -1 per timestep (-4 here).
        check(fdErr < 1e-6 and math.abs(gsum + 4) < 1e-6 and okShape and out.numel == 1,
            '240: ctc_loss backward matches a central finite difference on a two-label sequence',
            string.format('fdErr=%.2e gsum=%.2e shape=%s outNumel=%d', fdErr, gsum, tostring(okShape), out.numel))
    end
    -- Task 241: addmm gradient with non-default alpha and beta. Forward values are pinned by task 576 (VE3) and the
    -- chunk path by task 174ed (VE4); the backward scaling was only pinned with the default coefficients.
    do
        local function mk64(vals: { number }, shape: { number }): TypesMod.RuntimeValue
            return SC.tensor(vals, shape, nil, "float64")
        end
        local self = mk64({ 10, 20, 30, 40 }, { 2, 2 }); self.requires_grad = true
        local m1 = mk64({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }); m1.requires_grad = true
        local m2 = mk64({ 1, 0, 2, -1, 0, 1 }, { 3, 2 }); m2.requires_grad = true
        local w = mk64({ 1, 2, 3, 4 }, { 2, 2 })
        local out = self:addmm(m1, m2, 2, 3)
        out:mul(w):sum():backward()
        local function close(a: TypesMod.RuntimeValue, b: { number }): boolean
            local f = a:flatten()
            for i = 1, #b do
                if math.abs(f:get({ i }) - b[i]) > 1e-9 then return false end
            end
            return true
        end
        local fwdOk = math.abs(out:get({ 1, 1 }) - 40) < 1e-9 and math.abs(out:get({ 1, 2 }) - 62) < 1e-9
            and math.abs(out:get({ 2, 1 }) - 118) < 1e-9 and math.abs(out:get({ 2, 2 }) - 122) < 1e-9
        local gradOk = close(self.grad, { 3, 6, 9, 12 }) and close(m1.grad, { 2, 0, 4, 6, 4, 8 })
            and close(m2.grad, { 26, 36, 34, 48, 42, 60 })
        -- beta = 0 drops the bias from the graph entirely: self gets no gradient, the product keeps alpha * W.
        local self0 = mk64({ 10, 20, 30, 40 }, { 2, 2 }); self0.requires_grad = true
        local m10 = mk64({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }); m10.requires_grad = true
        local m20 = mk64({ 1, 0, 2, -1, 0, 1 }, { 3, 2 }); m20.requires_grad = true
        local out0 = self0:addmm(m10, m20, 2, 0)
        out0:sum():backward()
        local zeroOk = math.abs(out0:get({ 1, 1 }) - 10) < 1e-9 and self0.grad == nil
            and math.abs(m10.grad:get({ 1, 1 }) - 2) < 1e-9 and math.abs(m20.grad:get({ 1, 1 }) - 10) < 1e-9
        check(fwdOk and gradOk and zeroOk,
            '241: addmm with non-default alpha/beta scales self by beta and m1/m2 by alpha in backward',
            string.format('fwd=%s grad=%s beta0=%s', tostring(fwdOk), tostring(gradOk), tostring(zeroOk)))
    end
    -- Tasks 332/333: topk/sort gradient pins (task 190) and the indices graph decision.
    do
        local DType = require(script.Parent.Types).Enums.DType
        local vals = {}
        for i = 1, 32 do vals[i] = i end
        local function flatErr(actual: TypesMod.RuntimeValue, ref: { number }, n: number): number
            local m = 0
            for i = 1, n do m = math.max(m, math.abs(actual:get({ i }) - ref[i])) end
            return m
        end
        -- dim = 2, weighted grads 1..12 against a hand scatter loop.
        local x = SC.tensor(vals, { 4, 8 }); x.requires_grad = true
        local v, idx = x:topk(3, 2, true, true)
        check(v.requires_grad == true and v._op == 'topk' and idx.requires_grad == false and idx._op == nil,
            '332: topk values carry the graph while indices never do (requires_grad=false, _op=nil)',
            string.format('v.req=%s v._op=%s idx.req=%s idx._op=%s', tostring(v.requires_grad), tostring(v._op), tostring(idx.requires_grad), tostring(idx._op)))
        check(idx.dtype == DType.Int64 and idx.numel == 12,
            '332: topk indices are Int64 integers, so no gradient can flow through them', tostring(idx.dtype))
        local w = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 4, 3 })
        v:mul(w):sum():backward()
        local ref = {}
        for i = 1, 32 do ref[i] = 0 end
        for r = 1, 4 do
            for c = 1, 3 do
                local win = idx:get({ r, c })
                ref[(r - 1) * 8 + win] += w:get({ r, c })
            end
        end
        local refErr, gsum = 0, 0
        for i = 1, 32 do
            local g = x.grad:get({ math.floor((i - 1) / 8) + 1, ((i - 1) % 8) + 1 })
            refErr = math.max(refErr, math.abs(g - ref[i]))
            gsum += g
        end
        check(refErr == 0 and gsum == 78,
            '333: topk(3, dim=2) weighted gradient equals the hand-built scatter reference (4x8)',
            string.format('refErr=%.2e gsum=%s', refErr, tostring(gsum)))
        -- dim = 1.
        local x2 = SC.tensor(vals, { 4, 8 }); x2.requires_grad = true
        local v2, idx2 = x2:topk(2, 1, true, true)
        local w2v = {}
        for i = 1, 16 do w2v[i] = i end
        local w2 = SC.tensor(w2v, { 2, 8 })
        v2:mul(w2):sum():backward()
        local ref2 = {}
        for i = 1, 32 do ref2[i] = 0 end
        for c = 1, 8 do
            for r = 1, 2 do
                ref2[(idx2:get({ r, c }) - 1) * 8 + c] += w2:get({ r, c })
            end
        end
        local refErr2 = 0
        for i = 1, 4 do
            for j = 1, 8 do refErr2 = math.max(refErr2, math.abs(x2.grad:get({ i, j }) - ref2[(i - 1) * 8 + j])) end
        end
        check(refErr2 == 0, '333: topk(2, dim=1) gradient equals the hand-built scatter reference', string.format('refErr=%.2e', refErr2))
        -- Strided (:t()) input at dim = 1.
        local base = SC.tensor(vals, { 4, 8 })
        local xt = base:t()
        xt.requires_grad = true
        local v3, idx3 = xt:topk(2, 1, true, true)
        v3:sum():backward()
        local refErr3, stridedOk = -1, xt.grad ~= nil
        if stridedOk then
            local ref3 = {}
            for i = 1, 32 do ref3[i] = 0 end
            for c = 1, 4 do
                for r = 1, 2 do
                    ref3[(idx3:get({ r, c }) - 1) * 4 + c] += 1
                end
            end
            refErr3 = 0
            for i = 1, 8 do
                for j = 1, 4 do refErr3 = math.max(refErr3, math.abs(xt.grad:get({ i, j }) - ref3[(i - 1) * 4 + j])) end
            end
        end
        check(stridedOk and refErr3 == 0 and xt.grad:sum():item() == 8,
            '333: topk on a strided :t() input at dim=1 matches the hand scatter reference',
            string.format('gradNil=%s refErr=%.2e', tostring(xt.grad == nil), refErr3))
        -- sort gradients: every source element appears once, so every grad is exactly 1.
        local xs = SC.tensor(vals, { 4, 8 }); xs.requires_grad = true
        local sv = xs:sort(2, true)
        sv:sum():backward()
        local sortErr = 0
        for i = 1, 32 do sortErr = math.max(sortErr, math.abs(xs.grad:get({ math.floor((i - 1) / 8) + 1, ((i - 1) % 8) + 1 }) - 1)) end
        check(sortErr == 0, '333: sort(dim=2) gradient is exactly 1 for every entry', string.format('err=%.2e', sortErr))
        -- Detached input: no graph at all.
        local xd = SC.tensor(vals, { 4, 8 })
        local vd, idd = xd:topk(3, 2)
        check(vd.requires_grad == false and vd._op == nil and idd.requires_grad == false and idd._op == nil,
            '333: detached topk input builds no graph',
            string.format('v.req=%s v._op=%s idx.req=%s idx._op=%s', tostring(vd.requires_grad), tostring(vd._op), tostring(idd.requires_grad), tostring(idd._op)))
    end
    -- Task 386: setSeed stores and seeds; getSeed reports the stored value.
    do
        local prev = SC.getSeed()
        SC.setSeed(123456789)
        check(SC.getSeed() == 123456789, '386: getSeed returns the value set by setSeed', tostring(SC.getSeed()))
        SC.seed(4242)
        check(SC.getSeed() == 4242, '386: seed(n) stores the seed too', tostring(SC.getSeed()))
        local okNeg = pcall(function() SC.setSeed(-1) end)
        local okFrac = pcall(function() SC.setSeed(1.5) end)
        local okStr = pcall(function() SC.setSeed('7') end)
        check(not okNeg and not okFrac and not okStr, '386: setSeed rejects negative, fractional and non-number values', '')
        if prev ~= nil then SC.setSeed(prev) else SC.setSeed(0) end
    end
    -- Tasks 370/454: 1-D prompt parity and eval-mode generation.
    do
        local Enums = require(script.Parent.Types).Enums
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 1, 1, 8, 0.5, false, 0)
        local ids2 = SC.tensor({ 2, 4, 6 }, { 1, 3 }, nil, Enums.DType.Int64)
        local ids1 = SC.tensor({ 2, 4, 6 }, { 3 }, nil, Enums.DType.Int64)
        local out2 = model:generate(ids2, 4, { topK = 4, rng = sequenceRng(0.07, 0.37) })
        local out1 = model:generate(ids1, 4, { topK = 4, rng = sequenceRng(0.07, 0.37) })
        local same = out1.ndim == 1 and out1.shape[1] == 7
        if same then
            for t = 1, 7 do
                if out1:get({ t }) ~= out2:get({ 1, t }) then same = false end
            end
        end
        check(same, '370: a 1-D prompt gives the same tokens as the 2-D row and keeps shape [T + maxNew]',
            string.format('ndim=%d len=%s', out1.ndim, tostring(out1.shape[1])))
        local outS, lens = model:generate(ids1, 4, { topK = 1, stopId = 1 })
        check(outS.ndim == 1 and type(lens) == 'table' and lens[1] ~= nil,
            '370: a 1-D prompt with stopId still returns a 1-D sequence and per-row lengths', '')
        local okBadNdim = pcall(function() return model:generate(SC.tensor({ 1, 2 }, { 1, 1, 2 }, nil, Enums.DType.Int64), 1) end)
        check(not okBadNdim, '370: a 3-D prompt is still rejected', '')
        -- 454: dropout 0.5 is active in training, so two raw forwards differ; generate forces eval.
        model:train(true)
        local f1 = model:forward(ids2).logits
        local f2 = model:forward(ids2).logits
        local diff = 0
        for t = 1, 3 do
            for v = 1, 8 do
                if f1:get({ 1, t, v }) ~= f2:get({ 1, t, v }) then diff += 1 end
            end
        end
        check(diff > 0, '454: dropout = 0.5 makes two training-mode forwards differ', tostring(diff))
        local a = model:generate(ids2, 4, { topK = 4, rng = sequenceRng(0.11, 0.37) })
        local b = model:generate(ids2, 4, { topK = 4, rng = sequenceRng(0.11, 0.37) })
        local sameTrain = a.shape[2] == b.shape[2]
        if sameTrain then
            for t = 1, a.shape[2] do
                if a:get({ 1, t }) ~= b:get({ 1, t }) then sameTrain = false end
            end
        end
        check(sameTrain, '454: generate is deterministic with dropout = 0.5 while the model is in training mode', '')
        check(model:is_training() == true, '454: generate restores training mode after it returns', '')
        model:eval()
        model:generate(ids2, 2, { topK = 4, rng = sequenceRng(0.03, 0.37) })
        check(model:is_training() == false, '454: generate leaves eval mode unchanged', '')
        local okBadOpt = pcall(function() return model:generate(ids2, 1, { topk = 2 }) end)
        check(not okBadOpt, '454: generate still refuses unknown options', '')
    end
    -- Task 382: construction from independent rng streams, interleaved.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local Lin = require(script.Parent:FindFirstChild("Linear", true))
        local Emb = require(script.Parent:FindFirstChild("Embedding", true))
        local Conv = require(script.Parent:FindFirstChild("Conv2d", true))
        local Init = require(script.Parent:FindFirstChild("Initializers", true))
        local function equalParams(a, b)
            local sda, sdb = a:state_dict(), b:state_dict()
            local keys = {}
            local n = 0
            for k in pairs(sda) do keys[#keys + 1] = k end
            table.sort(keys)
            for k in pairs(sdb) do
                if sda[k] == nil then return false end
                n += 1
            end
            if n ~= #keys then return false end
            for i = 1, #keys do
                local x, y = sda[keys[i]], sdb[keys[i]]
                if x.numel ~= y.numel then return false end
                local xf, yf = x:reshape({ x.numel }), y:reshape({ y.numel })
                for j = 1, x.numel do
                    if xf:get({ j }) ~= yf:get({ j }) then return false end
                end
            end
            return true
        end
        local soloA = GPT.new(8, 8, 1, 1, 8, 0.1, false, 0, sequenceRng(0.101, 0.37))
        local soloB = GPT.new(8, 8, 1, 1, 8, 0.1, false, 0, sequenceRng(0.202, 0.37))
        local interA = GPT.new(8, 8, 1, 1, 8, 0.1, false, 0, sequenceRng(0.101, 0.37))
        local interB = GPT.new(8, 8, 1, 1, 8, 0.1, false, 0, sequenceRng(0.202, 0.37))
        check(equalParams(soloA, interA), '382: NanoGPT from stream A matches its solo build bit-for-bit after stream B was built', '')
        check(equalParams(soloB, interB), '382: NanoGPT from stream B matches its solo build bit-for-bit after stream A was built', '')
        check(equalParams(Lin.new(4, 3, true, sequenceRng(0.05, 0.37)), Lin.new(4, 3, true, sequenceRng(0.05, 0.37))), '382: Linear.new(..., rng) is reproducible', '')
        check(equalParams(Emb.new(6, 4, sequenceRng(0.09, 0.37)), Emb.new(6, 4, sequenceRng(0.09, 0.37))), '382: Embedding.new(..., rng) is reproducible', '')
        check(equalParams(Conv.new(2, 2, 2, 1, 0, true, sequenceRng(0.13, 0.37)), Conv.new(2, 2, 2, 1, 0, true, sequenceRng(0.13, 0.37))), '382: Conv2d.new(..., rng) is reproducible', '')
        local t1, t2 = SC.zeros({ 4 }), SC.zeros({ 4 })
        Init.uniform_(t1, 0, 1, sequenceRng(0.21, 0.37))
        Init.uniform_(t2, 0, 1, sequenceRng(0.21, 0.37))
        local initSame = t1.numel == t2.numel
        for i = 1, 4 do if t1:get({ i }) ~= t2:get({ i }) then initSame = false end end
        check(initSame, '382: nn.init uniform_ takes an rng and is reproducible', '')
        local okA = pcall(function() return Lin.new(2, 2, false, 5) end)
        local okB = pcall(function() return Emb.new(2, 2, 'rng') end)
        local okC = pcall(function() return Conv.new(1, 1, 2, 1, 0, false, 7) end)
        check(not okA and not okB and not okC, '382: a non-function rng is rejected by every constructor', '')
        local okBadRngInit = pcall(function() Init.uniform_(SC.zeros({ 2 }), 0, 1, 5) end)
        check(not okBadRngInit, '382: nn.init rejects a non-function rng', '')
    end

    -- Tasks 387/390: eval-mode forward is unaffected by reseeding after construction; dropout
    -- only acts in train mode (the 454 pins above show train-mode masks change the output).
    do
        local Enums = require(script.Parent.Types).Enums
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 1, 1, 8, 0.5, false, 0)
        model:eval()
        local ids = SC.tensor({ 2, 4, 6 }, { 1, 3 }, nil, Enums.DType.Int64)
        SC.setSeed(111)
        local a = model:forward(ids).logits
        SC.setSeed(222)
        local b = model:forward(ids).logits
        local seedFree = true
        for t = 1, 3 do
            for v = 1, 8 do
                if a:get({ 1, t, v }) ~= b:get({ 1, t, v }) then seedFree = false end
            end
        end
        check(seedFree, '390: eval-mode NanoGPT forward is unaffected by reseeding after construction', '')
        local hasDrop = model._modules["drop"] ~= nil and model._blocks[1]._modules["dropout1"] ~= nil
        check(hasDrop, '387: NanoGPT and GPTBlock carry Dropout modules that forward() applies', '')
    end

    -- Task 454 audit fix: a model with mixed child modes comes out of generate unchanged.
    do
        local Enums = require(script.Parent.Types).Enums
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 2, 1, 8, 0.5, false, 0)
        local ids = SC.tensor({ 2, 4, 6 }, { 1, 3 }, nil, Enums.DType.Int64)
        model:train(true)
        model._blocks[2]:eval()
        model:generate(ids, 2, { topK = 3, rng = sequenceRng(0.5, 0) })
        check(model:is_training() == true and model._blocks[1]:is_training() == true and model._blocks[2]:is_training() == false,
            '454: generate restores mixed train/eval child modes exactly', '')
        model:train(true)
    end

    -- Task 802: multi-actor computation pins (in-process runner, transport, template wiring,
    -- and DataParallel fallback accounting). Real Actor execution is also probed in Run mode.
    do
        local Transport = require(script.Parent.Parallel.Transport)
        local Runner = require(script.Parent.Parallel.ActorRunner)
        local DP = require(script.Parent.Parallel.DataParallel)
        local function enc(t: TypesMod.Tensor) return Transport.EncodeTensor(t) end
        local function dname(t: TypesMod.Tensor) return tostring(t.dtype) end
        local function md(a: TypesMod.Tensor, b: TypesMod.Tensor): number
            local x, y = a:to_table(), b:to_table()
            local d = 0
            for i = 1, #x do local v = math.abs(x[i] - y[i]); if v > d then d = v end end
            return d
        end
        local tpl = script.Parent.Parallel:FindFirstChild("LewaTorchWorkerTemplate")
        local tsrc = if tpl ~= nil and tpl:IsA("Script") then tpl.Source else ""
        check(tpl ~= nil and tpl:IsA("Script") and string.find(tsrc, "BindToMessageParallel", 1, true) ~= nil
            and string.find(tsrc, "ActorRunner", 1, true) ~= nil,
            '802: live worker template script is present and wired to BindToMessageParallel + ActorRunner',
            tostring(tpl and tpl.ClassName))
        local okPing, pingOk, pingPayload = pcall(Runner.ExecuteTask, { id = 0, kernel = "__ping" })
        check(okPing and pingOk == true and pingPayload == "pong", '802: ActorRunner ping returns pong', tostring(pingPayload))
        local A = SC.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        local B = SC.tensor({ 6, 5, 4, 3, 2, 1 }, { 2, 3 })
        local addRef = A:add(B)
        local okAdd, addPayload = Runner.ExecuteTask({ id = 1, kernel = "add", outShape = { 2, 3 },
            outDtypeName = dname(addRef), inputs = { enc(A), enc(B) }, workRange = { 0, 6 }, params = {} })
        local addGot = SC.zeros({ 2, 3 })
        if okAdd then Transport.WriteRange(addGot, 0, addPayload) end
        check(okAdd and md(addGot, addRef) == 0, '802: ActorRunner generic add matches same kernel', tostring(addPayload))
        local mulRef = A:mul(B)
        local okMul, mulPayload = Runner.ExecuteTask({ id = 2, kernel = "mul", outShape = { 2, 3 },
            outDtypeName = dname(mulRef), inputs = { enc(A), enc(B) }, workRange = { 0, 6 }, params = {} })
        local mulGot = SC.zeros({ 2, 3 })
        if okMul then Transport.WriteRange(mulGot, 0, mulPayload) end
        check(okMul and md(mulGot, mulRef) == 0, '802: ActorRunner generic mul matches same kernel', tostring(mulPayload))
        local W = SC.tensor({ 1, 0, 0, 1, 1, 1 }, { 3, 2 })
        local mmRef = A:matmul(W)
        local bid = Transport.CacheIdentity(W)
        local bkey = Transport.CacheKey(bid)
        local function mmTask(withPayload: boolean, id: number): TypesMod.ActorTask
            return { id = id, kind = "cached-mm", aPayload = enc(A),
                bPayload = if withPayload then enc(W) else nil,
                bRef = { key = bkey, uuid = bid.uuid, hver = bid.hver },
                outShape = { 2, 2 }, outDtypeName = dname(mmRef), params = {} }
        end
        local okMM, mmPayload = Runner.ExecuteCached(mmTask(true, 3))
        local mmGot = SC.zeros({ 2, 2 })
        if okMM then Transport.WriteRange(mmGot, 0, mmPayload) end
        check(okMM and md(mmGot, mmRef) == 0, '802: ActorRunner cached-mm matches matmul', tostring(mmPayload))
        local okMM2, mmPayload2 = Runner.ExecuteCached(mmTask(false, 4))
        local mmGot2 = SC.zeros({ 2, 2 })
        if okMM2 then Transport.WriteRange(mmGot2, 0, mmPayload2) end
        check(okMM2 and md(mmGot2, mmRef) == 0, '802: cached-mm second call reuses worker weight cache', tostring(mmPayload2))
        W:fill_(2)
        local bid2 = Transport.CacheIdentity(W)
        local bkey2 = Transport.CacheKey(bid2)
        local okStale, stalePayload = Runner.ExecuteCached({ id = 5, kind = "cached-mm", aPayload = enc(A),
            bRef = { key = bkey2, uuid = bid2.uuid, hver = bid2.hver },
            outShape = { 2, 2 }, outDtypeName = dname(mmRef), params = {} })
        check(not okStale and string.find(tostring(stalePayload), "cache-miss", 1, true) ~= nil,
            '802: mutated weight key misses worker cache', tostring(stalePayload))
        local mmRef2 = A:matmul(W)
        local okMM3, mmPayload3 = Runner.ExecuteCached({ id = 6, kind = "cached-mm", aPayload = enc(A),
            bPayload = enc(W), bRef = { key = bkey2, uuid = bid2.uuid, hver = bid2.hver },
            outShape = { 2, 2 }, outDtypeName = dname(mmRef2), params = {} })
        local mmGot3 = SC.zeros({ 2, 2 })
        if okMM3 then Transport.WriteRange(mmGot3, 0, mmPayload3) end
        check(okMM3 and md(mmGot3, mmRef2) == 0, '802: reshipped mutated weight matches new matmul', tostring(mmPayload3))
        local bias = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 })
        local addmmRef = bias:addmm(A, W, 2, 0.5)
        local okAM, amPayload = Runner.ExecuteCached({ id = 7, kind = "cached-addmm", aPayload = enc(A),
            bPayload = enc(W), sPayload = enc(bias), bRef = { key = bkey2, uuid = bid2.uuid, hver = bid2.hver },
            outShape = { 2, 2 }, outDtypeName = dname(addmmRef), params = { alpha = 2, beta = 0.5 } })
        local amGot = SC.zeros({ 2, 2 })
        if okAM then Transport.WriteRange(amGot, 0, amPayload) end
        check(okAM and md(amGot, addmmRef) == 0, '802: ActorRunner cached-addmm honours alpha and beta', tostring(amPayload))
        local Tr = SC.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):t()
        check(md(Transport.DecodeTensor(enc(Tr)), Tr) == 0, '802: Transport round-trips a transposed view', '')
        local oldT, oldB = DP.MAC_THRESHOLD, DP.WORKER_BYTES_BUDGET
        DP.MAC_THRESHOLD = 1
        DP.WORKER_BYTES_BUDGET = 1
        local fbStats0 = DP.Stats()
        local fb0 = fbStats0.fallback
        local P = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 }):set_config({ Parallel = { Workers = 2 } })
        local Q = SC.tensor({ 1, 0, 0, 1 }, { 2, 2 })
        local gotP = P:matmul(Q)
        local fbStats1 = DP.Stats()
        local fb1 = fbStats1.fallback
        DP.MAC_THRESHOLD, DP.WORKER_BYTES_BUDGET = oldT, oldB
        DP.Flush()
        local wantP = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 }):set_config({ Parallel = { Workers = 0 } }):matmul(Q)
        check(fb1 == fb0 + 1 and md(gotP, wantP) == 0, '802: DataParallel fallback increments Stats().fallback and keeps parity', tostring(fb1 - fb0))
        check(fbStats1.cacheHits == fbStats0.cacheHits and fbStats1.cacheMisses == fbStats0.cacheMisses
            and fbStats1.reshipped == fbStats0.reshipped,
            '804: DataParallel fallback leaves cache counters unchanged', '')
    end

    -- Task 804: DataParallel weight-cache accounting (the ship rule and the counter transitions).
    do
        local DP = require(script.Parent.Parallel.DataParallel)
        local s0 = DP.Stats()
        check(type(s0.cacheHits) == "number" and type(s0.cacheMisses) == "number" and type(s0.reshipped) == "number"
            and s0.cacheHits >= 0 and s0.cacheMisses >= 0 and s0.reshipped >= 0,
            '804: DataParallel.Stats reports numeric cacheHits, cacheMisses and reshipped', '')
        local pFirst = DP.WeightShipPlan(nil, 7)
        local pHit = DP.WeightShipPlan(7, 7)
        local pMut = DP.WeightShipPlan(6, 7)
        check(pFirst.ship == true and pFirst.reason == "first-use", '804: WeightShipPlan ships on first use', tostring(pFirst.reason))
        check(pHit.ship == false and pHit.reason == "hit", '804: WeightShipPlan hits when the sent version matches', tostring(pHit.reason))
        check(pMut.ship == true and pMut.reason == "mutated", '804: WeightShipPlan reships after a mutation', tostring(pMut.reason))
        local base = { cacheHits = 10, cacheMisses = 2, reshipped = 3 }
        local hit = DP.NextCacheAccounting(base, false, false)
        local reship = DP.NextCacheAccounting(base, true, false)
        local retry = DP.NextCacheAccounting(base, true, true)
        check(hit.cacheHits == 11 and hit.cacheMisses == 2 and hit.reshipped == 3,
            '804: a cached call counts one cache hit and no reship', tostring(hit.cacheHits))
        check(reship.cacheHits == 10 and reship.cacheMisses == 2 and reship.reshipped == 4,
            '804: a call that ships B counts one reship and no cache hit', tostring(reship.reshipped))
        check(retry.cacheHits == 10 and retry.cacheMisses == 3 and retry.reshipped == 4,
            '804: a cache-miss retry counts one miss and one reship', tostring(retry.cacheMisses))
        check(base.cacheHits == 10 and base.cacheMisses == 2 and base.reshipped == 3,
            '804: NextCacheAccounting leaves the previous counters untouched', '')
    end

    -- Tasks 378/379/396/562/563/570/571/572.
    do
        local Fn = require(script.Parent.NN.Functional)
        local Ck = require(script.Parent:FindFirstChild("Checkpoint"))
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local Enums = require(script.Parent.Types).Enums
        -- 378: force r >= untaken total with the last class already taken.
        local w378 = SC.tensor({ 0.4, 0.3, 0.3 }, { 3 })
        local seq378 = { 0.99, 1.0 }
        local s378 = 0
        local draw378 = Fn.multinomial(w378, 2, false, function() s378 += 1; return seq378[s378] end)
        local a378, b378 = draw378:get({ 1 }), draw378:get({ 2 })
        check(a378 == 3 and b378 == 2, '378: multinomial rounding fallback picks an untaken class', tostring(a378) .. ',' .. tostring(b378))
        -- 379: determinism for three model shapes, including a crop-path block_size.
        local function logitDiff(model, ids)
            local a = model:forward(ids).logits
            local b = model:forward(ids).logits
            local af, bf = a:reshape({ a.numel }), b:reshape({ b.numel })
            local d = 0
            for i = 1, a.numel do
                local v = math.abs(af:get({ i }) - bf:get({ i }))
                if v > d then d = v end
            end
            return d
        end
        local ids3 = SC.tensor({ 2, 4, 6 }, { 1, 3 }, nil, Enums.DType.Int64)
        local cropIds = SC.tensor({ 2, 4, 6, 1, 3, 5 }, { 1, 6 }, nil, Enums.DType.Int64)
        local cropTail = cropIds:narrow(2, 3, 4)
        local mA = GPT.new(8, 8, 1, 1, 8)
        local mB = GPT.new(8, 8, 2, 2, 8)
        local mC = GPT.new(8, 4, 1, 1, 8)
        check(logitDiff(mA, ids3) == 0, '379: default model logits are deterministic', '')
        check(logitDiff(mB, ids3) == 0, '379: n_layer=2 n_head=2 logits are deterministic', '')
        check(logitDiff(mC, cropTail) == 0, '379: small block_size crop-tail logits are deterministic', '')
        local g1 = mC:generate(cropIds, 2, { topK = 1, rng = sequenceRng(0.05, 0.37) })
        local g2 = mC:generate(cropIds, 2, { topK = 1, rng = sequenceRng(0.05, 0.37) })
        local cropSame = g1.shape[1] == g2.shape[1] and g1.shape[2] == g2.shape[2]
        if cropSame then
            for i = 1, g1.numel do
                if g1:reshape({ g1.numel }):get({ i }) ~= g2:reshape({ g2.numel }):get({ i }) then cropSame = false end
            end
        end
        check(cropSame, '379: generate with prompt longer than block_size is deterministic on the crop path', '')
        local cropLogits = mC:forward(cropTail).logits
        local bestV, bestVal = 1, -math.huge
        for v = 1, 8 do
            local val = cropLogits:get({ 1, 4, v })
            if val > bestVal then bestVal = val; bestV = v end
        end
        check(g1:get({ 1, 7 }) == bestV, '379: crop-path generate picks the crop-tail logits argmax', tostring(g1:get({ 1, 7 })) .. ' vs ' .. tostring(bestV))
        -- 396: every direct class required by Modules/init is in the aggregate.
        local Mods = SC.Modules
        local direct396 = { 'Module', 'Linear', 'Sequential', 'Embedding', 'ReLU', 'Gelu', 'Sigmoid', 'Tanh', 'SiLU', 'LeakyReLU', 'ELU', 'Softplus', 'Dropout', 'LayerNorm', 'RMSNorm', 'Softmax', 'Linear3d', 'MultiheadAttention', 'TransformerEncoderLayer', 'GPTBlock', 'Conv2d', 'LSTM' }
        local missing396 = {}
        for _, nm in ipairs(direct396) do
            if Mods[nm] == nil then table.insert(missing396, nm) end
        end
        check(#direct396 == 22 and #missing396 == 0, '396: Modules aggregate exposes all 22 direct module classes', table.concat(missing396, ','))
        check(Mods.Dropout ~= nil and Mods.LSTM ~= nil and Mods.RMSNorm ~= nil, '396: Modules aggregate has Dropout, LSTM and RMSNorm', '')
        -- 562: a model with an empty state dict round-trips with its config.
        local emptyModel = {
            state_dict = function() return {} end,
            vocab_size = 8, block_size = 4, n_layer = 1, n_head = 1, n_embd = 8,
        }
        local emptyState = Ck.save(emptyModel)
        local rtEmpty = Ck.decode(Ck.encode(emptyState))
        check(rtEmpty.model ~= nil and next(rtEmpty.model) == nil and rtEmpty.config ~= nil and rtEmpty.config.vocab_size == 8,
            '562: empty state_dict round-trips as an empty model plus config', tostring(rtEmpty.config and rtEmpty.config.vocab_size))
        local rtEmptyB = Ck.decodeBinary(Ck.encodeBinary(emptyState))
        check(rtEmptyB.model ~= nil and next(rtEmptyB.model) == nil and rtEmptyB.config ~= nil and rtEmptyB.config.vocab_size == 8,
            '562: empty checkpoint also round-trips through encodeBinary/decodeBinary', '')
        local loadedEmpty = nil
        local emptyTarget = {
            state_dict = function() return {} end,
            load_state_dict = function(_self, sd)
                loadedEmpty = sd
            end,
            vocab_size = 8, block_size = 4, n_layer = 1, n_head = 1, n_embd = 8,
        }
        Ck.load(emptyTarget, nil, nil, rtEmpty)
        check(loadedEmpty ~= nil and next(loadedEmpty) == nil, '562: load accepts the empty checkpoint instead of treating it as missing', '')
        -- 563: a negative __bin offset is refused by name.
        local badHeader = Ck.encode({ model = { w = { __bin = -4, numel = 1, shape = { 1 } } } })
        local badBlob = 'B1:' .. tostring(#badHeader) .. ':' .. badHeader .. string.rep('\0', 4)
        local okNegBin, errNegBin = pcall(function() return Ck.decodeBinary(badBlob) end)
        check(not okNegBin and string.find(tostring(errNegBin), 'negative', 1, true) ~= nil and string.find(tostring(errNegBin), '__bin', 1, true) ~= nil,
            '563: decodeBinary refuses a negative __bin offset by name', tostring(errNegBin):sub(1, 120))
        -- 570: catCopy fast path and legacy switch agree element for element.
        local prevStats570 = rawget(_G, '__lewaTorchCatStats')
        rawset(_G, '__lewaTorchCatStats', { fast = 0, generic = 0, copies = 0 })
        local a570 = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 })
        local b570 = SC.tensor({ 5, 6, 7, 8 }, { 2, 2 })
        local fast570 = a570:cat({ b570 }, 1)
        local stFast570 = rawget(_G, '__lewaTorchCatStats')
        rawset(_G, '__lewaTorchCatLegacy', true)
        local slow570 = a570:cat({ b570 }, 1)
        local stSlow570 = rawget(_G, '__lewaTorchCatStats')
        rawset(_G, '__lewaTorchCatLegacy', nil)
        rawset(_G, '__lewaTorchCatStats', prevStats570)
        local catAgree = fast570.shape[1] == 4 and fast570.shape[2] == 2 and slow570.shape[1] == 4 and slow570.shape[2] == 2
        local cf, cs = fast570:reshape({ 8 }), slow570:reshape({ 8 })
        for i = 1, 8 do
            if cf:get({ i }) ~= cs:get({ i }) then catAgree = false end
        end
        check(catAgree and stFast570.fast > 0 and stSlow570.generic > 0,
            '570: catCopy fast and __lewaTorchCatLegacy paths agree element for element',
            tostring(stFast570.fast) .. '/' .. tostring(stSlow570.generic))
        -- 571: stack refuses dim beyond ndim + 1 and names the error.
        local okStack571, errStack571 = pcall(function() return a570:stack({ b570 }, 5) end)
        check(not okStack571 and string.find(tostring(errStack571), 'dim out of range', 1, true) ~= nil,
            '571: stack dim beyond ndim + 1 is refused', tostring(errStack571):sub(1, 100))
        -- 572: cat names the disagreeing non-cat dim and both sizes.
        local m1572 = SC.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
        local m2572 = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 })
        local okCat572, errCat572 = pcall(function() return m1572:cat({ m2572 }, 1) end)
        check(not okCat572 and string.find(tostring(errCat572), 'cat shape mismatch dim 2: 3 vs 2', 1, true) ~= nil,
            '572: cat mismatch names dim and both sizes', tostring(errCat572):sub(1, 120))
        -- 561: strict framing refuses exactly one trailing newline.
        local text561 = Ck.encode({ model = { w = { 1 } } })
        local ok561, err561 = pcall(function() return Ck.decode(text561 .. '\n') end)
        check(not ok561 and string.find(tostring(err561), 'trailing', 1, true) ~= nil,
            '561: a trailing newline is refused deliberately by strict framing', tostring(err561):sub(1, 100))
        -- 564: optimizer state from a differently shaped model names m, v and velocity.
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local pA564 = TensorMod.new({ 4 })
        local pB564 = TensorMod.new({ 2, 2 })
        for i = 1, 4 do pA564:set_({ i }, i) end
        local optA564 = Opt.Adam({ pA564 }, { lr = 0.01 })
        pA564.grad = SC.ones({ 4 })
        optA564:step()
        local stateA564 = optA564:state_dict()
        local optB564 = Opt.Adam({ pB564 }, { lr = 0.01 })
        local okM564, errM564 = pcall(function() return optB564:load_state_dict(stateA564) end)
        check(not okM564 and string.find(tostring(errM564), 'moment shape mismatch', 1, true) ~= nil
            and string.find(tostring(errM564), 'field m', 1, true) ~= nil,
            '564: Adam refuses a different-shaped model state and names field m', tostring(errM564):sub(1, 140))
        local entryA564 = stateA564.states[1]
        local shapedM = TensorMod.new({ 2, 2 })
        local okV564, errV564 = pcall(function()
            return optB564:load_state_dict({ states = { { m = shapedM, v = entryA564.v, t = entryA564.t } } })
        end)
        check(not okV564 and string.find(tostring(errV564), 'moment shape mismatch', 1, true) ~= nil
            and string.find(tostring(errV564), 'field v', 1, true) ~= nil,
            '564: Adam refuses a different-shaped v and names field v', tostring(errV564):sub(1, 140))
        local pA564s = TensorMod.new({ 4 })
        for i = 1, 4 do pA564s:set_({ i }, i) end
        local sgdA564 = Opt.SGD({ pA564s }, { lr = 0.1, momentum = 0.9 })
        pA564s.grad = SC.ones({ 4 })
        sgdA564:step()
        local sgdState564 = sgdA564:state_dict()
        local pB564s = TensorMod.new({ 2, 2 })
        local sgdB564 = Opt.SGD({ pB564s }, { lr = 0.1, momentum = 0.9 })
        local okVel564, errVel564 = pcall(function() return sgdB564:load_state_dict(sgdState564) end)
        check(not okVel564 and string.find(tostring(errVel564), 'SGD velocity shape mismatch', 1, true) ~= nil
            and string.find(tostring(errVel564), 'field velocity', 1, true) ~= nil,
            '564: SGD refuses a different-shaped velocity and names the field', tostring(errVel564):sub(1, 140))
        -- 566/569: random fill contract is process-wide math.random, no independent stream option.
        SC.seed(424242)
        local r566a = SC.randn({ 8 })
        SC.seed(424242)
        local r566b = SC.randn({ 8 })
        local same566 = r566a.numel == r566b.numel
        if same566 then
            local af, bf = r566a:reshape({ 8 }), r566b:reshape({ 8 })
            for i = 1, 8 do
                if af:get({ i }) ~= bf:get({ i }) then same566 = false end
            end
        end
        SC.seed(424243)
        local r566c = SC.randn({ 8 })
        check(same566 and r566a:reshape({ 8 }):get({ 1 }) ~= r566c:reshape({ 8 }):get({ 1 }),
            '566: f32 randn follows process-wide seed and has no per-call stream', '')
        -- 568: randn reuses one scratch block per coroutine; seeded outputs stay exact
        -- across repeated small calls, a 20000-element grow, and a new coroutine.
        local function same568(a, b, n)
            if a.numel ~= n or b.numel ~= n then return false end
            for i = 1, n do
                local v = a:get({ i })
                if v ~= b:get({ i }) or v ~= v or math.abs(v) == math.huge then return false end
            end
            return true
        end
        SC.seed(777)
        local rn568a = SC.randn({ 32 })
        SC.seed(777)
        local ok568 = same568(rn568a, SC.randn({ 32 }), 32)
        local rn568big = SC.randn({ 20000 })
        local ok568big = rn568big.numel == 20000
        for _, idx in ipairs({ 1, 8193, 16384, 20000 }) do
            local v = rn568big:get({ idx })
            if v ~= v or math.abs(v) == math.huge then ok568big = false end
        end
        SC.seed(777)
        local ok568again = same568(rn568a, SC.randn({ 32 }), 32)
        SC.seed(988)
        local rn568exp = SC.randn({ 16 })
        SC.seed(988)
        local rn568co = nil
        local coOk568 = coroutine.resume(coroutine.create(function() rn568co = SC.randn({ 16 }) end))
        check(ok568 and ok568big and ok568again,
            '568: randn cached block keeps seeded parity across small and multi-block calls', '')
        check(coOk568 and rn568co ~= nil and same568(rn568exp, rn568co, 16),
            '568: randn new-coroutine call keeps seeded parity with its own cached block', '')
        SC.seed(77)
        local u569a = SC.zeros({ 6 }):uniform_()
        SC.seed(77)
        local u569b = SC.zeros({ 6 }):uniform_()
        local same569 = true
        for i = 1, 6 do
            if u569a:get({ i }) ~= u569b:get({ i }) then same569 = false end
        end
        check(same569 and u569a:get({ 1 }) >= 0 and u569a:get({ 1 }) <= 1,
            '569: Tensor:uniform_ exists and follows LewaTorch.seed', '')
        -- 671: a fractional index raises and names the value in the message.
        local t671 = SC.tensor({ 1, 2, 3 }, { 3 })
        local ok671, err671 = pcall(function() return t671:get({ 1.5 }) end)
        check(not ok671 and string.find(tostring(err671), 'got 1.5', 1, true) ~= nil,
            '671: get({1.5}) raises with the value in the message', tostring(err671):sub(1, 120))
        -- 312a: dense clone multi-span and non-f32 widths match the generic loop.
        local function denseCloneParity(shape, dtype)
            local n = 1
            for i = 1, #shape do n *= shape[i] end
            local vals = table.create(n)
            for i = 1, n do vals[i] = (i % 97) - 48 end
            local perm = SC.tensor(vals, shape, nil, dtype):permute({ 2, 3, 1 })
            rawset(_G, '__lewaTorchCloneNoFast', true)
            local generic = perm:clone()
            rawset(_G, '__lewaTorchCloneNoFast', nil)
            local hits0 = rawget(_G, '__lewaTorchCloneFastHits') or 0
            local fast = perm:clone()
            local hits1 = rawget(_G, '__lewaTorchCloneFastHits') or 0
            local eq = fast.shape[1] == generic.shape[1] and fast.shape[2] == generic.shape[2] and fast.shape[3] == generic.shape[3] and fast.numel == generic.numel
            local ff, gf = fast:reshape({ fast.numel }), generic:reshape({ generic.numel })
            for i = 1, fast.numel do
                if ff:get({ i }) ~= gf:get({ i }) then eq = false end
            end
            return eq and hits1 > hits0, tostring(hits1 - hits0)
        end
        local okCloneF32, dhF32 = denseCloneParity({ 4, 64, 256 }, Enums.DType.Float32)
        check(okCloneF32, '312a: multi-span f32 dense permute matches generic and hits fast', dhF32)
        local okCloneI64, dhI64 = denseCloneParity({ 4, 64, 256 }, Enums.DType.Int64)
        check(okCloneI64, '312a: multi-span Int64 dense permute matches generic and hits fast', dhI64)
        -- 455: reset cache keeps ownership fields and still rejects a foreign model.
        local ids455 = SC.tensor({ 2, 4, 6, 1 }, { 1, 4 }, nil, Enums.DType.Int64)
        local m455 = GPT.new(8, 8, 1, 1, 8)
        m455:eval()
        local rc455 = m455:newKVCache(1)
        m455:forward(ids455:narrow(2, 1, 2), nil, rc455)
        m455:resetKVCache(rc455)
        local ok455 = pcall(function() m455:forward(ids455, nil, rc455) end)
        local f455 = GPT.new(8, 8, 1, 1, 8)
        f455:eval()
        local okForeign455 = pcall(function() f455:forward(ids455, nil, rc455) end)
        check(ok455 and rc455.model == m455 and rc455.batch == 1, '455: reset cache keeps model and batch ownership', '')
        check(not okForeign455, '455: reset cache still rejects a foreign model', '')
        -- Task 453: shape-compatible architecture changes on the same model object.
        local GB453 = require(script.Parent:FindFirstChild('GPTBlock', true))
        local ids453 = SC.tensor({ 1, 2, 3, 4 }, { 1, 4 }, nil, Enums.DType.Int64)
        local function d453(step: TypesMod.RuntimeValue, full: TypesMod.RuntimeValue, pos: number): number
            local d = 0
            for j = 1, 8 do
                d = math.max(d, math.abs(step:get({ 1, 1, j }) - full:get({ 1, pos, j })))
            end
            return d
        end
        SC.seed(4531)
        local m453 = GPT.new(8, 8, 2, 2, 8)
        m453:eval()
        local c453 = m453:newKVCache(1)
        m453:forward(ids453:narrow(2, 1, 3), nil, c453)
        local nb453 = GB453.new(8, 2, 32, 0)
        m453:register_module('block3', nb453)
        table.insert(m453._blocks, nb453)
        local okIns453, errIns453 = pcall(function() return m453:forward(ids453:narrow(2, 4, 1), nil, c453) end)
        check(not okIns453 and string.find(tostring(errIns453), 'cache layer count mismatch: cache has 2 layer(s), model has 3 block(s)', 1, true) ~= nil and c453.len == 3,
            '453: stale cache after a manual layer insert is rejected by name and not advanced', tostring(errIns453))
        local fresh453 = m453:forward(ids453).logits
        local c453b = m453:newKVCache(1)
        m453:forward(ids453:narrow(2, 1, 3), nil, c453b)
        local step453 = m453:forward(ids453:narrow(2, 4, 1), nil, c453b).logits
        local d453b = d453(step453, fresh453, 4)
        check(#c453b.layers == 3 and d453b <= 1e-5, '453: rebuilt cache after the insert has 3 layers and matches a fresh forward', tostring(d453b))
        local m453s = GPT.new(8, 8, 2, 2, 8)
        m453s:eval()
        local cs453 = m453s:newKVCache(1)
        m453s:forward(ids453:narrow(2, 1, 3), nil, cs453)
        cs453.layers[1].k = SC.zeros({ 2, 7, 4 })
        local okK453, errK453 = pcall(function() return m453s:forward(ids453:narrow(2, 4, 1), nil, cs453) end)
        check(not okK453 and string.find(tostring(errK453), 'cache layer 1 key shape mismatch: expected [2, 8, 4], got [2, 7, 4]', 1, true) ~= nil and cs453.len == 3,
            '453: wrong per-layer key shape is rejected by layer and shape and not advanced', tostring(errK453))
        local cv453 = m453s:newKVCache(1)
        m453s:forward(ids453:narrow(2, 1, 3), nil, cv453)
        cv453.layers[2].v = SC.zeros({ 2, 8, 3 })
        local okV453, errV453 = pcall(function() return m453s:forward(ids453:narrow(2, 4, 1), nil, cv453) end)
        check(not okV453 and string.find(tostring(errV453), 'cache layer 2 value shape mismatch: expected [2, 8, 4], got [2, 8, 3]', 1, true) ~= nil,
            '453: wrong per-layer value shape is rejected by layer and shape', tostring(errV453))
        local cm453 = m453s:newKVCache(1)
        m453s:forward(ids453:narrow(2, 1, 3), nil, cm453)
        cm453.layers[1].maxLen = 9
        local okM453, errM453 = pcall(function() return m453s:forward(ids453:narrow(2, 4, 1), nil, cm453) end)
        check(not okM453 and string.find(tostring(errM453), 'cache layer 1 maxLen mismatch: expected 8, got 9', 1, true) ~= nil,
            '453: wrong per-layer maxLen is rejected by layer', tostring(errM453))
        local cx453 = m453s:newKVCache(1)
        m453s:forward(ids453:narrow(2, 1, 3), nil, cx453)
        cx453.layers[3] = { k = SC.zeros({ 2, 8, 4 }), v = SC.zeros({ 2, 8, 4 }), len = 0, maxLen = 8 }
        local okX453, errX453 = pcall(function() return m453s:forward(ids453:narrow(2, 4, 1), nil, cx453) end)
        check(not okX453 and string.find(tostring(errX453), 'cache layer count mismatch: cache has 3 layer(s), model has 2 block(s)', 1, true) ~= nil,
            '453: an extra cache layer is rejected by count', tostring(errX453))
        SC.seed(4535)
        local mw453 = GPT.new(8, 8, 2, 2, 8)
        mw453:eval()
        local cw453 = mw453:newKVCache(1)
        mw453:forward(ids453:narrow(2, 1, 3), nil, cw453)
        SC.seed(4536)
        local ow453 = GPT.new(8, 8, 2, 2, 8)
        ow453:eval()
        mw453:load_state_dict(ow453:state_dict())
        local stale453 = mw453:forward(ids453:narrow(2, 4, 1), nil, cw453).logits
        local freshW453 = mw453:forward(ids453).logits
        local dw453 = d453(stale453, freshW453, 4)
        check(dw453 > 1e-3, '453: plain cache stays per-build after a parameter re-init and mixes old K/V', tostring(dw453))
        SC.seed(4535)
        local mf453 = GPT.new(8, 8, 2, 2, 8)
        mf453:eval()
        local cf453 = mf453:newKVCache(1, nil, { fingerprint = true })
        mf453:forward(ids453:narrow(2, 1, 3), nil, cf453)
        SC.seed(4536)
        local of453 = GPT.new(8, 8, 2, 2, 8)
        of453:eval()
        mf453:load_state_dict(of453:state_dict())
        local okF453, errF453 = pcall(function() return mf453:forward(ids453:narrow(2, 4, 1), nil, cf453) end)
        check(not okF453 and string.find(tostring(errF453), 'NanoGPT cache is stale', 1, true) ~= nil,
            '453: fingerprint cache catches a parameter re-init as stale', tostring(errF453))
        SC.seed(4537)
        local ms453 = GPT.new(8, 8, 2, 2, 8)
        ms453:eval()
        local cs453b = ms453:newKVCache(1)
        ms453:forward(ids453:narrow(2, 1, 3), nil, cs453b)
        ms453._blocks[1], ms453._blocks[2] = ms453._blocks[2], ms453._blocks[1]
        local swapStep453 = ms453:forward(ids453:narrow(2, 4, 1), nil, cs453b).logits
        local swapFresh453 = ms453:forward(ids453).logits
        local dswap453 = d453(swapStep453, swapFresh453, 4)
        check(dswap453 > 1e-3, '453: same-count block swap stays outside the structural guard and mixes old K/V (per-build rule)', tostring(dswap453))
        SC.seed(4538)
        local mfs453 = GPT.new(8, 8, 2, 2, 8)
        mfs453:eval()
        local cfs453 = mfs453:newKVCache(1, nil, { fingerprint = true })
        mfs453:forward(ids453:narrow(2, 1, 3), nil, cfs453)
        mfs453._blocks[1], mfs453._blocks[2] = mfs453._blocks[2], mfs453._blocks[1]
        local okSwapF453, errSwapF453 = pcall(function() return mfs453:forward(ids453:narrow(2, 4, 1), nil, cfs453) end)
        check(okSwapF453, '453: fingerprint also accepts a block swap (order-insensitive sum)', tostring(errSwapF453))
    end

    -- Task 87 follow-up: tensor slice assignment t[{...}] = scalar|Tensor and Tensor:debug().
    do
        local Enums = require(script.Parent.Types).Enums
        local all = SC.All
        local function flat(t): { number }
            local out: { number } = {}
            local function walk(v: TypesMod.RuntimeValue): ()
                if type(v) == "table" then
                    local arr = v :: { TypesMod.RuntimeValue }
                    for i = 1, #arr do walk(arr[i]) end
                elseif type(v) == "number" then
                    out[#out + 1] = v
                end
            end
            walk(t:to_table())
            return out
        end
        local function eqv(t, want: { number }, tol: number?): boolean
            local got = flat(t)
            if #got ~= #want then return false end
            local lim = tol or 1e-6
            for i = 1, #got do
                if math.abs(got[i] - want[i]) > lim then return false end
            end
            return true
        end
        local function hasName(list: { string }, name: string): boolean
            for _, n in ipairs(list) do if n == name then return true end end
            return false
        end

        -- 1. Basic 1D slice overwrite.
        local t1 = SC.tensor({ 1, 2, 3, 4, 5 })
        t1[{ 2, 4 }] = SC.tensor({ 20, 30, 40 })
        check(eqv(t1, { 1, 20, 30, 40, 5 }), 'slice assign 1: basic 1D overwrite', '')
        -- 2. Broadcast one scalar to a 1D slice.
        local t2 = SC.zeros({ 5 })
        t2[{ 2, 4 }] = 9
        check(eqv(t2, { 0, 9, 9, 9, 0 }), 'slice assign 2: scalar broadcast', '')
        -- 3. Whole tensor in place, storage handle preserved.
        local t3 = SC.ones({ 4 })
        local h3 = t3._storageHandle
        t3[{ all }] = 7
        check(eqv(t3, { 7, 7, 7, 7 }) and t3._storageHandle == h3 and t3.shape[1] == 4,
            'slice assign 3: whole tensor in place keeps handle and shape', '')
        -- 4. Negative bounds select the last two elements.
        local t4 = SC.tensor({ 0, 1, 2, 3, 4 })
        t4[{ -2, all }] = -1
        check(eqv(t4, { 0, 1, 2, -1, -1 }), 'slice assign 4: negative start', '')
        -- 5. Stepped slice.
        local t5 = SC.zeros({ 6 })
        t5[{ 1, all, 2 }] = SC.tensor({ 1, 2, 3 })
        check(eqv(t5, { 1, 0, 2, 0, 3, 0 }), 'slice assign 5: stepped slice', '')
        -- 6. 2D row overwrite through a dropped row index and All columns.
        local m6 = SC.zeros({ 3, 3 })
        m6[{ 2, { all } }] = SC.tensor({ 4, 5, 6 })
        check(eqv(m6, { 0, 0, 0, 4, 5, 6, 0, 0, 0 }), 'slice assign 6: 2D row overwrite', '')
        -- 7. 2D column overwrite with a scalar.
        local m7 = SC.zeros({ 3, 3 })
        m7[{ { all }, 3 }] = 9
        check(eqv(m7, { 0, 0, 9, 0, 0, 9, 0, 0, 9 }), 'slice assign 7: 2D column overwrite', '')
        -- 8. 2D rectangular patch.
        local m8 = SC.zeros({ 4, 4 })
        m8[{ { 2, 3 }, { 2, 3 } }] = 5
        check(eqv(m8, { 0, 0, 0, 0, 0, 5, 5, 0, 0, 5, 5, 0, 0, 0, 0, 0 }), 'slice assign 8: 2D patch', '')
        -- 9. Broadcast a 1D row across two rows.
        local m9 = SC.zeros({ 4, 3 })
        m9[{ { 2, 3 }, { all } }] = SC.tensor({ 10, 20, 30 })
        check(eqv(m9, { 0, 0, 0, 10, 20, 30, 10, 20, 30, 0, 0, 0 }),
            'slice assign 9: row broadcast', '')
        -- 10. Broadcast a column vector across two columns.
        local m10 = SC.zeros({ 3, 4 })
        m10[{ { all }, { 2, 3 } }] = SC.tensor({ { 1 }, { 2 }, { 3 } })
        check(eqv(m10, { 0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 0 }),
            'slice assign 10: column vector broadcast', '')
        -- 11. Checkerboard from two 2D stepped slices.
        local m11 = SC.zeros({ 4, 4 })
        m11[{ { 1, all, 2 }, { 1, all, 2 } }] = 1
        m11[{ { 2, all, 2 }, { 2, all, 2 } }] = 1
        check(eqv(m11, { 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1 }),
            'slice assign 11: 2D checkerboard', '')
        -- 12. 3D channel zeroed.
        local img12 = SC.ones({ 3, 4, 4 })
        img12[{ 1, { all }, { all } }] = 0
        check(img12:get({ 1, 1, 1 }) == 0 and img12:get({ 1, 4, 4 }) == 0
                and img12:get({ 2, 1, 1 }) == 1 and img12:get({ 3, 4, 4 }) == 1,
            'slice assign 12: 3D channel zero', '')
        -- 13. 3D center box across all channels.
        local img13 = SC.zeros({ 3, 5, 5 })
        img13[{ { all }, { 2, 4 }, { 2, 4 } }] = 1
        local box13 = img13:get({ 1, 2, 2 }) == 1 and img13:get({ 3, 4, 4 }) == 1
            and img13:get({ 2, 3, 3 }) == 1 and img13:get({ 1, 1, 1 }) == 0
            and img13:get({ 1, 5, 3 }) == 0 and img13:get({ 3, 1, 5 }) == 0
        check(box13, 'slice assign 13: 3D box', '')
        -- 14. 4D batch top-left quadrant across all images and channels with All.
        local batch14 = SC.zeros({ 2, 2, 4, 4 })
        batch14[{ all, all, { 1, 2 }, { 1, 2 } }] = 1
        check(batch14:get({ 1, 1, 1, 1 }) == 1 and batch14:get({ 2, 2, 2, 2 }) == 1
                and batch14:get({ 1, 1, 2, 3 }) == 0 and batch14:get({ 2, 2, 3, 1 }) == 0
                and batch14:get({ 1, 2, 4, 4 }) == 0,
            'slice assign 14: 4D All quadrant', '')
        -- 15. Swap two rows through slice assignment plus clone.
        local m15 = SC.tensor({ { 1, 2 }, { 3, 4 } })
        local top15 = m15[{ { 1, 1 }, { all } }]:clone()
        m15[{ { 1, 1 }, { all } }] = m15[{ { 2, 2 }, { all } }]:clone()
        m15[{ { 2, 2 }, { all } }] = top15
        check(eqv(m15, { 3, 4, 1, 2 }), 'slice assign 15: row swap with clone', '')
        top15:destroy()
        -- Reverse-stepped replacement (Python example 15 adapted to 1-based inclusive).
        local rv = SC.tensor({ 1, 2, 3, 4, 5 })
        rv[{ 5, 3, -1 }] = SC.tensor({ 99, 88, 77 })
        check(eqv(rv, { 1, 2, 77, 88, 99 }), 'slice assign: reverse-stepped replacement', '')
        -- Overlap safety: same-storage row copy without an explicit clone.
        local sw = SC.tensor({ { 1, 2 }, { 3, 4 } })
        local row1 = sw[{ { 1, 1 }, { all } }]:clone()
        sw[{ { 1, 1 }, { all } }] = sw[{ { 2, 2 }, { all } }]
        sw[{ { 2, 2 }, { all } }] = row1
        check(eqv(sw, { 3, 4, 1, 2 }), 'slice assign: same-storage source is overlap-safe', '')
        row1:destroy()
        -- Dtype conversion on tensor assignment.
        local f32t = SC.tensor({ 1, 2, 3 }, { 3 }, nil, Enums.DType.Float32)
        f32t[{ 2, 3 }] = SC.tensor({ 7.5, 8.5 }, { 2 }, nil, Enums.DType.Float64)
        check(math.abs(f32t:get({ 1 }) - 1) < 1e-6 and math.abs(f32t:get({ 2 }) - 7.5) < 1e-5
                and math.abs(f32t:get({ 3 }) - 8.5) < 1e-5 and f32t.dtype == Enums.DType.Float32,
            'slice assign: tensor value casts to destination dtype', '')
        -- Empty target is a no-op; incompatible value on an empty target raises.
        local ev = SC.tensor({ 1, 2, 3 })
        ev[{ 5, 2 }] = 7
        local okE, errE = pcall(function() ev[{ 5, 2 }] = SC.tensor({ 1, 2 }) end)
        check(eqv(ev, { 1, 2, 3 }) and not okE and string.find(tostring(errE), 'broadcast', 1, true) ~= nil,
            'slice assign: empty target no-op and bad empty broadcast raises', tostring(errE):sub(1, 120))
        -- Assignment through a positive-step view writes the source storage.
        local vbase = SC.arange(1, 13):reshape({ 3, 4 })
        local win = vbase[{ { 1, 2 }, { 2, 3 } }]
        win[{ 1, { all } }] = 9
        check(vbase:get({ 1, 2 }) == 9 and vbase:get({ 1, 3 }) == 9 and vbase:get({ 1, 1 }) == 1
                and vbase:get({ 1, 4 }) == 4 and vbase:get({ 2, 2 }) == 6 and vbase:get({ 2, 3 }) == 7,
            'slice assign: writing a slice view writes its source', '')
        win:destroy()
        -- Refusals: bad broadcast shape and non-number/non-Tensor value.
        local rb = SC.zeros({ 5 })
        local okB, errB = pcall(function() rb[{ 2, 4 }] = SC.tensor({ 1, 2 }) end)
        local okW, errW = pcall(function() rb[{ 2, 4 }] = "x" end)
        check(not okB and string.find(tostring(errB), 'slice assignment', 1, true) ~= nil
                and string.find(tostring(errB), 'broadcast', 1, true) ~= nil,
            'slice assign: wrong broadcast shape raises named error', tostring(errB):sub(1, 140))
        check(not okW and string.find(tostring(errW), 'number or a Tensor', 1, true) ~= nil,
            'slice assign: wrong value type raises named error', tostring(errW):sub(1, 140))
        -- Data-change signal and version bump on slice assignment.
        local st = SC.zeros({ 4 })
        st.requires_grad = true
        local dbg0 = st:debug()
        local fired = 0
        local conn = st.OnDataChange:Connect(function() fired += 1 end)
        local hst = st._storageHandle
        st[{ 2, 3 }] = 5
        local dbg1 = st:debug()
        check(fired == 1 and st._storageHandle == hst and st.shape[1] == 4
                and dbg1.version > dbg0.version and st:get({ 2 }) == 5 and st:get({ 3 }) == 5,
            'slice assign: fires OnDataChange once and bumps version', '')
        conn:Disconnect()
        -- Tensor:debug() snapshot: fields, keys, methods, signals, storage.
        check(dbg0.shape[1] == 4 and dbg0.fields.dtype == Enums.DType.Float32 and dbg0.fields.numel == 4
                and dbg0.ndim == 1 and dbg0.fields.requires_grad == true,
            'debug: top-level and fields snapshot', '')
        check(dbg0.compiled == false and dbg0.fields.compiled == false
                and typeof(dbg0.compiled) == 'boolean' and typeof(dbg0.fields.compiled) == 'boolean',
            'debug: compiled is a boolean on uncompiled tensors', tostring(dbg0.compiled))
        check(dbg0.methodCount == #dbg0.methods and dbg0.methodCount > 200
                and hasName(dbg0.methods, 'debug') and hasName(dbg0.methods, 'copy_') and hasName(dbg0.methods, 'toString'),
            'debug: lists every tensor method including debug', tostring(dbg0.methodCount))
        local hasKeyShape, hasKeyVersion, hasKeyStorage = false, false, false
        for _, k in ipairs(dbg0.keys) do
            if k == 'shape' then hasKeyShape = true end
            if k == '_version' then hasKeyVersion = true end
            if k == '_storageHandle' then hasKeyStorage = true end
        end
        check(hasKeyShape and hasKeyVersion and hasKeyStorage and dbg0.keyTypes['shape'] == 'table'
                and dbg0.keyTypes['numel'] == 'number', 'debug: raw keys and value types listed', '')
        local allRaw = #dbg0.keys > 0
        for _, k in ipairs(dbg0.keys) do
            if dbg0.raw[k] == nil then allRaw = false end
        end
        check(allRaw and dbg0.raw.numel == 4 and dbg0.raw.shape[1] == 4
                and dbg0.raw._storageHandle == hst and dbg0.raw._version == dbg0.fields.version,
            'debug: raw map holds the value of every raw key', '')
        dbg0.raw.numel = 999
        check(st.numel == 4 and dbg0.fields.numel == 4, 'debug: raw map table is a copy', '')
        check(dbg0.storage.present and dbg0.storage.byteSize == 16 and dbg0.storage.chunkCount >= 1
                and dbg0.storage.refCount >= 1 and dbg0.storage.logicalBytes == 16
                and dbg0.storage.isView == false and dbg0.storage.statistics.totalBytes == 16,
            'debug: storage snapshot', '')
        check(dbg0.signals.OnDataChange.present == false and dbg0.signals.OnDataChange.stats == nil
                and #dbg0.signalNames == 7 and dbg0.signals.OnDataChange ~= nil,
            'debug: uncreated signals report absent without creating them', '')
        check(dbg1.signals.OnDataChange.present == true and dbg1.signals.OnDataChange.stats ~= nil
                and dbg1.signals.OnDataChange.stats.ConnectionCount == 1
                and dbg1.signals.OnDataChange.stats.FireCount == 1,
            'debug: created signal reports stats', '')
        check(dbg1.signals.OnDataChange.signal ~= nil and dbg1.signals.OnDataChange.signal == st.OnDataChange
                and dbg1.raw._sigDataChange == dbg1.signals.OnDataChange.signal,
            'debug: signal entry exposes the live signal object', '')
        local hook = st:register_hook(function(g) return g end)
        local dbg2 = st:debug()
        check(dbg2.hooks == 1 and dbg2.fields.hookCount == 1 and dbg2.fields.storageHandle == st._storageHandle,
            'debug: hook count and storage handle', '')
        hook.remove()
        local viewD = st[{ 1, 2 }]
        local vdbg = viewD:debug()
        check(vdbg.storage.isView == true and vdbg.storage.viewBase == st and vdbg.fields.viewBase == st
                and vdbg.storage.refCount >= 2,
            'debug: view reports base and retained storage', '')
        viewD:destroy()
        dbg0.shape[1] = 999
        dbg0.fields.shape[1] = 777
        dbg0.fields.strides[1] = 555
        check(st.shape[1] == 4 and st.strides[1] == 1, 'debug: returned shape/strides are copies', '')
        local cfgT = SC.zeros({ 2 })
        cfgT._configOverride = { Parallel = { Workers = 2 } }
        local cdbg = cfgT:debug()
        check(cdbg.fields.configOverride ~= nil and cdbg.fields.configOverride.Parallel ~= nil,
            'debug: config override copy is present', '')
        cdbg.fields.configOverride.Parallel.Workers = 77
        check(cfgT._configOverride.Parallel.Workers == 2 and cdbg.fields.configOverride.Parallel.Workers == 77,
            'debug: config override copy is deep', '')
        cfgT:destroy()
        local tempD = SC.zeros({ 2 })
        tempD:destroy()
        local deadD = tempD:debug()
        check(deadD.destroyed == true and deadD.storage.present == false and deadD.storage.byteSize == 0,
            'debug: destroyed tensor snapshot is safe', '')
    end

    -- Task 174eq: Modules.PReLU one-slope and per-channel layers (forward, grads, state, modes).
    do
        local Enums = require(script.Parent.Types).Enums
        local Mods = SC.Modules
        local p1 = Mods.PReLU.new(1, 0.25)
        local w1 = p1._parameters["weight"]
        local xin1 = SC.tensor({ { -2, -1 }, { 1, 2 } }, { 2, 2 }, nil, Enums.DType.Float32)
        local f1 = p1:forward(xin1):to_table()
        check(w1 ~= nil and w1.shape[1] == 1 and math.abs(w1:get({ 1 }) - 0.25) < 1e-6
                and math.abs(f1[1] + 0.5) < 1e-5 and math.abs(f1[2] + 0.25) < 1e-5
                and f1[3] == 1 and f1[4] == 2,
            '174eq: PReLU one-slope forward matches Activations.prelu', '')
        local xg = SC.tensor({ { -2, -1 }, { 1, 2 } }, { 2, 2 }, nil, Enums.DType.Float32)
        xg.requires_grad = true
        p1:forward(xg):sum():backward()
        local wg = p1._parameters["weight"].grad
        check(wg ~= nil and math.abs(wg:get({ 1 }) + 3) < 1e-4 and xg.grad ~= nil
                and math.abs(xg.grad:get({ 1, 1 }) - 0.25) < 1e-5 and xg.grad:get({ 2, 2 }) == 1,
            '174eq: PReLU backward populates weight.grad and input grad', '')
        local sd = p1:state_dict()
        local p1b = Mods.PReLU.new(1, 0.5)
        p1b:load_state_dict(sd)
        local ff1 = p1:forward(xin1):to_table()
        p1:train()
        local tr1 = p1:is_training()
        p1:eval()
        local ev1 = p1:is_training()
        local ff2 = p1:forward(xin1):to_table()
        check(sd["weight"] == w1 and math.abs(p1b._parameters["weight"]:get({ 1 }) - 0.25) < 1e-6
                and tr1 == true and ev1 == false and math.abs(ff1[1] - ff2[1]) < 1e-6,
            '174eq: PReLU state_dict round-trip and train/eval no-op', '')
        local p2 = Mods.PReLU.new(2, 0.1)
        local w2 = p2._parameters["weight"]
        w2:set_({ 1 }, 0.25)
        w2:set_({ 2 }, 0.5)
        local xin2 = SC.tensor({ { { -2, 1 }, { 1, -2 } } }, { 1, 2, 2 }, nil, Enums.DType.Float32)
        xin2.requires_grad = true
        local f2 = p2:forward(xin2)
        local fv2 = f2:to_table()
        f2:sum():backward()
        local wg2 = w2.grad
        check(#w2.shape == 1 and w2.shape[1] == 2
                and math.abs(fv2[1] + 0.5) < 1e-5 and fv2[2] == 1
                and fv2[3] == 1 and math.abs(fv2[4] + 1.0) < 1e-5
                and wg2 ~= nil and math.abs(wg2:get({ 1 }) + 2) < 1e-4 and math.abs(wg2:get({ 2 }) + 2) < 1e-4,
            '174eq: PReLU per-channel weights forward and weight.grad', '')
    end

    -- Task 174er: CTC loss gradients against finite differences and bad length/label refusals.
    do
        local Enums = require(script.Parent.Types).Enums
        local L = SC.NN.Losses
        local raw = {
            -0.30, -1.20, -2.10, -1.70, -1.10, -0.40, -1.90, -2.30,
            -2.00, -1.60, -0.35, -1.10, -1.30, -2.20, -1.50, -0.45,
            -0.80, -1.40, -0.60, -2.00, -1.90, -0.50, -1.70, -0.30,
            -0.25, -2.10, -1.30, -0.90, -1.60, -0.70, -2.20, -0.40,
        }
        local shape = { 4, 2, 4 }
        local tg = SC.tensor({ { 2, 2, 4 }, { 3, 1, 1 } }, { 2, 3 }, nil, Enums.DType.Int64)
        local inLens = SC.tensor({ 4, 2 }, { 2 }, nil, Enums.DType.Int64)
        local tarLens = SC.tensor({ 3, 1 }, { 2 }, nil, Enums.DType.Int64)
        local lp = SC.tensor(raw, shape, nil, Enums.DType.Float64)
        lp.requires_grad = true
        local loss = L.ctc_loss(lp, tg, inLens, tarLens, 1, 'sum')
        loss:backward()
        local g = lp.grad
        local eps = 1e-6
        local maxRel, checked = 0, 0
        local function lossAt(vals: { number }): number
            local t = SC.tensor(vals, shape, nil, Enums.DType.Float64)
            return L.ctc_loss(t, tg, inLens, tarLens, 1, 'sum'):item()
        end
        for i = 1, #raw do
            local orig = raw[i]
            raw[i] = orig + eps
            local fplus = lossAt(raw)
            raw[i] = orig - eps
            local fminus = lossAt(raw)
            raw[i] = orig
            local num = (fplus - fminus) / (2 * eps)
            local rem = (i - 1) % 8
            local ana = g:get({ (i - 1) // 8 + 1, rem // 4 + 1, rem % 4 + 1 })
            local diff = math.abs(num - ana)
            local rel = if math.abs(ana) > 1e-6 then diff / math.abs(ana) else diff
            if rel > maxRel then maxRel = rel end
            checked += 1
        end
        check(checked == 32 and maxRel < 1e-4,
            '174er: ctc_loss backward matches finite differences for log_probs', string.format('max rel %.3e over %d', maxRel, checked))
        local okLab, errLab = pcall(function()
            local bad = SC.tensor({ { 2, 9, 4 }, { 3, 1, 1 } }, { 2, 3 }, nil, Enums.DType.Int64)
            return L.ctc_loss(lp, bad, inLens, tarLens, 1, 'sum')
        end)
        local okLen, errLen = pcall(function()
            local badLens = SC.tensor({ 6, 2 }, { 2 }, nil, Enums.DType.Int64)
            return L.ctc_loss(lp, tg, badLens, tarLens, 1, 'sum')
        end)
        check(not okLab and string.find(tostring(errLab), 'targets[1,2]', 1, true) ~= nil
                and string.find(tostring(errLab), 'class id in 1..4', 1, true) ~= nil
                and not okLen and string.find(tostring(errLen), 'input_lengths[1] must be an integer in 1..4, got 6', 1, true) ~= nil,
            '174er: ctc_loss refuses out-of-range labels and input lengths', tostring(errLen):sub(1, 120))
    end

    -- Task 174ew: multi-output custom kernel with different output shapes and per-output shape function.
    do
        if ewSplitKernel == nil then
            ewSplitKernel = (SC.RegisterKernel({
                name = 'custom_ew_split',
                inputs = 1,
                outputs = 2,
                shape = function(shapes)
                    local s = shapes[1]
                    return { {}, { s[1] } }
                end,
                forward = function(ctx)
                    local x = ctx.input(1)
                    local a = ctx.output(1)
                    local b = ctx.output(2)
                    local n = ctx.inputShapes[1][1]
                    local total = 0
                    for i = 0, n - 1 do total += x[i] end
                    a[0] = total / n
                    for i = 0, n - 1 do b[i] = x[i] * 2 end
                    return a, b
                end,
            }) :: EWKernelFn)
        end
        local mean, doubled = (ewSplitKernel :: EWKernelFn)(SC.tensor({ 1, 2, 3 }))
        check(#mean.shape == 0 and mean.numel == 1 and math.abs(mean:item() - 2) < 1e-6
                and #doubled.shape == 1 and doubled.shape[1] == 3 and doubled:get({ 2 }) == 4 and doubled:get({ 3 }) == 6,
            '174ew: multi-output kernel returns differently shaped outputs', '')
        if ewBadKernel == nil then
            ewBadKernel = (SC.RegisterKernel({
                name = 'custom_ew_badshape',
                inputs = 1,
                outputs = 2,
                shape = function(shapes)
                    local s = shapes[1]
                    return { { s[1] } }
                end,
                forward = function(ctx)
                    local x = ctx.input(1)
                    local a, b = ctx.output(1), ctx.output(2)
                    local n = ctx.inputShapes[1][1]
                    for i = 0, n - 1 do a[i] = x[i]; b[i] = x[i] end
                    return a, b
                end,
            }) :: EWKernelFn)
        end
        local okSh, errSh = pcall(function() return (ewBadKernel :: EWKernelFn)(SC.tensor({ 1, 2 })) end)
        check(not okSh and string.find(tostring(errSh), 'must return 2 shapes, got 1', 1, true) ~= nil,
            '174ew: shape function returning fewer shapes than outputs raises', tostring(errSh):sub(1, 140))
        if ewBadListKernel == nil then
            ewBadListKernel = (SC.RegisterKernel({
                name = 'custom_ew_badlist',
                inputs = 1,
                outputs = 2,
                shape = { { 2 } },
                forward = function(ctx)
                    local x = ctx.input(1)
                    local a, b = ctx.output(1), ctx.output(2)
                    for i = 0, 1 do a[i] = x[i]; b[i] = x[i] end
                    return a, b
                end,
            }) :: EWKernelFn)
        end
        local okStatic, errStatic = pcall(function()
            return (ewBadListKernel :: EWKernelFn)(SC.tensor({ 1, 2 }))
        end)
        check(not okStatic and string.find(tostring(errStatic), 'shape list must have 2 entries', 1, true) ~= nil,
            '174ew: shape list length must match outputs', tostring(errStatic):sub(1, 140))
    end

    -- Task 183a: Tensor:maximum/minimum and Adam/AdamW amsgrad.
    do
        local S = require(script.Parent)
        local Opt = require(script.Parent.NN.Optimizers)
        local ma = S.tensor({ 1, 5, -2 })
        local mb = S.tensor({ 3, 2, -4 })
        check(same(tableOf(ma:maximum(mb)), { 3, 5, -2 })
                and same(tableOf(ma:minimum(mb)), { 1, 2, -4 }),
            '183a: Tensor:maximum/minimum elementwise values', '')
        local grid = S.tensor({ { 1, 5 }, { 3, 4 } })
        local row = S.tensor({ 2, 4 })
        local bmax = grid:maximum(row)
        local bmin = grid:minimum(row)
        check(#bmax.shape == 2 and bmax.shape[1] == 2 and bmax.shape[2] == 2
                and same(tableOf(bmax), { 2, 5, 3, 4 })
                and same(tableOf(bmin), { 1, 4, 2, 4 }),
            '183a: Tensor:maximum/minimum broadcast shape and values', '')
        check(same(tableOf(ma:maximum(0)), { 1, 5, 0 })
                and same(tableOf(ma:minimum(0)), { 0, 0, -2 }),
            '183a: Tensor:maximum/minimum scalar values', '')
        local gx = S.tensor({ 1, 5 }, nil, true)
        local gy = S.tensor({ 3, 2 }, nil, true)
        local gz = gx:maximum(gy)
        gz:sum():backward()
        local gxv: TypesMod.Tensor? = gx.grad
        local gyv: TypesMod.Tensor? = gy.grad
        local okGrad = false
        if gxv ~= nil and gyv ~= nil then
            local ax = gxv :: TypesMod.Tensor
            local ay = gyv :: TypesMod.Tensor
            okGrad = math.abs(ax:get({ 1 })) < 1e-3 and math.abs(ax:get({ 2 }) - 1) < 1e-3
                and math.abs(ay:get({ 1 }) - 1) < 1e-3 and math.abs(ay:get({ 2 })) < 1e-3
        end
        check(okGrad, '183a: Tensor:maximum backward picks each side', '')
        local gxMin = S.tensor({ 1, 5 }, nil, true)
        local gyMin = S.tensor({ 3, 2 }, nil, true)
        local gzMin = gxMin:minimum(gyMin)
        gzMin:sum():backward()
        local gxMinV: TypesMod.Tensor? = gxMin.grad
        local gyMinV: TypesMod.Tensor? = gyMin.grad
        local okGradMin = false
        if gxMinV ~= nil and gyMinV ~= nil then
            local ax = gxMinV :: TypesMod.Tensor
            local ay = gyMinV :: TypesMod.Tensor
            okGradMin = math.abs(ax:get({ 1 }) - 1) < 1e-3 and math.abs(ax:get({ 2 })) < 1e-3
                and math.abs(ay:get({ 1 })) < 1e-3 and math.abs(ay:get({ 2 }) - 1) < 1e-3
        end
        check(okGradMin, '183a: Tensor:minimum backward picks each side', '')
        local bgx = S.tensor({ { 1, 2 }, { 3, 4 } }, nil, true)
        local bgy = S.tensor({ 5, 6 }, nil, true)
        bgx:maximum(bgy):sum():backward()
        local bgxV: TypesMod.Tensor? = bgx.grad
        local bgyV: TypesMod.Tensor? = bgy.grad
        local okBcastGrad = false
        if bgxV ~= nil and bgyV ~= nil then
            local ax = bgxV :: TypesMod.Tensor
            local ay = bgyV :: TypesMod.Tensor
            okBcastGrad = true
            for i = 1, 2 do
                for j = 1, 2 do
                    if math.abs(ax:get({ i, j })) > 1e-3 then okBcastGrad = false end
                end
                if math.abs(ay:get({ i }) - 2) > 1e-3 then okBcastGrad = false end
            end
        end
        check(okBcastGrad, '183a: Tensor:maximum broadcast backward reduces to operand shapes', '')
        local function amsgradValue(p0: number, grads: { number }, lr: number, b1: number, b2: number, eps: number): number
            local p = p0
            local m, v, maxv = 0, 0, 0
            for t = 1, #grads do
                local g = grads[t]
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                if v > maxv then maxv = v end
                local bc1 = 1 - b1 ^ t
                local bc2 = 1 - b2 ^ t
                p = p - lr * (m / bc1) / (math.sqrt(maxv / bc2) + eps)
            end
            return p
        end
        local function plainAdamValue(p0: number, grads: { number }, lr: number, b1: number, b2: number, eps: number): number
            local p = p0
            local m, v = 0, 0
            for t = 1, #grads do
                local g = grads[t]
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                local bc1 = 1 - b1 ^ t
                local bc2 = 1 - b2 ^ t
                p = p - lr * (m / bc1) / (math.sqrt(v / bc2) + eps)
            end
            return p
        end
        local pA = S.tensor({ 1.0 }, nil, true)
        local adamA = Opt.Adam({ pA }, { lr = 0.5, betas = { 0.9, 0.999 }, eps = 1e-8, amsgrad = true })
        pA.grad = S.tensor({ 4.0 })
        adamA:step()
        pA.grad = S.tensor({ 0.01 })
        adamA:step()
        local wantA = amsgradValue(1.0, { 4.0, 0.01 }, 0.5, 0.9, 0.999, 1e-8)
        local plainA = plainAdamValue(1.0, { 4.0, 0.01 }, 0.5, 0.9, 0.999, 1e-8)
        check(math.abs(pA:item() - wantA) < 2e-4,
            '183a: amsgrad two-step value matches closed form',
            string.format('got %.8f want %.8f', pA:item(), wantA))
        check(math.abs(pA:item() - plainA) > 1e-6,
            '183a: amsgrad differs from plain Adam on the second step',
            string.format('amsgrad %.8f plain %.8f', pA:item(), plainA))
        local pResume = S.tensor({ 0.0 }, nil, true)
        local resumeOpt = Opt.Adam({ pResume }, { lr = 0.01 })
        pResume:copy_(pA)
        local saved = adamA:state_dict()
        local entryA = saved.states[1] :: { m: TypesMod.Tensor, v: TypesMod.Tensor, t: number, max_v: TypesMod.Tensor? }
        check(saved.amsgrad == true and entryA.max_v ~= nil and saved.kind == 'Adam',
            '183a: amsgrad state_dict carries amsgrad and max_v', '')
        resumeOpt:load_state_dict(saved)
        local function tryBadState(bad: TypesMod.Tensor | number): (boolean, string)
            local badState = ({
                states = { [1] = { m = entryA.m, v = entryA.v, t = entryA.t, max_v = bad } },
                count = 1,
                amsgrad = true,
                kind = 'Adam',
            } :: any) :: TypesMod.OptimizerStateInput
            local okb, errb = pcall(function() return resumeOpt:load_state_dict(badState) end)
            return okb, tostring(errb)
        end
        local okBadNum, errBadNum = tryBadState(5)
        check(not okBadNum and string.find(errBadNum, 'field max_v must be a Tensor', 1, true) ~= nil,
            '183a: load_state_dict refuses a non-tensor max_v by name', errBadNum:sub(1, 120))
        local okBadDtype, errBadDtype = tryBadState(S.tensor({ 0 }, { 1 }, nil, TypesMod.Enums.DType.Float64))
        check(not okBadDtype and string.find(errBadDtype, 'moment dtype mismatch', 1, true) ~= nil,
            '183a: load_state_dict refuses a wrong-dtype max_v by name', errBadDtype:sub(1, 120))
        local okBadShape, errBadShape = tryBadState(S.tensor({ 0, 0 }, { 2 }))
        check(not okBadShape and string.find(errBadShape, 'moment shape mismatch', 1, true) ~= nil
                and string.find(errBadShape, 'field max_v', 1, true) ~= nil,
            '183a: load_state_dict refuses a wrong-shape max_v by name', errBadShape:sub(1, 120))
        local badReq = (entryA.max_v :: TypesMod.Tensor):clone():requires_grad_(true)
        local okBadReq, errBadReq = tryBadState(badReq)
        check(not okBadReq and string.find(errBadReq, 'must not require grad', 1, true) ~= nil,
            '183a: load_state_dict refuses a requires_grad max_v by name', errBadReq:sub(1, 120))
        pA.grad = S.tensor({ -0.5 })
        pResume.grad = S.tensor({ -0.5 })
        adamA:step()
        resumeOpt:step()
        local wantNext = amsgradValue(1.0, { 4.0, 0.01, -0.5 }, 0.5, 0.9, 0.999, 1e-8)
        check(math.abs(pA:item() - pResume:item()) < 1e-6 and math.abs(pResume:item() - wantNext) < 2e-4,
            '183a: amsgrad state resume restores max_v and matches',
            string.format('resumed %.8f want %.8f', pResume:item(), wantNext))
        local function runDefault(name: string, flag: boolean?): { number }
            local p = S.tensor({ 1.0, -2.0 }, nil, true)
            local opt = if name == 'Adam'
                then Opt.Adam({ p }, { lr = 0.05, amsgrad = flag })
                else Opt.AdamW({ p }, { lr = 0.05, weight_decay = 0.01, amsgrad = flag })
            p.grad = S.tensor({ 0.5, -0.25 })
            opt:step()
            p.grad = S.tensor({ -0.1, 0.3 })
            opt:step()
            return p:to_table()
        end
        check(same(runDefault('Adam', nil), runDefault('Adam', false))
                and same(runDefault('AdamW', nil), runDefault('AdamW', false)),
            '183a: default Adam/AdamW matches explicit amsgrad=false bit-for-bit', '')
        local pW = S.tensor({ 1.0 }, nil, true)
        local adamW = Opt.AdamW({ pW }, { lr = 0.5, betas = { 0.9, 0.999 }, eps = 1e-8, weight_decay = 0.1, amsgrad = true })
        pW.grad = S.tensor({ 4.0 })
        adamW:step()
        pW.grad = S.tensor({ 0.01 })
        adamW:step()
        local pWRef = 1.0
        local mW, vW, maxW = 0, 0, 0
        local gradsW = { 4.0, 0.01 }
        for t = 1, #gradsW do
            local g = gradsW[t]
            mW = 0.9 * mW + 0.1 * g
            vW = 0.999 * vW + 0.001 * g * g
            if vW > maxW then maxW = vW end
            local bc1 = 1 - 0.9 ^ t
            local bc2 = 1 - 0.999 ^ t
            pWRef = pWRef * (1 - 0.5 * 0.1) - 0.5 * (mW / bc1) / (math.sqrt(maxW / bc2) + 1e-8)
        end
        check(math.abs(pW:item() - pWRef) < 2e-4,
            '183a: AdamW amsgrad two-step value matches closed form',
            string.format('got %.8f want %.8f', pW:item(), pWRef))
        local pPlain = S.tensor({ 1.0 }, nil, true)
        local plainOpt = Opt.Adam({ pPlain }, { lr = 0.01 })
        pPlain.grad = S.tensor({ 1.0 })
        plainOpt:step()
        local okPlainLoad = pcall(function() return resumeOpt:load_state_dict(plainOpt:state_dict()) end)
        local afterPlain = resumeOpt:state_dict()
        local afterEntry = afterPlain.states[1] :: { m: TypesMod.Tensor, v: TypesMod.Tensor, t: number, max_v: TypesMod.Tensor? }
        check(okPlainLoad and afterPlain.amsgrad == false and afterEntry.max_v == nil,
            '183a: loading amsgrad=false state clears amsgrad and omits max_v', '')
    end

    -- Task 174hj: pin the Pretrained base64 decoder fast path and quantized pack loading.
    do
        local P = require(script.Parent.Models.Pretrained)
        local alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        local function b64Encode(data: { number }): string
            local out: { string } = {}
            for i = 1, #data, 3 do
                local b0 = data[i] or 0
                local b1 = data[i + 1] or 0
                local b2 = data[i + 2] or 0
                local v = b0 * 65536 + b1 * 256 + b2
                out[#out + 1] = alpha:sub((v // 262144) % 64 + 1, (v // 262144) % 64 + 1)
                out[#out + 1] = alpha:sub((v // 4096) % 64 + 1, (v // 4096) % 64 + 1)
                out[#out + 1] = alpha:sub((v // 64) % 64 + 1, (v // 64) % 64 + 1)
                out[#out + 1] = alpha:sub(v % 64 + 1, v % 64 + 1)
            end
            local s = table.concat(out)
            local rem = #data % 3
            if rem == 1 then
                s = s:sub(1, #s - 2) .. "=="
            elseif rem == 2 then
                s = s:sub(1, #s - 1) .. "="
            end
            return s
        end
        local sizes = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 64 }
        for _, size in ipairs(sizes) do
            local data: { number } = table.create(size)
            for i = 1, size do data[i] = (i * 37 + size * 11) % 256 end
            local decoded = P._DecodeBase64ForTest(b64Encode(data))
            local ok = buffer.len(decoded) == size
            if ok then
                for i = 1, size do
                    if buffer.readu8(decoded, i - 1) ~= data[i] then
                        ok = false
                        break
                    end
                end
            end
            check(ok, "174hj: base64 decoder exact bytes for size " .. tostring(size), "")
        end
        local ConvAE = require(script.Parent.Models.Vision.ConvAutoencoder)
        local function putF32(list: { number }, v: number): ()
            local b = buffer.create(4)
            buffer.writef32(b, 0, v)
            for i = 0, 3 do table.insert(list, buffer.readu8(b, i)) end
        end
        local function putI8(list: { number }, v: number): ()
            table.insert(list, if v < 0 then v + 256 else v)
        end
        local function fnv32(data: { number }): string
            local h = 2166136261
            local function step(v: number): ()
                h = bit32.bxor(h, v)
                local lo = h % 65536
                local hi = (h - lo) / 65536
                h = (((lo * 16777619) % 4294967296) + (((hi * 16777619) % 65536) * 65536)) % 4294967296
            end
            local nWords = #data // 4
            for w = 0, nWords - 1 do
                local b0 = data[w * 4 + 1]
                local b1 = data[w * 4 + 2]
                local b2 = data[w * 4 + 3]
                local b3 = data[w * 4 + 4]
                step(b0 + b1 * 256 + b2 * 65536 + b3 * 16777216)
            end
            for i = nWords * 4 + 1, #data do step(data[i]) end
            return string.format("fnv1a32:%08x", h)
        end
        local function roundTrip(tag: string, c1: number, c2: number): ()
            local cfg = { in_chans = 1, img_size = 4, width1 = c1, width2 = c2 }
            local src = ConvAE.new(1, 4, c1, c2)
            local sd = src:state_dict()
            local names: { { name: string, tensor: TypesMod.Tensor } } = {}
            local seenT: { [TypesMod.Tensor]: boolean } = {}
            for k, t in pairs(sd) do
                if not seenT[t] then
                    seenT[t] = true
                    table.insert(names, { name = k, tensor = t })
                end
            end
            table.sort(names, function(x, y) return x.name < y.name end)
            local bytes: { number } = {}
            local tensors: { { name: string, shape: { number } } } = {}
            local want: { [string]: { number } } = {}
            for _, item in ipairs(names) do
                local t = item.tensor
                local sh: { number } = {}
                for i = 1, #t.shape do sh[i] = t.shape[i] end
                table.insert(tensors, { name = item.name, shape = sh })
                local rows = if #sh <= 1 then 1 else sh[1]
                for _ = 1, rows do putF32(bytes, 0.5) end
                local flat: { number } = table.create(t.numel)
                for i = 1, t.numel do
                    local q = (i * 7 + c1 * 3 + c2 * 5) % 25 - 12
                    flat[i] = q * 0.5
                    putI8(bytes, q)
                end
                want[item.name] = flat
            end
            local full = b64Encode(bytes)
            local cut = math.max(4, math.floor(#full / 8) * 4)
            local chunks: { string } = if cut < #full then { full:sub(1, cut), full:sub(cut + 1) } else { full }
            local spec = {
                kind = "convae", config = cfg, quant = "int8rows", hash = fnv32(bytes),
                tensors = tensors, chunks = chunks,
            }
            local name = "hj-b64-" .. tag
            local badName = name .. "-bad"
            P.Register(name, spec)
            local loaded = P.Load(name)
            local lsd = loaded:state_dict()
            local ok = true
            local detail = ""
            for _, item in ipairs(names) do
                local got = lsd[item.name]
                if got == nil then
                    ok = false
                    detail = "missing " .. item.name
                    break
                end
                local gt = got
                local flat = gt:reshape({ gt.numel }):to_table()
                local w = want[item.name]
                for i = 1, gt.numel do
                    if flat[i] ~= w[i] then
                        ok = false
                        detail = string.format("%s[%d]=%s want %s", item.name, i, tostring(flat[i]), tostring(w[i]))
                        break
                    end
                end
                if not ok then break end
            end
            check(ok, "174hj: " .. tag .. " quantized pack decodes every weight", detail)
            local badChunks = table.clone(chunks)
            local first = badChunks[1]:sub(1, 1)
            badChunks[1] = (if first == "A" then "B" else "A") .. badChunks[1]:sub(2)
            local badSpec = {
                kind = "convae", config = cfg, quant = "int8rows", hash = spec.hash,
                tensors = tensors, chunks = badChunks,
            }
            P.Register(badName, badSpec)
            local okBad, errBad = pcall(function() return P.Load(badName) end)
            check(not okBad and string.find(tostring(errBad), "hash mismatch", 1, true) ~= nil,
                "174hj: " .. tag .. " tampered payload hash is refused", tostring(errBad):sub(1, 140))
            P.Unregister(name)
            P.Unregister(badName)
        end
        roundTrip("rem1", 1, 1)
        roundTrip("rem0", 1, 2)
        roundTrip("rem2", 1, 3)
    end

    -- Task 371: one preallocated [B, prefix + maxNew] buffer written in place. Each forward
    -- reads a narrow view of the filled prefix; the result is narrowed to the tokens actually
    -- produced. Pins cover the view paths: batched rows, cached/plain parity, stopId cut,
    -- cache fallback past block_size, rolling re-prime, crop with batch, Int32 dtype,
    -- early stopId, and maxNew = 0.
    do
        local Enums = require(script.Parent.Types).Enums
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function prompt371(rows, dtype)
            local B, T = #rows, #rows[1]
            local t = TensorMod.new({ B, T }, { dtype = dtype or Enums.DType.Int64 })
            for b = 1, B do
                for i = 1, T do t:set_({ b, i }, rows[b][i]) end
            end
            return t
        end
        local function sameTokens(a, b)
            if a.ndim ~= b.ndim or a.shape[1] ~= b.shape[1] or a.shape[2] ~= b.shape[2] then return false end
            for i = 1, a.shape[1] do
                for t = 1, a.shape[2] do
                    if a:get({ i, t }) ~= b:get({ i, t }) then return false end
                end
            end
            return true
        end
        local mA = GPT.new(16, 8, 1, 2, 16)
        mA:eval()
        local mC = GPT.new(16, 4, 1, 1, 16)
        mC:eval()
        local pb = prompt371({ { 2, 4, 6 }, { 5, 1, 3 }, { 7, 2, 6 } })
        local plain = mA:generate(pb, 5, { topK = 3, rng = sequenceRng(0.25, 0) })
        local rowsOk = plain.shape[1] == 3 and plain.shape[2] == 8
        if rowsOk then
            for b = 1, 3 do
                local solo = mA:generate(prompt371({ { pb:get({ b, 1 }), pb:get({ b, 2 }), pb:get({ b, 3 }) } }), 5, { topK = 3, rng = sequenceRng(0.25, 0) })
                for t = 1, plain.shape[2] do
                    if solo:get({ 1, t }) ~= plain:get({ b, t }) then rowsOk = false end
                end
            end
        end
        check(rowsOk, '371: batched rows generated in one preallocated buffer match solo generation', '')
        local cached = mA:generate(pb, 5, { topK = 3, rng = sequenceRng(0.25, 0), useCache = true })
        check(sameTokens(plain, cached), '371: cached path over the preallocated buffer matches plain generation', '')
        local stopTok = plain:get({ 2, 5 })
        local cut, lens = mA:generate(pb, 7, { topK = 3, rng = sequenceRng(0.25, 0), stopId = stopTok })
        local maxLen = math.max(lens[1], lens[2], lens[3])
        local cutOk = cut.shape[1] == 3 and cut.shape[2] == maxLen and maxLen < 3 + 7
        local cutCached, lensCached = mA:generate(pb, 7, { topK = 3, rng = sequenceRng(0.25, 0), stopId = stopTok, useCache = true })
        if cutOk then
            for b = 1, 3 do
                for t = 1, cut.shape[2] do
                    if t > lens[b] and cut:get({ b, t }) ~= stopTok then cutOk = false end
                end
            end
            if not sameTokens(cut, cutCached) then cutOk = false end
            for b = 1, 3 do
                if lensCached[b] ~= lens[b] then cutOk = false end
            end
        end
        check(cutOk, '371: stopId result is narrowed to the longest row, not the full buffer', string.format('shape=%s maxLen=%s', tostring(cut.shape[2]), tostring(maxLen)))
        local p6 = prompt371({ { 2, 4, 6, 1, 3, 5 }, { 1, 3, 5, 2, 4, 6 } })
        local crossPlain = mA:generate(p6, 6, { topK = 2, rng = sequenceRng(0.3, 0) })
        local crossCached = mA:generate(p6, 6, { topK = 2, rng = sequenceRng(0.3, 0), useCache = true })
        check(sameTokens(crossPlain, crossCached) and crossCached.shape[2] == 12,
            '371: cached generation that outgrows block_size matches plain on the buffer', '')
        local p7 = prompt371({ { 2, 4, 6, 1, 3, 5, 2 }, { 1, 3, 5, 2, 4, 6, 1 } })
        local r1 = mA:generate(p7, 6, { topK = 2, rng = sequenceRng(0.7, 0), useCache = true, rollingWindow = 3 })
        local r2 = mA:generate(p7, 6, { topK = 2, rng = sequenceRng(0.7, 0), useCache = true, rollingWindow = 3 })
        local rollingOk = sameTokens(r1, r2) and r1.shape[1] == 2 and r1.shape[2] == 13
        if rollingOk then
            for b = 1, 2 do
                local solo = mA:generate(prompt371({ { p7:get({ b, 1 }), p7:get({ b, 2 }), p7:get({ b, 3 }), p7:get({ b, 4 }), p7:get({ b, 5 }), p7:get({ b, 6 }), p7:get({ b, 7 }) } }), 6, { topK = 2, rng = sequenceRng(0.7, 0), useCache = true, rollingWindow = 3 })
                for t = 1, r1.shape[2] do
                    if solo:get({ 1, t }) ~= r1:get({ b, t }) then rollingOk = false end
                end
            end
        end
        check(rollingOk, '371: rolling re-prime reads the buffer view deterministically and rows match solo generation', '')
        local pCrop = prompt371({ { 1, 2, 3, 4, 1, 2, 3 }, { 4, 3, 2, 1, 4, 3, 2 } })
        local cropOut = mC:generate(pCrop, 4, { topK = 2, rng = sequenceRng(0.3, 0) })
        local cropOk = cropOut.shape[1] == 2 and cropOut.shape[2] == 11
        if cropOk then
            for b = 1, 2 do
                local solo = mC:generate(prompt371({ { pCrop:get({ b, 1 }), pCrop:get({ b, 2 }), pCrop:get({ b, 3 }), pCrop:get({ b, 4 }), pCrop:get({ b, 5 }), pCrop:get({ b, 6 }), pCrop:get({ b, 7 }) } }), 4, { topK = 2, rng = sequenceRng(0.3, 0) })
                for t = 1, cropOut.shape[2] do
                    if solo:get({ 1, t }) ~= cropOut:get({ b, t }) then cropOk = false end
                end
            end
        end
        check(cropOk, '371: batched crop-path generation rows match solo generation', '')
        local p32 = prompt371({ { 1, 2, 3, 4 } }, Enums.DType.Int32)
        local out32 = mC:generate(p32, 3, { topK = 2, rng = sequenceRng(0.4, 0) })
        check(out32.dtype == Enums.DType.Int32 and out32.shape[2] == 7,
            '371: an Int32 prompt keeps Int32 through the preallocated buffer', tostring(out32.dtype))
        local firstTok = mA:generate(prompt371({ { 2, 4, 6, 1 } }), 12, { topK = 1 }):get({ 1, 5 })
        local early, earlyLens = mA:generate(prompt371({ { 2, 4, 6, 1 } }), 12, { topK = 1, stopId = firstTok })
        check(early.shape[2] == 5 and earlyLens ~= nil and earlyLens[1] == 5,
            '371: an early stopId cut returns the actual length, not the buffer capacity', tostring(early.shape[2]))
        local zero = mA:generate(pb, 0, { topK = 2 })
        local zeroOk = zero.shape[1] == 3 and zero.shape[2] == 3
        if zeroOk then
            for b = 1, 3 do
                for t = 1, 3 do
                    if zero:get({ b, t }) ~= pb:get({ b, t }) then zeroOk = false end
                end
            end
        end
        check(zeroOk, '371: maxNew = 0 returns exactly the prompt from the buffer', '')
    end

    -- Task 375: opts.padId for ragged batches. Rows carry padId on either end; real
    -- tokens start at position 1, pads stay out of forward and the stop logic, generate
    -- returns (seq, lengths) with per-row true lengths, and each row's first lengths[b]
    -- tokens equal the same row generated alone.
    do
        local Enums = require(script.Parent.Types).Enums
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function mk375(rows, dtype)
            local B, T = #rows, #rows[1]
            local t = TensorMod.new({ B, T }, { dtype = dtype or Enums.DType.Int64 })
            for b = 1, B do
                for i = 1, T do t:set_({ b, i }, rows[b][i]) end
            end
            return t
        end
        local function rowMatches(out, lens, b, solo)
            if lens[b] ~= solo.shape[2] then return false end
            for t = 1, lens[b] do
                if out:get({ b, t }) ~= solo:get({ 1, t }) then return false end
            end
            return true
        end
        local mA = GPT.new(16, 8, 1, 2, 16)
        mA:eval()
        local mC = GPT.new(16, 4, 1, 1, 16)
        mC:eval()
        local rows = { { 2, 4 }, { 5, 1, 3, 7 }, { 6, 2, 3 } }
        local right = mk375({ { 2, 4, 0, 0 }, { 5, 1, 3, 7 }, { 6, 2, 3, 0 } })
        local out, lens = mA:generate(right, 5, { topK = 3, rng = sequenceRng(0.25, 0), padId = 0 })
        local ok1 = out.shape[1] == 3 and out.shape[2] == 9 and type(lens) == 'table'
            and lens[1] == 7 and lens[2] == 9 and lens[3] == 8
        if ok1 then
            for b = 1, 3 do
                local solo = mA:generate(mk375({ rows[b] }), 5, { topK = 3, rng = sequenceRng(0.25, 0) })
                if not rowMatches(out, lens, b, solo) then ok1 = false end
                for t = lens[b] + 1, out.shape[2] do
                    if out:get({ b, t }) ~= 0 then ok1 = false end
                end
            end
        end
        check(ok1, '375: right-padded ragged batch gives each row the same tokens as solo generation and true lengths', table.concat(out.shape, 'x') .. ' lens=' .. table.concat(lens or {}, ','))
        local left = mk375({ { 0, 0, 2, 4 }, { 5, 1, 3, 7 }, { 0, 6, 2, 3 } })
        local outL, lensL = mA:generate(left, 5, { topK = 3, rng = sequenceRng(0.25, 0), padId = 0 })
        local ok2 = outL.shape[1] == out.shape[1] and outL.shape[2] == out.shape[2] and lensL ~= nil
        if ok2 then
            for b = 1, 3 do
                if lensL[b] ~= lens[b] then ok2 = false end
                for t = 1, out.shape[2] do
                    if outL:get({ b, t }) ~= out:get({ b, t }) then ok2 = false end
                end
            end
        end
        check(ok2, '375: left-padded rows match right-padded rows token-for-token', '')
        local stopTok = mA:generate(mk375({ rows[2] }), 6, { topK = 1 }):get({ 1, 5 })
        local cut, cutLens = mA:generate(right, 6, { topK = 1, stopId = stopTok, padId = 0 })
        local ok3 = type(cutLens) == 'table' and cut.shape[1] == 3
        local maxCutLen = 0
        if ok3 then
            for b = 1, 3 do
                local solo = mA:generate(mk375({ rows[b] }), 6, { topK = 1, stopId = stopTok })
                if not rowMatches(cut, cutLens, b, solo) then ok3 = false end
                if cutLens[b] > maxCutLen then maxCutLen = cutLens[b] end
            end
            if cut.shape[2] ~= maxCutLen then ok3 = false end
        end
        check(ok3, '375: ragged stopId lengths count true tokens and each row matches solo stop output', tostring(cut.shape[2]) .. ' max=' .. tostring(maxCutLen))
        local pEq = mk375({ { 1, 1, 2, 4, 1 }, { 3, 5, 7, 1, 1 } })
        local sEq, lEq = mA:generate(pEq, 4, { topK = 1, stopId = 1, padId = 1 })
        local soloEq1 = mA:generate(mk375({ { 2, 4 } }), 4, { topK = 1, stopId = 1 })
        local soloEq2 = mA:generate(mk375({ { 3, 5, 7 } }), 4, { topK = 1, stopId = 1 })
        local ok4 = lEq ~= nil and rowMatches(sEq, lEq, 1, soloEq1) and rowMatches(sEq, lEq, 2, soloEq2)
        check(ok4, '375: padId equal to stopId never treats prompt pads as stop hits', lEq and (tostring(lEq[1]) .. ',' .. tostring(lEq[2])) or 'nil')
        local z, zl = mA:generate(right, 0, { padId = 0 })
        local ok5 = z.shape[1] == 3 and z.shape[2] == 4 and zl ~= nil and zl[1] == 2 and zl[2] == 4 and zl[3] == 3
        if ok5 then
            for b = 1, 3 do
                for t = 1, zl[b] do
                    if z:get({ b, t }) ~= rows[b][t] then ok5 = false end
                end
                for t = zl[b] + 1, 4 do
                    if z:get({ b, t }) ~= 0 then ok5 = false end
                end
            end
        end
        check(ok5, '375: padId with maxNew = 0 returns true prompt lengths and pad tails', '')
        local uni = mk375({ { 2, 4, 0, 0 }, { 5, 1, 0, 0 } })
        local oc, lc = mA:generate(uni, 3, { topK = 2, rng = sequenceRng(0.4, 0), useCache = true, padId = 0 })
        local uc1 = mA:generate(mk375({ { 2, 4 } }), 3, { topK = 2, rng = sequenceRng(0.4, 0), useCache = true })
        local uc2 = mA:generate(mk375({ { 5, 1 } }), 3, { topK = 2, rng = sequenceRng(0.4, 0), useCache = true })
        local ok6 = lc ~= nil and lc[1] == 5 and lc[2] == 5 and oc.shape[2] == 5 and rowMatches(oc, lc, 1, uc1) and rowMatches(oc, lc, 2, uc2)
        check(ok6, '375: padId with equal true lengths still works with useCache', '')
        local ok7, err7 = pcall(function() return mA:generate(right, 2, { useCache = true, padId = 0 }) end)
        check(not ok7 and string.find(tostring(err7), 'equal true prompt lengths', 1, true) ~= nil,
            '375: padId with useCache refuses uneven true lengths by name', tostring(err7):sub(1, 120))
        local longIn = mk375({ { 0, 2, 4, 0, 0, 0 }, { 5, 1, 3, 7, 6, 2 } })
        local lo, ll = mC:generate(longIn, 3, { topK = 2, rng = sequenceRng(0.3, 0), padId = 0 })
        local ok8 = ll ~= nil and lo.shape[1] == 2
        if ok8 then
            local longRows = { { 2, 4 }, { 5, 1, 3, 7, 6, 2 } }
            for b = 1, 2 do
                local solo = mC:generate(mk375({ longRows[b] }), 3, { topK = 2, rng = sequenceRng(0.3, 0) })
                if not rowMatches(lo, ll, b, solo) then ok8 = false end
            end
        end
        local crossIn = mk375({ { 2, 4, 0, 0 }, { 5, 1, 3, 0 } })
        local co, cl = mC:generate(crossIn, 4, { topK = 2, rng = sequenceRng(0.3, 0), padId = 0 })
        if ok8 and cl ~= nil then
            local crossRows = { { 2, 4 }, { 5, 1, 3 } }
            for b = 1, 2 do
                local solo = mC:generate(mk375({ crossRows[b] }), 4, { topK = 2, rng = sequenceRng(0.3, 0) })
                if not rowMatches(co, cl, b, solo) then ok8 = false end
            end
        end
        check(ok8, '375: ragged crop path and generation crossing block_size match solo rows', '')
        local p32 = mk375({ { 2, 4, 0, 0 }, { 5, 1, 3, 0 } }, Enums.DType.Int32)
        local o32, l32 = mA:generate(p32, 2, { topK = 2, rng = sequenceRng(0.4, 0), padId = 0 })
        check(o32.dtype == Enums.DType.Int32 and l32 ~= nil and l32[1] == 4 and l32[2] == 5 and o32.shape[2] == 5,
            '375: an Int32 padded prompt keeps Int32 and true lengths', tostring(o32.dtype))
        local okBlank, errBlank = pcall(function() return mA:generate(mk375({ { 0, 0, 0 } }), 1, { padId = 0 }) end)
        local okFrac, errFrac = pcall(function() return mA:generate(right, 1, { padId = 0.5 }) end)
        check(not okBlank and string.find(tostring(errBlank), 'no real prompt token', 1, true) ~= nil
            and not okFrac and string.find(tostring(errFrac), 'padId must be an integer', 1, true) ~= nil,
            '375: a blank row and a fractional padId are refused by name', tostring(errBlank):sub(1, 80))
        local interior = mk375({ { 3, 2, 3, 4 }, { 5, 1, 3, 3 } })
        local io, il = mA:generate(interior, 2, { topK = 2, rng = sequenceRng(0.3, 0), padId = 3 })
        local is1 = mA:generate(mk375({ { 2, 3, 4 } }), 2, { topK = 2, rng = sequenceRng(0.3, 0) })
        local is2 = mA:generate(mk375({ { 5, 1 } }), 2, { topK = 2, rng = sequenceRng(0.3, 0) })
        check(il ~= nil and il[1] == 5 and il[2] == 4 and io.shape[2] == 5 and rowMatches(io, il, 1, is1) and rowMatches(io, il, 2, is2),
            '375: an interior padId stays a real prompt token', '')
        local pool = { { 2, 4 }, { 5, 1, 3, 7 }, { 6, 2, 3 }, { 1, 3, 8, 2, 5 }, { 4, 4, 4, 4, 4, 4 } }
        local streams = {}
        for i = 1, #pool do
            local base = mA:generate(mk375({ pool[i] }), 4, { topK = 2, rng = sequenceRng(0.37, 0) })
            local p = #pool[i]
            local st = {}
            for t = 1, 4 do st[t] = base:get({ 1, p + t }) end
            streams[i] = st
        end
        local pickA, pickB, cand = nil, nil, nil
        for a = 1, #pool do
            if cand == nil then
                for t = 1, 4 do
                    local v = streams[a][t]
                    if cand == nil then
                        for b = 1, #pool do
                            if cand == nil and b ~= a then
                                local seen = false
                                for u = 1, 4 do
                                    if streams[b][u] == v then seen = true end
                                end
                                if not seen then pickA, pickB, cand = a, b, v end
                            end
                        end
                    end
                end
            end
        end
        local ok10 = false
        local partialInfo = 'no candidate stop token'
        if cand ~= nil then
            local la, lb = #pool[pickA], #pool[pickB]
            local width = if la > lb then la else lb
            local r1r, r2r = {}, {}
            for t = 1, width do
                r1r[t] = if t <= la then pool[pickA][t] else 0
                r2r[t] = if t <= lb then pool[pickB][t] else 0
            end
            local pRight = mk375({ r1r, r2r })
            local po, pl = mA:generate(pRight, 4, { topK = 2, rng = sequenceRng(0.37, 0), stopId = cand, padId = 0 })
            local psA = mA:generate(mk375({ pool[pickA] }), 4, { topK = 2, rng = sequenceRng(0.37, 0), stopId = cand })
            local psB = mA:generate(mk375({ pool[pickB] }), 4, { topK = 2, rng = sequenceRng(0.37, 0), stopId = cand })
            local endA, endB = la + 4, lb + 4
            local finalW = endB
            ok10 = pl ~= nil and pl[1] < endA and pl[2] == endB and po.shape[2] == finalW
                and rowMatches(po, pl, 1, psA) and rowMatches(po, pl, 2, psB)
            partialInfo = pl and (tostring(pl[1]) .. ',' .. tostring(pl[2])) or 'nil'
            if ok10 then
                for t = pl[1] + 1, endA do
                    if po:get({ 1, t }) ~= cand then ok10 = false end
                end
                for t = endA + 1, finalW do
                    if po:get({ 1, t }) ~= 0 then ok10 = false end
                end
                for t = 1, endB do
                    if po:get({ 2, t }) ~= psB:get({ 1, t }) then ok10 = false end
                end
                for t = endB + 1, finalW do
                    if po:get({ 2, t }) ~= 0 then ok10 = false end
                end
            end
        end
        check(ok10, '375: ragged partial stopId keeps frozen stop repeats inside the row and padId only after its span', partialInfo)
    end

    -- Task 679: scoped storage lifetime (Allocator.withPool) reclaims intermediates and
    -- feeds the existing pool; kept/returned tensors and outside parameter grads survive.
    do
        local Alloc679 = require(script.Parent.Core.Storage.Allocator)
        local T679 = require(script.Parent.Core.Tensor.Tensor)
        local mid679, kept679
        local ret679 = Alloc679.withPool(function(scope)
            local a = T679.new({ 64 })
            a:fill_(2)
            mid679 = a
            kept679 = T679.new({ 64 })
            kept679:fill_(7)
            scope:keep(kept679)
            return 42
        end)
        check(ret679 == 42 and mid679._destroyed and not kept679._destroyed and kept679:get({ 1 }) == 7,
            '679: withPool destroys intermediates while scope:keep survives', '')
        local errT679
        local okErr679, msg679 = pcall(function()
            Alloc679.withPool(function()
                local t = T679.new({ 64 })
                t:fill_(1)
                errT679 = t
                error('boom679', 0)
            end)
        end)
        check(not okErr679 and string.find(tostring(msg679), 'boom679', 1, true) ~= nil and errT679._destroyed,
            '679: withPool error path reclaims intermediates and rethrows', '')
        local bigT679, bigStore679
        local before679 = Alloc679.PoolStats().entries
        Alloc679.withPool(function()
            bigT679 = T679.new({ 513, 512 })
            bigT679:fill_(9)
            bigStore679 = bigT679._storageHandle.storage
        end)
        local after679 = Alloc679.PoolStats().entries
        local fresh679 = T679.new({ 513, 512 })
        check(bigT679._destroyed and after679 == before679 + 1
            and rawequal(fresh679._storageHandle.storage, bigStore679) and fresh679:get({ 1, 1 }) == 0,
            '679: withPool releases 1MB storage into pool and reuse is zero-filled', tostring(before679) .. '->' .. tostring(after679))
        fresh679:destroy()
        local w679 = T679.new({ 8, 8 })
        w679:fill_(0.5)
        w679.requires_grad = true
        local x679 = T679.new({ 8, 8 })
        x679:fill_(2)
        local y679, loss679
        Alloc679.withPool(function()
            local y = w679:mul(x679)
            y679 = y
            local loss = y:sum()
            loss679 = loss
            loss:backward()
        end)
        check(y679._destroyed and loss679._destroyed and w679.grad ~= nil and not w679.grad._destroyed and w679.grad:get({ 1, 1 }) == 2,
            '679: external parameter grad survives scope while graph intermediates die', '')
        check(w679:release_grad() == true and w679.grad == nil, '679: kept grad is released explicitly', '')
        local outer679, inner679
        local out679 = Alloc679.withPool(function()
            local t = T679.new({ 8 })
            t:fill_(1)
            outer679 = t
            return Alloc679.withPool(function()
                local u = T679.new({ 8 })
                u:fill_(2)
                inner679 = u
                return u
            end)
        end)
        check(outer679._destroyed and not inner679._destroyed and out679 == inner679 and out679:get({ 1 }) == 2,
            '679: nested withPool transfers kept return and reclaims outer temp', '')
        local base679 = T679.new({ 16 })
        base679:fill_(3)
        local view679
        Alloc679.withPool(function()
            view679 = base679:narrow(1, 2, 4)
        end)
        check(view679._destroyed and not base679._destroyed and base679:get({ 1 }) == 3,
            '679: scoped view of outside base leaves the base alive', '')
        local tmpT679
        local box679 = Alloc679.withPool(function()
            local t = T679.new({ 4 })
            t:fill_(4)
            local tmp = t:clone()
            tmpT679 = tmp
            return t
        end)
        check(not box679._destroyed and box679:get({ 1 }) == 4 and tmpT679._destroyed,
            '679: returned tensor survives while temporary clone is destroyed', '')
        local viewBase679
        local viewRet679 = Alloc679.withPool(function()
            local b = T679.new({ 16 })
            b:fill_(8)
            viewBase679 = b
            return b:narrow(1, 5, 4)
        end)
        check(not viewRet679._destroyed and not viewBase679._destroyed and viewRet679._viewBase == viewBase679 and viewRet679:get({ 1 }) == 8,
            '679: returned view keeps its scope-owned base alive', '')
    end

    count += require(script.Parent.VerificationCompat).Run(kit)
    return count
end

return M
