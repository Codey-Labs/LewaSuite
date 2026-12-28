--!strict
--!optimize 2
-- Task 182a: sixth pin group split from the catch-all Extra4/Extra5 modules:
-- cross_entropy options/fuzz, scheduler sequences, NanoGPT training, and
-- Image.interpolate/Upsample pins keep both catch-all modules under budget.
local TypesMod = require(script.Parent.Types)
local SC = require(script.Parent)
local DT = TypesMod.Enums.DType
local M = {}
M.SOURCE_BUDGET = 80000
local function checkSourceBudget(len: number)
    assert(len <= M.SOURCE_BUDGET,
        string.format('VerificationExtra6 source budget exceeded: %d > %d', len, M.SOURCE_BUDGET))
end
function M.Run(kit: { [string]: TypesMod.RuntimeValue }): number
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail or '')
    end

    do
        -- Task 177: pin the fused cross_entropy options against the composed path and closed forms.
        local SCv = require(script.Parent)
        local Ev = SCv.Enums.DType
        local Tv = require(script.Parent.Core.Tensor.Tensor)
        local Fv = SCv.NN.Functional
        local C = 5
        local l3 = Tv.new({ 2, 3, C }, { dtype = Ev.Float32 })
        for i = 1, 2 * 3 * C do l3[i] = ((i * 47) % 89) / 17 - 2 end
        local t3 = Tv.new({ 2, 3 }, { dtype = Ev.Int64 })
        for b = 1, 2 do for s = 1, 3 do t3:set_({ b, s }, (b * 2 + s) % C + 1) end end
        local function runCE(logits, target, opts)
            local x = logits:clone()
            x.requires_grad = true
            local loss = Fv.cross_entropy(x, target, opts)
            local go = Tv.new({ 1 }, { dtype = Ev.Float32 })
            go:fill_(1)
            loss:backward(go)
            return loss:item(), x.grad
        end
        local function maxAbs(a, b)
            local m = 0
            for i = 1, a.numel do m = math.max(m, math.abs(a:reshape({ a.numel }):get({ i }) - b:reshape({ b.numel }):get({ i }))) end
            return m
        end
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        local f3, g3 = runCE(l3, t3, nil)
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local s3, sg3 = runCE(l3, t3, nil)
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        local dg3 = maxAbs(g3, sg3)
        check(f3 == s3 and dg3 < 1e-6,
            '177: 3-D [B,T,C] cross_entropy fused equals composed loss bit for bit, grad within 1e-6', tostring(f3) .. '/' .. tostring(s3) .. '/g=' .. tostring(dg3))
        local eps = 0.1
        local fS, gS = runCE(l3, t3, { label_smoothing = eps })
        local total, cnt = 0, 6
        for b = 1, 2 do for s = 1, 3 do
            local mx, sumx = -math.huge, 0
            local row = {}
            for j = 1, C do
                local v = l3:get({ b, s, j })
                row[j] = v
                sumx += v
                if v > mx then mx = v end
            end
            local esum = 0
            for j = 1, C do esum += math.exp(row[j] - mx) end
            local lse = mx + math.log(esum)
            total += (1 - eps) * (lse - row[t3:get({ b, s })]) + eps * (lse - sumx / C)
        end end
        local wantS = total / cnt
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local sS, gsS = runCE(l3, t3, { label_smoothing = eps })
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        check(math.abs(fS - wantS) < 1e-5 and math.abs(fS - sS) < 1e-5 and maxAbs(gS, gsS) < 1e-5,
            '177: label_smoothing=0.1 matches closed form and composed path', tostring(fS) .. '/' .. tostring(wantS) .. '/' .. tostring(sS))
        local ti = Tv.new({ 2, 3 }, { dtype = Ev.Int64 })
        for b = 1, 2 do for s = 1, 3 do ti:set_({ b, s }, if s == 3 then 99 else ((b * 2 + s) % C + 1)) end end
        local fI, gI = runCE(l3, ti, { ignore_index = 99 })
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local sI, gsI = runCE(l3, ti, { ignore_index = 99 })
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        local padMax = 0
        for b = 1, 2 do for j = 1, C do padMax = math.max(padMax, math.abs(gI:get({ b, 3, j }))) end end
        check(math.abs(fI - sI) < 1e-5 and maxAbs(gI, gsI) < 1e-5 and padMax == 0,
            '177: ignore_index skips rows in loss and grad, matches composed path', tostring(fI) .. '/' .. tostring(sI) .. '/' .. tostring(padMax))
    end

    do
        -- Task 178: cross_entropy shift=true (teacher forcing) equals explicit slice-and-copy.
        local SCs = require(script.Parent)
        local Es = SCs.Enums.DType
        local Ts = require(script.Parent.Core.Tensor.Tensor)
        local Fs = SCs.NN.Functional
        local Bs, Tn, Vs = 2, 4, 5
        local lg = Ts.new({ Bs, Tn, Vs }, { dtype = Es.Float32 })
        for i = 1, Bs * Tn * Vs do lg:set_({ 1 + (i - 1) // (Tn * Vs), 1 + ((i - 1) // Vs) % Tn, 1 + (i - 1) % Vs }, ((i * 41) % 89) / 19 - 2) end
        local tk = Ts.new({ Bs, Tn }, { dtype = Es.Int64 })
        for b = 1, Bs do for t = 1, Tn do tk:set_({ b, t }, ((b * 2 + t) % Vs) + 1) end end
        local tki = tk:clone()
        tki:set_({ 1, 3 }, 99)
        tki:set_({ 2, 4 }, 99)
        local function mkGo(shape)
            local g = Ts.new(shape, { dtype = Es.Float32 })
            g:fill_(1)
            return g
        end
        local function shiftRun(logits, tgt, opts)
            local x = logits:clone()
            x.requires_grad = true
            local loss = Fs.cross_entropy(x, tgt, opts)
            loss:backward(mkGo(loss.shape))
            local v = loss:item()
            if v == nil then
                local r = loss:reshape({ loss.numel })
                v = 0
                for i = 1, loss.numel do v += r:get({ i }) end
            end
            return v, x.grad
        end
        local function refRun(logits, tgt, opts)
            local x = logits:narrow(2, 1, Tn - 1):clone()
            x.requires_grad = true
            local tc = tgt:narrow(2, 2, Tn - 1):clone()
            local o = {}
            if opts ~= nil then for k, v in pairs(opts) do o[k] = v end end
            o.shift = nil
            local loss = Fs.cross_entropy(x, tc, o)
            loss:backward(mkGo(loss.shape))
            local full = Ts.new({ Bs, Tn, Vs }, { dtype = Es.Float32 })
            full:zero_()
            if x.grad ~= nil then
                for b = 1, Bs do for t = 1, Tn - 1 do for j = 1, Vs do full:set_({ b, t, j }, x.grad:get({ b, t, j })) end end end
            end
            local v = loss:item()
            if v == nil then
                local r = loss:reshape({ loss.numel })
                v = 0
                for i = 1, loss.numel do v += r:get({ i }) end
            end
            return v, full
        end
        local function gradDiff(a, b)
            local m = 0
            for i = 1, a.numel do
                local av = a:reshape({ a.numel }):get({ i })
                local bv = b:reshape({ b.numel }):get({ i })
                m = math.max(m, math.abs(av - bv))
            end
            return m
        end
        local l1, g1 = shiftRun(lg, tk, { shift = true })
        local r1, rg1 = refRun(lg, tk, nil)
        local d1 = gradDiff(g1, rg1)
        check(math.abs(l1 - r1) < 1e-7, '178: shifted CE loss matches explicit slice-and-copy within 1e-7', tostring(l1) .. '/' .. tostring(r1))
        local last = 0
        for b = 1, Bs do for j = 1, Vs do last = math.max(last, math.abs(g1:get({ b, Tn, j }))) end end
        check(d1 < 1e-7 and last == 0, '178: shifted CE grad matches slice-and-copy within 1e-7 and last row is zero', tostring(d1) .. '/' .. tostring(last))
        local l2, g2 = shiftRun(lg, tki, { shift = true, label_smoothing = 0.1, ignore_index = 99 })
        local r2, rg2 = refRun(lg, tki, { label_smoothing = 0.1, ignore_index = 99 })
        local l3, g3 = shiftRun(lg, tk, { shift = true, reduction = 'sum' })
        local r3, rg3 = refRun(lg, tk, { reduction = 'sum' })
        check(math.abs(l2 - r2) < 1e-7 and gradDiff(g2, rg2) < 1e-7 and math.abs(l3 - r3) < 1e-7 and gradDiff(g3, rg3) < 2e-7,
            '178: shifted CE smoothing/ignore/sum match explicit slice-and-copy (sum grad f32 rounding <= 2e-7)', tostring(math.abs(l2 - r2)) .. '/' .. tostring(gradDiff(g2, rg2)) .. '/' .. tostring(math.abs(l3 - r3)) .. '/' .. tostring(gradDiff(g3, rg3)))
        local ok2d, e2d = pcall(function() return Fs.cross_entropy(lg:reshape({ Bs * Tn, Vs }), tk:reshape({ Bs * Tn }), { shift = true }) end)
        local okTy, eTy = pcall(function() return Fs.cross_entropy(lg, tk, { shift = 'yes' }) end)
        check(not ok2d and tostring(e2d):find('shift needs 3-D', 1, true) ~= nil and not okTy and tostring(eTy):find('shift must be a boolean', 1, true) ~= nil,
            '178: shift rejects non-3-D logits and a non-boolean shift', tostring(e2d):sub(1, 60) .. '|' .. tostring(eTy):sub(1, 60))
    end

    do
        -- Task 180: regression pins from the CE fuzz (target-shape canonicalization, flat ceReduced target read).
        local SCg = require(script.Parent)
        local Eg = SCg.Enums.DType
        local Tg = require(script.Parent.Core.Tensor.Tensor)
        local Fg = SCg.NN.Functional
        local function runCase(lg, tgt, opts, slow)
            local x = lg:clone()
            x.requires_grad = true
            rawset(_G, '__lewaTorchCrossEntropySlow', if slow then true else nil)
            local loss = Fg.cross_entropy(x, tgt, opts)
            rawset(_G, '__lewaTorchCrossEntropySlow', nil)
            local go = Tg.new(loss.shape, { dtype = Eg.Float32 })
            go:fill_(1)
            loss:backward(go)
            local v
            if loss.numel == 1 then
                v = loss:item()
            else
                local r = loss:reshape({ loss.numel })
                v = 0
                for i = 1, loss.numel do v += r:get({ i }) end
            end
            return v, x.grad
        end
        local function maxAbsG(a, b)
            local m = 0
            for i = 1, a.numel do
                m = math.max(m, math.abs(a:reshape({ a.numel }):get({ i }) - b:reshape({ b.numel }):get({ i })))
            end
            return m
        end
        local l2 = Tg.new({ 2, 4 }, { dtype = Eg.Float32 })
        for i = 1, 8 do l2:set_({ 1 + (i - 1) // 4, 1 + (i - 1) % 4 }, ((i * 29) % 67) / 13 - 2) end
        local t21 = Tg.new({ 2, 1 }, { dtype = Eg.Int64 })
        t21:set_({ 1, 1 }, 2); t21:set_({ 2, 1 }, 4)
        local v1, g1 = runCase(l2, t21, { ignore_index = 4 }, false)
        local v2, g2 = runCase(l2, t21, { ignore_index = 4 }, true)
        check(math.abs(v1 - v2) < 1e-5 and maxAbsG(g1, g2) < 1e-5,
            '180: [N,1] target mean matches composed path after canonicalization', tostring(v1) .. '/' .. tostring(v2) .. '/' .. tostring(maxAbsG(g1, g2)))
        local l3 = Tg.new({ 2, 3, 4 }, { dtype = Eg.Float32 })
        for i = 1, 24 do l3:set_({ 1 + (i - 1) // 12, 1 + ((i - 1) // 4) % 3, 1 + (i - 1) % 4 }, ((i * 31) % 71) / 11 - 2) end
        local t3 = Tg.new({ 2, 3 }, { dtype = Eg.Int64 })
        for b = 1, 2 do for t = 1, 3 do t3:set_({ b, t }, ((b * 2 + t) % 4) + 1) end end
        for _, red in ipairs({ 'sum', 'none' }) do
            local a1, ag = runCase(l3, t3, { reduction = red, ignore_index = 2 }, false)
            local a2, ag2 = runCase(l3, t3, { reduction = red, ignore_index = 2 }, true)
            check(math.abs(a1 - a2) < 1e-5 and maxAbsG(ag, ag2) < 1e-5,
                '180: 3-D [B,T] target reduction ' .. red .. ' matches composed path', tostring(a1) .. '/' .. tostring(a2) .. '/' .. tostring(maxAbsG(ag, ag2)))
        end
        local t31 = Tg.new({ 2, 3, 1 }, { dtype = Eg.Int64 })
        for b = 1, 2 do for t = 1, 3 do t31:set_({ b, t, 1 }, ((b * 3 + t) % 4) + 1) end end
        local a1, ag = runCase(l3, t31, nil, false)
        local a2, ag2 = runCase(l3, t31, nil, true)
        check(math.abs(a1 - a2) < 1e-5 and maxAbsG(ag, ag2) < 1e-5,
            '180: 3-D [B,T,1] target mean matches composed path after canonicalization', tostring(a1) .. '/' .. tostring(a2) .. '/' .. tostring(maxAbsG(ag, ag2)))
    end

    do
        -- Task 181: pin full lr sequences for all six schedulers and the WarmupCosine edge
        -- total_steps == warmup_steps (returns eta_min, never divides by zero).
        local SCq = require(script.Parent)
        local Oq = SCq.NN.Optimizers
        local Tq = require(script.Parent.Core.Tensor.Tensor)
        local function fresh(lr)
            local p = Tq.new({ 1 })
            p:fill_(0)
            p.requires_grad = true
            return Oq.SGD({ p }, { lr = lr })
        end
        local function seq(sched, n, metrics)
            local out = {}
            for i = 1, n do
                sched:step(if metrics ~= nil then metrics[i] else nil)
                out[i] = sched:get_lr()
            end
            return out
        end
        local function eq(a, b, tol)
            if #a ~= #b then return false end
            for i = 1, #b do if not (math.abs(a[i] - b[i]) <= tol) then return false end end
            return true
        end
        local s1 = seq(Oq.StepLR(fresh(0.1), { step_size = 2, gamma = 0.5 }), 5)
        check(eq(s1, { 0.1, 0.05, 0.05, 0.025, 0.025 }, 1e-9), '181: StepLR sequence', table.concat(s1, ','))
        local s2 = seq(Oq.ExponentialLR(fresh(0.1), { gamma = 0.5 }), 3)
        check(eq(s2, { 0.05, 0.025, 0.0125 }, 1e-9), '181: ExponentialLR sequence', table.concat(s2, ','))
        local s3 = seq(Oq.CosineAnnealingLR(fresh(0.1), { T_max = 4, eta_min = 0.01 }), 5)
        check(math.abs(s3[1] - 0.086819805) < 1e-6 and math.abs(s3[2] - 0.055) < 1e-6 and math.abs(s3[3] - 0.023180195) < 1e-6
            and math.abs(s3[4] - 0.01) < 1e-6 and math.abs(s3[5] - 0.01) < 1e-6, '181: CosineAnnealingLR sequence clamps at eta_min', table.concat(s3, ','))
        local s4 = seq(Oq.ReduceLROnPlateau(fresh(0.1), { factor = 0.5, patience = 1 }), 5, { 5, 6, 6.5, 6.6, 6.7 })
        check(eq(s4, { 0.1, 0.1, 0.05, 0.05, 0.025 }, 1e-9), '181: ReduceLROnPlateau sequence', table.concat(s4, ','))
        local s5 = seq(Oq.LinearWarmup(fresh(0.1), { warmup_steps = 4 }), 5)
        check(eq(s5, { 0.025, 0.05, 0.075, 0.1, 0.1 }, 1e-9), '181: LinearWarmup sequence', table.concat(s5, ','))
        local s6 = seq(Oq.WarmupCosineLR(fresh(0.1), { warmup_steps = 2, total_steps = 10, eta_min = 0.01 }), 11)
        check(math.abs(s6[1] - 0.05) < 1e-9 and math.abs(s6[2] - 0.1) < 1e-9 and math.abs(s6[6] - 0.055) < 1e-9
            and math.abs(s6[10] - 0.01) < 1e-9 and math.abs(s6[11] - 0.01) < 1e-9, '181: WarmupCosineLR sequence', table.concat(s6, ','))
        local se = Oq.WarmupCosineLR(fresh(0.1), { warmup_steps = 10, total_steps = 10, eta_min = 0.02 })
        local nan = false
        local lr9 = nil
        for i = 1, 10 do
            se:step()
            if i == 9 then lr9 = se:get_lr() end
            if se:get_lr() ~= se:get_lr() then nan = true end
        end
        check(math.abs(Oq.warmupCosineLR(10, 0.1, 10, 10, 0.02) - 0.02) < 1e-12
            and math.abs(Oq.warmupCosineLR(11, 0.1, 10, 10, 0.02) - 0.02) < 1e-12
            and math.abs((lr9 or -1) - 0.09) < 1e-12 and not nan and math.abs(se:get_lr() - 0.02) < 1e-12,
            '181: WarmupCosineLR total_steps == warmup_steps returns eta_min at step total', tostring(lr9) .. '/' .. tostring(se:get_lr()))
        local wBad = Oq.WarmupCosineLR(fresh(0.1), { warmup_steps = 2, total_steps = 10 })
        local okW, eW = pcall(function() wBad:load_state_dict({ format = 1, last = 'bad' }) end)
        local lBad = Oq.LinearWarmup(fresh(0.1), { warmup_steps = 4 })
        local okL, eL = pcall(function() lBad:load_state_dict({ format = 1, last = 'bad' }) end)
        check(not okW and tostring(eW):find('WarmupCosineLR load_state_dict needs .last', 1, true) ~= nil
            and not okL and tostring(eL):find('LinearWarmup load_state_dict needs .last', 1, true) ~= nil,
            '181a: scheduler loaders name their own class in errors', tostring(eW):sub(1, 50) .. '|' .. tostring(eL):sub(1, 50))
    end

    do
        -- Task 182: NanoGPT training wiring: WarmupCosineLR warmup = 5% of steps, floor = 10% of
        -- peak lr, and train_step steps the scheduler after the optimizer.
        local SCn = require(script.Parent)
        local On = SCn.NN.Optimizers
        local Tn = require(script.Parent.Core.Tensor.Tensor)
        local ModelN = require(script.Parent.Models.Language.NanoGPT)
        local model = ModelN.new(12, 8, 1, 2, 8, 0, false)
        local opt = On.SGD(model:parameters(), { lr = 0.1 })
        local sched = model:training_scheduler(opt, 100)
        local idx = Tn.new({ 2, 4 }, { dtype = DT.Int64 })
        local tgt = Tn.new({ 2, 4 }, { dtype = DT.Int64 })
        for i = 1, 2 do
            for j = 1, 4 do
                idx:set_({ i, j }, i + j)
                tgt:set_({ i, j }, 1 + ((i + j) % 12))
            end
        end
        local order = {}
        local origOptStep, origSchedStep = opt.step, sched.step
        opt.step = function(self, ...)
            table.insert(order, 'opt')
            return origOptStep(self, ...)
        end
        sched.step = function(self, ...)
            table.insert(order, 'sched')
            return origSchedStep(self, ...)
        end
        local before = model.wte:parameters()[1]:clone()
        local lrs = {}
        local lossOk = true
        for i = 1, 20 do
            local out = model:train_step(idx, tgt, opt, sched)
            lrs[i] = opt:get_lr()
            local lv = out.loss:item()
            if out.loss == nil or lv ~= lv or lv == math.huge or lv == -math.huge then lossOk = false end
        end
        opt.step, sched.step = origOptStep, origSchedStep
        check(lossOk, '182: 20 train_step calls each return a finite loss', '')
        local rise = true
        for i = 2, 5 do if lrs[i] <= lrs[i - 1] then rise = false end end
        local fall = true
        for i = 6, 20 do if lrs[i] >= lrs[i - 1] then fall = false end end
        check(rise and math.abs(lrs[1] - 0.02) < 1e-12 and math.abs(lrs[5] - 0.1) < 1e-12 and lrs[6] < 0.1 and fall and lrs[20] >= 0.01 and lrs[20] < lrs[6],
            '182: 20-step train_step run rises for 5% warmup (0.02..0.1) then falls', tostring(lrs[1]) .. '/' .. tostring(lrs[5]) .. '/' .. tostring(lrs[20]))
        local orderOk = #order == 40
        if orderOk then
            for i = 1, 40, 2 do
                if order[i] ~= 'opt' or order[i + 1] ~= 'sched' then orderOk = false end
            end
        end
        check(orderOk, '182: train_step calls optimizer:step then scheduler:step each step', tostring(#order))
        local after = model.wte:parameters()[1]
        local moved = false
        for i = 1, math.min(before.numel, after.numel) do
            if math.abs(before:reshape({ before.numel }):get({ i }) - after:reshape({ after.numel }):get({ i })) > 0 then moved = true end
        end
        check(moved, '182: train_step changes a parameter', '')
        local okMissing, eMissing = pcall(function() return model:train_step(idx, tgt, opt, nil) end)
        check(not okMissing and tostring(eMissing):find('needs a scheduler', 1, true) ~= nil,
            '182: train_step refuses a missing scheduler', tostring(eMissing):sub(1, 80))
        local opt2 = On.SGD(model:parameters(), { lr = 0.05 })
        local sched2 = model:training_scheduler(opt2, 40)
        local l2first, l2peak
        sched2:step()
        l2first = opt2:get_lr()
        for _ = 2, 40 do sched2:step() end
        l2peak = opt2:get_lr()
        sched2:step()
        local l2over = opt2:get_lr()
        check(math.abs(l2first - 0.025) < 1e-12 and math.abs(l2peak - 0.005) < 1e-12 and math.abs(l2over - 0.005) < 1e-12,
            '182: training_scheduler uses 5% warmup and clamps at 10% of peak lr', tostring(l2first) .. '/' .. tostring(l2peak) .. '/' .. tostring(l2over))
    end

    do
        -- Audit task 180: flat 3-D targets under sum/none/mean must agree with [B,T] targets.
        local SCa = require(script.Parent)
        local Ea = SCa.Enums.DType
        local Ta = require(script.Parent.Core.Tensor.Tensor)
        local Fa = SCa.NN.Functional
        local logits = Ta.new({ 2, 3, 4 }, { dtype = Ea.Float32 })
        local lf = logits:reshape({ 24 })
        for i = 1, 24 do lf:set_({ i }, ((i * 37) % 23) / 7 - 1.5) end
        local vals = { 1, 2, 3, 4, 2, 1 }
        local tRows = Ta.new({ 2, 3 }, { dtype = Ea.Int64 })
        local trf = tRows:reshape({ 6 })
        local tFlat = Ta.new({ 6 }, { dtype = Ea.Int64 })
        for i = 1, 6 do
            trf:set_({ i }, vals[i])
            tFlat:set_({ i }, vals[i])
        end
        local flatOk = true
        local flatErr = ''
        for _, red in ipairs({ 'mean', 'sum', 'none' }) do
            local x1 = logits:clone(); x1.requires_grad = true
            local x2 = logits:clone(); x2.requires_grad = true
            local ok1, l1 = pcall(function() return Fa.cross_entropy(x1, tFlat, { reduction = red }) end)
            local ok2, l2 = pcall(function() return Fa.cross_entropy(x2, tRows, { reduction = red }) end)
            if not (ok1 and ok2) then
                flatOk = false; flatErr = red .. ':' .. tostring(l1):sub(1, 60) .. '|' .. tostring(l2):sub(1, 60)
            else
                local n1 = l1.numel
                if n1 ~= l2.numel then flatOk = false; flatErr = red .. ':numel' end
                local a1 = l1:reshape({ n1 })
                local a2 = l2:reshape({ n1 })
                for i = 1, n1 do if math.abs(a1:get({ i }) - a2:get({ i })) > 1e-6 then flatOk = false; flatErr = red .. ':loss' end end
                local go = Ta.new(l1.shape, { dtype = Ea.Float32 })
                go:fill_(1)
                l1:backward(go)
                l2:backward(go)
                if x1.grad == nil or x2.grad == nil then flatOk = false; flatErr = red .. ':gradnil' else
                    local gf = x1.grad:reshape({ 24 })
                    local gs = x2.grad:reshape({ 24 })
                    for i = 1, 24 do
                        if math.abs(gf:get({ i }) - gs:get({ i })) > 1e-6 then flatOk = false; flatErr = red .. ':grad' end
                    end
                end
            end
        end
        check(flatOk, 'audit: 3-D flat [B*T] target agrees with [B,T] for mean/sum/none', flatErr)
    end

    do
        local Modules = require(script.Parent.Modules.init)
        local Image = require(script.Parent.NN.Image)
        local function sameBits(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            if #a.shape ~= #b.shape then return false end
            local fa, fb = a:flatten(), b:flatten()
            if fa.numel ~= fb.numel then return false end
            for i = 1, fa.numel do
                if fa:get({ i }) ~= fb:get({ i }) then return false end
            end
            return true
        end
        check(type(Modules.Upsample) == 'table' and type(Modules.Upsample.new) == 'function', '205: Modules aggregate exports Upsample with a constructor', '')
        local xg = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        xg.requires_grad = true
        local yg = Image.interpolate(xg, { 3, 3 }, 'bilinear')
        yg:sum():backward()
        local gg = xg.grad
        local gOk = gg ~= nil
        if gOk then
            local gf = gg:flatten()
            for i = 1, 4 do
                if math.abs(gf:get({ i }) - 2.25) > 1e-4 then gOk = false end
            end
        end
        check(gOk, '205: bilinear interpolate backward is analytic (2x2->3x3 sum grad 2.25 each)', tostring(if gg ~= nil then gg:get({ 1, 1, 1, 1 }) else -1))
        local conv = Modules.Conv2d.new(1, 1, 2)
        local net = Modules.Sequential.new({ conv, Modules.Upsample.new({ 4, 4 }, 'bilinear') })
        local xa = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        xa.requires_grad = true
        local ya = net:forward(xa)
        check(#ya.shape == 4 and ya.shape[1] == 1 and ya.shape[2] == 1 and ya.shape[3] == 4 and ya.shape[4] == 4,
            '205: Sequential(Conv2d, Upsample) forward runs and gives [1,1,4,4]', table.concat(ya.shape, 'x'))
        ya:sum():backward()
        local gxa = xa.grad
        local gwa = conv.weight.grad
        local gba = conv.bias.grad
        local hasAGrads = gxa ~= nil and gwa ~= nil and gba ~= nil
        local xb = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        xb.requires_grad = true
        conv:zero_grad(true)
        local yb = Image.interpolate(conv:forward(xb), { 4, 4 }, 'bilinear')
        yb:sum():backward()
        local gxb = xb.grad
        local gwb = conv.weight.grad
        local gbb = conv.bias.grad
        local hasBGrads = gxb ~= nil and gwb ~= nil and gbb ~= nil
        check(sameBits(ya, yb), '205: Upsample output is bit-identical to explicit Image.interpolate', '')
        check(hasAGrads and hasBGrads and sameBits(gxa, gxb) and sameBits(gwa, gwb) and sameBits(gba, gbb),
            '205: Upsample grads are bit-identical to explicit interpolate grads', '')
    end
    do
        local Image = require(script.Parent.NN.Image)
        local function oldInterp(input: TypesMod.RuntimeValue, size: { number }, mode: string, align: boolean): TypesMod.RuntimeValue
            local TensorMod = require(script.Parent.Core.Tensor.Tensor)
            local function srcCoord(dst: number, din: number, dout: number, isNearest: boolean): number
                if dout == 1 then return 0 end
                if align then
                    local r = dst * (din - 1) / (dout - 1)
                    if isNearest then return math.floor(r + 0.5) end
                    return r
                end
                local scale = din / dout
                if isNearest then return math.floor(dst * scale) end
                return (dst + 0.5) * scale - 0.5
            end
            local n, cn, hi, wi = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
            local ho, wo = size[1], size[2]
            local out = TensorMod.new({ n, cn, ho, wo }, { dtype = input.dtype })
            if mode == 'nearest' then
                for b = 1, n do
                    for ch = 1, cn do
                        for oh = 1, ho do
                            local ys = srcCoord(oh - 1, hi, ho, true)
                            if ys < 0 then ys = 0 elseif ys > hi - 1 then ys = hi - 1 end
                            for ow = 1, wo do
                                local xs = srcCoord(ow - 1, wi, wo, true)
                                if xs < 0 then xs = 0 elseif xs > wi - 1 then xs = wi - 1 end
                                out:set_({ b, ch, oh, ow }, input:get({ b, ch, ys + 1, xs + 1 }))
                            end
                        end
                    end
                end
                return out
            end
            for b = 1, n do
                for ch = 1, cn do
                    for oh = 1, ho do
                        local ys = srcCoord(oh - 1, hi, ho, false)
                        local y0 = math.floor(ys)
                        local wy = ys - y0
                        local y0c, y1c
                        if y0 < 0 then y0c, y1c, wy = 0, 0, 0
                        elseif y0 >= hi - 1 then y0c, y1c, wy = hi - 1, hi - 1, 0
                        else y0c, y1c = y0, y0 + 1 end
                        for ow = 1, wo do
                            local xs = srcCoord(ow - 1, wi, wo, false)
                            local x0 = math.floor(xs)
                            local wx = xs - x0
                            local x0c, x1c
                            if x0 < 0 then x0c, x1c, wx = 0, 0, 0
                            elseif x0 >= wi - 1 then x0c, x1c, wx = wi - 1, wi - 1, 0
                            else x0c, x1c = x0, x0 + 1 end
                            local v00 = input:get({ b, ch, y0c + 1, x0c + 1 })
                            local v01 = input:get({ b, ch, y0c + 1, x1c + 1 })
                            local v10 = input:get({ b, ch, y1c + 1, x0c + 1 })
                            local v11 = input:get({ b, ch, y1c + 1, x1c + 1 })
                            local top = v00 + (v01 - v00) * wx
                            local bot = v10 + (v11 - v10) * wx
                            out:set_({ b, ch, oh, ow }, top + (bot - top) * wy)
                        end
                    end
                end
            end
            return out
        end
        local function bitsEqual(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            if #a.shape ~= #b.shape then return false end
            local fa, fb = a:flatten(), b:flatten()
            for i = 1, fa.numel do
                if fa:get({ i }) ~= fb:get({ i }) then return false end
            end
            return true
        end
        SC.manual_seed(206)
        local x1 = SC.rand({ 1, 2, 3, 4 })
        local nOk = bitsEqual(Image.interpolate(x1, { 6, 7 }, 'nearest', { align_corners = false }), oldInterp(x1, { 6, 7 }, 'nearest', false))
            and bitsEqual(Image.interpolate(x1, { 5, 9 }, 'nearest', { align_corners = true }), oldInterp(x1, { 5, 9 }, 'nearest', true))
        check(nOk, '206: nearest span path bit-identical to per-element loop (align false and true)', '')
        local bOk = bitsEqual(Image.interpolate(x1, { 6, 7 }, 'bilinear', { align_corners = false }), oldInterp(x1, { 6, 7 }, 'bilinear', false))
            and bitsEqual(Image.interpolate(x1, { 5, 9 }, 'bilinear', { align_corners = true }), oldInterp(x1, { 5, 9 }, 'bilinear', true))
        check(bOk, '206: bilinear two-row span path bit-identical to per-element loop (align false and true)', '')
        local xT = SC.rand({ 1, 4, 3, 2 }):transpose(3, 4)
        local xC = xT:contiguous()
        check(bitsEqual(Image.interpolate(xT, { 5, 7 }, 'bilinear'), Image.interpolate(xC, { 5, 7 }, 'bilinear')),
            '206: non-contiguous input is read in logical order and matches contiguous', '')
    end
    do
        local Image = require(script.Parent.NN.Image)
        local Functional = require(script.Parent.NN.Functional)
        local function bitsEqual(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            if #a.shape ~= #b.shape then return false end
            local fa, fb = a:flatten(), b:flatten()
            for i = 1, fa.numel do
                if fa:get({ i }) ~= fb:get({ i }) then return false end
            end
            return true
        end
        local constVals = table.create(16, 3.5)
        local xConst = SC.tensor(constVals, { 1, 1, 4, 4 })
        local yConst = Image.interpolate(xConst, { 6, 7 }, 'area')
        local constOk = true
        local cf = yConst:flatten()
        for i = 1, cf.numel do
            if math.abs(cf:get({ i }) - 3.5) > 1e-6 then constOk = false end
        end
        check(constOk, '207: area of a constant input stays constant (3.5)', '')
        SC.manual_seed(207)
        local x4 = SC.rand({ 1, 2, 4, 4 })
        local yArea = Image.interpolate(x4, { 2, 2 }, 'area')
        local yPool = Functional.avg_pool2d(x4, 2)
        check(bitsEqual(yArea, yPool), '207: area 4x4->2x2 bit-identical to avg_pool2d(2)', '')
        local xga = x4:clone(); xga.requires_grad = true
        local xgb = x4:clone(); xgb.requires_grad = true
        Image.interpolate(xga, { 2, 2 }, 'area'):sum():backward()
        Functional.avg_pool2d(xgb, 2):sum():backward()
        check(xga.grad ~= nil and xgb.grad ~= nil and bitsEqual(xga.grad, xgb.grad),
            '207: area backward parity with avg_pool2d(2)', '')
        local qVals = {}
        for r = 0, 5 do
            for c = 0, 5 do
                table.insert(qVals, r * r + 2 * c * c + 3 * r * c + 1)
            end
        end
        local xq = SC.tensor(qVals, { 1, 1, 6, 6 })
        local yq = Image.interpolate(xq, { 11, 11 }, 'bicubic', { align_corners = true })
        local qMax = 0
        for oh0 = 2, 7 do
            for ow0 = 2, 7 do
                local sy, sx = oh0 * 0.5, ow0 * 0.5
                local want = sy * sy + 2 * sx * sx + 3 * sy * sx + 1
                local d = math.abs(yq:get({ 1, 1, oh0 + 1, ow0 + 1 }) - want)
                if d > qMax then qMax = d end
            end
        end
        check(qMax < 1e-5, '207: bicubic reproduces a quadratic in the interior (maxdiff <= 1e-5)', string.format('maxdiff=%.2e', qMax))
        local stepVals = {}
        for r = 0, 3 do
            for c = 0, 3 do table.insert(stepVals, if c < 2 then 0 else 1) end
        end
        local xs = SC.tensor(stepVals, { 1, 1, 4, 4 })
        local ys = Image.interpolate(xs, { 8, 8 }, 'bicubic')
        local sFlat = ys:flatten()
        local mn, mx, finite = math.huge, -math.huge, true
        for i = 1, sFlat.numel do
            local v = sFlat:get({ i })
            if v ~= v or v == math.huge or v == -math.huge then finite = false end
            if v < mn then mn = v end
            if v > mx then mx = v end
        end
        check(finite and mn < 0 and mx > 1, '207: bicubic overshoots a step edge and stays finite', string.format('min=%.4f max=%.4f', mn, mx))
        local xg2 = x4:clone(); xg2.requires_grad = true
        local yg2 = Image.interpolate(xg2, { 5, 5 }, 'bicubic')
        yg2:sum():backward()
        local gOk = xg2.grad ~= nil
        if gOk then
            local gf = xg2.grad:flatten()
            for i = 1, gf.numel do
                local v = gf:get({ i })
                if v ~= v or v == math.huge or v == -math.huge then gOk = false end
            end
        end
        check(gOk, '207: bicubic keeps gradients finite through the backward tap scatter', '')
        local xn = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        xn.requires_grad = true
        Image.interpolate(xn, { 4, 4 }, 'nearest'):sum():backward()
        local ng = xn.grad
        local ngOk = ng ~= nil
        if ngOk then
            local nf = ng:flatten()
            for i = 1, 4 do
                if math.abs(nf:get({ i }) - 4) > 1e-6 then ngOk = false end
            end
        end
        check(ngOk, '207: nearest backward scatters each source cell 2x2=4 times (analytic)', '')
        local xov = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        xov.requires_grad = true
        Image.interpolate(xov, { 3, 3 }, 'area'):sum():backward()
        local og = xov.grad
        local ogOk = og ~= nil
        if ogOk then
            local of = og:flatten()
            for i = 1, 4 do
                if math.abs(of:get({ i }) - 2.25) > 1e-5 then ogOk = false end
            end
        end
        check(ogOk, '207: area upsampling overlapping windows sum gradient 2.25 per cell (analytic)', '')
        local fdv = { 0.5, -1, 2, 1.5, 0.25, -2, 3, -0.5, 1 }
        local xf = SC.tensor(fdv, { 1, 1, 3, 3 })
        xf.requires_grad = true
        Image.interpolate(xf, { 4, 4 }, 'bicubic'):sum():backward()
        local gb = xf.grad
        local fdBad = 0
        if gb == nil then
            fdBad = 1
        else
            local gf = gb:flatten()
            local h = 1e-2
            for i = 1, 9 do
                local vp = table.clone(fdv); vp[i] += h
                local vm = table.clone(fdv); vm[i] -= h
                local fp = Image.interpolate(SC.tensor(vp, { 1, 1, 3, 3 }), { 4, 4 }, 'bicubic'):sum():item()
                local fm = Image.interpolate(SC.tensor(vm, { 1, 1, 3, 3 }), { 4, 4 }, 'bicubic'):sum():item()
                local err = math.abs((fp - fm) / (2 * h) - gf:get({ i }))
                if err > fdBad then fdBad = err end
            end
        end
        check(fdBad < 1e-3, '207: bicubic backward matches central finite differences (max err < 1e-3)', string.format('maxerr=%.2e', fdBad))
    end
    do
        local Image = require(script.Parent.NN.Image)
        local function sameBits(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): boolean
            if #a.shape ~= #b.shape then return false end
            local fa, fb = a:flatten(), b:flatten()
            if fa.numel ~= fb.numel then return false end
            for i = 1, fa.numel do
                if fa:get({ i }) ~= fb:get({ i }) then return false end
            end
            return true
        end
        local function srcCoord(dst: number, din: number, dout: number, isNearest: boolean): number
            if dout == 1 then return 0 end
            local scale = din / dout
            if isNearest then return math.floor(dst * scale) end
            return (dst + 0.5) * scale - 0.5
        end
        local function nearIx(dst: number, din: number, dout: number): number
            local s = srcCoord(dst, din, dout, true)
            if s < 0 then return 0 elseif s > din - 1 then return din - 1 end
            return s
        end
        local function bilC(dst: number, din: number, dout: number): (number, number, number)
            local s = srcCoord(dst, din, dout, false)
            local i0 = math.floor(s)
            local w = s - i0
            if i0 < 0 then return 0, 0, 0 elseif i0 >= din - 1 then return din - 1, din - 1, 0 end
            return i0, i0 + 1, w
        end
        local function oldBack(input: TypesMod.RuntimeValue, grad: TypesMod.RuntimeValue, mode: string): TypesMod.RuntimeValue
            local TensorMod = require(script.Parent.Core.Tensor.Tensor)
            local g = TensorMod.new(input.shape, { dtype = input.dtype })
            g:zero_()
            local n, cn, hi, wi = input.shape[1], input.shape[2], input.shape[3], input.shape[4]
            local ho, wo = grad.shape[3], grad.shape[4]
            if mode == 'nearest' then
                for b = 1, n do
                    for ch = 1, cn do
                        for oh = 1, ho do
                            local gy = nearIx(oh - 1, hi, ho)
                            for ow = 1, wo do
                                local gx = nearIx(ow - 1, wi, wo)
                                local dst = { b, ch, gy + 1, gx + 1 }
                                g:set_(dst, g:get(dst) + grad:get({ b, ch, oh, ow }))
                            end
                        end
                    end
                end
                return g
            end
            for b = 1, n do
                for ch = 1, cn do
                    for oh = 1, ho do
                        local y0c, y1c, wy = bilC(oh - 1, hi, ho)
                        local wy0 = 1 - wy
                        for ow = 1, wo do
                            local x0c, x1c, wx = bilC(ow - 1, wi, wo)
                            local wx0 = 1 - wx
                            local gv = grad:get({ b, ch, oh, ow })
                            local c00 = { b, ch, y0c + 1, x0c + 1 }
                            local c01 = { b, ch, y0c + 1, x1c + 1 }
                            local c10 = { b, ch, y1c + 1, x0c + 1 }
                            local c11 = { b, ch, y1c + 1, x1c + 1 }
                            g:set_(c00, g:get(c00) + gv * (wx0 * wy0))
                            g:set_(c01, g:get(c01) + gv * (wx * wy0))
                            g:set_(c10, g:get(c10) + gv * (wx0 * wy))
                            g:set_(c11, g:get(c11) + gv * (wx * wy))
                        end
                    end
                end
            end
            return g
        end
        local xv, gv = {}, {}
        for i = 1, 24 do xv[i] = ((i * 17) % 29 - 14) * 0.125 end
        for i = 1, 84 do gv[i] = ((i * 13) % 31 - 15) * 0.0625 end
        for _, dt in ipairs({ TypesMod.Enums.DType.Float32, TypesMod.Enums.DType.Float64, TypesMod.Enums.DType.Float16, TypesMod.Enums.DType.BFloat16 }) do
            local x = SC.tensor(xv, { 1, 2, 3, 4 }, nil, dt)
            local go = SC.tensor(gv, { 1, 2, 6, 7 }, nil, dt)
            for _, mode in ipairs({ 'nearest', 'bilinear' }) do
                local xg = x:clone(); xg.requires_grad = true
                local y = Image.interpolate(xg, { 6, 7 }, mode)
                local fn = rawget(y, '_backward') :: ((TypesMod.RuntimeValue, TypesMod.RuntimeValue) -> { TypesMod.RuntimeValue })
                local newG = fn(y, go)[1]
                local oldG = oldBack(x, go, mode)
                check(sameBits(oldG, newG), '205a: ' .. mode .. ' span-aware backward is bit-identical to old loop (' .. tostring(dt) .. ')', '')
            end
        end
        local x4b = SC.tensor({ 1, 2, 3, 4 }, { 1, 1, 2, 2 })
        check(sameBits(Image.interpolate(x4b, { 4, 4 }), Image.interpolate(x4b, { 4, 4 }, 'nearest')),
            '207b: default mode stays nearest', '')
        local rmOk = Image.recommendedMode(x4b, { 1, 1 }) == 'area' and Image.recommendedMode(x4b, { 4, 4 }) == 'nearest'
            and Image.recommendedMode(x4b, { 4, 2 }) == 'nearest' and Image.recommendedMode(x4b, { 8, 8 }) == 'nearest'
        check(rmOk, '207b: recommendedMode selects area only when both axes shrink', '')
        check(sameBits(Image.interpolate(x4b, { 1, 1 }, Image.recommendedMode(x4b, { 1, 1 })), Image.interpolate(x4b, { 1, 1 }, 'area')),
            '207b: helper sends shrinking callers to explicit area', '')
    end

    do
        -- Backward-sweep hardening pins: dev-diagnosable errors for invalid loss inputs,
        -- non-tensor Identity input, and module registration cycles.
        local Tv2 = require(script.Parent.Core.Tensor.Tensor)
        local L = require(script.Parent.NN.Losses)
        local Mod = require(script.Parent.Modules.init)
        local function errMsg(fn)
            local ok, e = pcall(fn)
            return if ok then nil else tostring(e)
        end
        local a = Tv2.new({ 2, 2 })
        local b = Tv2.new({ 2, 3 })
        local e1 = errMsg(function() return L.binary_cross_entropy(a, b) end)
        check(e1 ~= nil and string.find(e1, 'shape mismatch of {2, 3}, expected {2, 2}', 1, true) ~= nil,
            'sweep pin: BCE target shape mismatch names both shapes', tostring(e1))
        local bad = Tv2.new({ 2, 2 }); bad:fill_(2)
        local e2 = errMsg(function() return L.binary_cross_entropy(a, bad) end)
        check(e2 ~= nil and string.find(e2, 'target values must be in [0, 1]', 1, true) ~= nil,
            'sweep pin: BCE out-of-range target reports range', tostring(e2))
        local e3 = errMsg(function() return Mod.Identity.new():forward(5) end)
        check(e3 ~= nil and string.find(e3, 'Identity:forward: input must be a Tensor', 1, true) ~= nil,
            'sweep pin: Identity refuses non-tensor input', tostring(e3))
        local root = Mod.Module.new('root')
        local e4 = errMsg(function() root:register_module('self', root) end)
        check(e4 ~= nil and string.find(e4, 'cycle detected', 1, true) ~= nil,
            'sweep pin: Module refuses self-registration cycle', tostring(e4))
    end

    do
        -- Task 806: the root module table is callable (alias of LewaTorch.new) and a
        -- tensor is callable with no arguments to make an independent copy (like :clone()).
        local Root = require(script.Parent)
        local E = TypesMod.Enums.DType
        local fromCall = Root({ 1, 2, 3 })
        check(Root.is_tensor(fromCall) and fromCall.shape[1] == 3 and fromCall:get({ 2 }) == 2,
            '806: LewaTorch(data) is callable and returns a tensor with the data', tostring(fromCall))
        check(Root(7):get({ 1 }) == 7, '806: LewaTorch(number) fills a scalar tensor', tostring(Root(7):get({ 1 })))
        local full = Root({ 1, 2, 3, 4 }, { 2, 2 }, true, E.Float64)
        check(full.shape[1] == 2 and full.shape[2] == 2 and full.requires_grad == true and full.dtype == E.Float64,
            '806: LewaTorch(data, shape, requires_grad, dtype) forwards every constructor argument',
            tostring(full.shape[1]) .. 'x' .. tostring(full.shape[2]) .. '/' .. tostring(full.requires_grad) .. '/' .. tostring(full.dtype))
        check(Root.tensor == Root.new, '806: LewaTorch.tensor stays the LewaTorch.new alias', '')
        local src = Root.tensor({ 1, 2, 3, 4 }, { 2, 2 })
        local copy = src()
        check(copy ~= src and Root.is_tensor(copy) and copy.shape[1] == 2 and copy.shape[2] == 2
            and copy.dtype == src.dtype and copy:get({ 1, 1 }) == 1 and copy:get({ 2, 2 }) == 4,
            '806: calling a tensor returns a new tensor with the same shape, dtype and values', '')
        copy:set_({ 1, 1 }, 99)
        check(src:get({ 1, 1 }) == 1, '806: mutating the copy leaves the source unchanged', tostring(src:get({ 1, 1 })))
        src:set_({ 2, 2 }, 77)
        check(copy:get({ 2, 2 }) == 4, '806: mutating the source leaves the copy unchanged', tostring(copy:get({ 2, 2 })))
        local viewSrc = Root.tensor({ 1, 2, 3, 6 }, { 2, 2 })
        local viewCopy = viewSrc:t()()
        check(viewCopy.shape[1] == 2 and viewCopy.shape[2] == 2 and viewCopy:is_contiguous()
            and viewCopy:get({ 1, 2 }) == 3 and viewCopy:get({ 2, 1 }) == 2,
            '806: calling a transposed view returns a contiguous copy', '')
        local g = Root.tensor({ 2, 3 }, { 2 }, true)
        local gc = g()
        gc:mul(3):sum():backward()
        local g1, g2 = g.grad and g.grad:get({ 1 }), g.grad and g.grad:get({ 2 })
        check(gc.requires_grad == true and g1 == 3 and g2 == 3,
            '806: calling a requires_grad tensor keeps the autograd link', tostring(g1) .. '/' .. tostring(g2))
        local okArgs, errArgs = pcall(function() return src(1) end)
        check(not okArgs and string.find(tostring(errArgs), 'takes no arguments', 1, true) ~= nil,
            '806: calling a tensor with arguments raises a clear error', tostring(errArgs))
        local okTensorData, errTensorData = pcall(function() return Root(src) end)
        check(not okTensorData and string.find(tostring(errTensorData), 'not a Tensor', 1, true) ~= nil,
            '806: LewaTorch(tensor) instead of a number or table raises a named error', tostring(errTensorData))
        local dead = Root.tensor({ 1 })
        dead:destroy()
        local okDead, errDead = pcall(function() return dead() end)
        check(not okDead and string.find(tostring(errDead), 'destroyed', 1, true) ~= nil,
            '806: calling a destroyed tensor raises a clear error', tostring(errDead))
    end

    checkSourceBudget(#script.Source)
    return count
end

return M
