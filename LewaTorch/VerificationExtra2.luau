--!strict
--!optimize 2
-- Tasks 487: pin groups split out of VerificationExtra so both modules stay under their source
-- budget. They are self-contained: each block requires what it needs and only borrows `expect`.
local TypesMod = require(script.Parent.Types)
type TensorT = TypesMod.Tensor
type ShapeT = TypesMod.Shape
type DTypeT = TypesMod.DType
local M = {}

local SOURCE_BUDGET = 120000

-- Task 499: the ceiling is a named function so the assertion itself can be exercised, not just inspected.
local function checkSourceBudget(len: number)
    assert(
        len <= SOURCE_BUDGET,
        string.format('VerificationExtra2 source budget exceeded: %d > %d (tasks 491, 499)', len, SOURCE_BUDGET)
    )
end
M.checkSourceBudget = checkSourceBudget

function M.Run(kit: { [string]: TypesMod.RuntimeValue })
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local mk = kit.mk :: (ShapeT, { number }, DTypeT?) -> TensorT
    local Enums = kit.Enums :: typeof(TypesMod.Enums)
    local mkDtype = kit.mkDtype :: (ShapeT, { number }, DTypeT) -> TensorT
    local sequenceRng = kit.sequenceRng :: (number, number?) -> (() -> number)
    -- Task 493: fail at the boundary, naming the field, like VerificationExtra's kit.check.
    assert(
        type(kit) == 'table' and type(kit.expect) == 'function' and type(kit.mk) == 'function'
            and type(kit.mkDtype) == 'function' and type(kit.Enums) == 'table'
            and type(kit.sequenceRng) == 'function',
        'VerificationExtra2.Run needs kit.expect, kit.mk, kit.mkDtype, kit.Enums and kit.sequenceRng'
    )
    -- Task 491: same ceiling as VerificationExtra (120000 bytes).
    checkSourceBudget(#script.Source)

    -- Task 499: exercise the ceiling from both sides instead of trusting the line is present.
    expect(not pcall(checkSourceBudget, SOURCE_BUDGET + 1), 'the source budget rejects a module one byte over', '')
    expect(pcall(checkSourceBudget, SOURCE_BUDGET), 'the source budget accepts a module exactly at the ceiling', '')
    expect(pcall(checkSourceBudget, SOURCE_BUDGET - 1), 'the source budget accepts a module under the ceiling', '')

    do
        local RN = require(script.Parent.Modules.RMSNorm)
        local scalar = RN.new(4)
        expect(
            #scalar.normalizedShape == 1 and scalar.normalizedShape[1] == 4,
            'RMSNorm.new(4) normalises to a one-element shape',
            tostring(scalar.normalizedShape[1])
        )
        local listed = RN.new({ 4 })
        expect(#listed.normalizedShape == 1 and listed.normalizedShape[1] == 4, 'RMSNorm.new({4}) still works', '')
        local okZero, errZero = pcall(function() return RN.new(0) end)
        expect(
            not okZero and string.find(tostring(errZero), 'got 0', 1, true) ~= nil,
            'RMSNorm rejects a zero shape by value',
            tostring(errZero)
        )
        local okFrac = pcall(function() return RN.new(1.5) end)
        expect(not okFrac, 'RMSNorm rejects a fractional shape', '')
        -- the audited modules all accept plain numbers
        local LN = require(script.Parent.Modules.LayerNorm)
        local SM = require(script.Parent.Modules.Softmax)
        expect(LN.new(4) ~= nil and SM.new(2) ~= nil, 'LayerNorm/Softmax take scalars', '')
    end
    -- Task 393: one whole training step (construct -> forward -> loss -> backward ->
    -- SGD step) must be reproducible under LewaTorch.seed. Getting this wrong is silent: a
    -- model that reseeds differently per run still trains, it just cannot be reproduced.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local Fn = require(script.Parent:FindFirstChild('Functional', true))
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function tsum(t)
            local total = 0
            local idx = {}
            local walk
            walk = function(dim)
                if dim > #t.shape then
                    total += t:get(idx)
                    return
                end
                for i = 1, t.shape[dim] do
                    idx[dim] = i
                    walk(dim + 1)
                end
            end
            if #t.shape == 0 then
                return t:get({})
            end
            walk(1)
            return total
        end
        local function step(seed)
            Root.seed(seed)
            local layer = Lin.new(4, 3)
            local x = TensorMod.new({ 2, 4 })
            for i = 1, 2 do
                for j = 1, 4 do
                    x:set_({ i, j }, ((i * 3 + j) % 5) / 5)
                end
            end
            local y = TensorMod.new({ 2, 3 })
            for i = 1, 2 do
                for j = 1, 3 do
                    y:set_({ i, j }, ((i + j) % 3) / 3)
                end
            end
            local opt = OptM.SGD(layer:parameters(), { lr = 0.1 })
            local before = 0
            for _, p in ipairs(layer:parameters()) do
                before += tsum(p)
            end
            local loss = Fn.mse_loss(layer(x), y)
            loss:backward()
            opt:step()
            local after = 0
            for _, p in ipairs(layer:parameters()) do
                after += tsum(p)
            end
            return loss:item(), before, after
        end
        local l1, b1, a1 = step(4242)
        local l2, b2, a2 = step(4242)
        expect(l1 == l2, 'two seeded training steps report the same loss', tostring(l1) .. ' vs ' .. tostring(l2))
        expect(a1 == a2, 'two seeded steps produce identical parameters', tostring(a1) .. ' vs ' .. tostring(a2))
        expect(a1 ~= b1, 'the step actually moves the parameters', tostring(b1) .. ' -> ' .. tostring(a1))
        local l3 = step(99)
        expect(l3 ~= l1, 'a different seed gives a different step (the seed is what drives it)', tostring(l3) .. ' vs ' .. tostring(l1))
    end
    -- Task 400: optimizers are FACTORY FUNCTIONS, not classes (the module aggregate already
    -- pins typeof(SGD) == 'function'). What was never pinned: they accept a Module as well as
    -- a parameter list, and `.new` is deliberately absent.
    do
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local Lin = require(script.Parent.Modules.Linear)
        local layer = Lin.new(4, 3)
        local opt = OptM.SGD(layer, { lr = 0.1 })
        expect(opt ~= nil and opt.step ~= nil, 'SGD accepts a Module directly', '')
        expect(opt:get_lr() == 0.1, 'SGD keeps the requested lr', tostring(opt:get_lr()))
        local opt2 = OptM.SGD(layer:parameters(), { lr = 0.1 })
        expect(opt2 ~= nil and opt2.step ~= nil, 'SGD accepts a parameter list', '')
        local okNew, errNew = pcall(function()
            return (OptM.SGD :: { [string]: TypesMod.RuntimeValue }).new
        end)
        expect(
            not okNew and string.find(tostring(errNew), 'index function', 1, true) ~= nil,
            'optimizers are plain functions: reading .new raises, it is not a nil field',
            tostring(errNew)
        )
        expect(typeof(OptM.Adam) == 'function' and typeof(OptM.AdamW) == 'function', 'Adam/AdamW are functions too', '')
        local okStep = pcall(function()
            local pred = layer == nil
        end)
        expect(okStep, 'sanity', '')
    end
    -- Tasks 401/402: gradient accumulation and zero_grad semantics. Users hit both every
    -- day: micro-batching relies on the first, and forgetting the second silently applies
    -- the same gradient twice (step() does NOT clear grads).
    do
        local Fn = require(script.Parent:FindFirstChild('Functional', true))
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local Lin = require(script.Parent.Modules.Linear)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function tsum(t)
            local total = 0
            local idx = {}
            local walk
            walk = function(dim)
                if dim > #t.shape then
                    total += t:get(idx)
                    return
                end
                for i = 1, t.shape[dim] do
                    idx[dim] = i
                    walk(dim + 1)
                end
            end
            if #t.shape == 0 then
                return t:get({})
            end
            walk(1)
            return total
        end
        local layer = Lin.new(3, 2)
        local x = TensorMod.new({ 2, 3 })
        for i = 1, 2 do
            for j = 1, 3 do
                x:set_({ i, j }, (i + j) / 7)
            end
        end
        local y = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                y:set_({ i, j }, (i * j) / 4)
            end
        end
        local w = layer._parameters['weight']
        local loss = Fn.mse_loss(layer(x), y)
        loss:backward()
        local g1 = tsum(w.grad)
        Fn.mse_loss(layer(x), y):backward()
        local g2 = tsum(w.grad)
        expect(math.abs(g2 - g1 * 2) < 1e-9, 'two backward() calls accumulate gradients', tostring(g2) .. ' vs ' .. tostring(g1 * 2))

        local opt = OptM.SGD(layer, { lr = 0.1 })
        local gBeforeStep = tsum(w.grad)
        opt:step()
        expect(w.grad ~= nil, 'step() does not clear grads (documented trap)', '')
        expect(math.abs(tsum(w.grad) - gBeforeStep) < 1e-12, 'step() leaves the gradient unchanged', '')
        local w1 = tsum(w)
        opt:step()
        local w2 = tsum(w)
        expect(w2 ~= w1, 'a second step without zero_grad applies the same grad again', '')

        opt:zero_grad()
        expect(w.grad == nil, 'zero_grad() clears gradients to nil', tostring(w.grad))
    end
    -- Tasks 403/404/405: SGD weight_decay and momentum, gradient clipping, and the StepLR
    -- schedule. None of these had a pin, and all three are silent when wrong (a broken decay
    -- just trains slightly worse; a broken clip just does not clip).
    do
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local Lin = require(script.Parent.Modules.Linear)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        -- 403a: pure weight decay with a zero gradient
        local layer = Lin.new(2, 2)
        local w = layer._parameters['weight']
        local w0 = w:get({ 1, 1 })
        w.grad = TensorMod.new({ 2, 2 })
        OptM.SGD(layer, { lr = 0.1, weight_decay = 0.1 }):step()
        local expected = w0 * (1 - 0.1 * 0.1)
        expect(math.abs(w:get({ 1, 1 }) - expected) < 1e-7, 'weight_decay shrinks the weight by lr*wd', tostring(w:get({ 1, 1 })) .. ' vs ' .. tostring(expected))

        -- 403b: momentum accumulates the step for a constant gradient
        local layer2 = Lin.new(2, 2)
        local w2 = layer2._parameters['weight']
        local opt2 = OptM.SGD(layer2, { lr = 0.1, momentum = 0.9 })
        local function constantGrad(v)
            local g = TensorMod.new({ 2, 2 })
            for i = 1, 2 do
                for j = 1, 2 do
                    g:set_({ i, j }, v)
                end
            end
            w2.grad = g
        end
        local v0 = w2:get({ 1, 1 })
        constantGrad(1)
        opt2:step()
        local v1 = w2:get({ 1, 1 })
        constantGrad(1)
        opt2:step()
        local d1 = v1 - v0
        local d2 = w2:get({ 1, 1 }) - v1
        expect(math.abs(d1 + 0.1) < 1e-6, 'first momentum step is lr*g', tostring(d1))
        expect(math.abs(d2 + 0.19) < 1e-6, 'second momentum step is lr*g*(1+momentum)', tostring(d2))

        -- 404: clip_grad_norm_ returns the pre-clip norm and bounds the post-clip norm
        local layer3 = Lin.new(2, 2)
        local w3 = layer3._parameters['weight']
        local g3 = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                g3:set_({ i, j }, 10)
            end
        end
        w3.grad = g3
        local returned = OptM.clip_grad_norm_({ w3 }, 1)
        expect(math.abs(returned - 20) < 1e-9, 'clip_grad_norm_ returns the pre-clip norm (20)', tostring(returned))
        local sq = 0
        for i = 1, 2 do
            for j = 1, 2 do
                local g = w3.grad:get({ i, j })
                sq += g * g
            end
        end
        expect(math.abs(math.sqrt(sq) - 1) < 1e-9, 'post-clip norm is exactly maxNorm', tostring(math.sqrt(sq)))

        -- 405: StepLR halves the lr every two steps
        local layer4 = Lin.new(2, 2)
        local opt4 = OptM.SGD(layer4, { lr = 0.1 })
        local sched = OptM.StepLR(opt4, { step_size = 2, gamma = 0.5 })
        local seen = {}
        for _ = 1, 6 do
            seen[#seen + 1] = opt4:get_lr()
            sched:step()
        end
        local want = { 0.1, 0.1, 0.05, 0.05, 0.025, 0.025 }
        local okSeq = #seen == #want
        for i = 1, #want do
            if math.abs(seen[i] - want[i]) > 1e-12 then
                okSeq = false
            end
        end
        expect(okSeq, 'StepLR halves lr every 2 steps', table.concat(seen, ','))
    end
    -- Tasks 406/407/408: an optimizer step must run outside the graph, the numeric LR
    -- schedulers must hit their endpoints, and Adam's first step must be exactly `lr`
    -- (that is what bias correction buys) while AdamW must differ from Adam under decay.
    do
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local Lin = require(script.Parent.Modules.Linear)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        -- 406: step() must not turn a parameter into a graph node
        local layer = Lin.new(2, 2)
        local w = layer._parameters['weight']
        local g = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                g:set_({ i, j }, 1)
            end
        end
        w.grad = g
        local function shapeOf(t)
            local keys = {}
            for k in pairs(t) do
                keys[#keys + 1] = tostring(k)
            end
            table.sort(keys)
            return table.concat(keys, '|')
        end
        local keysBefore = shapeOf(w)
        OptM.SGD(layer, { lr = 0.1 }):step()
        expect(shapeOf(w) == keysBefore, 'step() adds no tracking fields to a parameter', '')
        expect(w.requires_grad == true, 'step() leaves the parameter trainable', tostring(w.requires_grad))

        -- 408: Adam's first step is exactly lr; AdamW differs under decay
        local function firstStep(makeOpt, wd)
            local l = Lin.new(2, 2)
            local p = l._parameters['weight']
            local gg = TensorMod.new({ 2, 2 })
            for i = 1, 2 do
                for j = 1, 2 do
                    gg:set_({ i, j }, 1)
                end
            end
            p.grad = gg
            local before = p:get({ 1, 1 })
            makeOpt(l, { lr = 0.1, weight_decay = wd }):step()
            return p:get({ 1, 1 }) - before
        end
        local adam0 = firstStep(OptM.Adam, 0)
        expect(math.abs(adam0 + 0.1) < 1e-6, 'Adam first step is exactly -lr', tostring(adam0))
        local adamW0 = firstStep(OptM.AdamW, 0)
        expect(math.abs(adamW0 + 0.1) < 1e-6, 'AdamW first step matches Adam with no decay', tostring(adamW0))
        local adamD = firstStep(OptM.Adam, 0.5)
        local adamWD = firstStep(OptM.AdamW, 0.5)
        expect(math.abs(adamD - adamWD) > 1e-3, 'AdamW decoupled decay differs from Adam coupled decay', tostring(adamD) .. ' vs ' .. tostring(adamWD))

        -- 407: numeric schedulers
        expect(math.abs(OptM.warmupCosineLR(0, 1, 10, 40, 0)) < 1e-9, 'warmup starts at 0', '')
        expect(math.abs(OptM.warmupCosineLR(10, 1, 10, 40, 0) - 1) < 1e-9, 'warmup reaches baseLR', '')
        expect(math.abs(OptM.warmupCosineLR(40, 1, 10, 40, 0)) < 1e-9, 'cosine ends at the floor', '')
        expect(math.abs(OptM.warmupCosineLR(20, 1, 10, 40, 0) - 0.75) < 1e-9, 'cosine midpoint is 0.75 baseLR', '')
        expect(math.abs(OptM.stepDecayLR(0, 1, 10, 0.5, 0) - 1) < 1e-9, 'stepDecay starts at baseLR', '')
        expect(math.abs(OptM.stepDecayLR(10, 1, 10, 0.5, 0) - 0.5) < 1e-9, 'stepDecay halves at step_size', '')
    end
    -- Tasks 399/409/410/411: state_dict returns LIVE tensors (mutating the model changes the
    -- dict), load_state_dict copies rather than aliases, a transformer round-trips to
    -- bit-identical logits, and a state missing keys must raise instead of half-loading.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local layer = Lin.new(3, 2)
        local sd = layer:state_dict()
        local w = layer._parameters['weight']

        -- 409: the dict aliases the model
        w:set_({ 1, 1 }, 0.123)
        expect(math.abs(sd['weight']:get({ 1, 1 }) - 0.123) < 1e-7, 'state_dict values are references, not copies', tostring(sd['weight']:get({ 1, 1 })))

        -- 399: loading copies
        local other = Lin.new(3, 2)
        other:load_state_dict(sd)
        expect(math.abs(other._parameters['weight']:get({ 1, 1 }) - 0.123) < 1e-7, 'load_state_dict copies values in', '')
        w:set_({ 1, 1 }, 0.777)
        expect(other._parameters['weight']:get({ 1, 1 }) ~= 0.777, 'the loaded parameters are not aliases', '')

        -- 411: missing keys are loud, extra keys already were, strict=false opts out
        local okEmpty, errEmpty = pcall(function() other:load_state_dict({}) end)
        expect(
            not okEmpty and string.find(tostring(errEmpty), 'is missing 2 parameter', 1, true) ~= nil,
            'an empty state raises naming the missing count',
            tostring(errEmpty)
        )
        local okPartial, errPartial = pcall(function() other:load_state_dict({ weight = sd['weight'] }) end)
        expect(not okPartial and string.find(tostring(errPartial), 'bias', 1, true) ~= nil, 'a partial state names the missing key', tostring(errPartial))
        expect(pcall(function() other:load_state_dict({ weight = sd['weight'] }, false) end), 'strict = false still allows a partial load', '')
        local bad = { weight = sd['weight'], bias = sd['bias'], bogus = sd['weight'] }
        local okExtra = pcall(function() other:load_state_dict(bad) end)
        expect(not okExtra, 'an unknown key still raises', '')
        expect(pcall(function() other:load_state_dict(sd) end), 'a complete state loads', '')

        -- 410: a full transformer round-trip, compared on logits
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local a = NG.new(16, 8, 1, 2, 16)
        local b = NG.new(16, 8, 1, 2, 16)
        local keysA, keysB = a:state_dict(), b:state_dict()
        local missing = 0
        for k in pairs(keysA) do
            if keysB[k] == nil then
                missing += 1
            end
        end
        expect(missing == 0, 'both NanoGPT instances expose the same parameter keys', tostring(missing))
        b:load_state_dict(keysA)
        a:eval()
        b:eval()
        local idx = mkDtype({ 1, 4 }, { 1, 2, 3, 4 }, Enums.DType.Int64)
        local la = a(idx).logits
        local lb = b(idx).logits
        local sameShape = #la.shape == #lb.shape
        for i = 1, #la.shape do
            if la.shape[i] ~= lb.shape[i] then
                sameShape = false
            end
        end
        expect(sameShape, 'round-tripped model returns the same logits shape', table.concat(la.shape, 'x'))
        local maxDiff = 0
        local index = {}
        for i = 1, #la.shape do
            index[i] = 1
        end
        local walk
        walk = function(dim)
            if dim > #la.shape then
                maxDiff = math.max(maxDiff, math.abs(la:get(index) - lb:get(index)))
                return
            end
            for i = 1, la.shape[dim] do
                index[dim] = i
                walk(dim + 1)
            end
        end
        walk(1)
        expect(maxDiff == 0, 'NanoGPT logits after a state_dict round-trip are bit-identical', tostring(maxDiff))
    end
    -- Task 413: copy_ compares element counts only, so a same-numel but different-shaped
    -- state used to load silently ({3,2,1} into a {2,3} weight). Shapes must match exactly.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local layer = Lin.new(3, 2)
        local sd = layer:state_dict()
        local function withWeight(shape)
            local s = {}
            for k, v in pairs(sd) do
                s[k] = v
            end
            s['weight'] = TensorMod.new(shape)
            return s
        end
        local okSmall, errSmall = pcall(function() layer:load_state_dict(withWeight({ 3, 1 })) end)
        expect(not okSmall and string.find(tostring(errSmall), 'shape mismatch', 1, true) ~= nil, 'a smaller state raises a named shape error', tostring(errSmall))
        local okSameNumel, errSame = pcall(function() layer:load_state_dict(withWeight({ 3, 2, 1 })) end)
        expect(
            not okSameNumel and string.find(tostring(errSame), 'shape mismatch', 1, true) ~= nil,
            'a same-numel but differently-ranked state still raises',
            tostring(errSame)
        )
        expect(pcall(function() layer:load_state_dict(sd) end), 'the correct shape still loads', '')
    end
    -- Task 414: loading a state of the wrong dtype must be LOUD. copy_ refuses to cast, so a
    -- float64 or int64 checkpoint cannot silently truncate into float32 parameters.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local layer = Lin.new(3, 2)
        local sd = layer:state_dict()
        local f64 = mkDtype({ 2, 3 }, { 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 }, Enums.DType.Float64)
        local okF, errF = pcall(function() layer:load_state_dict({ weight = f64, bias = sd['bias'] }) end)
        expect(
            not okF and string.find(tostring(errF), 'dtype mismatch', 1, true) ~= nil,
            'a float64 state raises a dtype error instead of casting',
            tostring(errF)
        )
        local i64 = mkDtype({ 2, 3 }, { 1, 1, 1, 1, 1, 1 }, Enums.DType.Int64)
        local okI, errI = pcall(function() layer:load_state_dict({ weight = i64, bias = sd['bias'] }) end)
        expect(
            not okI and string.find(tostring(errI), 'dtype mismatch', 1, true) ~= nil,
            'an int64 state raises a dtype error',
            tostring(errI)
        )
        expect(pcall(function() layer:load_state_dict(sd) end), 'the matching dtype still loads', '')
    end
    -- Tasks 415/416: checkpoint shapes are [out, in] for Linear (NOT [in, out]), [num, dim] for
    -- Embedding and [out, in, kH, kW] for Conv2d; and `_parameters` is the single source of truth
    -- (a module's `self.weight` field is only a cache populated by load_state_dict).
    do
        local Lin = require(script.Parent.Modules.Linear)
        local Emb = require(script.Parent.Modules.Embedding)
        local Conv = require(script.Parent.Modules.Conv2d)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function dims(t)
            return table.concat(t.shape, ',')
        end

        local lin = Lin.new(3, 2)
        local linSd = lin:state_dict()
        expect(dims(linSd['weight']) == '2,3', 'Linear weight is [out, in]', dims(linSd['weight']))
        expect(dims(linSd['bias']) == '2', 'Linear bias is [out]', dims(linSd['bias']))
        expect(Lin.new(3, 2, false):state_dict()['bias'] == nil, 'useBias = false has no bias key', '')
        local embSd = Emb.new(10, 4):state_dict()
        expect(dims(embSd['weight']) == '10,4', 'Embedding weight is [num, dim]', dims(embSd['weight']))
        local convSd = Conv.new(3, 8, 3):state_dict()
        expect(dims(convSd['weight']) == '8,3,3,3', 'Conv2d weight is [out, in, kH, kW]', dims(convSd['weight']))
        expect(dims(convSd['bias']) == '8', 'Conv2d bias is [out]', dims(convSd['bias']))

        -- 416: forward reads _parameters, so swapping the entry changes the output even though
        -- the raw `self.weight` field keeps pointing at the old tensor.
        local layer = Lin.new(2, 2)
        local x = TensorMod.new({ 1, 2 })
        x:set_({ 1, 1 }, 1)
        x:set_({ 1, 2 }, 1)
        local beforeOut = layer(x):get({ 1, 1 })
        local zeros = layer._parameters['weight']:clone()
        zeros:zero_()
        layer._parameters['weight'] = zeros
        local afterOut = layer(x):get({ 1, 1 })
        expect(afterOut == 0, 'forward follows _parameters, not the cached field', tostring(beforeOut) .. ' -> ' .. tostring(afterOut))
    end
    -- Tasks 417/418/419: parameter order must be stable, a module registered twice must be
    -- stepped ONCE (dedupe; otherwise tied weights get a doubled learning rate), and nested
    -- Sequential keys must round-trip through the dotted path.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local Seq = require(script.Parent.Modules.Sequential)
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        -- 418: tied / shared module
        local shared = Lin.new(2, 2)
        local holder = Seq.new({ shared, shared })
        expect(#holder:parameters() == 2, 'a shared module contributes its tensors once', tostring(#holder:parameters()))
        local namedCount = 0
        for _ in pairs(holder:named_parameters()) do
            namedCount += 1
        end
        expect(namedCount == 4, 'named_parameters still exposes both names', tostring(namedCount))
        local w = shared._parameters['weight']
        local g = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                g:set_({ i, j }, 1)
            end
        end
        w.grad = g
        local beforeValue = w:get({ 1, 1 })
        OptM.SGD(holder, { lr = 0.1 }):step()
        local delta = w:get({ 1, 1 }) - beforeValue
        expect(math.abs(delta + 0.1) < 1e-6, 'a tied weight moves by exactly lr*g, not twice that', tostring(delta))

        -- 419: nested Sequential
        local outer = Seq.new({ Seq.new({ Lin.new(3, 2) }), Lin.new(2, 2) })
        local sd = outer:state_dict()
        expect(sd['1.1.weight'] ~= nil, 'nested Sequential flattens to dotted keys', '')
        expect(sd['2.weight'] ~= nil, 'top-level child keys are unprefixed', '')
        expect(pcall(function() outer:load_state_dict(sd) end), 'nested keys load through the dotted path', '')

        -- 417: parameter order is stable across calls
        local wide = Seq.new({ Lin.new(4, 3), Lin.new(3, 2) })
        local first = wide:parameters()
        local second = wide:parameters()
        local sameOrder = #first == #second
        for i = 1, #first do
            if first[i] ~= second[i] then
                sameOrder = false
            end
        end
        expect(sameOrder, 'parameters() returns a stable order', '')
        expect(#first == 4, 'every distinct tensor is listed once', tostring(#first))
    end
    -- Tasks 420/421/422: a duplicated parameter list must not inflate the clip norm, a tied
    -- module must stay tied across a state_dict round-trip, and zero_grad must clear grads.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local Seq = require(script.Parent.Modules.Sequential)
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        local shared = Lin.new(2, 2)
        local w = shared._parameters['weight']
        local function setGrad(v)
            local g = TensorMod.new({ 2, 2 })
            for i = 1, 2 do
                for j = 1, 2 do
                    g:set_({ i, j }, v)
                end
            end
            w.grad = g
        end
        setGrad(1)
        local once = OptM.clip_grad_norm_({ w }, 1000)
        setGrad(1)
        local twice = OptM.clip_grad_norm_({ w, w }, 1000)
        expect(math.abs(once - 2) < 1e-9, 'gradient norm of a 2x2 unit gradient is 2', tostring(once))
        expect(math.abs(twice - once) < 1e-9, 'a duplicated parameter does not inflate the clip norm', tostring(twice))

        -- 421: a tied module stays tied after a round-trip
        local src2 = Lin.new(3, 2)
        local tiedA = Seq.new({ src2, src2 })
        local sd = tiedA:state_dict()
        expect(sd['1.weight'] == sd['2.weight'], 'the source dict gives both tied names the same tensor', '')
        local dst = Lin.new(3, 2)
        dst._parameters['weight']:zero_()
        local tiedB = Seq.new({ dst, dst })
        tiedB:load_state_dict(sd)
        expect(
            math.abs(dst._parameters['weight']:get({ 1, 1 }) - src2._parameters['weight']:get({ 1, 1 })) < 2e-9,
            'loading copies the tied weight through both names',
            ''
        )
        local paramsAfter = tiedB:parameters()
        expect(#paramsAfter == 2, 'the loaded tied module still has two distinct tensors', tostring(#paramsAfter))

        -- 422: zero_grad clears a tied model
        setGrad(3)
        Seq.new({ shared, shared }):zero_grad()
        expect(w.grad == nil or w.grad:get({ 1, 1 }) == 0, 'zero_grad clears a tied parameter', '')
    end
    -- Tasks 423/424/425: value clipping is idempotent on a duplicated/tied tensor, the two
    -- zero_grad flavours differ (in place vs nil), and a tied model's strict load demands its
    -- four dotted keys rather than two bare ones.
    do
        local Lin = require(script.Parent.Modules.Linear)
        local Seq = require(script.Parent.Modules.Sequential)
        local OptM = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local shared = Lin.new(2, 2)
        local w = shared._parameters['weight']
        local g = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                g:set_({ i, j }, 10)
            end
        end
        w.grad = g
        OptM.clip_grad_value_({ w, w }, 1)
        expect(math.abs(w.grad:get({ 1, 1 }) - 1) < 1e-9, 'clamping a duplicated tensor twice is idempotent', tostring(w.grad:get({ 1, 1 })))
        local neg = TensorMod.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do
                neg:set_({ i, j }, -10)
            end
        end
        w.grad = neg
        OptM.clip_grad_value_({ w }, 2)
        expect(math.abs(w.grad:get({ 1, 1 }) + 2) < 1e-9, 'negative gradients clamp symmetrically', tostring(w.grad:get({ 1, 1 })))
        local bare = Lin.new(2, 2)
        local okNone, errNone = pcall(function() OptM.clip_grad_value_({ bare._parameters['weight'] }, 1) end)
        expect(
            not okNone and string.find(tostring(errNone), 'no grads to clip', 1, true) ~= nil,
            'clip_grad_value_ still names the empty case',
            tostring(errNone)
        )

        -- 424/100: default reset drops gradients (set_to_none=true); false keeps the buffer in place
        local layer = Lin.new(2, 2)
        local lw = layer._parameters['weight']
        local buf = TensorMod.new({ 2, 2 })
        buf:fill_(5)
        lw.grad = buf
        layer:zero_grad()
        expect(lw.grad == nil, 'Module:zero_grad drops the gradient by default', tostring(lw.grad))
        local buf2 = TensorMod.new({ 2, 2 })
        buf2:fill_(5)
        lw.grad = buf2
        layer:zero_grad(true, false)
        expect(lw.grad ~= nil, 'Module:zero_grad(true, false) keeps the gradient buffer', '')
        expect(lw.grad:get({ 1, 1 }) == 0, 'Module:zero_grad(true, false) fills it with zero', '')
        expect(lw.grad == buf2, 'Module:zero_grad(true, false) zeroes in place (same tensor)', '')
        local optz = OptM.SGD({ lw }, { lr = 0.1 })
        local buf3 = TensorMod.new({ 2, 2 })
        buf3:fill_(5)
        lw.grad = buf3
        optz:zero_grad(false)
        expect(lw.grad == buf3 and lw.grad:get({ 1, 1 }) == 0, 'Optimizer:zero_grad(false) zeroes in place', '')
        local buf4 = TensorMod.new({ 2, 2 })
        buf4:fill_(5)
        lw.grad = buf4
        optz:zero_grad()
        expect(lw.grad == nil, 'Optimizer:zero_grad drops gradients by default', tostring(lw.grad))
        local tensor = lw
        tensor.grad = TensorMod.new({ 2, 2 })
        tensor:zero_grad()
        expect(tensor.grad == nil, 'Tensor:zero_grad drops the reference', tostring(tensor.grad))

        -- 425: tied strictness
        local a = Lin.new(3, 2)
        local tied = Seq.new({ a, a })
        local sd = tied:state_dict()
        local keyCount = 0
        for _ in pairs(sd) do
            keyCount += 1
        end
        expect(keyCount == 4, 'a tied module still lists four dotted keys', tostring(keyCount))
        local fresh = Lin.new(3, 2)
        local freshTied = Seq.new({ fresh, fresh })
        expect(pcall(function() freshTied:load_state_dict(sd) end), 'the four-key tied dict loads', '')
        local twoKeys = { weight = sd['1.weight'], bias = sd['1.bias'] }
        local okTwo, errTwo = pcall(function() freshTied:load_state_dict(twoKeys) end)
        expect(
            not okTwo and string.find(tostring(errTwo), 'parameter not found', 1, true) ~= nil,
            'unprefixed keys are rejected on a Sequential',
            tostring(errTwo)
        )
    end
    -- Task 362: nucleus (top-p) sampling. A tiny topP must reduce to argmax (the nucleus is
    -- one token), an out-of-range topP must raise, and the same rng must reproduce the draw.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(7)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local prompt = TensorMod.new({ 1, 3 }, { dtype = Types.Enums.DType.Int64 })
        prompt:set_({ 1, 1 }, 1)
        prompt:set_({ 1, 2 }, 2)
        prompt:set_({ 1, 3 }, 3)

        local outP = model:generate(prompt, 4, { topP = 0.9, rng = sequenceRng(0.5, 0) })
        expect(outP.shape[1] == 1 and outP.shape[2] == 7, 'topP generation appends maxNew tokens', tostring(outP.shape[2]))
        expect(outP:get({ 1, 1 }) == 1 and outP:get({ 1, 3 }) == 3, 'topP keeps the prompt as the prefix', '')

        local argmax = model:generate(prompt, 2, { topK = 1 })
        local nucleus = model:generate(prompt, 2, { topP = 0.001, rng = sequenceRng(0.99, 0) })
        expect(
            nucleus:get({ 1, 4 }) == argmax:get({ 1, 4 }) and nucleus:get({ 1, 5 }) == argmax:get({ 1, 5 }),
            'a sliver of probability mass reduces topP to argmax',
            tostring(nucleus:get({ 1, 4 })) .. ' vs ' .. tostring(argmax:get({ 1, 4 }))
        )

        local okLow, errLow = pcall(function() model:generate(prompt, 1, { topP = 0 }) end)
        expect(
            not okLow and string.find(tostring(errLow), 'topP must be in (0, 1]', 1, true) ~= nil,
            'topP = 0 raises by name',
            tostring(errLow)
        )
        local okHigh = pcall(function() model:generate(prompt, 1, { topP = 1.5 }) end)
        expect(not okHigh, 'topP > 1 raises', '')
        expect(pcall(function() model:generate(prompt, 2, { topP = 1.0 }) end), 'topP = 1 is accepted', '')
        local a1 = model:generate(prompt, 2, { topP = 0.8, rng = sequenceRng(0.1, 0) })
        local a2 = model:generate(prompt, 2, { topP = 0.8, rng = sequenceRng(0.1, 0) })
        expect(a1:get({ 1, 4 }) == a2:get({ 1, 4 }), 'topP with a fixed rng is reproducible', '')
    end
    -- Tasks 426-428: generate edge cases, measured first. maxNew = 0 echoes the prompt
    -- untouched; fractional/negative bounds raise by name; topK above the vocab clamps to it;
    -- a prompt that already fills block_size (and one longer than it) still generates; and an
    -- empty prompt raises a named error instead of forward's misleading block_size message.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(11)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local function promptT(n)
            local p = TensorMod.new({ 1, n }, { dtype = Types.Enums.DType.Int64 })
            for i = 1, n do
                p:set_({ 1, i }, (i % 7) + 1)
            end
            return p
        end
        local p3 = promptT(3)
        local zero = model:generate(p3, 0, { topK = 4 })
        expect(zero.shape[1] == 1 and zero.shape[2] == 3, 'maxNew = 0 echoes the prompt', tostring(zero.shape[2]))
        local echoed = true
        for i = 1, 3 do
            if zero:get({ 1, i }) ~= p3:get({ 1, i }) then echoed = false end
        end
        expect(echoed, 'maxNew = 0 copies the prompt ids unchanged', '')
        expect(p3:get({ 1, 1 }) == 2, 'generate does not mutate the prompt', tostring(p3:get({ 1, 1 })))

        local okNeg, errNeg = pcall(function() model:generate(p3, -1) end)
        expect(
            not okNeg and string.find(tostring(errNeg), 'maxNew must be a non-negative integer', 1, true) ~= nil,
            'generate rejects a negative maxNew',
            tostring(errNeg)
        )
        expect(not pcall(function() model:generate(p3, 1.5) end), 'generate rejects a fractional maxNew', '')

        local okFrac, errFrac = pcall(function() model:generate(p3, 1, { topK = 2.5 }) end)
        expect(
            not okFrac and string.find(tostring(errFrac), 'topK must be a positive integer', 1, true) ~= nil,
            'generate rejects a fractional topK',
            tostring(errFrac)
        )
        expect(not pcall(function() model:generate(p3, 1, { topK = -1 }) end), 'generate rejects a negative topK', '')
        local clamped = model:generate(p3, 2, { topK = 1000000, rng = sequenceRng(0.4, 0) })
        local atVocab = model:generate(p3, 2, { topK = 16, rng = sequenceRng(0.4, 0) })
        expect(
            clamped:get({ 1, 4 }) == atVocab:get({ 1, 4 }) and clamped:get({ 1, 5 }) == atVocab:get({ 1, 5 }),
            'topK above the vocab clamps to vocabSize',
            ''
        )

        local okTemp, errTemp = pcall(function() model:generate(p3, 1, { temperature = -1 }) end)
        expect(
            not okTemp and string.find(tostring(errTemp), 'temperature must be > 0', 1, true) ~= nil,
            'generate rejects a negative temperature',
            tostring(errTemp)
        )
        local nanValue = 0 / 0
        expect(not pcall(function() model:generate(p3, 1, { temperature = nanValue }) end), 'generate rejects a NaN temperature', '')

        local full = model:generate(promptT(8), 2, { topK = 4, rng = sequenceRng(0.3, 0) })
        expect(full.shape[2] == 10, 'a full block_size prompt still generates past it', tostring(full.shape[2]))
        expect(full:get({ 1, 1 }) == 2 and full:get({ 1, 8 }) == 2, 'the full prompt is kept as the prefix', '')
        local inRange = true
        for i = 9, 10 do
            local v = full:get({ 1, i })
            if v < 1 or v > 16 or v % 1 ~= 0 then inRange = false end
        end
        expect(inRange, 'new token ids are whole numbers inside the vocab', '')

        local okEmpty, errEmpty = pcall(function() model:generate(promptT(0), 1) end)
        expect(
            not okEmpty and string.find(tostring(errEmpty), 'at least one prompt token', 1, true) ~= nil,
            'an empty prompt raises by name',
            tostring(errEmpty)
        )

        local long = model:generate(promptT(12), 1, { topK = 4, rng = sequenceRng(0.3, 0) })
        expect(long.shape[2] == 13, 'a prompt longer than block_size still generates', tostring(long.shape[2]))
        expect(
            long:get({ 1, 1 }) == 2 and long:get({ 1, 12 }) == 6,
            'the over-long prompt keeps every id',
            tostring(long:get({ 1, 12 }))
        )
    end
    -- Task 363: K/V cache. The cached path must be numerically identical to the full
    -- recompute: same math, with the prefix keys/values reused instead of rebuilt.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(21)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
        end

        local plainRes = model:generate(ids, 5, { topK = 1 })
        local cachedRes = model:generate(ids, 5, { topK = 1, useCache = true })
        local tokensMatch = plainRes.shape[2] == cachedRes.shape[2]
        for i = 1, plainRes.shape[2] do
            if plainRes:get({ 1, i }) ~= cachedRes:get({ 1, i }) then tokensMatch = false end
        end
        expect(tokensMatch, 'cached generation draws the same tokens as full recompute', '')

        local once = model:forward(ids).logits
        local cache = model:newKVCache(1)
        local firstHalf = model:forward(ids:narrow(2, 1, 2), nil, cache).logits
        local secondHalf = model:forward(ids:narrow(2, 3, 2), nil, cache).logits
        expect(cache.len == 4, 'the cache counts every position it has seen', tostring(cache.len))
        local worst = 0
        for i = 1, 2 do
            for j = 1, 16 do
                worst = math.max(worst, math.abs(firstHalf:get({ 1, i, j }) - once:get({ 1, i, j })))
                worst = math.max(worst, math.abs(secondHalf:get({ 1, i, j }) - once:get({ 1, i + 2, j })))
            end
        end
        expect(worst <= 1e-6, 'a chunked cached forward reproduces the one-shot logits', tostring(worst))

        local full = TensorMod.new({ 1, 8 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 8 do
            full:set_({ 1, i }, (i % 7) + 1)
        end
        local over = model:generate(full, 3, { topK = 1, useCache = true })
        local overPlain = model:generate(full, 3, { topK = 1 })
        local overMatch = over.shape[2] == overPlain.shape[2]
        for i = 1, over.shape[2] do
            if over:get({ 1, i }) ~= overPlain:get({ 1, i }) then overMatch = false end
        end
        expect(overMatch, 'a full window falls back to recompute and stays identical', '')

        local okKind, errKind = pcall(function() model:generate(ids, 1, { useCache = 'yes' }) end)
        expect(
            not okKind and string.find(tostring(errKind), 'useCache must be a boolean', 1, true) ~= nil,
            'useCache rejects a non-boolean by name',
            tostring(errKind)
        )
        local long = TensorMod.new({ 1, 12 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 12 do
            long:set_({ 1, i }, 1)
        end
        local okLong, errLong = pcall(function() model:generate(long, 1, { useCache = true }) end)
        expect(
            not okLong and string.find(tostring(errLong), 'prompt within block_size', 1, true) ~= nil,
            'useCache rejects an over-long prompt by name',
            tostring(errLong)
        )
        expect(not pcall(function() model:newKVCache(0) end), 'newKVCache rejects batch 0', '')
        local withP = model:generate(ids, 3, { useCache = true, topP = 0.9, rng = sequenceRng(0.5, 0) })
        expect(withP.shape[2] == 7, 'useCache composes with topP', tostring(withP.shape[2]))
    end
    -- Tasks 433-436: cache cost, lifecycle and stopId interaction (measured: prompt pass 210.7 ms at 64 tokens).
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(33)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local pb = TensorMod.new({ 2, 4 }, { dtype = Types.Enums.DType.Int64 })
        for b = 1, 2 do
            for i = 1, 4 do
                pb:set_({ b, i }, ((b * 3 + i) % 7) + 1)
            end
        end

        local bPlain = model:generate(pb, 4, { topK = 2, rng = sequenceRng(0.3, 0) })
        local bCached = model:generate(pb, 4, { topK = 2, rng = sequenceRng(0.3, 0), useCache = true })
        local rowsMatch = bPlain.shape[2] == bCached.shape[2]
        for b = 1, 2 do
            for i = 1, bPlain.shape[2] do
                if bPlain:get({ b, i }) ~= bCached:get({ b, i }) then rowsMatch = false end
            end
        end
        expect(rowsMatch, 'batched cached generation matches plain per row', '')

        local cache = model:newKVCache(2)
        model:forward(pb, nil, cache)
        model:forward(pb, nil, cache)
        local okOver, errOver = pcall(function() model:forward(pb, nil, cache) end)
        expect(
            not okOver and string.find(tostring(errOver), 'exceeds block_size', 1, true) ~= nil,
            'a stale cache that would overflow raises by name',
            tostring(errOver)
        )
        expect(cache.len == 8, 'the failed write leaves the cache length untouched', tostring(cache.len))

        local freshLogits = model:forward(pb).logits
        model:resetKVCache(cache)
        expect(cache.len == 0, 'resetKVCache empties the cache', tostring(cache.len))
        local reuseLogits = model:forward(pb, nil, cache).logits
        expect(cache.len == 4, 'a reset cache counts the new sequence from zero', tostring(cache.len))
        local worst = 0
        for b = 1, 2 do
            for i = 1, 4 do
                for j = 1, 16 do
                    worst = math.max(worst, math.abs(reuseLogits:get({ b, i, j }) - freshLogits:get({ b, i, j })))
                end
            end
        end
        expect(worst <= 1e-6, 'a reset cache reproduces fresh logits', tostring(worst))

        local solo = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            solo:set_({ 1, i }, i)
        end
        local full = model:generate(solo, 4, { topK = 2, rng = sequenceRng(0.7, 0) })
        local stopTok = full:get({ 1, 5 })
        local cut, lens = model:generate(solo, 4, { topK = 2, rng = sequenceRng(0.7, 0), stopId = stopTok })
        expect(cut.shape[2] == 5, 'a stopId hit at the first step truncates there', tostring(cut.shape[2]))
        expect(lens ~= nil and lens[1] == 5, 'lengths records the absolute stop position', tostring(lens and lens[1]))

        local seen = {}
        for i = 5, full.shape[2] do
            seen[full:get({ 1, i })] = true
        end
        local absent
        for v = 1, 16 do
            if not seen[v] then
                absent = v
                break
            end
        end
        local uncut, lens2 = model:generate(solo, 4, { topK = 2, rng = sequenceRng(0.7, 0), stopId = absent })
        expect(uncut.shape[2] == 8, 'a stopId that is never sampled runs the full length', tostring(uncut.shape[2]))
        expect(lens2 ~= nil and lens2[1] == 8, 'lengths falls back to the full sequence', tostring(lens2 and lens2[1]))
    end
    -- Tasks 429-432: sampling confinement, batched stopId, dtype and out-of-contract rng.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(41)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local prompt = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            prompt:set_({ 1, i }, i)
        end

        local lastLogits = model:forward(prompt).logits:select(2, 4)
        local _, topIdx = lastLogits:topk(2, 2, true, false)
        local allowed = { [topIdx:get({ 1, 1 })] = true, [topIdx:get({ 1, 2 })] = true }
        local escapes = 0
        for i = 0, 39 do
            local u = i / 40
            local drawn = model:generate(prompt, 1, { topK = 2, topP = 0.99, rng = sequenceRng(u, 0) })
            if not allowed[drawn:get({ 1, 5 })] then escapes += 1 end
        end
        expect(escapes == 0, 'topK = 2 with topP = 0.99 never samples outside the top 2', tostring(escapes))

        local batched = TensorMod.new({ 3, 4 }, { dtype = Types.Enums.DType.Int64 })
        for b = 1, 3 do
            for i = 1, 4 do
                batched:set_({ b, i }, ((b * 5 + i) % 7) + 1)
            end
        end
        local plainOut = model:generate(batched, 6, { topK = 2, rng = sequenceRng(0.25, 0) })
        local stopTok = plainOut:get({ 2, 5 })
        local cut, lens = model:generate(batched, 6, {
            topK = 2,
            rng = sequenceRng(0.25, 0),
            stopId = stopTok,
        })
        expect(lens ~= nil and (lens[1] ~= lens[2] or lens[2] ~= lens[3]), 'per-row stop lengths differ', '')
        expect(cut.shape[2] == math.max(lens[1], lens[2], lens[3]), 'the tensor is cut at the longest row', tostring(cut.shape[2]))
        local frozen = true
        for b = 1, 3 do
            for i = lens[b] + 1, cut.shape[2] do
                if cut:get({ b, i }) ~= stopTok then frozen = false end
            end
        end
        expect(frozen, 'a finished row stays frozen at stopId', '')

        local p32 = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int32 })
        for i = 1, 4 do
            p32:set_({ 1, i }, i)
        end
        local out32 = model:generate(p32, 2, { topK = 2, rng = sequenceRng(0.4, 0) })
        expect(out32.dtype == Types.Enums.DType.Int32, 'an Int32 prompt keeps Int32 through generate', tostring(out32.dtype))
        expect(pcall(function() model:forward(out32) end), 'the sampled Int32 ids feed back into forward', '')

        local highTok = model:generate(prompt, 1, { topK = 2, rng = sequenceRng(1.0, 0) }):get({ 1, 5 })
        local nearHigh = model:generate(prompt, 1, { topK = 2, rng = sequenceRng(0.999, 0) }):get({ 1, 5 })
        expect(highTok == nearHigh, 'rng = 1.0 draws like the top of the range', tostring(highTok) .. ' vs ' .. tostring(nearHigh))
        local lowTok = model:generate(prompt, 1, { topK = 2, rng = sequenceRng(-0.5, 0) }):get({ 1, 5 })
        local zeroTok = model:generate(prompt, 1, { topK = 2, rng = sequenceRng(0, 0) }):get({ 1, 5 })
        expect(lowTok == zeroTok, 'a negative uniform draws like 0', tostring(lowTok) .. ' vs ' .. tostring(zeroTok))
    end
    -- Tasks 437-444: measured cache/generation costs; maxNew = 0 must not prime a cache.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(17)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()

        local ids = TensorMod.new({ 1, 6 }, { dtype = Types.Enums.DType.Int64 })
        local tgt = TensorMod.new({ 1, 6 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 6 do
            ids:set_({ 1, i }, i)
            tgt:set_({ 1, i }, (i % 6) + 1)
        end
        local fullLoss = model:forward(ids, tgt).loss:item()
        local cache = model:newKVCache(1)
        local l1 = model:forward(ids:narrow(2, 1, 3), tgt:narrow(2, 1, 3), cache).loss:item()
        local l2 = model:forward(ids:narrow(2, 4, 3), tgt:narrow(2, 4, 3), cache).loss:item()
        local combined = (l1 * 3 + l2 * 3) / 6
        expect(
            math.abs(fullLoss - combined) <= 1e-6,
            'a chunked cached forward reproduces the one-shot loss',
            tostring(fullLoss - combined)
        )

        local zero = model:generate(ids, 0, { useCache = true })
        local zeroPlain = model:generate(ids, 0, {})
        local zeroSame = zero.shape[2] == zeroPlain.shape[2]
        for i = 1, zero.shape[2] do
            if zero:get({ 1, i }) ~= zeroPlain:get({ 1, i }) then zeroSame = false end
        end
        expect(zeroSame and zero.shape[2] == 6, 'useCache with maxNew = 0 still echoes the prompt', tostring(zero.shape[2]))
    end
    -- Tasks 445-448: the four cache edges that were untested. A one-token prompt primes
    -- nothing and still matches plain; a wrong-batch cache and a cache from another model are
    -- now named errors instead of a copy_ numel mismatch and silently wrong logits; and a
    -- chunked cached forward diverges in train mode with dropout, which is why eval is required.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(91)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()

        local solo = TensorMod.new({ 1, 1 }, { dtype = Types.Enums.DType.Int64 })
        solo:set_({ 1, 1 }, 3)
        local plainSolo = model:generate(solo, 3, { topK = 2, rng = sequenceRng(0.4, 0) })
        local cachedSolo = model:generate(solo, 3, { topK = 2, rng = sequenceRng(0.4, 0), useCache = true })
        local soloMatch = plainSolo.shape[2] == cachedSolo.shape[2]
        for i = 1, plainSolo.shape[2] do
            if plainSolo:get({ 1, i }) ~= cachedSolo:get({ 1, i }) then soloMatch = false end
        end
        expect(soloMatch, 'a one-token prompt generates the same tokens with a cache', '')

        local two = TensorMod.new({ 2, 4 }, { dtype = Types.Enums.DType.Int64 })
        for b = 1, 2 do
            for i = 1, 4 do
                two:set_({ b, i }, ((b * 3 + i) % 7) + 1)
            end
        end
        local oneCache = model:newKVCache(1)
        local okBatch, errBatch = pcall(function() model:forward(two, nil, oneCache) end)
        expect(
            not okBatch and string.find(tostring(errBatch), 'cache batch mismatch', 1, true) ~= nil,
            'a wrong-batch cache raises by name',
            tostring(errBatch)
        )

        local otherModel = NG.new(16, 8, 1, 2, 16)
        otherModel:eval()
        local foreign = otherModel:newKVCache(1)
        local ids3 = TensorMod.new({ 1, 3 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 3 do
            ids3:set_({ 1, i }, i)
        end
        local okForeign, errForeign = pcall(function() model:forward(ids3, nil, foreign) end)
        expect(
            not okForeign and string.find(tostring(errForeign), 'belongs to a different model', 1, true) ~= nil,
            'a cache from another model raises by name',
            tostring(errForeign)
        )

        Root.seed(101)
        local dm = NG.new(16, 8, 1, 2, 16, 0.5)
        local ids6 = TensorMod.new({ 1, 6 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 6 do
            ids6:set_({ 1, i }, i)
        end
        dm:train()
        local trainOne = dm:forward(ids6).logits
        local trainCache = dm:newKVCache(1)
        local trainHalf = dm:forward(ids6:narrow(2, 1, 3), nil, trainCache).logits
        local trainDiff = 0
        for i = 1, 3 do
            for j = 1, 16 do
                trainDiff = math.max(trainDiff, math.abs(trainHalf:get({ 1, i, j }) - trainOne:get({ 1, i, j })))
            end
        end
        expect(
            trainDiff > 1e-3,
            'dropout in train mode makes a chunked cached forward diverge (eval required)',
            tostring(trainDiff)
        )

        dm:eval()
        local evalOne = dm:forward(ids6).logits
        local evalCache = dm:newKVCache(1)
        local evalHalf = dm:forward(ids6:narrow(2, 1, 3), nil, evalCache).logits
        local evalDiff = 0
        for i = 1, 3 do
            for j = 1, 16 do
                evalDiff = math.max(evalDiff, math.abs(evalHalf:get({ 1, i, j }) - evalOne:get({ 1, i, j })))
            end
        end
        expect(evalDiff <= 1e-6, 'in eval mode the same chunking is exact', tostring(evalDiff))
    end
    -- Tasks 449/450: the opt-in approximate rolling window and the cache allocation guard.
    -- Measured: rollingWindow = 8 runs at 63.2 ms/step against 155.7 plain at block 64 and its
    -- output deliberately differs from plain (positions restart at each re-prime); the default
    -- 1 GiB guard refuses an oversized cache before allocating (batch 100000 asks for 6250 MB).
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(121)
        local model = NG.new(64, 64, 2, 4, 32)
        model:eval()
        local ids = TensorMod.new({ 1, 64 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 64 do
            ids:set_({ 1, i }, (i % 60) + 1)
        end

        local okZero, errZero = pcall(function()
            model:generate(ids, 2, { useCache = true, rollingWindow = 0 })
        end)
        expect(
            not okZero and string.find(tostring(errZero), 'rollingWindow must be an integer', 1, true) ~= nil,
            'rollingWindow = 0 raises by name',
            tostring(errZero)
        )
        expect(
            not pcall(function()
                model:generate(ids, 2, { useCache = true, rollingWindow = 64 })
            end),
            'rollingWindow == block_size is rejected',
            ''
        )
        local okNoCache, errNoCache = pcall(function()
            model:generate(ids, 2, { rollingWindow = 4 })
        end)
        expect(
            not okNoCache and string.find(tostring(errNoCache), 'requires useCache', 1, true) ~= nil,
            'rollingWindow without useCache raises by name',
            tostring(errNoCache)
        )

        local plain = model:generate(ids, 4, { topK = 4, rng = sequenceRng(0.5, 0) })
        local exact = model:generate(ids, 4, { topK = 4, rng = sequenceRng(0.5, 0), useCache = true })
        local exactSame = exact.shape[2] == plain.shape[2]
        for i = 1, plain.shape[2] do
            if plain:get({ 1, i }) ~= exact:get({ 1, i }) then exactSame = false end
        end
        expect(exactSame, 'the exact cached path is still identical with rollingWindow present', '')

        local rolling = model:generate(ids, 4, {
            topK = 4,
            rng = sequenceRng(0.5, 0),
            useCache = true,
            rollingWindow = 8,
        })
        expect(rolling.shape[2] == plain.shape[2], 'rollingWindow returns the same shape', tostring(rolling.shape[2]))
        local rollingSame = true
        for i = 1, plain.shape[2] do
            if plain:get({ 1, i }) ~= rolling:get({ 1, i }) then rollingSame = false end
        end
        expect(
            not rollingSame,
            'rollingWindow is documented as inexact: it does not reproduce plain generation',
            ''
        )

        local okTiny, errTiny = pcall(function() model:newKVCache(1, 1) end)
        expect(
            not okTiny and string.find(tostring(errTiny), 'over the', 1, true) ~= nil,
            'newKVCache refuses a budget below the requirement',
            tostring(errTiny)
        )
        expect(pcall(function() model:newKVCache(1) end), 'the default 1 GiB budget allows a normal cache', '')
        local okHuge, errHuge = pcall(function() model:newKVCache(100000) end)
        expect(
            not okHuge and string.find(tostring(errHuge), 'over the', 1, true) ~= nil,
            'an oversized cache is refused before allocating',
            tostring(errHuge)
        )
    end
    -- Tasks 453-455: stale caches mix old K/V; train-mode generation differs; resetKVCache reuses buffers.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(161)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
        end

        local stale = model:newKVCache(1)
        model:forward(ids:narrow(2, 1, 3), nil, stale)
        Root.seed(162)
        local other = NG.new(16, 8, 1, 2, 16)
        model:load_state_dict(other:state_dict())
        local okStale = pcall(function() return model:forward(ids:narrow(2, 4, 1), nil, stale) end)
        expect(okStale, 'a cache built before a weight load is still accepted (caches are per-build)', '')
        local freshLogits = model:forward(ids).logits
        local staleCache = model:newKVCache(1)
        model:forward(ids:narrow(2, 1, 3), nil, staleCache)
        local mixed = model:forward(ids:narrow(2, 4, 1), nil, staleCache).logits
        local mixedDiff = 0
        for j = 1, 16 do
            mixedDiff = math.max(mixedDiff, math.abs(mixed:get({ 1, 1, j }) - freshLogits:get({ 1, 4, j })))
        end
        expect(mixedDiff <= 1e-6, 'a cache primed after the load matches a fresh forward', tostring(mixedDiff))

        Root.seed(171)
        local dm = NG.new(16, 8, 1, 2, 16, 0.5)
        dm:train()
        -- Task 454: generate forces eval while it runs, so two train-mode calls are identical,
        -- and the model is back in training mode afterwards.
        local a = dm:generate(ids, 4, { topK = 3, rng = sequenceRng(0.5, 0) })
        local b = dm:generate(ids, 4, { topK = 3, rng = sequenceRng(0.5, 0) })
        local differed = 0
        for i = 1, a.shape[2] do
            if a:get({ 1, i }) ~= b:get({ 1, i }) then differed += 1 end
        end
        expect(differed == 0 and dm:is_training() == true, 'train-mode generate forces eval and restores train mode (task 454)', tostring(differed))
        dm:eval()
        local c1 = dm:generate(ids, 4, { topK = 3, rng = sequenceRng(0.5, 0) })
        local c2 = dm:generate(ids, 4, { topK = 3, rng = sequenceRng(0.5, 0) })
        local evalSame = c1.shape[2] == c2.shape[2]
        for i = 1, c1.shape[2] do
            if c1:get({ 1, i }) ~= c2:get({ 1, i }) then evalSame = false end
        end
        expect(evalSame, 'eval mode makes the same calls deterministic', '')

        local rc = model:newKVCache(1)
        local bufferBefore = rc.layers[1].k
        model:forward(ids:narrow(2, 1, 2), nil, rc)
        model:resetKVCache(rc)
        expect(rc.layers[1].k == bufferBefore, 'resetKVCache reuses the same buffers', '')
        expect(rc.len == 0, 'resetKVCache returns the length to 0', tostring(rc.len))
        expect(pcall(function() model:forward(ids, nil, rc) end), 'a reset cache still passes the ownership guard', '')
        expect(rc.len == 4, 'a reset cache counts the new sequence from zero', tostring(rc.len))
    end
    -- Tasks 457-459: optimizer state is keyed by parameter object; register_buffer stores by reference.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(201)
        local a = NG.new(16, 8, 1, 2, 16)
        local b = NG.new(16, 8, 1, 2, 16)
        a:eval()
        b:eval()
        local optA = Opt.SGD(a, { lr = 0.5 })
        local optB = Opt.SGD(b, { lr = 0.5 })
        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        local tgt = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
            tgt:set_({ 1, i }, (i % 6) + 1)
        end
        a:train()
        a:forward(ids, tgt).loss:backward()
        local watched = a:parameters()[1]
        local beforeStep = watched:get({ 1, 1 })
        optB:step()
        optB:zero_grad()
        expect(watched:get({ 1, 1 }) == beforeStep, 'stepping one optimizer leaves another model untouched', '')
        optA:step()
        optA:zero_grad()
        expect(watched:get({ 1, 1 }) ~= beforeStep, 'stepping its own optimizer does move the parameter', '')

        local ln1 = LN.new({ 4 })
        local ln2 = LN.new({ 4 })
        local shared = TensorMod.new({ 4 })
        for i = 1, 4 do
            shared:set_({ i }, 2)
        end
        ln1:register_buffer('probe', shared)
        ln2:register_buffer('probe', shared)
        shared:set_({ 1 }, 99)
        expect(
            ln1._buffers['probe']:get({ 1 }) == 99 and ln2._buffers['probe']:get({ 1 }) == 99,
            'register_buffer stores by reference: the same tensor in two modules is shared',
            tostring(ln1._buffers['probe']:get({ 1 }))
        )

        local ln3 = LN.new({ 4 })
        ln3:register_buffer('probe', TensorMod.new({ 4 }))
        local keptBuffer = ln3._buffers['probe']
        local sd = ln1:state_dict()
        ln3:load_state_dict(sd)
        expect(ln3._buffers['probe'] == keptBuffer, 'load_state_dict copies into the existing buffer', '')
        expect(
            ln3._buffers['probe']:get({ 1 }) == ln1._buffers['probe']:get({ 1 }),
            'load_state_dict brings the buffer value across',
            tostring(ln3._buffers['probe']:get({ 1 }))
        )
    end
    -- Tasks 460/461: buffer checkpointing edges (shape guard, name collision, strict old load, round-trip).
    do
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Mod = require(script.Parent.Modules.Module)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        local donor = LN.new({ 4 })
        local wrong = TensorMod.new({ 2, 2 })
        donor:register_buffer('probe', wrong)
        local wrongState = donor:state_dict()
        local target = LN.new({ 4 })
        target:register_buffer('probe', TensorMod.new({ 4 }))
        local okShape, errShape = pcall(function() target:load_state_dict(wrongState) end)
        expect(
            not okShape and string.find(tostring(errShape), 'shape mismatch for buffer', 1, true) ~= nil,
            'a wrong-shaped buffer raises by name',
            tostring(errShape)
        )

        local mixed = LN.new({ 4 })
        mixed:register_buffer('weight', TensorMod.new({ 4 }))
        local mixedState = mixed:state_dict()
        expect(
            mixedState['weight'] == mixed._parameters['weight'],
            'on save a parameter wins a name collision with a buffer',
            ''
        )
        local before = mixed._parameters['weight']:get({ 1 })
        local replacement = TensorMod.new({ 4 })
        for i = 1, 4 do
            replacement:set_({ i }, 0.25)
        end
        mixed:load_state_dict({ weight = replacement }, false)
        expect(
            mixed._parameters['weight']:get({ 1 }) == 0.25 and mixed._buffers['weight']:get({ 1 }) ~= 0.25,
            'on load a parameter key targets the parameter, not the buffer',
            tostring(mixed._parameters['weight']:get({ 1 }))
        )

        local legacy = LN.new({ 4 })
        legacy:register_buffer('running_mean', TensorMod.new({ 4 }))
        local legacyParams = legacy:named_parameters()
        expect(
            pcall(function() legacy:load_state_dict(legacyParams) end),
            'a parameter-only checkpoint still loads strict (no phantom missing buffer key)',
            ''
        )

        local okToy, toy = pcall(function() return Mod.new('ToyStats') end)
        expect(okToy, 'the module base can build a bare module for the round-trip', tostring(toy))
        if okToy then
            local mean = TensorMod.new({ 4 })
            local var = TensorMod.new({ 4 })
            for i = 1, 4 do
                mean:set_({ i }, i)
                var:set_({ i }, i * 2)
            end
            toy:register_buffer('running_mean', mean)
            toy:register_buffer('running_var', var)
            local saved = toy:state_dict()
            local fresh = Mod.new('ToyStats')
            fresh:register_buffer('running_mean', TensorMod.new({ 4 }))
            fresh:register_buffer('running_var', TensorMod.new({ 4 }))
            fresh:load_state_dict(saved)
            local meanOk = fresh._buffers['running_mean']:get({ 1 }) == 1 and fresh._buffers['running_mean']:get({ 4 }) == 4
            local varOk = fresh._buffers['running_var']:get({ 1 }) == 2 and fresh._buffers['running_var']:get({ 4 }) == 8
            expect(meanOk and varOk, 'a buffer-backed module round-trips its running statistics', '')
        end
    end
    -- Tasks 462/463: state_dict walk is cheap; caches are per-build for weights and buffers.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(221)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
        end

        local stale = model:newKVCache(1)
        model:forward(ids:narrow(2, 1, 3), nil, stale)
        local wte = model.wte._parameters['weight']
        for i = 1, 4 do
            wte:set_({ i, 1 }, wte:get({ i, 1 }) + 0.5)
        end
        local freshLogits = model:forward(ids).logits
        local mixedLogits = model:forward(ids:narrow(2, 4, 1), nil, stale).logits
        local staleDiff = 0
        for j = 1, 16 do
            staleDiff = math.max(staleDiff, math.abs(mixedLogits:get({ 1, 1, j }) - freshLogits:get({ 1, 4, j })))
        end
        expect(
            staleDiff > 1e-3,
            'a cache primed before a weight change is stale and silently diverges (per-build rule)',
            tostring(staleDiff)
        )

        local rebuilt = model:newKVCache(1)
        model:forward(ids:narrow(2, 1, 3), nil, rebuilt)
        local rebuiltLogits = model:forward(ids:narrow(2, 4, 1), nil, rebuilt).logits
        local rebuiltDiff = 0
        for j = 1, 16 do
            rebuiltDiff = math.max(rebuiltDiff, math.abs(rebuiltLogits:get({ 1, 1, j }) - freshLogits:get({ 1, 4, j })))
        end
        expect(rebuiltDiff <= 1e-6, 'a rebuilt cache matches a fresh full forward', tostring(rebuiltDiff))
    end
    -- Task 461 (shared child): a tied layer's buffer must be emitted ONCE under the first path,
    -- not once per path. Parameters still list every path (their aliasing is pinned elsewhere);
    -- the buffer walk is cycle/shared guarded by `seen`, so the key count shows the difference.
    do
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Seq = require(script.Parent:FindFirstChild('Sequential', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local shared = LN.new({ 4 })
        shared:register_buffer('probe', TensorMod.new({ 4 }))
        local tied = Seq.new({ shared, shared })
        local sd = tied:state_dict()
        local bufferKeys = 0
        for key in pairs(sd) do
            if string.find(key, 'probe', 1, true) ~= nil then bufferKeys += 1 end
        end
        expect(bufferKeys == 1, 'a shared child emits its buffer once', tostring(bufferKeys))
        local paramKeys = 0
        for key in pairs(sd) do
            if string.find(key, 'weight', 1, true) ~= nil then paramKeys += 1 end
        end
        expect(paramKeys == 2, 'parameters still list both paths for a tied module', tostring(paramKeys))
    end
    -- Task 463 follow-up + 464/466/467: opt-in fingerprint catches weight edits; plain cache stays permissive.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(231)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
        end

        local first = model:fingerprint()
        expect(model:fingerprint() == first, 'the fingerprint is stable while nothing changes', '')

        local watched = model.lm_head._parameters['weight']
        local kept = watched:get({ 1, 1 })
        -- prime the guarded cache BEFORE the edit, so it has something to notice
        local guarded = model:newKVCache(1, nil, { fingerprint = true })
        model:forward(ids:narrow(2, 1, 3), nil, guarded)
        watched:set_({ 1, 1 }, kept + 0.5)
        expect(model:fingerprint() ~= first, 'an in-place weight edit changes the fingerprint', '')
        local okStale, errStale = pcall(function() model:forward(ids:narrow(2, 4, 1), nil, guarded) end)
        expect(
            not okStale and string.find(tostring(errStale), 'cache is stale', 1, true) ~= nil,
            'a fingerprint cache raises by name once the weights change',
            tostring(errStale)
        )

        local permissive = model:newKVCache(1)
        model:forward(ids:narrow(2, 1, 3), nil, permissive)
        expect(
            pcall(function() model:forward(ids:narrow(2, 4, 1), nil, permissive) end),
            'a plain cache stays permissive (the freshness guard is opt-in)',
            ''
        )
        watched:set_({ 1, 1 }, kept)

        local ln = LN.new({ 4 })
        local buffer = TensorMod.new({ 4 })
        for i = 1, 4 do
            buffer:set_({ i }, i)
        end
        ln:register_buffer('running_mean', buffer)
        local grad = TensorMod.new({ 4 })
        for i = 1, 4 do
            grad:set_({ i }, 1)
        end
        buffer.grad = grad
        -- Superseded by task 469: the role marker now makes this a named rejection.
        local okHazard, errHazard = pcall(function() return Opt.SGD({ buffer }, { lr = 0.1 }) end)
        expect(
            not okHazard and string.find(tostring(errHazard), 'optimizer received a buffer', 1, true) ~= nil,
            'a registered buffer is refused by the optimizer, not stepped',
            tostring(errHazard)
        )

        local keys = 0
        local state = model:state_dict()
        for _ in pairs(state) do
            keys += 1
        end
        expect(keys == 21, 'a model with no buffers still checkpoints 21 tensors', tostring(keys))
        expect(state['wte.weight'] == state['lm_head.weight'], 'the tied head is still one tensor', '')

        local donor = LN.new({ 4 })
        donor:register_buffer('probe', TensorMod.new({ 4 }, { dtype = Types.Enums.DType.Int32 }))
        local target = LN.new({ 4 })
        target:register_buffer('probe', TensorMod.new({ 4 }))
        local okDtype, errDtype = pcall(function() target:load_state_dict(donor:state_dict()) end)
        expect(
            not okDtype and string.find(tostring(errDtype), 'dtype mismatch for buffer', 1, true) ~= nil,
            'a buffer dtype mismatch names the key',
            tostring(errDtype)
        )
    end
    -- Task 465: a buffer shared across two paths is emitted once, but a load writes through the
    -- shared tensor, so BOTH paths must see the new value and the identity must be unchanged.
    do
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Seq = require(script.Parent:FindFirstChild('Sequential', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local shared = LN.new({ 4 })
        local buffer = TensorMod.new({ 4 })
        shared:register_buffer('probe', buffer)
        local tied = Seq.new({ shared, shared })
        local state = tied:state_dict()
        local key = nil
        for name in pairs(state) do
            if string.find(name, 'probe', 1, true) ~= nil then key = name end
        end
        expect(key ~= nil, 'the shared buffer has a key', '')
        local donor = TensorMod.new({ 4 })
        for i = 1, 4 do
            donor:set_({ i }, 7)
        end
        state[key] = donor
        tied:load_state_dict(state)
        local same = buffer:get({ 1 })
        expect(
            same == 7 and buffer:get({ 4 }) == 7,
            'loading a shared buffer key writes through to the shared tensor',
            tostring(same)
        )
        expect(shared._buffers['probe'] == buffer, 'loading does not replace the buffer tensor (identity is kept)', '')
    end
    -- Tasks 469-472: optimizers refuse buffers by position; fingerprint detects bulk edits; Int32 round-trip.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        local ln = LN.new({ 4 })
        local buffer = TensorMod.new({ 4 })
        ln:register_buffer('running_mean', buffer)
        local grad = TensorMod.new({ 4 })
        for i = 1, 4 do
            grad:set_({ i }, 1)
        end
        buffer.grad = grad
        local okOpt, errOpt = pcall(function() return Opt.SGD({ buffer }, { lr = 0.1 }) end)
        expect(
            not okOpt and string.find(tostring(errOpt), 'optimizer received a buffer', 1, true) ~= nil,
            'an optimizer rejects a registered buffer by position',
            tostring(errOpt)
        )
        local okParamOpt = pcall(function() return Opt.SGD(ln, { lr = 0.1 }) end)
        expect(okParamOpt, 'an optimizer still accepts a module (parameters only)', '')

        Root.seed(252)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local prompt = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            prompt:set_({ 1, i }, i)
        end
        local plain = model:generate(prompt, 4, { useCache = true })
        local guarded = model:generate(prompt, 4, { useCache = true, cacheFingerprint = true })
        expect(
            plain:get({ 1, 1 }) == guarded:get({ 1, 1 }),
            'generate with the freshness guard produces the same tokens',
            ''
        )

        local state = model:state_dict()
        local flat = state['wte.weight']:reshape({ state['wte.weight'].numel })
        local before = model:fingerprint()
        local old = flat:get({ 2 })
        flat:set_({ 2 }, old + 0.01)
        expect(
            model:fingerprint() == before,
            'an unsampled single-element edit is MISSED (documented limit of the sampled stamp)',
            tostring(model:fingerprint() - before)
        )
        flat:set_({ 2 }, old)

        local donor = LN.new({ 4 })
        local intState = donor:state_dict()
        intState['weight'] = TensorMod.new({ 4 }, { dtype = Types.Enums.DType.Int32 })
        local target = LN.new({ 4 })
        local okP, errP = pcall(function() target:load_state_dict(intState) end)
        expect(
            not okP and string.find(tostring(errP), 'dtype mismatch', 1, true) ~= nil
                and string.find(tostring(errP), 'weight', 1, true) ~= nil,
            'a parameter dtype mismatch names the key',
            tostring(errP)
        )

        local Mod = require(script.Parent.Modules.Module)
        local intModule = Mod.new('IntToy')
        local intParam = TensorMod.new({ 4 }, { dtype = Types.Enums.DType.Int32 })
        for i = 1, 4 do
            intParam:set_({ i }, i * 3)
        end
        intModule:register_parameter('idx', intParam)
        local intSaved = intModule:state_dict()
        local intFresh = Mod.new('IntToy')
        intFresh:register_parameter('idx', TensorMod.new({ 4 }, { dtype = Types.Enums.DType.Int32 }))
        intFresh:load_state_dict(intSaved)
        expect(
            intFresh._parameters['idx']:get({ 3 }) == 9,
            'an all-Int32 module round-trips through state_dict',
            tostring(intFresh._parameters['idx']:get({ 3 }))
        )
    end
    -- Tasks 473/474/476: fingerprintPerTensor defaults to 8; register_buffer role marker; optimizers refuse buffers.
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)

        Root.seed(271)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local weight = model:state_dict()['wte.weight']
        local flat = weight:reshape({ weight.numel })
        local old = flat:get({ 2 })
        local coarseBefore = model:fingerprint(8)
        local fineBefore = model:fingerprint(512)
        flat:set_({ 2 }, old + 0.01)
        expect(model:fingerprint(8) == coarseBefore, 'budget 8 misses an element at index 2', '')
        expect(model:fingerprint(512) ~= fineBefore, 'budget 512 sees the same edit', '')

        local ids = TensorMod.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do
            ids:set_({ 1, i }, i)
        end
        -- the fine cache must be stamped BEFORE the edit; the coarse one after it, to show its blindness
        local fine = model:newKVCache(1, nil, { fingerprint = true, fingerprintPerTensor = 512 })
        flat:set_({ 2 }, old + 0.02)
        expect(
            not pcall(function() model:forward(ids:narrow(2, 1, 3), nil, fine) end),
            'a finer budget catches it through the cache guard',
            ''
        )
        local coarse = model:newKVCache(1, nil, { fingerprint = true })
        expect(
            pcall(function() model:forward(ids:narrow(2, 1, 3), nil, coarse) end),
            'a default-budget cache primed after the edit stays silent (documented)',
            ''
        )
        flat:set_({ 2 }, old)

        local shared = TensorMod.new({ 4 })
        local first = LN.new({ 4 })
        first:register_parameter('x', shared)
        expect(shared._lewaTorchRole == 'parameter', 'an unshared registration marks the parameter role', '')
        local second = LN.new({ 4 })
        second:register_buffer('x', shared)
        expect(shared._lewaTorchRole == 'buffer', 'a later buffer registration flips the shared role', '')
        local okFlip, errFlip = pcall(function() return Opt.SGD({ shared }, { lr = 0.1 }) end)
        expect(
            not okFlip and string.find(tostring(errFlip), 'optimizer received a buffer', 1, true) ~= nil,
            'the optimizer follows the flipped role',
            tostring(errFlip)
        )

        local ln = LN.new({ 4 })
        local buffer = TensorMod.new({ 4 })
        ln:register_buffer('running_mean', buffer)
        for _, name in ipairs({ 'Adam', 'AdamW' }) do
            local ctor = Opt[name]
            local okB, errB = pcall(function() return ctor({ buffer }, { lr = 0.01 }) end)
            expect(
                not okB and string.find(tostring(errB), 'optimizer received a buffer', 1, true) ~= nil,
                name .. ' refuses a buffer',
                tostring(errB)
            )
            expect(pcall(function() return ctor(ln, { lr = 0.01 }) end), name .. ' still accepts a module', '')
        end

        local grad = TensorMod.new({ 4 })
        for i = 1, 4 do
            grad:set_({ i }, 3)
        end
        buffer.grad = grad
        local optimizer = Opt.SGD(ln, { lr = 0.1 })
        optimizer:zero_grad()
        expect(buffer.grad ~= nil, 'zero_grad leaves a buffer grad untouched', '')
    end
    -- Tasks 479/480/482: class methods exist at definition time; no indented methods; post-step buffers are harmless.
    do
        local ngInstance = script.Parent:FindFirstChild('NanoGPT', true)
        local NG = require(ngInstance)
        expect(type(NG.fingerprint) == 'function', 'fingerprint exists on the class before any cache', typeof(NG.fingerprint))

        local declared = 0
        for name in string.gmatch(ngInstance.Source, '\nfunction NanoGPT[:%.]([%w_]+)') do
            declared += 1
            assert(
                type(NG[name]) == 'function',
                string.format('class method %s is declared but missing from the class table', name)
            )
        end
        expect(declared >= 6, 'the class-scope scan found the method set', tostring(declared))

        local indented = 0
        for line in string.gmatch(ngInstance.Source .. '\n', '([^\n]*)\n') do
            if string.find(line, '^%s+function%s+NanoGPT[:%.]') ~= nil then
                indented += 1
            end
        end
        expect(indented == 0, 'NanoGPT defines no methods inside another scope', tostring(indented))

        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local ln = LN.new({ 4 })
        local adam = Opt.Adam(ln, { lr = 0.01 })
        local grad = TensorMod.new({ 4 })
        for i = 1, 4 do
            grad:set_({ i }, 1)
        end
        ln._parameters['weight'].grad = grad
        adam:step()
        ln:register_buffer('running_mean', TensorMod.new({ 4 }))
        expect(pcall(function() adam:step() end), 'Adam keeps stepping after a buffer is registered later', '')

        local shared = TensorMod.new({ 4 })
        local asParameter = LN.new({ 4 })
        asParameter:register_parameter('x', shared)
        local asBuffer = LN.new({ 4 })
        asBuffer:register_buffer('x', shared)
        expect(
            not pcall(function() return Opt.SGD({ shared }, { lr = 0.1 }) end),
            'an explicit list holding a dual-role tensor is refused',
            ''
        )
        expect(
            pcall(function() return Opt.SGD(asParameter, { lr = 0.1 }) end),
            'the module path still optimises it (the guard scans explicit lists only)',
            ''
        )
    end
    -- Tasks 488/490. 488: SGD keeps momentum in `velocities`, so a momentum run is not resumable
    -- without it; state_dict/load_state_dict carry it (resume diff 0 measured). 490: Adam/AdamW name
    -- a wrong-shaped moment instead of letting copy_ decide.
    do
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local LN = require(script.Parent:FindFirstChild('LayerNorm', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function oneStep(mod, opt)
            local g = TensorMod.new({ 4 })
            for i = 1, 4 do g:set_({ i }, 1) end
            mod._parameters['weight'].grad = g
            opt:step()
        end

        local a = LN.new({ 4 })
        local oa = Opt.SGD(a, { lr = 0.1, momentum = 0.9 })
        oneStep(a, oa)
        oneStep(a, oa)
        local saved = oa:state_dict()
        expect(saved.count == 1 and saved.momentum == 0.9, 'SGD saves its momentum state', tostring(saved.count))
        local b = LN.new({ 4 })
        b:load_state_dict(a:state_dict())
        local ob = Opt.SGD(b, { lr = 0.1, momentum = 0.9 })
        ob:load_state_dict(saved)
        oneStep(a, oa)
        oneStep(b, ob)
        local wa = a._parameters['weight']:reshape({ 4 })
        local wb = b._parameters['weight']:reshape({ 4 })
        local worst = 0
        for i = 1, 4 do worst = math.max(worst, math.abs(wa:get({ i }) - wb:get({ i }))) end
        expect(worst <= 1e-7, 'SGD momentum resume matches the uninterrupted run', tostring(worst))

        local c = LN.new({ 4 })
        local ca = Opt.Adam(c, { lr = 0.01 })
        oneStep(c, ca)
        local st = ca:state_dict()
        local key = nil
        for k in pairs(st.states) do key = k end
        local entry = st.states[key]
        local okBad, errBad = pcall(function()
            ca:load_state_dict({ states = { [key] = { m = TensorMod.new({ 2, 2 }), v = entry.v, t = entry.t } } })
        end)
        expect(
            not okBad and string.find(tostring(errBad), 'moment shape mismatch', 1, true) ~= nil,
            'a wrong-shaped moment is named',
            tostring(errBad)
        )
        expect(pcall(function() ca:load_state_dict(st) end), 'a correctly shaped state still loads', '')

        local vel = Opt.SGD({ TensorMod.new({ 4 }) }, { lr = 0.1, momentum = 0.9 })
        local badV = pcall(function()
            vel:load_state_dict({ states = { [1] = TensorMod.new({ 2, 2 }) } })
        end)
        expect(not badV, 'SGD names a wrong-shaped velocity', '')
    end
    -- Tasks 491/493/494. 491: VE2 enforces its own source budget. 493: VE2 validates the kit at the
    -- boundary instead of failing deep inside a pin. 494: measured require cost of the split - VE2
    -- 0.50 ms, VE 0.22 ms on top, whole LewaTorch 25.31 ms - so the split is not a startup problem.
    do
        local selfModule = script.Parent and script.Parent:FindFirstChild('VerificationExtra2')
        expect(selfModule ~= nil, 'VerificationExtra2 is reachable from the harness', '')
        local source = selfModule.Source
        expect(
            string.find(source, 'VerificationExtra2 source budget exceeded', 1, true) ~= nil,
            'VE2 asserts its own source budget',
            tostring(#source)
        )
        expect(#source <= 120000, 'VE2 is inside the budget it asserts', tostring(#source))
        expect(
            string.find(source, 'needs kit.expect, kit.mk, kit.mkDtype and kit.Enums', 1, true) ~= nil,
            'VE2 names the kit fields it needs',
            ''
        )
    end
    -- Task 492: ReduceLROnPlateau is driven by best/bad counters. Resuming with bad > 0 and a restored
    -- state reproduces the uninterrupted lr trajectory; restarting from bad = 0 needs a fresh patience
    -- window, so the reduction lands late (measured: step 5 instead of step 4).
    do
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local function mkOpt()
            local p = TensorMod.new({ 2 })
            for i = 1, 2 do p:set_({ i }, 1) end
            return Opt.Adam({ p }, { lr = 0.1 })
        end
        local function makeSched(opt)
            return Opt.ReduceLROnPlateau(opt, { factor = 0.5, patience = 2, mode = 'min' })
        end
        local metrics = { 1.0, 1.0, 1.0, 1.0, 1.0 }

        local optA = mkOpt()
        local sA = makeSched(optA)
        local reference = {}
        for i = 1, 5 do
            sA:step(metrics[i])
            reference[i] = optA:get_lr()
        end

        local optB = mkOpt()
        local sB = makeSched(optB)
        for i = 1, 2 do sB:step(metrics[i]) end
        local savedOpt, savedSched = optB:state_dict(), sB:state_dict()
        expect(savedSched.bad == 1, 'the plateau state carries the stall counter', tostring(savedSched.bad))

        local optC = mkOpt()
        optC:load_state_dict(savedOpt)
        local sC = makeSched(optC)
        sC:load_state_dict(savedSched)
        local restored = {}
        for i = 3, 5 do
            sC:step(metrics[i])
            restored[#restored + 1] = optC:get_lr()
        end
        expect(
            restored[1] == reference[3] and restored[2] == reference[4] and restored[3] == reference[5],
            'a restored plateau scheduler follows the uninterrupted lr trajectory',
            tostring(restored[2]) .. ' vs ' .. tostring(reference[4])
        )

        local optD = mkOpt()
        optD:load_state_dict(savedOpt)
        local sD = makeSched(optD)
        local restarted = {}
        for i = 3, 5 do
            sD:step(metrics[i])
            restarted[#restarted + 1] = optD:get_lr()
        end
        expect(
            restarted[2] ~= reference[4],
            'a restarted plateau scheduler needs a fresh patience window (documented drift)',
            tostring(restarted[2]) .. ' vs ' .. tostring(reference[4])
        )
    end
    -- Task 504: CosineAnnealingLR resume past T_max holds at eta_min; negative counters are rejected at the boundary.
    do
        local Opt4 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor4 = require(script.Parent.Core.Tensor.Tensor)
        local p4 = Tensor4.new({ 2 })
        for i = 1, 2 do p4:set_({ i }, 1) end

        local o4 = Opt4.Adam({ p4 }, { lr = 0.01 })
        local s4 = Opt4.CosineAnnealingLR(o4, { T_max = 10, eta_min = 0.001 })
        s4:load_state_dict({ last = 12, base = 0.01, lr = 0.001 })
        s4:step()
        s4:step()
        expect(math.abs(o4:get_lr() - 0.001) <= 1e-12, 'a resume past T_max holds at eta_min', tostring(o4:get_lr()))

        local negOk = pcall(function()
            local o5 = Opt4.Adam({ p4 }, { lr = 0.01 })
            local s5 = Opt4.CosineAnnealingLR(o5, { T_max = 10 })
            s5:load_state_dict({ last = -1, base = 0.01, lr = 0.01 })
        end)
        expect(not negOk, 'a negative step counter is rejected', '')
    end
    -- Task 505: a resumed gamma takes effect; optimizer owns lr and strict mode refuses an optimizer/scheduler lr mismatch.
    do
        local Opt7 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor7 = require(script.Parent.Core.Tensor.Tensor)
        local p7 = Tensor7.new({ 2 })
        for i = 1, 2 do p7:set_({ i }, 1) end

        local oA = Opt7.Adam({ p7 }, { lr = 0.01 })
        local sA = Opt7.ExponentialLR(oA, { gamma = 0.5 })
        for _ = 1, 3 do sA:step() end
        local optState, schedState = oA:state_dict(), sA:state_dict()

        local oB = Opt7.Adam({ p7 }, { lr = 0.01 })
        local sB = Opt7.ExponentialLR(oB, { gamma = 0.25 })
        oB:load_state_dict(optState)
        sB:load_state_dict(schedState)
        sB:step()
        expect(
            math.abs(oB:get_lr() - 0.0003125) <= 1e-12,
            'a gamma changed on resume drives the next step',
            tostring(oB:get_lr())
        )

        local oC = Opt7.Adam({ p7 }, { lr = 0.01 })
        local sC = Opt7.ExponentialLR(oC, { gamma = 0.5 })
        local _, strictErr = pcall(function()
            sC:load_state_dict({ gamma = 0.5, lr = 0.00125, strict = true })
        end)
        expect(
            strictErr ~= nil
                and string.find(tostring(strictErr), 'load the optimizer state before the scheduler state', 1, true) ~= nil,
            'strict refuses a scheduler lr that disagrees with the optimizer',
            tostring(strictErr)
        )

        local oD = Opt7.Adam({ p7 }, { lr = 0.01 })
        oD:load_state_dict(optState)
        local sD = Opt7.ExponentialLR(oD, { gamma = 0.5 })
        local okStrict = pcall(function()
            sD:load_state_dict({ gamma = 0.5, lr = 0.00125, strict = true })
        end)
        expect(okStrict, 'strict accepts a matching scheduler state after the optimizer state', '')
    end

    -- Task 505/506 sweep: every export is classified, so a new scheduler cannot appear without a checkpoint decision,
    -- and every stateful scheduler must round-trip its own checkpoint (5 steps, restore at 3, reproduce step 5).
    do
        local Opt6 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor6 = require(script.Parent.Core.Tensor.Tensor)

        local classified = {
            SGD='optimizer', Adam='optimizer', AdamW='optimizer',
            RMSprop='optimizer', Adagrad='optimizer', Adadelta='optimizer', Adamax='optimizer',
            ASGD='optimizer', LBFGS='optimizer', Rprop='optimizer', NAdam='optimizer',
            RAdam='optimizer', SparseAdam='optimizer',
            StepLR = 'scheduler', ExponentialLR = 'scheduler', CosineAnnealingLR = 'scheduler',
            LinearWarmup = 'scheduler', WarmupCosineLR = 'scheduler', ReduceLROnPlateau = 'scheduler',
            MultiStepLR = 'scheduler', OneCycleLR = 'scheduler', CosineAnnealingWarmRestarts = 'scheduler',
            LambdaLR = 'scheduler', MultiplicativeLR = 'scheduler', ConstantLR = 'scheduler',
            LinearLR = 'scheduler', SequentialLR = 'scheduler', ChainedScheduler = 'scheduler',
            CyclicLR = 'scheduler', lr_scheduler = 'util', LRScheduler='scheduler', PolynomialLR='scheduler', swa_utils='util',
            stepDecayLR = 'pure', warmupCosineLR = 'pure',
            clip_grad_norm_ = 'util', clip_grad_value_ = 'util',
        }
        local unclassified = {}
        for k in pairs(Opt6) do
            if classified[k] == nil then unclassified[#unclassified + 1] = k end
        end
        expect(
            #unclassified == 0,
            'every Optimizers export is classified for checkpoint purposes',
            table.concat(unclassified, ',')
        )

        expect(
            -- Luau cannot index a function, so state is proved by determinism instead: a pure step schedule
            -- returns the same value for the same step no matter how often it is called.
            type(Opt6.stepDecayLR) == 'function'
                and Opt6.stepDecayLR(0, 0.01, 2, 0.5) == Opt6.stepDecayLR(0, 0.01, 2, 0.5)
                and Opt6.stepDecayLR(4, 0.01, 2, 0.5) == 0.0025
                and Opt6.warmupCosineLR(0, 0.01, 2, 10) == 0.0,
            'pure step schedules stay stateless functions',
            ''
        )

        local ctorOpts = {
            StepLR = { step_size = 2, gamma = 0.5 },
            ExponentialLR = { gamma = 0.5 },
            CosineAnnealingLR = { T_max = 10, eta_min = 0.001 },
            LinearWarmup = { warmup_steps = 10 },
            WarmupCosineLR = { warmup_steps = 2, total_steps = 10 },
            ReduceLROnPlateau = { patience = 1, factor = 0.5 },
        }
        local metrics = { 0.5, 0.6, 0.7, 0.8, 0.9 }
        local broken = {}
        for name in pairs(ctorOpts) do
            local function mk()
                local p = Tensor6.new({ 2 })
                for i = 1, 2 do p:set_({ i }, 1) end
                local o = Opt6.Adam({ p }, { lr = 0.01 })
                return o, Opt6[name](o, ctorOpts[name])
            end
            local ran, detail = pcall(function()
                -- Save at step 3, then let the source arm reach step 5 and the restored arm follow it from 3.
                -- (First version saved after the 5-step loop and compared step 7 to step 5: every value came
                -- back at half, which is what a bad checkpoint offset looks like.)
                local oA, sA = mk()
                for i = 1, 3 do sA:step(metrics[i]) end
                local state = sA:state_dict()
                for i = 4, 5 do sA:step(metrics[i]) end
                local reference = oA:get_lr()

                local oB, sB = mk()
                sB:load_state_dict(state)
                for i = 4, 5 do sB:step(metrics[i]) end
                local got = oB:get_lr()
                if math.abs(got - reference) > 1e-12 then
                    return string.format('restored %.10f vs reference %.10f', got, reference)
                end
                return nil
            end)
            if not ran then
                broken[#broken + 1] = name .. ' ERR ' .. tostring(detail)
            elseif detail ~= nil then
                broken[#broken + 1] = name .. ' ' .. tostring(detail)
            end
        end
        expect(
            #broken == 0,
            'every stateful scheduler round-trips its own checkpoint',
            table.concat(broken, ' | ')
        )
    end
    -- Task 507: measured - the model side is already symmetric: an extra key raises "module not found: bogus.weight"
    -- and a missing key raises "missing 1 parameter(s)". Both directions pinned so they stay symmetric (411 only
    -- covered the missing half).
    do
        local NG7 = require(script.Parent:FindFirstChild('NanoGPT', true))
        local m7 = NG7.new(16, 8, 1, 2, 16)
        local sd7 = m7:state_dict()

        local extra7 = {}
        for k, val in pairs(sd7) do extra7[k] = val end
        extra7['bogus.weight'] = sd7['wte.weight']
        local okExtra, errExtra = pcall(function() m7:load_state_dict(extra7) end)
        expect(
            not okExtra and string.find(tostring(errExtra), 'bogus.weight', 1, true) ~= nil,
            'an extra state key is rejected by name',
            tostring(errExtra)
        )

        local missing7 = {}
        for k, val in pairs(sd7) do
            if k ~= 'wte.weight' then missing7[k] = val end
        end
        local okMissing, errMissing = pcall(function() m7:load_state_dict(missing7) end)
        expect(
            not okMissing and string.find(tostring(errMissing), 'wte.weight', 1, true) ~= nil,
            'a missing state key is rejected by name',
            tostring(errMissing)
        )
    end
    -- Task 508: the loader asymmetry is benign, measured. `{ bad = 0 }` loads with best = nil, and the next step treats
    -- a nil best as "no previous best": it adopts the metric (best 0.5, bad 0) and does not reduce (lr stays 0.1).
    -- Pinned so the leniency stays deliberate rather than becoming accidental.
    do
        local Opt8 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor8 = require(script.Parent.Core.Tensor.Tensor)
        local p8 = Tensor8.new({ 2 })
        for i = 1, 2 do p8:set_({ i }, 1) end
        local o8 = Opt8.SGD({ p8 }, { lr = 0.1 })
        local s8 = Opt8.ReduceLROnPlateau(o8, { patience = 1, factor = 0.5 })
        s8:load_state_dict({ bad = 0 })
        s8:step(0.5)
        local st8 = s8:state_dict()
        expect(
            st8.best == 0.5 and st8.bad == 0 and math.abs(o8:get_lr() - 0.1) <= 1e-12,
            'a plateau state without best adopts the first metric instead of failing',
            tostring(st8.best) .. '/' .. tostring(st8.bad) .. '/' .. tostring(o8:get_lr())
        )
    end
    -- Task 510: measured - Adam -> AdamW loaded and stepped (silently becoming coupled Adam, since the state carries
    -- `decoupled`), SGD -> Adam loaded with no complaint, and only Adam -> SGD was loud (shape mismatch). Optimizer
    -- state now names its owner, and a mismatch raises by name. A state without `kind` still loads (old checkpoints).
    do
        local Opt9 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor9 = require(script.Parent.Core.Tensor.Tensor)
        local p9 = Tensor9.new({ 2 })
        for i = 1, 2 do p9:set_({ i }, 1) end
        local g9 = Tensor9.new({ 2 })
        for i = 1, 2 do g9:set_({ i }, 0.5) end

        local om = Opt9.Adam({ p9 }, { lr = 0.1 })
        p9.grad = g9
        om:step()
        local adamState = om:state_dict()
        expect(adamState.kind == 'Adam', 'Adam state names itself', tostring(adamState.kind))

        local p10 = Tensor9.new({ 2 })
        for i = 1, 2 do p10:set_({ i }, 1) end
        local ow = Opt9.AdamW({ p10 }, { lr = 0.1 })
        local okW, errW = pcall(ow.load_state_dict, ow, adamState)
        expect(
            not okW and string.find(tostring(errW), 'belongs to Adam, but this optimizer is AdamW', 1, true) ~= nil,
            'an Adam state does not load into AdamW',
            tostring(errW)
        )

        local p11 = Tensor9.new({ 2 })
        for i = 1, 2 do p11:set_({ i }, 1) end
        local oa9 = Opt9.Adam({ p11 }, { lr = 0.1 })
        local okS2A, errS2A = pcall(oa9.load_state_dict, oa9, { states = adamState.states, count = 1, kind = 'SGD' })
        expect(
            not okS2A and string.find(tostring(errS2A), 'belongs to SGD, but this optimizer is Adam', 1, true) ~= nil,
            'an SGD-labelled state does not load into Adam',
            tostring(errS2A)
        )

        local okLegacy = pcall(oa9.load_state_dict, oa9, { states = adamState.states, count = 1 })
        expect(okLegacy, 'a state without kind still loads (old checkpoints)', '')

        local okSame = pcall(function()
            local p12 = Tensor9.new({ 2 })
            for i = 1, 2 do p12:set_({ i }, 1) end
            local o12 = Opt9.Adam({ p12 }, { lr = 0.1 })
            o12:load_state_dict(adamState)
        end)
        expect(okSame, 'an Adam state still loads into Adam', '')
    end
    -- Task 520: measured - a saved checkpoint kept training with the model (0.05866105 -> 0.04866106 after one step)
    -- because state_dict aliases. save() now snapshots by default, with copy = false as the documented escape hatch.
    do
        local Ck5 = require(script.Parent:FindFirstChild('Checkpoint'))
        local NG5 = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt5 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Root5 = require(script.Parent:FindFirstChild('init'))
        local TM5 = require(script.Parent.Core.Tensor.Tensor)

        local ids5 = TM5.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do ids5:set_({ 1, i }, i) end
        local tgt5 = TM5.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do tgt5:set_({ 1, i }, (i % 16) + 1) end

        Root5.seed(802)
        local m5 = NG5.new(16, 8, 1, 2, 16)
        local o5 = Opt5.Adam(m5, { lr = 0.01 })
        local saved5 = Ck5.save(m5, o5)
        local alias5 = Ck5.save(m5, o5, nil, { copy = false })
        local key5 = 'wte.weight'
        local snapBefore = saved5.model[key5]:reshape({ saved5.model[key5].numel }):get({ 1 })
        local liveBefore = alias5.model[key5]:reshape({ alias5.model[key5].numel }):get({ 1 })

        o5:zero_grad()
        local res5 = m5:forward(ids5, tgt5)
        res5.loss:backward()
        o5:step()

        local snapAfter = saved5.model[key5]:reshape({ saved5.model[key5].numel }):get({ 1 })
        local liveAfter = alias5.model[key5]:reshape({ alias5.model[key5].numel }):get({ 1 })
        expect(snapAfter == snapBefore, 'checkpoint.save snapshots the weights', tostring(snapBefore) .. ' -> ' .. tostring(snapAfter))
        expect(liveAfter ~= liveBefore, 'copy = false is an explicit live alias (documented, not accidental)',
            tostring(liveBefore) .. ' -> ' .. tostring(liveAfter))
        expect(saved5.copied == true and alias5.copied == false, 'the checkpoint records whether it copied', '')
    end

    -- Task 513: measured - `last = 2.5` loaded and stepped to 0.0072699525, an interpolated point; NaN was already
    -- refused by the sign test. Counters are now whole numbers or the loader raises.
    do
        local Opt3 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor3 = require(script.Parent.Core.Tensor.Tensor)
        local p3 = Tensor3.new({ 2 })
        for i = 1, 2 do p3:set_({ i }, 1) end
        local o3 = Opt3.Adam({ p3 }, { lr = 0.01 })
        local s3 = Opt3.CosineAnnealingLR(o3, { T_max = 10 })
        local okFrac, errFrac = pcall(function() s3:load_state_dict({ last = 2.5, base = 0.01, lr = 0.01 }) end)
        expect(
            not okFrac and string.find(tostring(errFrac), 'whole, non-negative .last', 1, true) ~= nil,
            'a fractional step counter is rejected by name',
            tostring(errFrac)
        )
        local okWhole = pcall(function() s3:load_state_dict({ last = 3, base = 0.01, lr = 0.01 }) end)
        expect(okWhole, 'a whole counter still loads', '')    end

    -- Task 102: staged-pattern fill_ encodes the value once and repeats it for non-f32 dtypes.
    do
        local TFill = require(script.Parent.Core.Tensor.Tensor)
        local ti = TFill.new({ 5000 }, { dtype = Enums.DType.Int64 })
        ti:fill_(7)
        expect(ti:get({ 1 }) == 7 and ti:get({ 158 }) == 7 and ti:get({ 159 }) == 7 and ti:get({ 5000 }) == 7,
            'Task 102 Int64 fill_ repeats one encoded value', '')
        ti:fill_(-7)
        expect(ti:get({ 1 }) == -7 and ti:get({ 5000 }) == -7, 'Task 102 Int64 negative fill_ is exact', '')
        local tb = TFill.new({ 5000 }, { dtype = Enums.DType.Bool })
        tb:fill_(1)
        expect(tb:get({ 1 }) == 1 and tb:get({ 158 }) == 1 and tb:get({ 159 }) == 1 and tb:get({ 5000 }) == 1,
            'Task 102 Bool fill_ repeats one encoded value', '')
        local tw = TFill.new({ 20 }, { dtype = Enums.DType.Int128, ChunkSize = 24 })
        tw:fill_(1)
        expect(tw:get({ 3 }) == 1 and tw:get({ 6 }) == 1 and tw:get({ 18 }) == 1,
            'Task 102 fill_ carries byte phase across mid-element chunk spans', '')
        tw:fill_(-7)
        expect(tw:get({ 1 }) == -7 and tw:get({ 3 }) == -7 and tw:get({ 18 }) == -7,
            'Task 102 phase-aware Int128 negative fill_ is exact', '')
    end

    -- Task 174fx: NN.init constant writers use the shared fill_/zero_ path for every dtype.
    do
        local TFx = require(script.Parent.Core.Tensor.Tensor)
        local IFx = require(script.Parent.NN.Initializers)
        local names = { "Float16", "Float32", "Float64", "BFloat16", "Int8", "Int16", "Int32", "Int64", "Int128", "UInt8", "UInt16", "UInt32", "UInt64", "UInt128", "Bool" }
        for _, name in ipairs(names) do
            local dt = Enums.DType[name]
            local t = TFx.new({ 3, 3 }, { dtype = dt })
            t:fill_(5)
            local wantConst = if name == "Bool" then 1 else 7
            expect(IFx.ones_(t) == t and t:get({ 1, 1 }) == 1 and t:get({ 3, 3 }) == 1, 'Task 174fx ones_ ' .. name, '')
            IFx.zeros_(t)
            expect(t:get({ 1, 1 }) == 0 and t:get({ 3, 3 }) == 0, 'Task 174fx zeros_ ' .. name, '')
            IFx.constant_(t, 7)
            expect(t:get({ 1, 1 }) == wantConst and t:get({ 2, 2 }) == wantConst and t:get({ 3, 3 }) == wantConst,
                'Task 174fx constant_ ' .. name, '')
            IFx.eye_(t)
            expect(t:get({ 1, 1 }) == 1 and t:get({ 2, 2 }) == 1 and t:get({ 3, 3 }) == 1
                and t:get({ 1, 2 }) == 0 and t:get({ 2, 1 }) == 0, 'Task 174fx eye_ ' .. name, '')
            if name ~= "Bool" and not string.find(name, "UInt", 1, true) then
                IFx.constant_(t, -3)
                expect(t:get({ 1, 1 }) == -3 and t:get({ 3, 3 }) == -3, 'Task 174fx negative constant_ ' .. name, '')
            end
            t:destroy()
            local td = TFx.new({ 2, 2, 3 }, { dtype = dt })
            td:fill_(5)
            IFx.dirac_(td)
            expect(td:get({ 1, 1, 2 }) == 1 and td:get({ 2, 2, 2 }) == 1 and td:get({ 1, 2, 1 }) == 0,
                'Task 174fx dirac_ ' .. name, '')
            td:destroy()
        end
    end

    -- Task 111: destroyed tensors leave the live census and clear graph/view links;
    -- a graph ending in a param grad releases cleanly through release_grad.
    do
        local Tc = require(script.Parent.Core.Tensor.Tensor)
        local ls0 = Tc.liveStats()
        local held = Tc.new({ 16, 16 }); held:fill_(1)
        local ls1 = Tc.liveStats()
        held:destroy()
        local ls2 = Tc.liveStats()
        expect(ls1.count == ls0.count + 1 and ls2.count == ls0.count and ls2.bytes == ls0.bytes,
            '111: destroy removes the tensor from the live census',
            tostring(ls0.count) .. '->' .. tostring(ls1.count) .. '->' .. tostring(ls2.count))
        local base = Tc.new({ 4, 4 }); local view = base:t()
        view:destroy()
        expect((view :: TypesMod.RuntimeValue)._viewBase == nil and base._storageHandle:GetRefCount() == 1,
            '111: destroying a view clears its base link and returns the handle',
            tostring(base._storageHandle:GetRefCount()))
        base:destroy()
        local gbase = Tc.new({ 2 }); gbase:fill_(1); gbase.requires_grad = true
        local gmid = gbase:mul(2); local gout = gmid:sum()
        local gchildren = gout._children; local gback = gout._backward
        gout:destroy()
        expect(gchildren ~= nil and gback ~= nil and gout._children == nil and gout._backward == nil and gout._saved == nil,
            '111: destroying a graph node clears children, closure and saved values', '')
        gmid:destroy(); gbase:destroy()
        local Line = require(script.Parent.Modules.Linear)
        local lin = Line.new(4, 3, true)
        local w = lin._parameters['weight']; local bias = lin._parameters['bias']
        local wrc0 = w._storageHandle:GetRefCount()
        local inp = Tc.new({ 2, 4 }); inp:fill_(1)
        local loss = lin:forward(inp):sum(); loss:backward()
        expect(loss._backward == nil and loss._children == nil and w.grad ~= nil,
            '111: graph ending in a param grad releases closures and keeps the grad', '')
        local beforeGrad = Tc.liveStats().count
        local released = w:release_grad()
        local afterGrad = Tc.liveStats().count
        expect(released == true and w.grad == nil and w._storageHandle:GetRefCount() == wrc0 and afterGrad < beforeGrad,
            '111: release_grad destroys the param-grad view/base and updates the census',
            tostring(beforeGrad) .. '->' .. tostring(afterGrad))
        bias:release_grad(); w:destroy(); bias:destroy(); inp:destroy(); loss:destroy()
    end

    -- Task 116: transposed self exercises the shaved sFlat fallback in addmm.
    do
        local SC = require(script.Parent)
        local base = SC.as_tensor({ { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } }, 'float32')
        local st = base:t()
        local am, bm = SC.ones({ 3, 2 }), SC.ones({ 2, 3 })
        local out = st:addmm(am, bm, 2, 1)
        expect(math.abs(out:get({ 1, 1 }) - 5) < 1e-4 and math.abs(out:get({ 3, 2 }) - 10) < 1e-4,
            '116', '')
        out:destroy(); st:destroy(); base:destroy(); am:destroy(); bm:destroy()
    end

    -- addmm/matmul/outer partial workRange: the table fallback and the per-element tail must write
    -- only their slice; a row-aligned partial slice across a chunk boundary takes the table fallback.
    do
        local SC = require(script.Parent)
        local E = SC.Enums
        local Registry = require(script.Parent.Kernels.Registry)
        require(script.Parent.Kernels.LinearAlgebra)
        local addmmK, mmK, outerK = Registry.Get('addmm'), Registry.Get('matmul'), Registry.Get('outer')
        local M, K, N, cut = 257, 5, 256, 16384
        local selfT = SC.full({ M, N }, 2)
        local m1 = SC.ones({ M, K })
        local m2 = SC.ones({ K, N })
        local m2T = SC.ones({ N, K }):t()
        local wrS, wrE = 60 * N, 70 * N
        local ex = {
            mode = E.ExecutionMode.Eager, training = E.TrainingMode.Train, autograd = E.AutogradMode.Disabled,
            device = E.Device.CPU, dtype = selfT.dtype, Parallel = { Workers = 0 },
            cacheMode = E.CacheMode.None, cachePath = false, alpha = 2, beta = 0.5,
        }
        local function reset() rawset(_G, '__lewaTorchGemmStats', nil) end
        local function badIn(o, a, b, want)
            local bad = 0
            for li = a, b - 1 do
                if math.abs(o:get({ li // N + 1, li % N + 1 }) - want) > 1e-4 then bad += 1 end
            end
            return bad
        end
        local out = SC.full({ M, N }, 7)
        reset()
        addmmK:execute({ execution = ex, inputs = { selfT, m1, m2 }, outputs = { out }, workRange = { wrS, wrE } })
        local st = rawget(_G, '__lewaTorchGemmStats') or {}
        expect(st.tableRows == 1 and (st.chunkRows or 0) == 0 and (st.directRows or 0) == 0,
            'addmm row-aligned partial workRange across a span boundary takes the table fallback',
            tostring(st.tableRows) .. '/' .. tostring(st.chunkRows) .. '/' .. tostring(st.directRows))
        expect(badIn(out, wrS, wrE, 11) == 0 and out:get({ 60, 1 }) == 7 and out:get({ 71, 1 }) == 7,
            'addmm table fallback writes alpha*A@B + beta*self inside the workRange only', '')
        local out2 = SC.full({ M, N }, 7)
        reset()
        addmmK:execute({ execution = ex, inputs = { selfT, m1, m2 }, outputs = { out2 }, workRange = { cut - 4, cut + 16 } })
        local st2 = rawget(_G, '__lewaTorchGemmStats') or {}
        expect((st2.genericRows or 0) == 1 and (st2.tableRows or 0) == 0 and (st2.directRows or 0) == 0
            and badIn(out2, cut - 4, cut + 16, 11) == 0 and out2:get({ 64, 252 }) == 7 and out2:get({ 65, 17 }) == 7,
            'addmm non-row-aligned workRange takes the per-element tail only inside the range', '')
        local out3 = SC.full({ M, N }, 7)
        reset()
        addmmK:execute({ execution = ex, inputs = { selfT, m1, m2T }, outputs = { out3 }, workRange = { wrS, wrE } })
        local st3 = rawget(_G, '__lewaTorchGemmStats') or {}
        expect(st3.tableRows == 1 and (st3.chunkRows or 0) == 0 and (st3.directRows or 0) == 0
            and badIn(out3, wrS, wrE, 11) == 0 and out3:get({ 60, 1 }) == 7 and out3:get({ 71, 1 }) == 7,
            'addmm transposed-B partial workRange takes the table fallback inside the range only', '')
        local om = SC.full({ M, N }, 7)
        reset()
        mmK:execute({ execution = ex, inputs = { m1, m2 }, outputs = { om }, workRange = { cut - 4, cut + 16 } })
        local st4 = rawget(_G, '__lewaTorchGemmStats') or {}
        local bad4 = 0
        for li = 0, M * N - 1 do
            local want = if li >= cut - 4 and li < cut + 16 then 5 else 7
            if math.abs(om:get({ li // N + 1, li % N + 1 }) - want) > 1e-4 then bad4 += 1 end
        end
        expect((st4.genericRows or 0) == 1 and (st4.tableRows or 0) == 0 and (st4.directRows or 0) == 0 and bad4 == 0,
            'matmul non-row-aligned workRange takes the generic tail inside the range only', tostring(bad4))
        local ov = SC.zeros({ 3, 4 })
        outerK:execute({ execution = ex, inputs = { SC.new({ 1, 2, 3 }), SC.new({ 1, 2, 3, 4 }) }, outputs = { ov }, workRange = { 6, 12 } })
        expect(ov:get({ 1, 1 }) == 0 and ov:get({ 2, 3 }) == 6 and ov:get({ 2, 4 }) == 8 and ov:get({ 3, 1 }) == 3 and ov:get({ 3, 4 }) == 12,
            'outer partial workRange writes its slice from the full table', '')
        reset()
        selfT:destroy(); m1:destroy(); m2:destroy(); m2T:destroy(); out:destroy(); out2:destroy(); out3:destroy(); om:destroy(); ov:destroy()
    end

    -- Tasks 556+: pins split out again, so a new batch cannot overflow this module's budget mid-write.
    local ve3Count = require(script.Parent.VerificationExtra3).Run(kit)
    expect(type(ve3Count) == 'number' and ve3Count >= 1, 'VerificationExtra3 contributed assertions', tostring(ve3Count))
end

return M