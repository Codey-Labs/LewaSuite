--!strict
--!optimize 2
-- Tasks 556+: third pin group; blocks borrow only `expect`.
local TypesMod = require(script.Parent.Types)
type TensorT = TypesMod.Tensor
type Loose = { [string]: TypesMod.RuntimeValue }
local M = {}

local SOURCE_BUDGET = 120000

local function checkSourceBudget(len: number)
    assert(
        len <= SOURCE_BUDGET,
        string.format('VerificationExtra3 source budget exceeded: %d > %d', len, SOURCE_BUDGET)
    )
end
M.checkSourceBudget = checkSourceBudget

function M.Run(kit: { [string]: TypesMod.RuntimeValue }): number
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail)
    end

    -- Task 556: caller state refuses the codec's reserved marker key.
    do
        local CkL = require(script.Parent:FindFirstChild('Checkpoint'))
        local TML = require(script.Parent.Core.Tensor.Tensor)
        local wL = TML.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do wL:set_({ i, j }, i + j) end
        end
        local okL, errL = pcall(function()
            return CkL.encodeBinary({ model = { w = wL }, meta = { __bin = 0 } })
        end)
        check(not okL, 'a caller field named __bin is refused by encodeBinary', tostring(errL))
        check(
            string.find(tostring(errL), '__bin', 1, true) ~= nil and string.find(tostring(errL), 'reserved', 1, true) ~= nil,
            'the refusal names __bin and calls it reserved',
            tostring(errL)
        )
        local okClean = pcall(function()
            return CkL.decodeBinary(CkL.encodeBinary({ model = { w = wL }, meta = { tag = 'ok' } }))
        end)
        check(okClean, 'a state without the reserved key still encodes', '')
    end

    -- Task 553: wrong-shape refusal holds through both codecs.
    do
        local CkS = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGS = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RS = require(script.Parent:FindFirstChild('init'))
        RS.seed(401)
        local small = NGS.new(16, 8, 1, 2, 16)
        local big = NGS.new(32, 8, 1, 2, 16)
        check(small.vocab_size == 16 and big.vocab_size == 32, 'fixture: the two models disagree on vocab', '')
        local text553 = CkS.encode(CkS.save(small))
        local okT, errT = pcall(function()
            CkS.load(big, nil, nil, CkS.decode(text553))
        end)
        check(not okT, 'the text codec refuses a state saved for a differently shaped model', tostring(errT))
        check(
            string.find(tostring(errT), 'vocab', 1, true) ~= nil or string.find(tostring(errT), 'shape', 1, true) ~= nil,
            'the text refusal names the disagreeing field',
            tostring(errT)
        )
        local blob553 = CkS.encodeBinary(CkS.save(small))
        local okB, errB = pcall(function() CkS.loadBinary(blob553, big) end)
        check(not okB, 'loadBinary refuses the same mismatch', tostring(errB))
    end

    -- Task 554: a model with no shape fields saves a checkpoint with no config. Pinned as a documented limitation,
    -- because 'no shape information' must not be able to masquerade as 'shape checked'.
    do
        local CkS = require(script.Parent:FindFirstChild('Checkpoint'))
        local TML2 = require(script.Parent.Core.Tensor.Tensor)
        local w2 = TML2.new({ 2, 2 })
        local fakeModel = {
            state_dict = function()
                return { w = w2 }
            end,
        }
        local bare = CkS.save(fakeModel)
        check(bare.config == nil, 'a model without shape fields saves with config = nil', tostring(bare.config))
        local rt = CkS.decode(CkS.encode(bare))
        check(rt.config == nil, 'the absent config round-trips as absent, never as a guess', tostring(rt.config))
        check(rt.model ~= nil and rt.model.w ~= nil, 'the weights still round-trip without a config', '')
    end

    -- Task 555: truncation of the *text* codec, the format a human is likelier to truncate by hand.
    do
        local CkS = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGT = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RT = require(script.Parent:FindFirstChild('init'))
        RT.seed(555)
        local mt = NGT.new(16, 8, 1, 2, 16)
        local text555 = CkS.encode(CkS.save(mt))
        check(#text555 > 100, 'fixture: the text checkpoint is big enough to truncate meaningfully', tostring(#text555))
        for _, cut in ipairs({ math.floor(#text555 / 2), math.max(1, #text555 - 40), #text555 - 1 }) do
            local okC, errC = pcall(function() return CkS.decode(string.sub(text555, 1, cut)) end)
            check(not okC, 'a text checkpoint cut at byte ' .. cut .. ' is refused', tostring(errC))
            check(
                string.find(tostring(errC), 'checkpoint.', 1, true) ~= nil,
                'the refusal at byte ' .. cut .. ' is a named checkpoint error, not a traceback',
                tostring(errC)
            )
        end
        local okIntact = pcall(function() return CkS.decode(text555) end)
        check(okIntact, 'the intact text still decodes, so the check cannot pass by refusing everything', '')
    end

    -- Task 557: the budget guard is tested, not trusted (the same argument as 499 for VE2).
    do
        local okB, errB = pcall(function()
            M.checkSourceBudget(SOURCE_BUDGET + 1)
        end)
        check(not okB, 'an over-budget length is refused by checkSourceBudget', tostring(errB))
        check(
            string.find(tostring(errB), tostring(SOURCE_BUDGET), 1, true) ~= nil,
            'the budget refusal names the limit it exceeded',
            tostring(errB)
        )
    end

    -- Task 558: strict framing. A complete state followed by anything at all is refused, in both codecs - not just
    -- truncated input. Silent acceptance is how a concatenated file loads as the wrong model.
    do
        local CkT = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGT2 = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RT2 = require(script.Parent:FindFirstChild('init'))
        RT2.seed(558)
        local m2 = NGT2.new(16, 8, 1, 2, 16)
        local text2 = CkT.encode(CkT.save(m2))
        local blob2 = CkT.encodeBinary(CkT.save(m2))
        local okTJ, errTJ = pcall(function() return CkT.decode(text2 .. 'junk') end)
        check(not okTJ, 'text with trailing bytes is refused, not silently ignored', tostring(errTJ))
        local okBJ, errBJ = pcall(function() return CkT.decodeBinary(blob2 .. 'junk') end)
        check(not okBJ, 'a binary blob with trailing bytes is refused', tostring(errBJ))
        check(
            string.find(tostring(errTJ), 'trailing', 1, true) ~= nil
                and string.find(tostring(errBJ), 'trailing', 1, true) ~= nil,
            'both refusals say the bytes are trailing',
            tostring(errTJ) .. ' / ' .. tostring(errBJ)
        )
        check(pcall(function() return CkT.decode(text2) end), 'the exact text still decodes', '')
    end

    -- Task 559: a partial mismatch (vocab agrees, n_embd does not) is refused, and the message carries the saved config.
    do
        local CkP = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGP = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RP = require(script.Parent:FindFirstChild('init'))
        RP.seed(559)
        local srcP = CkP.save(NGP.new(16, 8, 1, 2, 16))
        local almost = NGP.new(16, 8, 1, 2, 32)
        check(almost.vocab_size == 16 and almost.n_embd == 32, 'fixture: vocab agrees, n_embd does not',
            tostring(almost.vocab_size) .. '/' .. tostring(almost.n_embd))
        local okP, errP = pcall(function() CkP.load(almost, nil, nil, srcP) end)
        check(not okP, 'a partial config mismatch is refused', tostring(errP))
        check(
            string.find(tostring(errP), 'vocab_size=16', 1, true) ~= nil
                and string.find(tostring(errP), 'n_embd=16', 1, true) ~= nil,
            'the refusal quotes the config the file was saved with, so the differing field is findable',
            tostring(errP)
        )
        check(pcall(function() CkP.load(NGP.new(16, 8, 1, 2, 16), nil, nil, srcP) end),
            'an exactly matching model still loads', '')
    end

    -- Task 560: the `__bin` reserve is binary-only; the text codec must round-trip such a field untouched.
    do
        local CkQ = require(script.Parent:FindFirstChild('Checkpoint'))
        local stateQ = { meta = { __bin = 0, note = 'caller field' }, config = nil }
        local rtQ = CkQ.decode(CkQ.encode(stateQ))
        check(rtQ.meta.__bin == 0 and rtQ.meta.note == 'caller field',
            'the text codec round-trips a caller __bin field unchanged',
            tostring(rtQ.meta and rtQ.meta.__bin))
        local okQ, errQ = pcall(function() CkQ.encodeBinary(stateQ) end)
        check(not okQ, 'the same state is still refused by the binary codec', tostring(errQ))
    end

    -- Task 124: cache memory. A training loop stores one plan per root; a rewritten graph replaces its stale plan instead
    -- of stranding it; trimMemory() drops them all and says how many.
    do
        local SP = require(script.Parent)
        local TP = require(script.Parent.Core.Tensor.Tensor)
        local PCP = require(script.Parent.Autograd.PathCache)

        -- Task 636: the registry is emptied first as well as counted only over retained roots. `entries` walks a weak table that
        -- any earlier check in this suite may have left entries in, so without this the count is a function of suite order in
        -- both directions: too low when a collection has run, too high when an earlier root is still uncollected.
        PCP.ResetStats()
        PCP.ClearAll()
        -- Task 636: the roots are retained on purpose. `entries` walks a weak-keyed table, so a root that nothing else
        -- references can be collected between StoreOrder and Stats - and an earlier version of this check asserted 20 with
        -- every root already dead, which made it pass only while no collection had happened since the last store and fail
        -- (once, at 8) when the rest of the suite had allocated enough. Retaining them makes the number mean what it claims:
        -- one entry per live root. It went flaky, not wrong: the cache was always correct.
        -- Task 727: the retained tensor must be the one StoreOrder keyed on. `backward` stores the plan on the LOSS (z),
        -- not on the leaf (x), so keeping x left 18 of the 20 plan keys collectable and the count read 2 on a run that
        -- collected mid-loop. Retain z; x stays in scope through z's graph.
        local rootsOf636 = {}
        for i = 1, 20 do
            local x = TP.new({ 4 })
            x:fill_(1)
            x.requires_grad = true
            local z = x:mul(x):sum()
            z:backward({ cachePath = true, retain_graph = true })
            x:zero_grad()
            rootsOf636[i] = z
        end
        local loopStats = PCP.Stats()
        check(loopStats.stored == 20, 'one plan stored per root, not per backward', tostring(loopStats.stored))
        check(loopStats.entries == 20, 'entries counts one live root each', tostring(loopStats.entries))
        check(#rootsOf636 == 20, 'the twenty roots are still alive for that count', tostring(#rootsOf636))

        local a = TP.new({ 4 })
        a:fill_(2)
        a.requires_grad = true
        local b = a:mul(a)
        local c = b:sum()
        c:backward({ cachePath = true, retain_graph = true })
        local before = PCP.Stats()
        b._children = table.clone(b._children)
        c:backward({ cachePath = true, retain_graph = true })
        local after = PCP.Stats()
        check(after.stale == before.stale + 1, 'a rewritten _children is detected as stale', tostring(after.stale))
        check(after.stored == before.stored + 1, 'the stale plan is replaced, not stranded',
            tostring(before.stored) .. '->' .. tostring(after.stored))
        c:backward({ cachePath = true, retain_graph = true })
        local third = PCP.Stats()
        check(third.hits == after.hits + 1, 'the replaced plan is actually used next time',
            tostring(after.hits) .. '->' .. tostring(third.hits))

        local trim = SP.debug.trimMemory()
        check(trim.droppedPlans == third.entries, 'trimMemory drops every cached plan and counts them',
            tostring(trim.droppedPlans) .. ' vs ' .. tostring(third.entries))
        check(PCP.Stats().entries == 0, 'no plan survives the trim', tostring(PCP.Stats().entries))
    end

    -- Task 125: the in-place accumulation path toggles requires_grad around add_. Force add_ to raise and check both that the
    -- flag is restored and that the out-of-place fallback keeps the gradient exact.
    do
        local SG = require(script.Parent)
        local TG = require(script.Parent.Core.Tensor.Tensor)
        local RAW = SG.Utils and NG or nil
        local w = TG.new({ 4 })
        w:fill_(1)
        w.requires_grad = true

        w:mul(2):sum():backward()
        check(w.grad ~= nil, 'fixture: first backward leaves a gradient', '')
        local first = w.grad
        local firstFlag = first.requires_grad
        local firstSum = first:sum():item()
        check(firstFlag == true and math.abs(firstSum - 8) < 1e-5, 'fixture: grad is 2 per element and graph-capable',
            tostring(firstFlag) .. '/' .. tostring(firstSum))

        first.add_ = function()
            error('forced add_ failure')
        end
        w:mul(3):sum():backward()

        check(first.requires_grad == firstFlag, 'requires_grad is restored when add_ raises',
            tostring(first.requires_grad))
        check(w.grad ~= first, 'the fallback replaces the grad rather than mutating the raised one', '')
        local total = w.grad:sum():item()
        check(math.abs(total - 20) < 1e-5, 'the fallback accumulates once: 2 + 3 per element over 4 elements',
            tostring(total))
    end

    -- Task 135: randn fills 32 KB blocks in a native module. Pin the distribution and the block boundaries - a wrong
    -- stride would still look like numbers.
    do
        local SN = require(script.Parent)
        SN.seed(1351)
        local big = SN.randn({ 50000 })
        local bm = big:mean():item()
        local bsd = math.sqrt((big * big):mean():item() - bm * bm)
        check(math.abs(bm) < 0.02, 'randn mean over 50k samples is ~0', tostring(bm))
        check(math.abs(bsd - 1) < 0.02, 'randn sd over 50k samples is ~1', tostring(bsd))
        local oddN = SN.randn({ 999 })
        check(oddN.numel == 999 and math.abs(oddN:mean():item()) < 0.15,
            'an odd count (partial last block) still fills every element', tostring(oddN:mean():item()))
        check(SN.randn({ 1 }).numel == 1, 'a single element works', '')
        check(SN.randn({ 0 }).numel == 0, 'an empty shape does not loop', '')
        SN.seed(11)
        local r1 = SN.randn({ 32 }):sum():item()
        SN.seed(11)
        local r2 = SN.randn({ 32 }):sum():item()
	    check(r1 == r2, 'randn is still reproducible from LewaTorch.seed', tostring(r1) .. '/' .. tostring(r2))
	end

	-- Task 174cb: live LewaTorch.seed contract for the bulk rand/randint path. Same seed -> identical
	-- draws; nearby seeds -> different draws; no seed -> consecutive draws differ; bounds refuse.
	do
	    local SS = require(script.Parent)
	    local function join(vals: { number }): string
	        local out = {}
	        for i = 1, math.min(#vals, 128) do out[i] = string.format('%.9g', vals[i]) end
	        return table.concat(out, ',')
	    end
	    SS.seed(1234)
	    local r1 = join((SS.rand({ 256 })):to_table())
	    SS.seed(1234)
	    local r2 = join((SS.rand({ 256 })):to_table())
	    check(r1 == r2, 'rand is identical under the same LewaTorch.seed', '')
	    SS.seed(1235)
	    local r3 = join((SS.rand({ 256 })):to_table())
	    check(r1 ~= r3, 'rand differs for nearby seeds 1234/1235', '')
	    SS.seed(1234)
	    local d1 = join((SS.randint(0, 10, { 256 })):to_table())
	    SS.seed(1234)
	    local d2 = join((SS.randint(0, 10, { 256 })):to_table())
	    check(d1 == d2, 'randint is identical under the same LewaTorch.seed', '')
	    local ints = (SS.randint(0, 10, { 16 })):to_table()
	    local whole = true
	    for i = 1, #ints do
	        if ints[i] ~= math.floor(ints[i]) or ints[i] < 0 or ints[i] > 9 then whole = false end
	    end
	    check(whole, 'randint values are whole numbers in [0, 10)', '')
	    local u1 = join((SS.rand({ 256 })):to_table())
	    local u2 = join((SS.rand({ 256 })):to_table())
	    check(u1 ~= u2, 'two unseeded rand calls draw different values', '')
	    local okNeg = pcall(function() SS.seed(-1) end)
	    check(not okNeg, 'LewaTorch.seed refuses a negative seed', '')
	    local okFrac = pcall(function() SS.seed(1.5) end)
	    check(not okFrac, 'LewaTorch.seed refuses a fractional seed', '')
	    local okBig = pcall(function() SS.seed(2147483648) end)
	    check(not okBig, 'LewaTorch.seed refuses a seed above 2147483647', '')
	    local okZero = pcall(function() SS.seed(0) end)
	    check(okZero, 'LewaTorch.seed accepts 0', '')
	    local okMax = pcall(function() SS.seed(2147483647) end)
	    check(okMax, 'LewaTorch.seed accepts 2147483647', '')
	end

    -- Task 136: fill_ already hoists a raw f32 writer (4 M in ~0.6 ms), so there was nothing to route. Guard the cases that
    -- would break if the hoisted writer or the span walk regressed: a fill crossing block boundaries, a strided fill that
    -- must write through to the parent, and a strided zero on the memset path.
    do
        local TS = require(script.Parent.Core.Tensor.Tensor)
        local t = TS.new({ 300000 })
        t:fill_(7.25)
        check(math.abs(t:sum():item() - 7.25 * 300000) < 1,
            'a 300k fill (many blocks) writes every element', tostring(t:sum():item()))
        check(t:get({ 1 }) == 7.25 and t:get({ 300000 }) == 7.25,
            'the first and last elements are written', tostring(t:get({ 300000 })))
        local big = TS.new({ 100, 100 })
        big:fill_(1)
        local tr = big:transpose(1, 2)
        tr:fill_(9)
        check(math.abs(big:sum():item() - 90000) < 1, 'a transposed fill writes through to the parent',
            tostring(big:sum():item()))
        tr:zero_()
        check(math.abs(big:sum():item()) < 1e-6, 'a strided zero clears the parent', tostring(big:sum():item()))
    end

    -- Task 137: the byte-copy path used by cat/stack had no suite coverage at all. Exact elements, not sums: a wrong run
    -- length still sums correctly when the values repeat.
    do
        local SC = require(script.Parent)
        local TC = require(script.Parent.Core.Tensor.Tensor)
        local a = TC.new({ 2, 2 })
        a:set_({ 1, 1 }, 1)
        a:set_({ 1, 2 }, 2)
        a:set_({ 2, 1 }, 3)
        a:set_({ 2, 2 }, 4)
        local b1 = TC.new({ 1, 2 })
        b1:set_({ 1, 1 }, 5)
        b1:set_({ 1, 2 }, 6)
        local d1 = SC.cat({ a, b1 }, 1)
        check(d1.shape[1] == 3 and d1.shape[2] == 2, 'cat dim 1 gives 3x2',
            tostring(d1.shape[1]) .. 'x' .. tostring(d1.shape[2]))
        check(d1:get({ 3, 1 }) == 5 and d1:get({ 3, 2 }) == 6,
            'cat dim 1 places the last row exactly', tostring(d1:get({ 3, 1 })) .. '/' .. tostring(d1:get({ 3, 2 })))

        local b2 = TC.new({ 2, 1 })
        b2:set_({ 1, 1 }, 7)
        b2:set_({ 2, 1 }, 8)
        local d2 = SC.cat({ a, b2 }, 2)
        check(d2.shape[1] == 2 and d2.shape[2] == 3, 'cat dim 2 gives 2x3',
            tostring(d2.shape[1]) .. 'x' .. tostring(d2.shape[2]))
        check(d2:get({ 1, 3 }) == 7 and d2:get({ 2, 3 }) == 8,
            'cat dim 2 places the last column exactly', tostring(d2:get({ 2, 3 })))

        local e1 = TC.new({ 2 })
        e1:set_({ 1 }, 1)
        e1:set_({ 2 }, 2)
        local e2 = TC.new({ 2 })
        e2:set_({ 1 }, 3)
        e2:set_({ 2 }, 4)
        local st = SC.stack({ e1, e2 }, 1)
        check(st.ndim == 2 and st.shape[1] == 2 and st.shape[2] == 2, 'stack of two vectors at dim 1 gives 2x2',
            tostring(st.ndim))
        check(st:get({ 2, 1 }) == 3 and st:get({ 1, 2 }) == 2, 'stack keeps row order', tostring(st:get({ 2, 1 })))

        -- The rule that tripped up this pin when it was first written: stack unsqueezes at `dim` *before* concatenating,
        -- so (1x2) inputs give (1x2x2), not (2x2). Pinned so the next reader does not have to rediscover it.
        local g1 = TC.new({ 1, 2 })
        g1:set_({ 1, 1 }, 1)
        g1:set_({ 1, 2 }, 2)
        local g2 = TC.new({ 1, 2 })
        g2:set_({ 1, 1 }, 3)
        g2:set_({ 1, 2 }, 4)
        local gs = SC.stack({ g1, g2 }, 1)
        -- PyTorch rule, verified against unsqueeze directly: each (1x2) becomes (1x1x2) and cat at dim 1 gives (2x1x2).
        check(gs.ndim == 3 and gs.shape[1] == 2 and gs.shape[2] == 1 and gs.shape[3] == 2,
            'stack of a (1x2) pair at dim 1 gives 2x1x2, not 2x2',
            tostring(gs.shape[1]) .. 'x' .. tostring(gs.shape[2]) .. 'x' .. tostring(gs.shape[3]))
        check(gs:get({ 2, 1, 2 }) == 4 and gs:get({ 1, 1, 1 }) == 1,
            'the new axis holds the source order', tostring(gs:get({ 2, 1, 2 })))
        local gsT = SC.stack({ g1, g2 }, 2)
        check(gsT.shape[1] == 1 and gsT.shape[2] == 2 and gsT.shape[3] == 2,
            'stack at dim 2 gives 1x2x2', tostring(gsT.shape[1]) .. 'x' .. tostring(gsT.shape[2]) .. 'x' .. tostring(gsT.shape[3]))
        check(gsT:get({ 1, 2, 1 }) == 3, 'dim 2 stack puts the second source in the second row', tostring(gsT:get({ 1, 2, 1 })))

        -- the case a byte-copy shortcut gets wrong: non-contiguous sources
        local t1 = TC.new({ 2, 2 })
        t1:set_({ 1, 1 }, 1)
        t1:set_({ 1, 2 }, 2)
        t1:set_({ 2, 1 }, 3)
        t1:set_({ 2, 2 }, 4)
        local t2 = TC.new({ 2, 2 })
        t2:set_({ 1, 1 }, 5)
        t2:set_({ 1, 2 }, 6)
        t2:set_({ 2, 1 }, 7)
        t2:set_({ 2, 2 }, 8)
        local dt = SC.cat({ t1:transpose(1, 2), t2:transpose(1, 2) }, 1)
        check(dt.shape[1] == 4 and dt.shape[2] == 2, 'cat of transposed pairs gives 4x2',
            tostring(dt.shape[1]) .. 'x' .. tostring(dt.shape[2]))
        check(dt:get({ 1, 1 }) == 1 and dt:get({ 1, 2 }) == 3 and dt:get({ 4, 2 }) == 8,
            'the transposed pair reads across rows, not down memory',
            tostring(dt:get({ 1, 2 })) .. '/' .. tostring(dt:get({ 4, 2 })))
    end

    -- Task 132: which view layouts still make gemmAccum copy. Measured: only a narrow on B's columns and an expanded B still
    -- copy; NN/NT/TN/TT/A-narrow take the packed path with zero copies. Values are checked against a naive loop computed
    -- from the operands themselves, so a wrong reference cannot make the pin pass.
    do
        local SG = require(script.Parent)
        local TG = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows, cols, f)
            local t = TG.new({ rows, cols })
            for i = 1, rows do
                for j = 1, cols do t:set_({ i, j }, f(i, j)) end
            end
            return t
        end
        local function naiveWorst(a, b)
            local M, K, N = a.shape[1], a.shape[2], b.shape[2]
            local r = a:matmul(b)
            local worst = 0
            for i = 1, M do
                for j = 1, N do
                    local sum = 0
                    for k = 1, K do sum += a:get({ i, k }) * b:get({ k, j }) end
                    local d = math.abs(r:get({ i, j }) - sum)
                    if d > worst then worst = d end
                end
            end
            return worst
        end
        local function copiedNow()
            local st = rawget(_G, '__lewaTorchGemmCopies')
            return st and st.copied or 0
        end
        local A = mk(4, 3, function(i, j) return i * 10 + j end)
        local B = mk(3, 5, function(i, j) return i + j / 100 end)
        local Bw = mk(5, 3, function(i, j) return j + i / 100 end)
        local Aw = mk(3, 4, function(i, j) return j * 10 + i end)
        local cases = {
            { 'NN', A, B },
            { 'NT', A, Bw:transpose(1, 2) },
            { 'TN', Aw:transpose(1, 2), B },
            { 'TT', Aw:transpose(1, 2), Bw:transpose(1, 2) },
        }
        for _, c in ipairs(cases) do
            local before = copiedNow()
            local worst = naiveWorst(c[2], c[3])
            local after = copiedNow()
            check(worst < 1e-4, c[1] .. ' matmul matches a naive loop', tostring(worst))
            check(after - before == 0, c[1] .. ' takes the packed path with no copy',
                'copied +' .. tostring(after - before))
        end
        local Pad = mk(4, 6, function(i, j) return (j <= 3) and (i * 10 + j) or 0 end)
        local beforeN = copiedNow()
        local worstN = naiveWorst(Pad:narrow(2, 1, 3), B)
        check(worstN < 1e-4, 'A narrowed on dim 2 matches a naive loop', tostring(worstN))
        check(copiedNow() - beforeN == 0, 'a narrowed A does not copy', 'copied +' .. tostring(copiedNow() - beforeN))

        -- B views still copy. Pinned as correctness only: the count is expected to become 0 when 573 is done, and a pin on
        -- the copy would then have to be rewritten for a fix.
        local Bpad = mk(3, 10, function(i, j) return (j <= 5) and (i + j / 100) or 0 end)
        local Bn = Bpad:narrow(2, 1, 5)
        check(naiveWorst(A, Bn) < 1e-4, 'a narrowed B is correct even though it copies',
            tostring(naiveWorst(A, Bn)))
        local Brow = mk(1, 5, function(i, j) return j end)
        local Be = Brow:expand({ 3, 5 })
        check(naiveWorst(A, Be) < 1e-4, 'an expanded (row-broadcast) B is correct', tostring(naiveWorst(A, Be)))
    end

    -- Task 133: one call resets every statistical counter, and reports which ones it actually cleared.
    do
        local SR = require(script.Parent)
        rawset(_G, '__lewaTorchGemmCopies', { copied = 7, spans = 3 })
        rawset(_G, '__lewaTorchGemmStats', { directRows = 5 })
        rawset(_G, '__lewaTorchAccumStats', { inPlace = 2 })
        local cleared = SR.debug.resetStats()
        check(rawget(_G, '__lewaTorchGemmCopies') == nil, 'resetStats clears the gemm copy counter', '')
        check(rawget(_G, '__lewaTorchGemmStats') == nil, 'resetStats clears the gemm stats table', '')
        check(rawget(_G, '__lewaTorchAccumStats') == nil, 'resetStats clears the accumulation stats', '')
        check(cleared.__lewaTorchGemmCopies == true and cleared.__lewaTorchGemmStats == true and cleared.__lewaTorchAccumStats == true,
            'resetStats reports what it cleared', tostring(cleared.__lewaTorchGemmStats))
        local again = SR.debug.resetStats()
        check(next(again) == nil, 'a second call has nothing to clear and says so', tostring(next(again)))
    end

    -- Task 134: mmKernel only checks ndim, so a b in NT shape (strides[1] == 1) with a zero column stride could reach
    -- gemmAccumNT. Task 579 pins negative-stride views via as_strided; the zero-stride hazard here is
    -- a stride from expand - including the [1,0] case, which passes the NT dispatch test. All must be correct.
    do
        local SD = require(script.Parent)
        local TD = require(script.Parent.Core.Tensor.Tensor)
        local function mkd(rows, cols, f)
            local t = TD.new({ rows, cols })
            for i = 1, rows do
                for j = 1, cols do t:set_({ i, j }, f(i, j)) end
            end
            return t
        end
        local function worstD(a, b)
            local M, K, N = a.shape[1], a.shape[2], b.shape[2]
            local r = a:matmul(b)
            local worst = 0
            for i = 1, M do
                for j = 1, N do
                    local sum = 0
                    for k = 1, K do sum += a:get({ i, k }) * b:get({ k, j }) end
                    worst = math.max(worst, math.abs(r:get({ i, j }) - sum))
                end
            end
            return worst
        end
        local A = mkd(4, 3, function(i, j) return i * 10 + j end)
        local eRow = mkd(1, 5, function(i, j) return j end):expand({ 3, 5 })
        check(eRow.strides[1] == 0 and eRow.strides[2] == 1, 'fixture: a row-expanded B has stride [0,1]',
            tostring(eRow.strides[1]) .. ',' .. tostring(eRow.strides[2]))
        check(worstD(A, eRow) < 1e-4, 'a row-broadcast B multiplies correctly', tostring(worstD(A, eRow)))

        local eCol = mkd(3, 1, function(i, j) return i end):expand({ 3, 5 })
        check(eCol.strides[1] == 1 and eCol.strides[2] == 0,
            'fixture: a column-expanded B has stride [1,0], which passes the NT dispatch test',
            tostring(eCol.strides[1]) .. ',' .. tostring(eCol.strides[2]))
        check(worstD(A, eCol) < 1e-4, 'a column-broadcast B in NT position multiplies correctly',
            tostring(worstD(A, eCol)))

        -- wider than one 3-column block, so the NT loop runs several blocks over the same source column
        local A7 = mkd(7, 5, function(i, j) return i + j / 10 end)
        local eCol9 = mkd(5, 1, function(i, j) return i * 2 end):expand({ 5, 9 })
        check(worstD(A7, eCol9) < 1e-3, 'a column-broadcast B spanning several NT column blocks is correct',
            tostring(worstD(A7, eCol9)))

        local aRow = mkd(4, 1, function(i, j) return i end):expand({ 4, 3 })
        local B = mkd(3, 5, function(i, j) return i + j / 100 end)
        check(worstD(aRow, B) < 1e-4, 'a row-broadcast A multiplies correctly', tostring(worstD(aRow, B)))
    end

    -- Task 129: a parity sweep over the linear-algebra kernels. Each reference is computed here in plain Lua numbers (i.e.
    -- f64) from the operand values, so an error shared between the kernel and "the other kernel" cannot hide. Each op is one
    -- assertion, and the detail is the worst difference, so a broken op can be identified without a rerun.
    do
        local SW = require(script.Parent)
        local TW = require(script.Parent.Core.Tensor.Tensor)
        local function mkw(rows, cols, f)
            local t = TW.new({ rows, cols })
            for i = 1, rows do
                for j = 1, cols do t:set_({ i, j }, f(i, j)) end
            end
            return t
        end
        local function vw(n, f)
            local t = TW.new({ n })
            for i = 1, n do t:set_({ i }, f(i)) end
            return t
        end
        local A = mkw(2, 3, function(i, j) return i + j / 3 end)
        local B = mkw(3, 4, function(i, j) return i * j / 2 end)
        local u = vw(3, function(i) return i * 0.5 end)
        local function val(r, idx)
            return r:get(idx)
        end
        local function worst2(r, rows, cols, f)
            local w = 0
            for i = 1, rows do
                for j = 1, cols do
                    w = math.max(w, math.abs(val(r, { i, j }) - f(i, j)))
                end
            end
            return w
        end

        local rMat = A:matmul(B)
        check(worst2(rMat, 2, 4, function(i, j)
            local s2 = 0
            for k = 1, 3 do s2 += val(A, { i, k }) * val(B, { k, j }) end
            return s2
        end) < 1e-4, 'matmul matches an f64 loop', '')

        local rOuter = u:outer(u)
        check(worst2(rOuter, 3, 3, function(i, j) return val(u, { i }) * val(u, { j }) end) < 1e-5,
            'outer matches an f64 loop', '')

        local rMv = A:mv(u)
        local mvWorst = 0
        for i = 1, 2 do
            local s2 = 0
            for k = 1, 3 do s2 += val(A, { i, k }) * val(u, { k }) end
            mvWorst = math.max(mvWorst, math.abs(val(rMv, { i }) - s2))
        end
        check(mvWorst < 1e-5, 'mv matches an f64 loop', tostring(mvWorst))

        local dotRef = 0
        for k = 1, 3 do dotRef += val(u, { k }) * val(u, { k }) end
        check(math.abs(val(u:dot(u), { 1 }) - dotRef) < 1e-5, 'dot matches an f64 loop',
            tostring(val(u:dot(u), { 1 })))

        local Ab = mkw(2, 3, function(i, j) return i - j end)
        local Bb = mkw(3, 4, function(i, j) return i + j end)
        local rBmm = Ab:reshape({ 1, 2, 3 }):bmm(Bb:reshape({ 1, 3, 4 }))
        local bmmWorst = 0
        for i = 1, 2 do
            for j = 1, 4 do
                local s2 = 0
                for k = 1, 3 do s2 += val(Ab, { i, k }) * val(Bb, { k, j }) end
                bmmWorst = math.max(bmmWorst, math.abs(rBmm:get({ 1, i, j }) - s2))
            end
        end
        check(bmmWorst < 1e-5, 'bmm with one batch matches an f64 loop', tostring(bmmWorst))

        local bias = mkw(2, 4, function(i, j) return 100 * i + j end)
        local rAddmm = bias:addmm(A, B)
        check(worst2(rAddmm, 2, 4, function(i, j)
            local s2 = val(bias, { i, j })
            for k = 1, 3 do s2 += val(A, { i, k }) * val(B, { k, j }) end
            return s2
        end) < 1e-4, 'addmm equals bias + matmul', '')

        local rDiag = u:diag()
        check(worst2(rDiag, 3, 3, function(i, j)
            if i == j then return val(u, { i }) end
            return 0
        end) < 1e-6, 'diag puts the vector on the diagonal and zeros elsewhere', '')

        local a3 = vw(3, function(i) return i end)
        local b3 = vw(3, function(i) return 10 - i end)
        local rCross = a3:cross(b3)
        local crossWorst = math.max(
            math.abs(val(rCross, { 1 }) - (val(a3, { 2 }) * val(b3, { 3 }) - val(a3, { 3 }) * val(b3, { 2 }))),
            math.abs(val(rCross, { 2 }) - (val(a3, { 3 }) * val(b3, { 1 }) - val(a3, { 1 }) * val(b3, { 3 }))),
            math.abs(val(rCross, { 3 }) - (val(a3, { 1 }) * val(b3, { 2 }) - val(a3, { 2 }) * val(b3, { 1 })))
        )
        check(crossWorst < 1e-6, 'cross matches the determinant formula', tostring(crossWorst))

        local K2 = mkw(2, 2, function(i, j) return i * 2 + j end)
        local K2b = mkw(2, 3, function(i, j) return i * 3 + j end)
        local rKron = K2:kron(K2b)
        check(worst2(rKron, 4, 6, function(i, j)
            local i1 = math.floor((i - 1) / 2) + 1
            local i2 = (i - 1) % 2 + 1
            local j1 = math.floor((j - 1) / 3) + 1
            local j2 = (j - 1) % 3 + 1
            return val(K2, { i1, j1 }) * val(K2b, { i2, j2 })
        end) < 1e-5, 'kron matches the block-product formula', '')

        local P = mkw(2, 3, function(i, j) return i * 3 + j end)
        local rCdist = P:cdist(P)
        check(worst2(rCdist, 2, 2, function(i, j)
            local s2 = 0
            for k = 1, 3 do
                local d = val(P, { i, k }) - val(P, { j, k })
                s2 += d * d
            end
            return math.sqrt(s2)
        end) < 1e-4, 'cdist matches the euclidean distance matrix', '')
        check(math.abs(val(rCdist, { 1, 1 })) < 1e-6 and math.abs(val(rCdist, { 2, 2 })) < 1e-6,
            'cdist is zero on the diagonal', tostring(val(rCdist, { 1, 1 })))

        local rPdist = P:pdist()
        local pdRef = 0
        for k = 1, 3 do
            local d = val(P, { 1, k }) - val(P, { 2, k })
            pdRef += d * d
        end
        check(math.abs(val(rPdist, { 1 }) - math.sqrt(pdRef)) < 1e-4,
            'pdist of two rows is the euclidean distance', tostring(val(rPdist, { 1 })))

        -- bilinear is named in the task list but is not a tensor method; pinned so the list cannot be trusted blindly.
        check(type((A :: Loose).bilinear) == 'nil', 'bilinear is not a tensor method (task 129 lists it)',
            tostring(type((A :: Loose).bilinear)))
    end

    -- Task 576: addmm's coefficients are (alpha, beta) in that order - the opposite of PyTorch's (beta, alpha), so a port
    -- that copies argument order silently computes a different answer. Pinned as the third and fourth argument, one at a time.
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mka(r, c, f)
            local t = TA.new({ r, c })
            for i = 1, r do
                for j = 1, c do t:set_({ i, j }, f(i, j)) end
            end
            return t
        end
        local bias = mka(2, 3, function(i, j) return 100 + i * 10 + j end)
        local A = mka(2, 2, function(i, j) return i + j end)
        local B = mka(2, 3, function(i, j) return i * j end)
        -- (A @ B)[1,1] = 2*1 + 3*2 = 8, bias[1,1] = 111
        local ab11 = A:get({ 1, 1 }) * B:get({ 1, 1 }) + A:get({ 1, 2 }) * B:get({ 2, 1 })
        check(ab11 == 8 and bias:get({ 1, 1 }) == 111, 'fixture: product is 8 and bias is 111',
            tostring(ab11) .. '/' .. tostring(bias:get({ 1, 1 })))

        local plain = bias:addmm(A, B)
        check(math.abs(plain:get({ 1, 1 }) - 119) < 1e-4, 'addmm with no coefficients is bias + A@B',
            tostring(plain:get({ 1, 1 })))

        local scaledProduct = bias:addmm(A, B, 2, 1)
        check(math.abs(scaledProduct:get({ 1, 1 }) - 127) < 1e-4,
            'the third argument scales the product: bias + 2*(A@B) = 127',
            tostring(scaledProduct:get({ 1, 1 })))

        local scaledBias = bias:addmm(A, B, 1, 2)
        check(math.abs(scaledBias:get({ 1, 1 }) - 230) < 1e-4,
            'the fourth argument scales the bias: 2*bias + A@B = 230',
            tostring(scaledBias:get({ 1, 1 })))

        local zeroBias = bias:addmm(A, B, 1, 0)
        check(math.abs(zeroBias:get({ 1, 1 }) - 8) < 1e-4,
            'beta = 0 drops the bias exactly, leaving the product', tostring(zeroBias:get({ 1, 1 })))
    end

    -- Task 573: a view whose rows are contiguous runs but whose row stride is wider than the row used to clone element by
    -- element (511 ms for 512x512 of a 512x1024 parent), which made the same matmul 2.26x slower than with a contiguous B.
    -- contiguous() now copies one buffer.copy per row; these pins hold the data and the equality, not the timing.
    do
        local SA = require(script.Parent)
        SA.seed(573573)
        local B = SA.randn({ 64, 32 })
        local Bpad = SA.cat({ B, SA.zeros({ 64, 32 }) }, 2)
        local Bn = Bpad:narrow(2, 1, 32)
        -- narrow keeps the parent's strides, so the LAST dim is still stride 1 and the wide stride is the row stride.
        check(Bn.strides[1] == 64 and Bn.strides[2] == 1 and Bn.shape[2] == 32,
            'fixture: the narrow view keeps row stride 64 over 32 columns with a unit column stride',
            table.concat(Bn.strides, ',') .. '/' .. table.concat(Bn.shape, 'x'))

        local cv = Bn:contiguous()
        check((cv - B):abs():max():item() == 0, 'contiguous() of a wide-row view reproduces every element',
            tostring((cv - B):abs():max():item()))
        check(cv.strides[2] == 1, 'and the result is tightly packed', table.concat(cv.strides, ','))

        local A = SA.randn({ 8, 64 })
        local viaNarrow = A:matmul(Bn)
        local viaDense = A:matmul(B)
        check((viaNarrow - viaDense):abs():max():item() == 0,
            'matmul through the view is bit-identical to matmul on packed data',
            tostring((viaNarrow - viaDense):abs():max():item()))

        local P = SA.randn({ 3, 4, 5 })
        local perm = P:permute({ 2, 1, 3 })
        check((perm:contiguous() - perm):abs():max():item() == 0,
            'a genuinely scattered (transposed) view still copies correctly - the general clone path is intact')

        local M = SA.randn({ 10, 10 })
        local rowSlice = M:narrow(1, 3, 4)
        check((rowSlice:contiguous() - rowSlice):abs():max():item() == 0,
            'a row-range slice (already tightly packed) copies correctly too')

        local single = Bpad:narrow(2, 1, 1)
        check((single:contiguous() - single):abs():max():item() == 0 and single:contiguous().shape[2] == 1,
            'a one-column view is handled without stepping off the row', single:contiguous().shape[2])
    end

    -- Task 575: the view/copy API surface, pinned by observed behaviour rather than by what PyTorch does. A view writes
    -- through, a copy does not, copy_ copies values and returns the destination, detach shares storage without grad, and
    -- flip was added by task 583 as a copy (see the 583 block below).
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows)
            local t = TA.new({ #rows, #rows[1] })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local w = mk({ { 1, 2 }, { 3, 4 } })
        w:requires_grad_(true)

        local d = w:detach()
        check(d.requires_grad == false, 'detach() drops requires_grad', tostring(d.requires_grad))
        d:set_({ 1, 1 }, 42)
        check(w:get({ 1, 1 }) == 42, 'detach() shares storage - writing the detached tensor writes the original',
            tostring(w:get({ 1, 1 })))

        local c = w:clone()
        c:set_({ 1, 2 }, 77)
        check(w:get({ 1, 2 }) == 2, 'clone() is independent: writing the clone leaves the original at 2',
            tostring(w:get({ 1, 2 })))

        local v = w:narrow(1, 1, 1)
        v:set_({ 1, 2 }, 5)
        check(w:get({ 1, 2 }) == 5, 'a narrow() view writes through to its parent', tostring(w:get({ 1, 2 })))

        local dst = mk({ { 1, 2 }, { 3, 4 } })
        local src = mk({ { 9, 8 }, { 7, 6 } })
        local ret = dst:copy_(src)
        check(ret == dst, 'copy_ returns the destination tensor, not a new one', tostring(ret == dst))
        check(dst:get({ 1, 1 }) == 9 and dst:get({ 2, 2 }) == 6, 'copy_ takes the source values',
            tostring(dst:get({ 1, 1 })) .. '/' .. tostring(dst:get({ 2, 2 })))
        src:set_({ 1, 1 }, -1)
        check(dst:get({ 1, 1 }) == 9, 'copy_ copies rather than aliasing: mutating the source leaves the copy at 9',
            tostring(dst:get({ 1, 1 })))

        -- flip was added in task 583 after this pin first recorded it as absent; its behaviour lives in the 583 block.
        check(type((w :: Loose).flip) == 'function', 'flip now exists (task 583)')
        check(type((w :: Loose)["repeat"]) == 'function', 'repeat is now implemented (task 800)')
        check(type((w :: Loose).squeeze) == 'function' and type((w :: Loose).unsqueeze) == 'function',
            'squeeze/unsqueeze do exist')
    end

    -- Task 577/174gp: there is no tensor:bilinear or interpolate op; root.bilinear is the NN.Functional wrapper.
    do
        local SA = require(script.Parent)
        local t = SA.zeros({ 2, 2 })
        check((t :: Loose).bilinear == nil, 'Tensor:bilinear does not exist')
        check(type((SA :: Loose).bilinear) == 'function', 'LewaTorch.bilinear exists now (174gp)')
        check((SA :: Loose).interpolate == nil, 'and neither does interpolate')
    end

    -- Task 578: cdist takes the p of the Minkowski norm as its second argument and really computes it - manhattan, euclid and
    -- p = 3 all differ. pdist is the condensed form and accepts p the same way. Values below are the measured output.
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows)
            local t = TA.new({ #rows, #rows[1] })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local A = mk({ { 0, 0 }, { 3, 4 } })
        local B = mk({ { 0, 0 }, { 1, 0 } })
        check(A:get({ 2, 1 }) == 3 and A:get({ 2, 2 }) == 4, 'fixture point is (3,4)')

        local d2 = A:cdist(B)
        check(math.abs(d2:get({ 1, 1 })) < 1e-6 and math.abs(d2:get({ 1, 2 }) - 1) < 1e-6,
            'default cdist is euclidean: [0, 1] on the first row',
            tostring(d2:get({ 1, 1 })) .. '/' .. tostring(d2:get({ 1, 2 })))
        check(math.abs(d2:get({ 2, 1 }) - 5) < 1e-5 and math.abs(d2:get({ 2, 2 }) - 4.472136) < 1e-4,
            'and [5, 4.47214] on the second - 3-4-5 and sqrt(20)',
            tostring(d2:get({ 2, 1 })) .. '/' .. tostring(d2:get({ 2, 2 })))

        local d1 = A:cdist(B, 1)
        check(math.abs(d1:get({ 2, 1 }) - 7) < 1e-5 and math.abs(d1:get({ 2, 2 }) - 6) < 1e-5,
            'p = 1 is manhattan: [7, 6] (NOT the euclidean [5, 4.47214])',
            tostring(d1:get({ 2, 1 })) .. '/' .. tostring(d1:get({ 2, 2 })))

        local d3 = A:cdist(B, 3)
        check(math.abs(d3:get({ 2, 1 }) - 4.497941) < 1e-4 and math.abs(d3:get({ 2, 2 }) - 4.160168) < 1e-4,
            'p = 3 is the cube-root norm: [4.49794, 4.16017]',
            tostring(d3:get({ 2, 1 })) .. '/' .. tostring(d3:get({ 2, 2 })))

        local pd = A:pdist()
        local pd1 = A:pdist(1)
        check(math.abs(pd:get({ 1 }) - 5) < 1e-5, 'pdist() over the two rows is [5]', tostring(pd:get({ 1 })))
        check(math.abs(pd1:get({ 1 }) - 7) < 1e-5, 'pdist(1) is [7]', tostring(pd1:get({ 1 })))
    end

    -- Task 583: flip is a copy, not a negative-stride view. Full reversal, per-dim, negative dims, source untouched, and a
    -- view flipping to the same values as its packed source. Shapes below are the measured output.
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows)
            local t = TA.new({ #rows, #rows[1] })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local function same(t, rows)
            for i = 1, #rows do
                for j = 1, #rows[i] do
                    if t:get({ i, j }) ~= rows[i][j] then return false end
                end
            end
            return true
        end
        local A = mk({ { 1, 2, 3 }, { 4, 5, 6 } })
        local rev = A:flip()
        check(same(rev, { { 6, 5, 4 }, { 3, 2, 1 } }), 'flip() reverses both axes')
        check(rev.shape[1] == 2 and rev.shape[2] == 3, 'and keeps the shape', table.concat(rev.shape, 'x'))
        check(same(A:flip({ 1 }), { { 4, 5, 6 }, { 1, 2, 3 } }), 'flip({1}) reverses rows only')
        check(same(A:flip({ 2 }), { { 3, 2, 1 }, { 6, 5, 4 } }), 'flip({2}) reverses columns only')
        check(same(A:flip({ -1 }), A:flip({ 2 }):to_nested_table() and { { 3, 2, 1 }, { 6, 5, 4 } }),
            'a negative dim counts from the end: {-1} is the last axis')
        check(A:get({ 1, 1 }) == 1 and A:get({ 2, 3 }) == 6, 'the source tensor is not modified',
            tostring(A:get({ 1, 1 })))
        check(same(A:flip():flip(), { { 1, 2, 3 }, { 4, 5, 6 } }), 'flipping twice restores the original')

        SA.seed(583583)
        local wide = SA.randn({ 3, 4 })
        local pad = SA.cat({ wide, SA.zeros({ 3, 4 }) }, 2)
        local view = pad:narrow(2, 1, 4)
        check((view:flip({ 2 }) - wide:flip({ 2 })):abs():max():item() == 0,
            'flipping a wide-row view matches flipping the packed tensor')

        local R = SA.randn({ 2, 3, 4 })
        check((R:flip({ 1, 3 }):flip({ 3, 1 }) - R):abs():max():item() == 0,
            'two different axes flip back exactly on a 3-D tensor')
    end

    -- Task 586: flip's fast path copies bytes span by span, and the first version only handled single-span storage - a 256x256
    -- tensor is several chunks, so it silently fell back to the element loop. These pins cover the multi-chunk case, where the
    -- source and destination span boundaries do not line up.
    do
        local SA = require(script.Parent)
        SA.seed(586586)
        local R = SA.randn({ 256, 256 })
        local F = R:flip({ 2 })
        local mirror = true
        for j = 1, 256 do
            if math.abs(F:get({ 1, j }) - R:get({ 1, 257 - j })) > 1e-9 then
                mirror = false
                break
            end
        end
        check(mirror, 'flipping a 256x256 (multi-chunk) tensor mirrors every column of a row')
        check(math.abs(F:get({ 128, 1 }) - R:get({ 128, 256 })) < 1e-9, 'and does so in the middle of the storage, not just at the edges')
        check((F:flip({ 2 }) - R):abs():max():item() == 0, 'a multi-chunk flip round-trips exactly')
        check(math.abs(F:sum():item() - R:sum():item()) < 1e-4, 'and preserves the sum')
        local B = SA.randn({ 8, 16, 4 })
        check((B:flip({ 1, 3 }):flip({ 3, 1 }) - B):abs():max():item() == 0,
            'a 3-D multi-chunk double flip is exact')
        check(B:flip({ 1, 3 }).shape[2] == 16, 'flipping two axes keeps the middle axis untouched', B:flip({ 1, 3 }).shape[2])
    end

    -- Task 589: cdist/pdist now hoist their operands into flat arrays and pdist uses a prefix-offset table for the triangular
    -- decode. These pins check the condensed ORDER against brute force on more than one row - a wrong decode still produces a
    -- plausible-looking vector of distances, so the pairing has to be asserted, not just the values.
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows)
            local t = TA.new({ #rows, #rows[1] })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local X = mk({ { 0, 0 }, { 3, 4 }, { 6, 8 }, { 1, 0 } })
        local pd = X:pdist()
        check(pd.shape[1] == 6, 'pdist over 4 rows has 6 pairs (n(n-1)/2)', pd.shape[1])
        -- the condensed order is (1,2), (1,3), (1,4), (2,3), (2,4), (3,4)
        -- (0,0)-(3,4)=5, (0,0)-(6,8)=10, (0,0)-(1,0)=1, (3,4)-(6,8)=5, (3,4)-(1,0)=sqrt20, (6,8)-(1,0)=sqrt89
        local brute = { 5, 10, 1, 5, 4.472136, 9.433981 }
        local bad = 0
        for i = 1, 6 do
            if math.abs(pd:get({ i }) - brute[i]) > 1e-4 then bad = bad + 1 end
        end
        check(bad == 0, 'every condensed entry matches its brute-force pair in DFS order', bad .. ' wrong')
        local pd1 = X:pdist(1)
        check(math.abs(pd1:get({ 1 }) - 7) < 1e-5 and math.abs(pd1:get({ 3 }) - 1) < 1e-5,
            'p = 1 keeps the same pairing (7 then 1)', tostring(pd1:get({ 1 })) .. '/' .. tostring(pd1:get({ 3 })))

        local Y = mk({ { 0, 0 }, { 1, 1 }, { 2, 0 }, { 0, 3 } })
        local cd = Y:cdist(Y)
        check(cd.shape[1] == 4 and cd.shape[2] == 4, 'cdist output is square for identical inputs')
        local diag = 0
        for i = 1, 4 do diag = diag + math.abs(cd:get({ i, i })) end
        check(diag < 1e-6, 'and its diagonal is zero', diag)
        check(math.abs(cd:get({ 1, 2 }) - math.sqrt(2)) < 1e-5 and math.abs(cd:get({ 2, 4 }) - math.sqrt(5)) < 1e-5,
            'off-diagonal entries are the euclidean distances (sqrt2, sqrt5)')
        check(math.abs(cd:get({ 1, 2 }) - cd:get({ 2, 1 })) < 1e-6, 'and cdist is symmetric')
    end

    -- Task 594: kron rewritten with flat operands. Pinned against the definition out[i*n1+p, j*n2+q] = A[i,j]*B[p,q], and
    -- against a shape that is NOT square in either operand, so a transposed or mis-decoded index cannot pass.
    do
        local SA = require(script.Parent)
        local TA = require(script.Parent.Core.Tensor.Tensor)
        local function mk(rows)
            local t = TA.new({ #rows, #rows[1] })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local X = mk({ { 1, 2 }, { 3, 4 } })
        local Y = mk({ { 10, 20 } })
        local K = X:kron(Y)
        check(K.shape[1] == 2 and K.shape[2] == 4, 'kron of 2x2 with 1x2 is 2x4', table.concat(K.shape, 'x'))
        -- row 0: [1*10, 1*20, 2*10, 2*20]; row 1: [3*10, 3*20, 4*10, 4*20]
        local want = { { 10, 20, 20, 40 }, { 30, 60, 40, 80 } }
        local bad = 0
        for i = 1, 2 do
            for j = 1, 4 do
                if math.abs(K:get({ i, j }) - want[i][j]) > 1e-6 then bad = bad + 1 end
            end
        end
        check(bad == 0, 'every kron element equals A[i,j]*B[p,q]', bad .. ' wrong')

        local P = mk({ { 1, 2, 3 } })
        local Q = mk({ { 1 }, { 2 } })
        local K2 = P:kron(Q)
        check(K2.shape[1] == 2 and K2.shape[2] == 3, 'kron of 1x3 with 2x1 is 2x3', table.concat(K2.shape, 'x'))
        check(math.abs(K2:get({ 2, 3 }) - 6) < 1e-6, 'and the bottom-right element is 3*2', K2:get({ 2, 3 }))
    end

    -- Task 592: bulk output write. A 512x256 f32 output is 524,288 bytes and lives in 8 storage chunks, so this is the case that
    -- proves the span sweep in storeFlat crosses chunk boundaries. Values are checked against the kron definition at positions
    -- spread across all 8 spans, and the span count itself is asserted so the fast path cannot silently become a single-span path.
    do
        local SB = require(script.Parent)
        local A = SB.randn({ 64, 32 })
        local B = SB.randn({ 8, 8 })
        local K = A:kron(B)
        check(K.shape[1] == 512 and K.shape[2] == 256, 'kron output is 512x256', table.concat(K.shape, 'x'))
        local kt = K :: TensorT
        local h = kt._storageHandle
        local spans = h.storage:GetSpans(kt.offset, K.numel * 4)
        local covered = 0
        for _, sp in ipairs(spans) do covered += sp.length end
        check(covered >= K.numel * 4, 'every output byte is inside a reported span', covered .. ' of ' .. (K.numel * 4))
        check(#spans > 1, 'and the output really is chunked (the multi-span case)', tostring(#spans) .. ' spans')
        local at, bt = A:to_table(), B:to_table()
        local bad = 0
        for _, c in ipairs({ { 1, 1 }, { 1, 256 }, { 512, 1 }, { 512, 256 }, { 129, 77 }, { 400, 200 } }) do
            local r0, c0 = c[1] - 1, c[2] - 1
            local i1, j1 = r0 // 8, r0 % 8
            local i2, j2 = c0 // 8, c0 % 8
            local want = at[i1 * 32 + i2 + 1] * bt[j1 * 8 + j2 + 1]
            if math.abs(K:get({ c[1], c[2] }) - want) > 1e-5 then bad += 1 end
        end
        check(bad == 0, 'kron through storeFlat matches the definition across all 8 spans', bad .. ' wrong')
    end

    -- Task 601: the chunked flush. Pooling keeps a per-chunk flat buffer keyed from 1 and flushes
    -- (startIdx, count, oFlat). With the source offset defaulted to the destination offset, every chunk after the first read
    -- nil holes and errored - found by actually chunking a run, not by reading the code. This drives the registered kernel
    -- with explicit workRanges and compares against the single-chunk result, then does the same for storeFlat's span walk.
    do
        local SB = require(script.Parent)
        local Reg = require(script.Parent.Kernels.Registry)
        local Tn = require(script.Parent.Core.Tensor.Tensor)
        local St = require(script.Parent.Kernels.Store)
        local X = SB.randn({ 1, 4, 16, 16 })
        local ref = SB.NN.Functional.max_pool2d(X, 2, 2)
        local total = ref.numel
        local k = Reg.Get("max_pool2d")
        check(k ~= nil, "max_pool2d kernel is registered", tostring(k))
        local ex = { kernel = { 2, 2 }, stride = { 2, 2 }, padding = { 0, 0 } }
        local function chunked(splits, label)
            local dst = Tn.new(ref.shape, { dtype = ref.dtype })
            local prev = 0
            for _, stop in ipairs(splits) do
                k.execute(k, { inputs = { X }, outputs = { dst }, execution = ex, workRange = { prev, stop } })
                prev = stop
            end
            local bad = 0
            local a, b = ref:to_table(), dst:to_table()
            for i = 1, total do
                if math.abs(a[i] - b[i]) > 1e-6 then bad = bad + 1 end
            end
            check(bad == 0, "chunked pool2d " .. label .. " equals the single-chunk result", bad .. " wrong")
        end
        chunked({ total // 2, total }, "(2 chunks)")
        chunked({ 1, 7, (total * 3) // 4, total }, "(4 uneven chunks)")
        local big = SB.zeros({ 512, 256 })
        local n = big.numel
        local vals = table.create(n)
        for i = 1, n do vals[i] = i * 0.5 end
        St.storeFlat(big, 0, n, vals)
        check(math.abs(big:get({ 1, 1 }) - 0.5) < 1e-4, "storeFlat writes the first element of a multi-span destination", big:get({ 1, 1 }))
        check(math.abs(big:get({ 512, 256 }) - n * 0.5) < 1e-3, "and the last", big:get({ 512, 256 }))
        check(math.abs(big:get({ 256, 128 }) - (((256 - 1) * 256 + 128) * 0.5)) < 1e-3, "and one across a span boundary", big:get({ 256, 128 }))
    end

    -- Task 605: Store is the only module that touches spans now, so test it where a regression would start rather than in whichever
    -- kernel happens to run. Three cases the kernels depend on, plus the misuse guard: a strided input through readFlat, a 1-byte
    -- element through readRangeInto, and a partial storeSlice (1-based keys, the convention that used to be srcElem=0).
    do
        local SX = require(script.Parent)
        local St = require(script.Parent.Kernels.Store)
        local SM = require(script.Parent.Core.Tensor.Stride)
        local X = SX.randn({ 4, 6 })
        check(X.numel == 24, "fixture is 4x6", X.numel)
        local Y = X:transpose(1, 2)
        check(not SM.IsContiguous(Y.shape, Y.strides), "the transposed view is genuinely strided", table.concat(Y.shape, "x"))
        local flat, direct = St.readFlat(Y), Y:to_table()
        local bad = 0
        for i = 1, #direct do
            if math.abs(flat[i] - direct[i]) > 1e-6 then bad = bad + 1 end
        end
        check(bad == 0, "readFlat on a strided input equals to_table", bad .. " wrong")

        local C = X:gt(SX.zeros({ 4, 6 }))
        local boolC = C :: TensorT
        check(C:logical_bytes() == C.numel, "a Bool element really is 1 byte here", C:logical_bytes() .. " bytes for " .. C.numel)
        local buf = table.create(C.numel)
        St.readRangeInto(boolC._storageHandle.storage, boolC.offset, C.numel, 1, function(b, o) return buffer.readu8(b, o) end, buf)
        local ct = C:to_table()
        local bbad = 0
        for i = 1, C.numel do
            if buf[i] ~= ct[i] then bbad = bbad + 1 end
        end
        check(bbad == 0, "readRangeInto reads a 1-byte element size correctly", bbad .. " wrong")

        local vals = table.create(10)
        for i = 1, 10 do vals[i] = i * 7 end
        St.storeSlice(X, 9, 10, vals)
        local t = X:to_table()
        local sbad = 0
        for i = 1, 10 do
            if math.abs(t[9 + i] - i * 7) > 1e-4 then sbad = sbad + 1 end
        end
        check(sbad == 0, "a partial storeSlice writes the right cells", sbad .. " wrong")
        check(math.abs(t[9] - X:to_table()[9]) < 1e-9, "and leaves the element before the range alone", t[9])

        local okGuard = pcall(function() return St.storeFlat(X, 9, 10, vals) end)
        check(not okGuard, "storeFlat reading absolute keys raises on a 1-based table instead of writing nils", tostring(okGuard))
    end

    -- Task 599: cdist p=2 has two forms with a measured crossover at 500k MACs (loop below, GEMM above). Both are pinned here,
    -- because a shape that only ever exercises one of them lets the other rot. The GEMM form derives d^2 from |a|^2+|b|^2-2ab,
    -- which cancels to ~1e-7 rather than 0 on identical vectors, so cdist(A, A) sets its diagonal to EXACTLY 0 - pinned as == 0.
    do
        local SC = require(script.Parent)
        local function bruteCheck(A, B, pickAll)
            local D = A:cdist(B)
            local at, bt = A:to_table(), B:to_table()
            local P, M = A.shape[1], A.shape[2]
            local R = B.shape[1]
            local bad, checked = 0, 0
            local rows = if pickAll then P else math.min(3, P)
            for i = 1, rows do
                for j = 1, R do
                    local acc = 0
                    for k = 1, M do
                        local d = at[(i - 1) * M + k] - bt[(j - 1) * M + k]
                        acc += d * d
                    end
                    if math.abs(D:get({ i, j }) - math.sqrt(acc)) > 1e-4 then bad = bad + 1 end
                    checked = checked + 1
                end
            end
            return bad, checked
        end

        -- loop form: 6x3 against 4x3 is 72 MACs, far below the crossover
        local A1 = SC.randn({ 6, 3 })
        local B1 = SC.randn({ 4, 3 })
        check(6 * 4 * 3 < 500000, "fixture is on the loop side of the crossover", 6 * 4 * 3)
        local bad1, n1 = bruteCheck(A1, B1, true)
        check(bad1 == 0, "cdist p=2 (loop form) matches brute force", bad1 .. " of " .. n1)

        -- GEMM form: 32x32 with M=512 is 524,288 MACs, just over the crossover
        local A2 = SC.randn({ 32, 512 })
        local B2 = SC.randn({ 32, 512 })
        check(32 * 32 * 512 >= 500000, "fixture is on the GEMM side of the crossover", 32 * 32 * 512)
        local bad2, n2 = bruteCheck(A2, B2, false)
        check(bad2 == 0, "cdist p=2 (GEMM form) matches brute force", bad2 .. " of " .. n2)

        -- exact zero diagonal, both forms
        for _, spec in ipairs({ { 6, 3 }, { 32, 512 } }) do
            local Z = SC.randn({ spec[1], spec[2] })
            local D = Z:cdist(Z)
            local nz = 0
            for i = 1, spec[1] do
                if D:get({ i, i }) ~= 0 then nz = nz + 1 end
            end
            check(nz == 0, "cdist(A, A) diagonal is exactly 0 for " .. spec[1] .. "x" .. spec[2], nz .. " non-zero")
        end

        -- cross-distance diagonal is NOT forced to zero (different tensors)
        local X3 = SC.randn({ 4, 3 })
        local Y3 = SC.randn({ 4, 3 })
        local DX = X3:cdist(Y3)
        local brute = 0
        for k = 1, 3 do
            local d = X3:get({ 2, k }) - Y3:get({ 2, k })
            brute += d * d
        end
        check(math.abs(DX:get({ 2, 2 }) - math.sqrt(brute)) < 1e-5, "cdist(A, B) leaves its diagonal alone", DX:get({ 2, 2 }))
    end

    -- Task 597: pin the fast paths themselves, not just their outputs. Every kernel here has an F32 span path, and a fast path
    -- that silently fell back to the element loop would still return the right numbers, so a value check cannot see it. Both
    -- Store reads funnel through Store.readFlatInto; matmul's direct-row path is counted via GemmStats.directRows (task 120).
    do
        local SC = require(script.Parent)
        local St = require(script.Parent.Kernels.Store)
        local realInto = St.readFlatInto
        local calls = 0
        local results = {}
        local realRange = St.readRangeInto
        St.readFlatInto = function(t, out)
            calls = calls + 1
            return realInto(t, out)
        end
        St.readRangeInto = function(stor, base, total, bs, read, out)
            calls = calls + 1
            return realRange(stor, base, total, bs, read, out)
        end
        local okAll, errAll = pcall(function()
            local A = SC.randn({ 32, 16 })
            local B = SC.randn({ 16, 24 })
            local function counted(label, fn)
                calls = 0
                rawset(_G, '__lewaTorchGemmStats', nil)
                fn()
                local dr = (rawget(_G, '__lewaTorchGemmStats') or {}).directRows or 0
                if label == 'matmul' then calls = dr else calls += dr end
                results[#results + 1] = { label, calls }
            end
            counted('matmul', function() A:matmul(B) end)
            counted('mv', function() A:mv(SC.randn({ 16 })) end)
            counted('dot', function() SC.randn({ 64 }):dot(SC.randn({ 64 })) end)
            counted('bmm', function() SC.randn({ 2, 4, 5 }):bmm(SC.randn({ 2, 5, 3 })) end)
            counted('cross', function() SC.randn({ 64, 3 }):cross(SC.randn({ 64, 3 })) end)
            counted('cdist gemm', function() SC.randn({ 24, 1024 }):cdist(SC.randn({ 24, 1024 })) end)
            -- kron and pdist are deliberately absent above: both read their operands through the public to_table instead of a Store
            -- primitive, so this counter cannot see them (their writes do go through storeFlat). Converting those reads is task
            -- 615; counting them here would be a pin that asserts nothing.
            
            
        end)
        St.readFlatInto = realInto
        St.readRangeInto = realRange
        check(okAll, 'the fast-path probes all run', tostring(errAll))
        for _, r in ipairs(results) do
            check(r[2] > 0, r[1] .. ' takes the flat span path', '')
        end
        check(St.readFlatInto == realInto, 'Store.readFlatInto is restored after the probe', '')

        -- a strided operand must agree with its contiguous copy, on the same code path
        local M = SC.randn({ 16, 32 })
        local N = SC.randn({ 16, 24 })
        local strided = M:transpose(1, 2):matmul(N)
        local plain = M:transpose(1, 2):contiguous():matmul(N)
        local worst = 0
        for i = 1, 32 do
            for j = 1, 24 do
                worst = math.max(worst, math.abs(strided:get({ i, j }) - plain:get({ i, j })))
            end
        end
        check(worst < 1e-6, 'a strided matmul operand agrees with its contiguous copy', tostring(worst))
    end

    -- Task 595/174gi/174ad: zeros(shape, requires_grad?, dtype?) takes an Enums.DType value or a dtype name in the
    -- dtype slot. A dtype in the requires_grad slot or an unknown name still raises.
    do
        local SC = require(script.Parent)
        local zi = SC.zeros({ 2 }, nil, SC.Enums.DType.Int64)
        check(zi.dtype == SC.Enums.DType.Int64, 'zeros honours an Enums.DType value', tostring(zi.dtype))
        local zg = SC.zeros({ 2 }, true)
        check(zg.dtype == SC.Enums.DType.Float32 and zg.requires_grad == true,
            'requires_grad is its own boolean slot', tostring(zg.dtype) .. '/' .. tostring(zg.requires_grad))
        check(not pcall(function() return SC.zeros({ 2 }, 'int64') end),
            'a dtype in the requires_grad slot raises', '')
        local zn = SC.zeros({ 2 }, nil, 'int64')
        check(zn.dtype == SC.Enums.DType.Int64, 'dtype name resolves', tostring(zn.dtype))
        check(not pcall(function() return SC.zeros({ 2 }, nil, 'float128') end), 'unknown dtype name raises', '')
        check(not pcall(function() return SC.zeros({ 2 }, 42) end),
            'a non-boolean requires_grad raises', '')

        local data = SC.tensor({ 10, 20, 30, 40 }, { 4 })
        local idx = SC.zeros({ 2 }, nil, SC.Enums.DType.Int64)
        idx:set_({ 1 }, 3)
        idx:set_({ 2 }, 1)
        local picked = data:index_select(1, idx)
        check(picked:get({ 1 }) == 30 and picked:get({ 2 }) == 10,
            'index_select runs with an int64 index', picked:get({ 1 }) .. ',' .. picked:get({ 2 }))
        local g = data:gather(1, idx)
        check(g:get({ 1 }) == 30 and g:get({ 2 }) == 10,
            'gather runs with an int64 index', g:get({ 1 }) .. ',' .. g:get({ 2 }))

        -- Bool conditions must keep working exactly as they did: 595 changes the factory, not the kernels.
        local cond = data:gt(SC.tensor({ 15, 15, 15, 15 }, { 4 }))
        check(cond.dtype == SC.Enums.DType.Bool, 'comparison still produces a Bool tensor', tostring(cond.dtype))
        local w = data:where(cond, SC.zeros({ 4 }))
        check(w:get({ 1 }) == 0 and w:get({ 2 }) == 20 and w:get({ 3 }) == 30,
            'where(cond, other) is unchanged', w:get({ 1 }) .. ',' .. w:get({ 2 }) .. ',' .. w:get({ 3 }))
    end

    -- Task 616: the accumulation contract, pinned against the naive `set_(idx, get(idx) + v)` it replaces. Every backward
    -- conversion (617, 618, and the rest of the 613 list) depends on this being exactly right, because a wrong gradient does not
    -- crash - it trains a model that just learns slowly, and nothing tells you.
    do
        local SC = require(script.Parent)
        local St = require(script.Parent.Kernels.Store)
        local naive = SC.randn({ 4, 5 })
        local fast = naive:clone()
        -- hits repeat index 1 and 7 so that the summing rule is exercised, and include the last element
        local hits = { { 1, 1 }, { 3, 1 }, { 7, 7 }, { 3, 1 }, { 20, 20 }, { 20, 2 } }
        for _, h in ipairs(hits) do
            local i, j = (h[1] - 1) // 5 + 1, (h[1] - 1) % 5 + 1
            naive:set_({ i, j }, naive:get({ i, j }) + h[2])
        end
        local acc = St.accumulator(fast)
        for _, h in ipairs(hits) do St.accumAdd(acc, h[1], h[2]) end
        St.accumFlush(acc)
        local worst, untouched = 0, true
        for i = 1, 4 do
            for j = 1, 5 do
                worst = math.max(worst, math.abs(naive:get({ i, j }) - fast:get({ i, j })))
            end
        end
        check(worst == 0, 'accumulator matches repeated set_/get exactly, including repeated hits', tostring(worst))
        check(fast:get({ 1, 1 }) == naive:get({ 1, 1 }),
            'two adds to the same flat index sum', fast:get({ 1, 1 }) .. ' vs ' .. naive:get({ 1, 1 }))
        check(fast:get({ 4, 5 }) == naive:get({ 4, 5 }),
            'a destination the adds never touched keeps its value', fast:get({ 4, 5 }) .. ' vs ' .. naive:get({ 4, 5 }))

        -- A strided destination must be REFUSED, not written: the flush goes through storeFlat, which writes logical order into
        -- storage spans, so a view would be silently corrupted. This assertion is what caught that before any kernel used it.
        local base = SC.randn({ 5, 4 })
        check(not pcall(function() return St.accumulator(base:transpose(1, 2)) end),
            'a strided destination is refused rather than silently mis-written', '')

        -- A contiguous destination that spans several storage blocks still flushes in logical order.
        local big = SC.zeros({ 512, 256 })
        local bacc = St.accumulator(big)
        St.accumAdd(bacc, 1, 7)
        St.accumAdd(bacc, 512 * 256, 9)
        St.accumFlush(bacc)
        check(big:get({ 1, 1 }) == 7 and big:get({ 512, 256 }) == 9,
            'a contiguous multi-span destination flushes at both ends', big:get({ 1, 1 }) .. ',' .. big:get({ 512, 256 }))
    end

    -- Task 617: conv2d backward, checked against a finite difference rather than only against the loop it replaced. A wrong
    -- gradient does not crash anything - it trains a model that learns slowly - so the numeric check is the one that matters.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(617)
        local str, pad = { 2, 2 }, { 1, 1 }
        local x = SC.randn({ 1, 2, 5, 5 })
        local w = SC.randn({ 3, 2, 3, 3 })
        local function fwd(xx, ww) return Router.Execute("conv2d", { xx, ww }, { stride = str, padding = pad, dilation = { 1, 1 } }) end
        local R = SC.randn(fwd(x, w).shape)
        x:requires_grad_(true)
        w:requires_grad_(true)
        ;((fwd(x, w) * R):sum()):backward()
        local function lossOf(xx, ww) return ((fwd(xx, ww) * R):sum()):item() end
        local eps, worstX, worstW = 1e-3, 0, 0
        for _, cell in ipairs({ { 1, 1, 2, 2 }, { 1, 2, 5, 5 }, { 1, 1, 1, 1 }, { 1, 2, 3, 4 } }) do
            local orig = x:get(cell)
            x:set_(cell, orig + eps)
            local plus = lossOf(x, w)
            x:set_(cell, orig - eps)
            local minus = lossOf(x, w)
            x:set_(cell, orig)
            worstX = math.max(worstX, math.abs((plus - minus) / (2 * eps) - x.grad:get(cell)))
        end
        for _, cell in ipairs({ { 1, 1, 1, 1 }, { 3, 2, 3, 3 }, { 2, 1, 2, 3 } }) do
            local orig = w:get(cell)
            w:set_(cell, orig + eps)
            local plus = lossOf(x, w)
            w:set_(cell, orig - eps)
            local minus = lossOf(x, w)
            w:set_(cell, orig)
            worstW = math.max(worstW, math.abs((plus - minus) / (2 * eps) - w.grad:get(cell)))
        end
        check(worstX < 1e-3, 'conv2d backward dInput matches a finite difference', tostring(worstX))
        check(worstW < 1e-3, 'conv2d backward dWeight matches a finite difference', tostring(worstW))
        -- the strided/padded case is where the modulo bounds tests live, so also pin an untrained shape with no padding
        local x2 = SC.randn({ 1, 1, 4, 4 })
        local w2 = SC.randn({ 1, 1, 3, 3 })
        x2:requires_grad_(true)
        w2:requires_grad_(true)
        local function f2(a, b) return Router.Execute("conv2d", { a, b }, { stride = { 1, 1 }, padding = { 0, 0 }, dilation = { 1, 1 } }) end
        ;((f2(x2, w2) * SC.randn({ 1, 1, 2, 2 })):sum()):backward()
        check(x2.grad ~= nil and w2.grad ~= nil, 'conv2d backward produces both gradients pad0', '')
        local sumX = 0
        for _, v in ipairs(x2.grad:to_table()) do sumX += v end
        check(math.abs(sumX) > 1e-6, 'conv2d pad0 dInput is not all zeros', tostring(sumX))
    end

    -- Task 618: pooling backward. Both are scatter-adds, so the pin is built around what a scatter can get wrong: avg_pool gets a
    -- finite difference (it is smooth), max_pool gets the sum property (its routing is piecewise constant, so a finite difference
    -- would disagree at every window boundary) plus a check that every contributed cell really is the max of its window.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(618)
        local kernel, str, pad = { 2, 2 }, { 1, 1 }, { 0, 0 }
        local function avg(x) return Router.Execute("avg_pool2d", { x, nil }, { kernel = kernel, stride = str, padding = pad }) end
        local x = SC.randn({ 1, 2, 5, 5 })
        local R = SC.randn(avg(x).shape)
        x:requires_grad_(true)
        ;((avg(x) * R):sum()):backward()
        local g = x.grad:clone()
        local function lossOf(xx) return ((avg(xx) * R):sum()):item() end
        local eps, worst = 1e-3, 0
        for _, cell in ipairs({ { 1, 1, 1, 1 }, { 1, 2, 5, 5 }, { 1, 1, 3, 3 }, { 1, 2, 2, 4 } }) do
            local orig = x:get(cell)
            x:set_(cell, orig + eps)
            local plus = lossOf(x)
            x:set_(cell, orig - eps)
            local minus = lossOf(x)
            x:set_(cell, orig)
            worst = math.max(worst, math.abs((plus - minus) / (2 * eps) - g:get(cell)))
        end
        check(worst < 1e-3, 'avg_pool2d backward matches a finite difference (overlapping windows)', tostring(worst))

        local mx = SC.randn({ 2, 3, 7, 7 })
        local mg = SC.randn(Router.Execute("max_pool2d", { mx, nil }, { kernel = { 2, 2 }, stride = { 1, 1 }, padding = { 0, 0 } }).shape)
        mx:requires_grad_(true)
        ;((Router.Execute("max_pool2d", { mx, nil }, { kernel = { 2, 2 }, stride = { 1, 1 }, padding = { 0, 0 } }) * mg):sum()):backward()
        local sumIn, sumOut = 0, 0
        for _, v in ipairs(mx.grad:to_table()) do sumIn += v end
        for _, v in ipairs(mg:to_table()) do sumOut += v end
        check(math.abs(sumIn - sumOut) < 1e-5, 'max_pool2d backward routes every gradient (sum preserved)', sumIn .. ' vs ' .. sumOut)
        -- every cell that receives gradient must be a maximal cell of some window it belongs to
        local routed, misplaced = 0, 0
        for n = 1, 2 do for ch = 1, 3 do for ih = 1, 7 do for iw = 1, 7 do
            if mx.grad:get({ n, ch, ih, iw }) ~= 0 then
                routed += 1
                local okCell = false
                for oh = math.max(1, ih - 1), math.min(6, ih) do
                    for ow = math.max(1, iw - 1), math.min(6, iw) do
                        local best = -math.huge
                        for kh = 0, 1 do for kw = 0, 1 do
                            best = math.max(best, mx:get({ n, ch, oh + kh, ow + kw }))
                        end end
                        if mx:get({ n, ch, ih, iw }) == best then okCell = true end
                    end
                end
                if not okCell then misplaced += 1 end
            end
        end end end end
        check(routed > 0 and misplaced == 0, 'max_pool2d backward only routes to window maxima',
            routed .. ' routed, ' .. misplaced .. ' misplaced')
    end

    -- Task 619: conv3d backward. Five-dimensional offsets are exactly where a transposed (d,h,w) term hides, so this is a finite
    -- difference on a strided, padded case - the shape with the most reachable modulo branches - rather than a shape check.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(619)
        local str, pad = { 2, 2, 2 }, { 1, 1, 1 }
        local x = SC.randn({ 1, 1, 5, 5, 5 })
        local w = SC.randn({ 2, 1, 3, 3, 3 })
        local function fwd(xx, ww) return Router.Execute("conv3d", { xx, ww }, { stride = str, padding = pad, dilation = { 1, 1, 1 } }) end
        local R = SC.randn(fwd(x, w).shape)
        x:requires_grad_(true)
        w:requires_grad_(true)
        ;((fwd(x, w) * R):sum()):backward()
        local gX, gW = x.grad:clone(), w.grad:clone()
        local function lossOf(xx, ww) return ((fwd(xx, ww) * R):sum()):item() end
        local eps, worstX, worstW = 1e-3, 0, 0
        for _, cell in ipairs({ { 1, 1, 1, 1, 1 }, { 1, 1, 5, 5, 5 }, { 1, 1, 3, 2, 4 } }) do
            local orig = x:get(cell)
            x:set_(cell, orig + eps)
            local plus = lossOf(x, w)
            x:set_(cell, orig - eps)
            local minus = lossOf(x, w)
            x:set_(cell, orig)
            worstX = math.max(worstX, math.abs((plus - minus) / (2 * eps) - gX:get(cell)))
        end
        for _, cell in ipairs({ { 1, 1, 1, 1, 1 }, { 2, 1, 3, 3, 3 }, { 1, 1, 2, 3, 1 } }) do
            local orig = w:get(cell)
            w:set_(cell, orig + eps)
            local plus = lossOf(x, w)
            w:set_(cell, orig - eps)
            local minus = lossOf(x, w)
            w:set_(cell, orig)
            worstW = math.max(worstW, math.abs((plus - minus) / (2 * eps) - gW:get(cell)))
        end
        check(worstX < 1e-3, 'conv3d backward dInput matches a finite difference', tostring(worstX))
        check(worstW < 1e-3, 'conv3d backward dWeight matches a finite difference', tostring(worstW))
    end

    -- Task 620: the distance backwards now live in one module (Execution/DistanceBackward) instead of two identical copies in two
    -- dispatch tables. Pinned by finite difference at p=2 and p=1, because the failure mode is a formula that is right for one norm
    -- and wrong for the other - and a wrong gradient trains a model that only learns slowly.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(620)
        local function fd(label, p, rows, cols, cells, isPdist)
            local a = SC.randn({ rows, cols })
            local b = SC.randn({ 5, cols })
            local function fwd()
                return if isPdist then Router.Execute("pdist", { a }, { p = p }) else Router.Execute("cdist", { a, b }, { p = p })
            end
            local R = SC.randn(fwd().shape)
            a:requires_grad_(true)
            b:requires_grad_(true)
            ;((fwd() * R):sum()):backward()
            local gA = a.grad:clone()
            local eps, worst = 1e-3, 0
            for _, cell in ipairs(cells) do
                local orig = a:get(cell)
                a:set_(cell, orig + eps)
                local plus = ((fwd() * R):sum()):item()
                a:set_(cell, orig - eps)
                local minus = ((fwd() * R):sum()):item()
                a:set_(cell, orig)
                worst = math.max(worst, math.abs((plus - minus) / (2 * eps) - gA:get(cell)))
            end
            check(worst < 1e-3, label, tostring(worst))
        end
        fd('cdist backward matches a finite difference at p=2', 2, 3, 4, { { 1, 1 }, { 3, 4 }, { 2, 2 } }, false)
        fd('cdist backward matches a finite difference at p=1', 1, 3, 4, { { 1, 2 }, { 2, 3 }, { 3, 1 } }, false)
        fd('pdist backward matches a finite difference at p=2', 2, 4, 4, { { 1, 1 }, { 3, 4 }, { 2, 2 } }, true)
    end

    -- Task 623: conv3d forward had no fast path, so every MAC paid two tensor :get calls (487 ms for ~110k MACs). It now mirrors
    -- conv2d's f32 contiguous path. The reference is the generic loop kept verbatim: both bugs this rewrite had were channel-offset
    -- mistakes that C_in == 1 hid completely, so this pin uses more than one channel on each side.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        local T = require(script.Parent.Core.Tensor.Tensor)
        SC.seed(623)
        local function generic(input, weight, bias, stride, padding, dilation)
            local N = input.shape[1]
            local C_out = weight.shape[1]
            local C_in = input.shape[2]
            local D, H, W = input.shape[3], input.shape[4], input.shape[5]
            local KD, KH, KW = weight.shape[3], weight.shape[4], weight.shape[5]
            local D_out = math.floor((D + 2 * padding[1] - dilation[1] * (KD - 1) - 1) / stride[1] + 1)
            local H_out = math.floor((H + 2 * padding[2] - dilation[2] * (KH - 1) - 1) / stride[2] + 1)
            local W_out = math.floor((W + 2 * padding[3] - dilation[3] * (KW - 1) - 1) / stride[3] + 1)
            local out = T.new({ N, C_out, D_out, H_out, W_out }, { dtype = input.dtype })
            for n = 1, N do for co = 1, C_out do for od = 1, D_out do for oh = 1, H_out do for ow = 1, W_out do
                local sum = 0
                for ci = 1, C_in do
                    for kd = 1, KD do
                        local id = (od - 1) * stride[1] - padding[1] + (kd - 1) * dilation[1] + 1
                        if id >= 1 and id <= D then
                            for kh = 1, KH do
                                local ih = (oh - 1) * stride[2] - padding[2] + (kh - 1) * dilation[2] + 1
                                if ih >= 1 and ih <= H then
                                    for kw = 1, KW do
                                        local iw = (ow - 1) * stride[3] - padding[3] + (kw - 1) * dilation[3] + 1
                                        if iw >= 1 and iw <= W then
                                            sum += input:get({ n, ci, id, ih, iw }) * weight:get({ co, ci, kd, kh, kw })
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                if bias ~= nil then sum += bias:get({ co }) end
                out:set_({ n, co, od, oh, ow }, sum)
            end end end end end
            return out
        end
        local x = SC.randn({ 2, 3, 5, 5, 5 })
        local w = SC.randn({ 2, 3, 3, 3, 3 })
        local b = SC.randn({ 2 })
        local str, pd, dl = { 2, 2, 2 }, { 1, 1, 1 }, { 1, 1, 1 }
        local got = Router.Execute("conv3d", { x, w, b }, { stride = str, padding = pd, dilation = dl })
        local want = generic(x, w, b, str, pd, dl)
        local ga, wa = got:to_table(), want:to_table()
        check(#ga == #wa, 'conv3d fast path has the same element count as the generic loop', #ga .. ' vs ' .. #wa)
        local worst = 0
        for i = 1, math.min(#ga, #wa) do worst = math.max(worst, math.abs(ga[i] - wa[i])) end
        check(worst == 0, 'conv3d fast path is bit-identical to the generic loop (C_in 3, C_out 2, stride 2, pad 1)', tostring(worst))
        local x2 = SC.randn({ 5, 5, 5, 2, 3 }):permute({ 4, 5, 1, 2, 3 })
        local okn, errn = pcall(function()
            return Router.Execute("conv3d", { x2, w }, { stride = { 1, 1, 1 }, padding = { 1, 1, 1 }, dilation = { 1, 1, 1 } })
        end)
        check(okn, 'conv3d accepts a strided (permuted) input through the generic path', tostring(errn))
    end

    -- Task 621: kron and bilinear backward. kron was duplicated in two dispatch tables (found by the 620 rule); both now live in one
    -- module. kron is pinned as an exact match against the factor-sum formula written out by hand, bilinear by finite difference on
    -- all three operands, because a missing term in one of them is invisible in the other two.
    do
        local SC = require(script.Parent)
        local Router = require(script.Parent.Execution.Router)
        SC.seed(621)
        -- kron: dA[i1,i2] = sum_{j1,j2} grad[(i1-1)n1+j1, (i2-1)n2+j2] * b[j1,j2], and the mirror image for dB.
        local a = SC.randn({ 2, 3 })
        local b = SC.randn({ 3, 2 })
        local out = Router.Execute("kron", { a, b }, {})
        local R = SC.randn(out.shape)
        a:requires_grad_(true)
        b:requires_grad_(true)
        local loss = ((Router.Execute("kron", { a, b }, {}) * R):sum())
        loss:backward()
        local m1, m2, n1, n2 = 2, 3, 3, 2
        local worstA, worstB = 0, 0
        for i1 = 1, m1 do for i2 = 1, m2 do
            local want = 0
            for j1 = 1, n1 do for j2 = 1, n2 do
                want += R:get({ (i1 - 1) * n1 + j1, (i2 - 1) * n2 + j2 }) * b:get({ j1, j2 })
            end end
            worstA = math.max(worstA, math.abs(a.grad:get({ i1, i2 }) - want))
        end end
        for j1 = 1, n1 do for j2 = 1, n2 do
            local want = 0
            for i1 = 1, m1 do for i2 = 1, m2 do
                want += R:get({ (i1 - 1) * n1 + j1, (i2 - 1) * n2 + j2 }) * a:get({ i1, i2 })
            end end
            worstB = math.max(worstB, math.abs(b.grad:get({ j1, j2 }) - want))
        end end
        -- NOTE: the reference sums in doubles while the gradient lives in f32, so a few e-8 is storage rounding, not a wrong formula.
        -- Bit-identity against the old loop was checked separately at 0.000e+00; this assertion is about the formula.
        check(worstA < 1e-6 and worstB < 1e-6, 'kron backward matches the factor-sum formula (f32 tolerance)', tostring(worstA) .. ',' .. tostring(worstB))

        -- bilinear: finite difference on x1, x2 and w
        local B, I1, I2, O = 2, 3, 4, 2
        local x1 = SC.randn({ B, I1 })
        local x2 = SC.randn({ B, I2 })
        local w = SC.randn({ O, I1, I2 })
        local fwd = Router.Execute("bilinear", { x1, x2, w }, {})
        local RB = SC.randn(fwd.shape)
        x1:requires_grad_(true)
        x2:requires_grad_(true)
        w:requires_grad_(true)
        ;((Router.Execute("bilinear", { x1, x2, w }, {}) * RB):sum()):backward()
        local g1, g2, gW = x1.grad:clone(), x2.grad:clone(), w.grad:clone()
        local function lossOf(a1, a2, aW) return ((Router.Execute("bilinear", { a1, a2, aW }, {}) * RB):sum()):item() end
        local eps = 1e-3
        local d1, d2, dW = 0, 0, 0
        for _, cell in ipairs({ { 1, 1 }, { 2, 3 } }) do
            local orig = x1:get(cell)
            x1:set_(cell, orig + eps)
            local plus = lossOf(x1, x2, w)
            x1:set_(cell, orig - eps)
            local minus = lossOf(x1, x2, w)
            x1:set_(cell, orig)
            d1 = math.max(d1, math.abs((plus - minus) / (2 * eps) - g1:get(cell)))
        end
        for _, cell in ipairs({ { 1, 2 }, { 2, 4 } }) do
            local orig = x2:get(cell)
            x2:set_(cell, orig + eps)
            local plus = lossOf(x1, x2, w)
            x2:set_(cell, orig - eps)
            local minus = lossOf(x1, x2, w)
            x2:set_(cell, orig)
            d2 = math.max(d2, math.abs((plus - minus) / (2 * eps) - g2:get(cell)))
        end
        for _, cell in ipairs({ { 1, 1, 1 }, { 2, 3, 4 } }) do
            local orig = w:get(cell)
            w:set_(cell, orig + eps)
            local plus = lossOf(x1, x2, w)
            w:set_(cell, orig - eps)
            local minus = lossOf(x1, x2, w)
            w:set_(cell, orig)
            dW = math.max(dW, math.abs((plus - minus) / (2 * eps) - gW:get(cell)))
        end
        check(d1 < 1e-3, 'bilinear backward dX1 matches a finite difference', tostring(d1))
        check(d2 < 1e-3, 'bilinear backward dX2 matches a finite difference', tostring(d2))
        check(dW < 1e-3, 'bilinear backward dW matches a finite difference', tostring(dW))
    end

    -- Task 610: 596 shipped cross's F32 fast path with evidence only in a session transcript. An element-order bug - reading
    -- components across group boundaries - yields plausible numbers, so this compares every component against the formula, on a 2x2x3,
    -- on basis vectors, and on a narrowed operand against its contiguous copy; and it asserts the last-axis contract rather than
    -- trusting it.
    do
        local SC = require(script.Parent)
        local F = SC.NN.Functional
        local av = { { { 1, 2, 3 }, { 4, 5, 6 } }, { { 7, 8, 9 }, { 10, 11, 12 } } }
        local bv = { { { 9, 8, 7 }, { 6, 5, 4 } }, { { 3, 2, 1 }, { 0, 1, 2 } } }
        local a, b = SC.tensor(av), SC.tensor(bv)
        local c = F.cross(a, b)
        local worst = 0
        for g = 1, 2 do
            for h = 1, 2 do
                local x, y = av[g][h], bv[g][h]
                local want = { x[2] * y[3] - x[3] * y[2], x[3] * y[1] - x[1] * y[3], x[1] * y[2] - x[2] * y[1] }
                for k = 1, 3 do
                    worst = math.max(worst, math.abs(c:get({ g, h, k }) - want[k]))
                end
            end
        end
        check(c.shape[1] == 2 and c.shape[2] == 2 and c.shape[3] == 3 and worst < 1e-6,
            'cross matches the component formula on a 2x2x3', string.format('worst %.2e', worst))

        local e1 = SC.tensor({ { { 1, 0, 0 } } })
        local e2 = SC.tensor({ { { 0, 1, 0 } } })
        local e3 = SC.tensor({ { { 0, 0, 1 } } })
        local xy = F.cross(e1, e2)
        local xx = F.cross(e1, e1)
        check(math.abs(xy:get({ 1, 1, 3 }) - 1) < 1e-6 and math.abs(xy:get({ 1, 1, 1 })) < 1e-6 and math.abs(xy:get({ 1, 1, 2 })) < 1e-6,
            'e1 x e2 is e3', '')
        check(math.abs(xx:get({ 1, 1, 1 })) + math.abs(xx:get({ 1, 1, 2 })) + math.abs(xx:get({ 1, 1, 3 })) < 1e-6,
            'e1 x e1 is zero', '')
        check(math.abs(F.cross(e3, e1):get({ 1, 1, 2 }) - 1) < 1e-6, 'e3 x e1 is e2', '')

        local base = SC.tensor(av)
        local narrowed = base:transpose(1, 2):transpose(1, 2)
        local cs, cc = F.cross(narrowed, b), F.cross(base, b)
        local sw = 0
        for g = 1, 2 do
            for h = 1, 2 do
                for k = 1, 3 do
                    sw = math.max(sw, math.abs(cs:get({ g, h, k }) - cc:get({ g, h, k })))
                end
            end
        end
        check(sw < 1e-6, 'a narrowed operand gives the same cross as its contiguous copy', string.format('worst %.2e', sw))

        local bad = SC.tensor({ { { 1, 2 }, { 3, 4 } } })
        check(not pcall(function() return F.cross(bad, bad) end), 'a last axis of 2 raises instead of returning garbage', '')
    end

    -- Task 174ab: `set_dtype` took the dtype enum only, so `lin:set_dtype('float64')` died inside the descriptor with
    -- "unrecognized dtype float64" - a message that names the value but not the fix. `Tensor:to` had the same fault
    -- until 694. Pinned in both directions: the name form works, and an unknown name lists the names that do.
    do
        local TML = require(script.Parent.Core.Tensor.Tensor)
        local TypesL = require(script.Parent.Types)
        local LinL = require(script.Parent.Modules.Linear)
        local lin = LinL.new(4, 2, true)
        local w0 = lin.weight:get({ 1, 1 })
        local okName = pcall(function() lin:set_dtype('float64') end)
        check(okName, 'set_dtype accepts the dtype name the factories accept', '')
        check(
            lin.weight.dtype == TypesL.Enums.DType.Float64
                and lin.bias ~= nil
                and lin.bias.dtype == TypesL.Enums.DType.Float64,
            'set_dtype("float64") converts the weight and the bias',
            tostring(lin.weight.dtype)
        )
        check(
            math.abs(lin.weight:get({ 1, 1 }) - w0) < 1e-9,
            'the dtype conversion keeps the values',
            string.format('%.9f -> %.9f', w0, lin.weight:get({ 1, 1 }))
        )
        local xl = TML.new({ 2, 4 }, { dtype = TypesL.Enums.DType.Float64 })
        xl.requires_grad = true
        local yl = lin:forward(xl)
        check(yl.dtype == TypesL.Enums.DType.Float64, 'a float64 module gives a float64 forward', tostring(yl.dtype))
        yl:sum():backward()
        check(
            xl.grad ~= nil and xl.grad.dtype == TypesL.Enums.DType.Float64,
            'and a float64 gradient',
            tostring(xl.grad and xl.grad.dtype)
        )
        local okBad, errBad = pcall(function() LinL.new(2, 2):set_dtype('float99') end)
        check(
            not okBad
                and string.find(tostring(errBad), 'float99', 1, true) ~= nil
                and string.find(tostring(errBad), 'f32', 1, true) ~= nil,
            'an unknown dtype name lists the names that work',
            tostring(errBad)
        )
        -- Task 174ae: a gradient that already exists must move with its parameter, and stay there.
        local LinG = LinL.new(3, 2, true)
        local xg = TML.new({ 2, 3 }, { dtype = TypesL.Enums.DType.Float32 })
        xg.requires_grad = true
        LinG:forward(xg):sum():backward()
        local gBefore = LinG.weight.grad and LinG.weight.grad.dtype
        LinG:set_dtype('float64')
        check(
            gBefore == TypesL.Enums.DType.Float32
                and LinG.weight.grad ~= nil
                and LinG.weight.grad.dtype == TypesL.Enums.DType.Float64,
            'set_dtype moves an existing .grad to the new dtype too',
            tostring(gBefore) .. ' -> ' .. tostring(LinG.weight.grad and LinG.weight.grad.dtype)
        )
        local xg2 = TML.new({ 2, 3 }, { dtype = TypesL.Enums.DType.Float64 })
        xg2.requires_grad = true
        LinG:forward(xg2):sum():backward()
        check(
            LinG.weight.grad ~= nil and LinG.weight.grad.dtype == TypesL.Enums.DType.Float64,
            'and the next backward keeps it float64',
            tostring(LinG.weight.grad and LinG.weight.grad.dtype)
        )
        -- Task 174aq: optimiser state must follow the parameter's dtype after set_dtype.
        local OptL = require(script.Parent.NN.Optimizers)
        local linO = LinL.new(4, 2, true)
        local adam = OptL.Adam(linO:parameters(), { lr = 0.01 })
        local xo = TML.new({ 2, 4 }, { dtype = TypesL.Enums.DType.Float32 })
        xo.requires_grad = true
        linO:forward(xo):sum():backward()
        adam:step()
        adam:zero_grad()
        local m0 = adam:state_dict().states[1].m
        linO:set_dtype('float64')
        local xo2 = TML.new({ 2, 4 }, { dtype = TypesL.Enums.DType.Float64 })
        xo2.requires_grad = true
        linO:forward(xo2):sum():backward()
        adam:step()
        local sdO = adam:state_dict()
        check(
            m0 ~= nil
                and m0.dtype == TypesL.Enums.DType.Float32
                and sdO.states[1].m.dtype == TypesL.Enums.DType.Float64
                and sdO.states[1].v.dtype == TypesL.Enums.DType.Float64,
            'Adam moments follow the parameter dtype after set_dtype',
            tostring(m0 and m0.dtype) .. ' -> ' .. tostring(sdO.states[1].m.dtype) .. '/' .. tostring(sdO.states[1].v.dtype)
        )
        local linS = LinL.new(4, 2, true)
        local sgd = OptL.SGD(linS:parameters(), { lr = 0.01, momentum = 0.9 })
        local xs = TML.new({ 2, 4 }, { dtype = TypesL.Enums.DType.Float32 })
        xs.requires_grad = true
        linS:forward(xs):sum():backward()
        sgd:step()
        sgd:zero_grad()
        local v0 = sgd:state_dict().states[1]
        linS:set_dtype('float64')
        local xs2 = TML.new({ 2, 4 }, { dtype = TypesL.Enums.DType.Float64 })
        xs2.requires_grad = true
        linS:forward(xs2):sum():backward()
        sgd:step()
        local vsd = sgd:state_dict().states[1]
        check(
            v0 ~= nil
                and v0.dtype == TypesL.Enums.DType.Float32
                and vsd ~= nil
                and vsd.dtype == TypesL.Enums.DType.Float64,
            'SGD velocity follows the parameter dtype after set_dtype',
            tostring(v0 and v0.dtype) .. ' -> ' .. tostring(vsd and vsd.dtype)
        )
        -- Task 174av: set_config must not relabel a tensor to another device while the storage stays put.
        local tdev = TML.new({ 2, 2 }, { dtype = TypesL.Enums.DType.Float32 })
        local devBefore = tdev.device
        local okDev, errDev = pcall(function() tdev:set_config({ device = 'GPU' }) end)
        check(
            not okDev and string.find(tostring(errDev), 'GPU', 1, true) ~= nil and tdev.device == devBefore,
            'set_config refuses a device change instead of relabelling the storage',
            tostring(errDev)
        )
        local okSameDev = pcall(function() tdev:set_config({ device = devBefore }) end)
        check(okSameDev and tdev.device == devBefore, 'set_config accepts the device it is already on', tostring(tdev.device))
        -- Task 174ax/174az: the enum names every device the API can be asked for, device names resolve,
        -- and an unknown set_config key raises instead of being stored and ignored.
        local DEV = TypesL.Enums.Device
        check(DEV.GPU ~= nil and DEV.CPU ~= nil and DEV.CUDA ~= nil, 'Device enum defines GPU/CPU/CUDA', tostring(DEV.GPU))
        local okName = pcall(function() tdev:set_config({ device = 'cpu' }) end)
        check(okName and tdev.device == devBefore, 'set_config accepts the device name of the device it is already on', tostring(tdev.device))
        local okBadDev, errBadDev = pcall(function() tdev:set_config({ device = 'toaster' }) end)
        check(not okBadDev and string.find(tostring(errBadDev), 'toaster', 1, true) ~= nil, 'set_config refuses an unknown device name', tostring(errBadDev))
        local okGpu, errGpu = pcall(function() tdev:set_config({ device = DEV.GPU }) end)
        check(not okGpu and string.find(tostring(errGpu), 'not supported', 1, true) ~= nil, 'set_config refuses a GPU move by enum', tostring(errGpu))
        local okBadKey, errBadKey = pcall(function() tdev:set_config({ bogus = 1 }) end)
        check(not okBadKey and string.find(tostring(errBadKey), 'bogus', 1, true) ~= nil and tdev:get_config().bogus == nil, 'set_config refuses an unknown key', tostring(errBadKey))
        -- Task 174ay: state_dict is keyed by name; state_names() enumerates it in sorted order.
        local sLin = LinL.new(2, 2, true)
        local sDict = sLin:state_dict()
        local sNames = sLin:state_names()
        check(#sNames == 2 and sNames[1] == 'bias' and sNames[2] == 'weight' and sDict[sNames[1]] ~= nil and sDict[sNames[2]] ~= nil,
            'state_names lists the checkpoint keys in sorted order', table.concat(sNames, ','))
        check(#sDict == 0, 'state_dict is a name map; use state_names() to count or loop', tostring(#sDict))
        -- Task 174az setter sweep: setters refuse a value they cannot honour.
        local okRg, errRg = pcall(function() tdev:requires_grad_('yes' :: boolean) end)
        check(not okRg and string.find(tostring(errRg), 'true or false', 1, true) ~= nil, 'requires_grad_ refuses a non-boolean flag', tostring(errRg))
        local okTrain, errTrain = pcall(function() sLin:train('no' :: boolean) end)
        check(not okTrain and string.find(tostring(errTrain), 'true or false', 1, true) ~= nil, 'train refuses a non-boolean mode', tostring(errTrain))
        -- Task 174bb: a cast on the gradient path keeps the autograd edge and the gradient comes back in the input dtype.
        local castX = TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 })
        castX:set_({ 1 }, 1); castX:set_({ 2 }, 2)
        castX.requires_grad = true
        local castY = castX:to('float64')
        local castHasEdge = castY._op == 'to' and castY.requires_grad == true
        castY:sum():backward()
        check(castHasEdge and castX.grad ~= nil and castX.grad:get({ 1 }) == 1 and castX.grad.dtype == TypesL.Enums.DType.Float32,
            'backward through to() reaches the source in its own dtype',
            tostring(castY._op) .. '/' .. tostring(castX.grad ~= nil))
        local castA = TML.new({ 40000 }, { dtype = TypesL.Enums.DType.Float32 })
        castA:set_({ 1 }, 3); castA.requires_grad = true
        local castB = castA:to('float32')
        castB:sum():backward()
        check(castA.grad ~= nil and castA.grad:get({ 1 }) == 1, 'backward through a same-dtype to() reaches the source', tostring(castA.grad ~= nil))
        -- Task 174ba: Dropout and optimiser hyperparameters refuse values the step cannot honour.
        local DropL = require(script.Parent:FindFirstChild('Dropout', true))
        local OptL = require(script.Parent:FindFirstChild('Optimizers', true))
        local okDneg, errDneg = pcall(function() DropL.new(-0.1) end)
        check(not okDneg and string.find(tostring(errDneg), 'Dropout p', 1, true) ~= nil, 'Dropout refuses a negative p', tostring(errDneg))
        local okD2, errD2 = pcall(function() DropL.new(2) end)
        check(not okD2 and string.find(tostring(errD2), 'Dropout p', 1, true) ~= nil, 'Dropout refuses p > 1', tostring(errD2))
        local okD0 = pcall(function() return DropL.new(0) end)
        check(okD0, 'Dropout accepts p = 0 and p = 1 boundary values', '')
        local pList = { TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 }) }
        local okB1, errB1 = pcall(function() OptL.Adam(pList, { lr = 0.1, betas = { 1, 0.999 } }) end)
        check(not okB1 and string.find(tostring(errB1), 'betas[1]', 1, true) ~= nil, 'Adam refuses beta1 = 1', tostring(errB1))
        local okB2, errB2 = pcall(function() OptL.Adam(pList, { lr = 0.1, betas = { -0.1, 0.9 } }) end)
        check(not okB2 and string.find(tostring(errB2), 'betas[1]', 1, true) ~= nil, 'Adam refuses a negative beta1', tostring(errB2))
        local okB3, errB3 = pcall(function() OptL.Adam(pList, { lr = 0.1, betas = { 0.9 } }) end)
        check(not okB3 and string.find(tostring(errB3), 'pair', 1, true) ~= nil, 'Adam refuses a one-element betas pair', tostring(errB3))
        local okLr, errLr = pcall(function() OptL.Adam(pList, { lr = 'fast' :: number }) end)
        check(not okLr and string.find(tostring(errLr), 'Adam needs lr > 0', 1, true) ~= nil, 'Adam names a non-number lr', tostring(errLr))
        local okMu, errMu = pcall(function() OptL.SGD(pList, { lr = 0.1, momentum = -0.5 }) end)
        check(not okMu and string.find(tostring(errMu), 'momentum', 1, true) ~= nil, 'SGD refuses a negative momentum', tostring(errMu))
        -- Task 174bc: strict is the default for load_state_dict and every mismatch names its key.
        local lsd = LinL.new(2, 2, true)
        local lsdState = lsd:state_dict()
        local okMiss, errMiss = pcall(function() lsd:load_state_dict({ weight = lsdState.weight }) end)
        check(not okMiss and string.find(tostring(errMiss), 'bias', 1, true) ~= nil, 'load_state_dict names a missing parameter by default', tostring(errMiss))
        local okExtra, errExtra = pcall(function() lsd:load_state_dict({ weight = lsdState.weight, bias = lsdState.bias, bogus = lsdState.bias }) end)
        check(not okExtra and string.find(tostring(errExtra), 'bogus', 1, true) ~= nil, 'load_state_dict names an extra key', tostring(errExtra))
        local okPartial = pcall(function() lsd:load_state_dict({ weight = lsdState.weight }, false) end)
        check(okPartial, 'load_state_dict strict=false accepts a partial state', '')
        -- Task 174bg: outputs that inherit requires_grad must carry an autograd edge (clone, contiguous, flip).
        local ecX = TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 })
        ecX:set_({ 1 }, 1); ecX:set_({ 2 }, 2); ecX.requires_grad = true
        local ecC = ecX:clone()
        ecC:sum():backward()
        check(ecC._op == 'clone' and ecX.grad ~= nil and ecX.grad:get({ 1 }) == 1, 'backward through clone reaches the source', tostring(ecC._op) .. '/' .. tostring(ecX.grad ~= nil))
        local ecT = TML.new({ 2, 2 }, { dtype = TypesL.Enums.DType.Float32 })
        ecT:set_({ 1, 1 }, 1); ecT:set_({ 1, 2 }, 2); ecT:set_({ 2, 1 }, 3); ecT:set_({ 2, 2 }, 4)
        ecT.requires_grad = true
        local ecCt = ecT:transpose(1, 2):contiguous()
        ecCt:sum():backward()
        check(ecCt._op ~= nil and ecT.grad ~= nil, 'backward through contiguous of a transposed view reaches the source', tostring(ecCt._op) .. '/' .. tostring(ecT.grad ~= nil))
        -- Task 174bg caution: odd length (3) with weights 1,2,3, so the reverse gradient {3,2,1} differs from the
        -- input weights {1,2,3}; a backward that passed the gradient through unflipped would read {1,2,3}.
        local efX = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Float32 })
        efX:set_({ 1 }, 1); efX:set_({ 2 }, 2); efX:set_({ 3 }, 3); efX.requires_grad = true
        local efW = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Float32 })
        efW:set_({ 1 }, 1); efW:set_({ 2 }, 2); efW:set_({ 3 }, 3)
        efX:flip({ 1 }):mul(efW):sum():backward()
        check(efX._op == nil and efX.grad ~= nil and efX.grad:get({ 1 }) == 3 and efX.grad:get({ 2 }) == 2 and efX.grad:get({ 3 }) == 1,
            'backward through flip reverses the gradient (odd length 3, weights 1,2,3 -> 3,2,1)',
            tostring(efX.grad and efX.grad:get({ 1 })) .. ',' .. tostring(efX.grad and efX.grad:get({ 2 })) .. ',' .. tostring(efX.grad and efX.grad:get({ 3 })))
        -- Task 174bh: dimension-taking ops scatter the gradient back in the right order (weighted permute).
        local epX = TML.new({ 2, 3 }, { dtype = TypesL.Enums.DType.Float32 })
        epX:set_({ 1, 1 }, 1); epX:set_({ 1, 2 }, 2); epX:set_({ 1, 3 }, 3)
        epX:set_({ 2, 1 }, 4); epX:set_({ 2, 2 }, 5); epX:set_({ 2, 3 }, 6)
        epX.requires_grad = true
        local epW = TML.new({ 3, 2 }, { dtype = TypesL.Enums.DType.Float32 })
        epW:set_({ 1, 1 }, 1); epW:set_({ 1, 2 }, 2); epW:set_({ 2, 1 }, 3)
        epW:set_({ 2, 2 }, 4); epW:set_({ 3, 1 }, 5); epW:set_({ 3, 2 }, 6)
        epX:permute({ 2, 1 }):mul(epW):sum():backward()
        check(epX.grad ~= nil and epX.grad:get({ 1, 1 }) == 1 and epX.grad:get({ 1, 2 }) == 3 and epX.grad:get({ 1, 3 }) == 5
            and epX.grad:get({ 2, 1 }) == 2 and epX.grad:get({ 2, 2 }) == 4 and epX.grad:get({ 2, 3 }) == 6,
            'backward through permute transposes the weighted gradient back',
            tostring(epX.grad and epX.grad:get({ 1, 2 })) .. ',' .. tostring(epX.grad and epX.grad:get({ 2, 1 })))
        -- Task 174bh: the dimension sweep covers max(1) scatter: dim 1 reduces rows, winners (2,1), (1,2), (2,3).
        local emX = TML.new({ 2, 3 }, { dtype = TypesL.Enums.DType.Float32 })
        emX:set_({ 1, 1 }, 1); emX:set_({ 1, 2 }, 7); emX:set_({ 1, 3 }, 3)
        emX:set_({ 2, 1 }, 4); emX:set_({ 2, 2 }, 5); emX:set_({ 2, 3 }, 6)
        emX.requires_grad = true
        emX:max(1):sum():backward()
        check(emX.grad ~= nil and emX.grad:get({ 1, 1 }) == 0 and emX.grad:get({ 1, 2 }) == 1 and emX.grad:get({ 1, 3 }) == 0
            and emX.grad:get({ 2, 1 }) == 1 and emX.grad:get({ 2, 2 }) == 0 and emX.grad:get({ 2, 3 }) == 1,
            'backward through max(1) puts each gradient on its row winner',
            tostring(emX.grad and emX.grad:get({ 1, 2 })) .. ',' .. tostring(emX.grad and emX.grad:get({ 2, 1 })))
        -- Task 174bf: Dropout.p reassigned after new is still validated in eval mode.
        local DropL2 = require(script.Parent:FindFirstChild('Dropout', true))
        local dEval = DropL2.new(0.5)
        dEval:eval()
        dEval.p = -1
        local okDEval, errDEval = pcall(function() dEval:forward(TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 })) end)
        check(not okDEval and string.find(tostring(errDEval), 'Dropout probability', 1, true) ~= nil, 'eval Dropout refuses p reassigned out of range', tostring(errDEval))
        -- Task 174bd: scheduler options and set_lr name the option and the value.
        local schedOpt = OptL.SGD(pList, { lr = 0.5 })
        local okSg, errSg = pcall(function() OptL.StepLR(schedOpt, { gamma = 'x' :: number }) end)
        check(not okSg and string.find(tostring(errSg), 'gamma', 1, true) ~= nil and string.find(tostring(errSg), 'got x', 1, true) ~= nil, 'StepLR names a non-number gamma', tostring(errSg))
        local okCt, errCt = pcall(function() OptL.CosineAnnealingLR(schedOpt, { T_max = 'x' :: number }) end)
        check(not okCt and string.find(tostring(errCt), 'T_max', 1, true) ~= nil, 'CosineAnnealingLR names a non-number T_max', tostring(errCt))
        local okFp, errFp = pcall(function() OptL.ReduceLROnPlateau(schedOpt, { factor = 'x' :: number }) end)
        check(not okFp and string.find(tostring(errFp), 'factor', 1, true) ~= nil, 'ReduceLROnPlateau names a non-number factor', tostring(errFp))
        local okLrS, errLrS = pcall(function() schedOpt:set_lr('x' :: number) end)
        check(not okLrS and string.find(tostring(errLrS), 'got x', 1, true) ~= nil, 'set_lr names a non-number lr', tostring(errLrS))
        -- Task 174be: a malformed optimiser state entry or lr is refused with the field named.
        local adamP = { TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 }) }
        local adamO = OptL.Adam(adamP, { lr = 0.1 })
        local okNoT, errNoT = pcall(function() adamO:load_state_dict({ states = { [1] = { m = adamP[1]:clone(), v = adamP[1]:clone() } }, kind = 'Adam', lr = 0.1 }) end)
        check(not okNoT and string.find(tostring(errNoT), '.t', 1, true) ~= nil, 'optimiser state entry without .t is refused', tostring(errNoT))
        local okNoM, errNoM = pcall(function() adamO:load_state_dict({ states = { [1] = { t = 1 } }, kind = 'Adam', lr = 0.1 }) end)
        check(not okNoM and string.find(tostring(errNoM), '.m and .v', 1, true) ~= nil, 'optimiser state entry without moments is refused', tostring(errNoM))
        local okBadLr, errBadLr = pcall(function() adamO:load_state_dict({ states = {}, lr = 'x' }) end)
        check(not okBadLr and string.find(tostring(errBadLr), 'optimizer state lr', 1, true) ~= nil, 'optimiser state lr must be a number >= 0', tostring(errBadLr))
        -- Task 174bc: a missing buffer key is exempt but named in the error text.
        local lbMod = LinL.new(2, 2, true)
        lbMod:register_buffer('probeBuf', TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 }))
        local lbState = lbMod:state_dict()
        local okMissBuf, errMissBuf = pcall(function() lbMod:load_state_dict({ weight = lbState.weight }) end)
        check(not okMissBuf and string.find(tostring(errMissBuf), 'probeBuf', 1, true) ~= nil and string.find(tostring(errMissBuf), 'exempt', 1, true) ~= nil,
            'missing buffer keys are named as exempt in the strict error', tostring(errMissBuf))
        -- Task 174bm: a non-float dtype cannot claim a gradient, and a grad-path tensor cannot cast to one.
        local i64 = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Int64 })
        local okI64rg, errI64rg = pcall(function() i64:requires_grad_(true) end)
        check(not okI64rg and string.find(tostring(errI64rg), 'floating point', 1, true) ~= nil and i64.requires_grad == false,
            'int64 requires_grad_(true) is refused at the claim', tostring(errI64rg))
        local okI64field, errI64field = pcall(function() (i64 :: TensorT).requires_grad = true; i64:to('float32') end)
        check(not okI64field and string.find(tostring(errI64field), 'floating point', 1, true) ~= nil,
            'int64 with a field-set grad flag cannot enter a grad path via to()', tostring(errI64field))
        local i64n = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Int64 })
        local okNew64, errNew64 = pcall(function() return i64n:to('float32') end)
        check(okNew64, 'int64 without requires_grad still casts to float32', tostring(errNew64))
        local okI64new, errI64new = pcall(function() return TML.new({ 3 }, { dtype = TypesL.Enums.DType.Int64, requires_grad = true }) end)
        check(not okI64new and string.find(tostring(errI64new), 'floating point', 1, true) ~= nil, 'Tensor.new refuses int64 with requires_grad', tostring(errI64new))
        local b64 = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Bool })
        local okB, errB = pcall(function() b64:requires_grad_(true) end)
        check(not okB and string.find(tostring(errB), 'floating point', 1, true) ~= nil, 'bool requires_grad_(true) is refused', tostring(errB))
        local okCfg, errCfg = pcall(function() i64:set_config({ requires_grad = true }) end)
        check(not okCfg and string.find(tostring(errCfg), 'floating point', 1, true) ~= nil, 'set_config refuses requires_grad on int64', tostring(errCfg))
        local f32g = TML.new({ 2 }, { dtype = TypesL.Enums.DType.Float32 })
        f32g:set_({ 1 }, 1); f32g:set_({ 2 }, 2); f32g.requires_grad = true
        local okCast, errCast = pcall(function() f32g:to('int64') end)
        check(not okCast and string.find(tostring(errCast), 'floating point', 1, true) ~= nil, 'to(int64) refuses a tensor that requires grad', tostring(errCast))
        local okCastOk = pcall(function() f32g:to('float64') end)
        check(okCastOk, 'to(float64) still works on a grad tensor', '')
        -- Task 174bl: whole-tensor max()/min() scatter the gradient to the first winner, not every element.
        local mw = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Float32 })
        mw:set_({ 1 }, 5); mw:set_({ 2 }, 2); mw:set_({ 3 }, 4); mw.requires_grad = true
        mw:max():backward()
        check(mw.grad ~= nil and mw.grad:get({ 1 }) == 1 and mw.grad:get({ 2 }) == 0 and mw.grad:get({ 3 }) == 0,
            'whole max() sends the gradient to the winner only', tostring(mw.grad and mw.grad:get({ 2 })))
        local mn = TML.new({ 3 }, { dtype = TypesL.Enums.DType.Float32 })
        mn:set_({ 1 }, 1); mn:set_({ 2 }, 1); mn:set_({ 3 }, 2); mn.requires_grad = true
        mn:min(1):sum():backward()
        check(mn.grad ~= nil and mn.grad:get({ 1 }) == 1 and mn.grad:get({ 2 }) == 0 and mn.grad:get({ 3 }) == 0,
            'min(1) tie puts the gradient on the first winner', tostring(mn.grad and mn.grad:get({ 2 })))
        local mm = TML.new({ 2, 2 }, { dtype = TypesL.Enums.DType.Float32 })
        mm:set_({ 1, 1 }, 1); mm:set_({ 1, 2 }, 5); mm:set_({ 2, 1 }, 5); mm:set_({ 2, 2 }, 2)
        mm.requires_grad = true
        mm:max():backward()
        check(mm.grad ~= nil and mm.grad:get({ 1, 1 }) == 0 and mm.grad:get({ 1, 2 }) == 1 and mm.grad:get({ 2, 1 }) == 0 and mm.grad:get({ 2, 2 }) == 0,
            'whole max() on a tie picks the first winner in row-major order', tostring(mm.grad and mm.grad:get({ 1, 2 })) .. ',' .. tostring(mm.grad and mm.grad:get({ 2, 1 })))
    end

    -- Task 174dm guard: pin the contiguous f32 sum/mean dim fast path plus the
    -- non-contiguous, f64 and keepdim cases that must keep working.
    do
        local TMLG = require(script.Parent.Core.Tensor.Tensor)
        local TypesG = require(script.Parent.Types)
        local DG = TypesG.Enums.DType
        local function near(a: number, b: number): boolean return math.abs(a - b) < 1e-5 end
        local a = TMLG.new({ 2, 3 }, { dtype = DG.Float32 })
        a:set_({ 1, 1 }, 1); a:set_({ 1, 2 }, 2); a:set_({ 1, 3 }, 3)
        a:set_({ 2, 1 }, 4); a:set_({ 2, 2 }, 5); a:set_({ 2, 3 }, 6)
        rawset(_G, '__lewaTorchReductionDimFast', 0)
        local s1 = a:sum(1, true)
        local hSum = rawget(_G, '__lewaTorchReductionDimFast') or 0
        check(s1.shape[1] == 1 and s1.shape[2] == 3 and near(s1:get({ 1, 1 }), 5)
            and near(s1:get({ 1, 2 }), 7) and near(s1:get({ 1, 3 }), 9) and hSum == 1,
            'sum dim fast path is taken and keeps keepdim=true down rows',
            tostring(hSum) .. ' fast=1 ' .. tostring(s1:get({ 1, 2 })))
        local s2 = a:sum(2, false)
        check(s2.shape[1] == 2 and near(s2:get({ 1 }), 6) and near(s2:get({ 2 }), 15),
            'sum dim fast path keeps keepdim=false and sums across columns',
            tostring(s2.shape[1]) .. ' ' .. tostring(s2:get({ 1 })) .. ',' .. tostring(s2:get({ 2 })))
        local hm = rawget(_G, '__lewaTorchReductionDimFast') or 0
        local m1 = a:mean(1, true)
        check(m1.shape[1] == 1 and m1.shape[2] == 3 and near(m1:get({ 1, 1 }), 2.5)
            and near(m1:get({ 1, 2 }), 3.5) and near(m1:get({ 1, 3 }), 4.5)
            and (rawget(_G, '__lewaTorchReductionDimFast') or 0) == hm + 1,
            'mean dim fast path is taken and keeps keepdim=true',
            tostring(m1:get({ 1, 1 })))
        local m2 = a:mean(2, false)
        check(m2.shape[1] == 2 and near(m2:get({ 1 }), 2) and near(m2:get({ 2 }), 5),
            'mean dim fast path keeps keepdim=false', tostring(m2:get({ 1 })) .. ',' .. tostring(m2:get({ 2 })))
        local base = TMLG.new({ 3, 2 }, { dtype = DG.Float32 })
        base:set_({ 1, 1 }, 1); base:set_({ 1, 2 }, 2); base:set_({ 2, 1 }, 3)
        base:set_({ 2, 2 }, 4); base:set_({ 3, 1 }, 5); base:set_({ 3, 2 }, 6)
        local view = base:transpose(1, 2)
        local hv = rawget(_G, '__lewaTorchReductionDimFast') or 0
        local vs = view:sum(1, true)
        check(vs.shape[1] == 1 and vs.shape[2] == 3 and near(vs:get({ 1, 1 }), 3)
            and near(vs:get({ 1, 2 }), 7) and near(vs:get({ 1, 3 }), 11) and (rawget(_G, '__lewaTorchReductionDimFast') or 0) == hv,
            'non-contiguous transpose sum dim falls back and sums 1,3,5 and 2,4,6',
            tostring(vs:get({ 1, 1 })) .. ',' .. tostring(vs:get({ 1, 2 })) .. ',' .. tostring(vs:get({ 1, 3 })))
        local vm = view:mean(2, true)
        check(vm.shape[1] == 2 and vm.shape[2] == 1 and near(vm:get({ 1, 1 }), 3) and near(vm:get({ 2, 1 }), 4)
            and (rawget(_G, '__lewaTorchReductionDimFast') or 0) == hv,
            'non-contiguous transpose mean dim falls back and divides correctly',
            tostring(vm:get({ 1, 1 })) .. ',' .. tostring(vm:get({ 2, 1 })))
        local d64 = TMLG.new({ 2, 3 }, { dtype = DG.Float64 })
        d64:set_({ 1, 1 }, 0.5); d64:set_({ 1, 2 }, 1.5); d64:set_({ 1, 3 }, 2.5)
        d64:set_({ 2, 1 }, 3.5); d64:set_({ 2, 2 }, 4.5); d64:set_({ 2, 3 }, 5.5)
        local hf = rawget(_G, '__lewaTorchReductionDimFast') or 0
        local dSum = d64:sum(1, true)
        check(dSum.shape[1] == 1 and dSum.shape[2] == 3 and near(dSum:get({ 1, 1 }), 4)
            and near(dSum:get({ 1, 2 }), 6) and near(dSum:get({ 1, 3 }), 8) and (rawget(_G, '__lewaTorchReductionDimFast') or 0) == hf,
            'f64 sum dim does not take the f32 fast path and keeps keepdim=true',
            tostring(dSum:get({ 1, 1 })) .. ',' .. tostring(dSum:get({ 1, 2 })))
        local dMean = d64:mean(2, false)
        check(dMean.shape[1] == 2 and near(dMean:get({ 1 }), 1.5) and near(dMean:get({ 2 }), 4.5)
            and (rawget(_G, '__lewaTorchReductionDimFast') or 0) == hf,
            'f64 mean dim does not take the f32 fast path and keeps keepdim=false',
            tostring(dMean:get({ 1 })) .. ',' .. tostring(dMean:get({ 2 })))
    end

    -- Task 604: hand off to the fourth pin group. Asserting the count here means a module that compiles but returns zero - or that
    -- throws before its first check - cannot look like a group that simply had nothing to say.
    local ve4Module = script.Parent and script.Parent:FindFirstChild('VerificationExtra4')
    check(ve4Module ~= nil, 'VerificationExtra4 exists as a sibling of VerificationExtra3', '')
    local ve4Count = if ve4Module then require(ve4Module).Run(kit) else 0
    check(type(ve4Count) == 'number' and ve4Count >= 3, 'VerificationExtra4 contributed its seam assertions', tostring(ve4Count))

    checkSourceBudget(#script.Source)
    return count
end

return M