--!strict
--!optimize 2
local TypesMod = require(script.Parent.Types)
--//////////////////////////////////////////////////////////////
-- VerificationFastPaths  extracted from Verification (task 301).
--
-- Fast-path pin group moved out of the main suite to stay under the
-- 200,000-char ModuleScript.Source cap. Receives helpers as a KIT table so
-- it never requires Verification back (cycle).
--
-- Called as: require(script.Parent.VerificationFastPaths)(kit)
--//////////////////////////////////////////////////////////////
local LewaTorch = require(script.Parent)

type Kit = { [string]: TypesMod.RuntimeValue }

return function(kit: Kit)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local expectVals = kit.expectVals
    local expectItem = kit.expectItem
    local expectOk = kit.expectOk
    local ectx = kit.ectx
    local shapeStr = kit.shapeStr
    -- Task 308: an under-filled kit names the field instead of failing at nil.
    assert(kit.check ~= nil, "VERIFY_KIT is missing helpers: check (nil)")
    ;(kit.check :: (TypesMod.RuntimeValue, TypesMod.RuntimeValue) -> ())(kit, { "expect", "expectVals", "expectItem", "expectOk", "ectx", "shapeStr", "num", "hits", "ab", "mk", "mkDtype", "Enums", "Functional", "Tensor", "Types" })
    assert(#script.Source <= 150000, "source budget exceeded: " .. #script.Source .. " > 150000 (task 316)")    local num = kit.num
    local hits = kit.hits
    local ab = kit.ab
    local mk = kit.mk
    local mkDtype = kit.mkDtype
    local Enums = kit.Enums
    local Functional = kit.Functional
    local Tensor = kit.Tensor
    local Types = kit.Types
        -- 272: masked_select span path
        local tm = Tensor.new({ 2, 2 })
        tm:set_({ 1, 1 }, 1)
        tm:set_({ 1, 2 }, 2)
        tm:set_({ 2, 1 }, 3)
        tm:set_({ 2, 2 }, 4)
        local mm = Tensor.new({ 2, 2 })
        mm:zero_()
        mm:set_({ 1, 1 }, 1)
        mm:set_({ 2, 2 }, 1)
        rawset(_G, "__lewaTorchMaskedSelectFast", 0)
        local selF = tm:masked_select(mm)
        expect((rawget(_G, "__lewaTorchMaskedSelectFast") or 0) == 1, "masked_select: contiguous f32 mask takes the span fast path")
        expect(selF.numel == 2 and selF:get({ 1 }) == 1 and selF:get({ 2 }) == 4, "masked_select: partial mask selects in row-major order")
        local sb = Tensor.new({ 4, 4 })
        sb:zero_()
        local mb = Tensor.new({ 4, 4 })
        mb:fill_(1)
        rawset(_G, "__lewaTorchMaskedSelectFast", 0)
        local selS = sb:t():masked_select(mb)
        expect((rawget(_G, "__lewaTorchMaskedSelectFast") or 0) == 0, "masked_select: a strided input takes the loop, not the fast path")
        expect(selS.numel == 16, "masked_select: all-ones mask selects everything")
        local me = Tensor.new({ 2, 2 })
        me:zero_()
        expect(tm:masked_select(me).numel == 0, "masked_select: an all-zero mask selects nothing")
        rawset(_G, "__lewaTorchMaskedSelectFast", nil)

        -- 273: cross_entropy ignore_index rows are zeroed by memset, with grad parity
        -- Task 276: the fallback now honours ignore_index/label_smoothing on non-contiguous
        -- logits, so this block pins the fused path and the new fallback pins live below.
        -- built by hand: mean over the two valid rows of -log_softmax at the target.
        local FuncPins = require(script.Parent.NN.Functional)
        local EnumsPins = require(script.Parent.Types).Enums
        local lx = Tensor.new({ 3, 3 })
        lx:set_({ 1, 1 }, 0.1)
        lx:set_({ 1, 2 }, 0.2)
        lx:set_({ 1, 3 }, 0.3)
        lx:set_({ 2, 1 }, 5.0)
        lx:set_({ 2, 2 }, -5.0)
        lx:set_({ 2, 3 }, 0.0)
        lx:set_({ 3, 1 }, 0.3)
        lx:set_({ 3, 2 }, 0.1)
        lx:set_({ 3, 3 }, 0.2)
        local tg = Tensor.new({ 3 }, { dtype = Enums.DType.Int64 })
        tg:set_({ 1 }, 1)
        tg:set_({ 2 }, 99)
        tg:set_({ 3 }, 3)
        local lp = FuncPins.log_softmax(lx, 2)
        local refLoss = ((-lp:get({ 1, 1 })) + (-lp:get({ 3, 3 }))) / 2
        local fused = FuncPins.cross_entropy(lx, tg, { ignore_index = 99 }):item()
        expect(math.abs(fused - refLoss) < 1e-6, "cross_entropy: ignore_index mean matches the two-row hand reference")
        local g1 = Tensor.new({ 1 })
        g1:fill_(1)
        local xf = lx:clone()
        xf.requires_grad = true
        FuncPins.cross_entropy(xf, tg, { ignore_index = 99 }):backward(g1)
        local gFast = xf.grad
        local p11, p12, p13 = math.exp(lp:get({ 1, 1 })), math.exp(lp:get({ 1, 2 })), math.exp(lp:get({ 1, 3 }))
        local want = { (p11 - 1) / 2, p12 / 2, p13 / 2 }
        local worst = 0
        for j = 1, 3 do
            worst = math.max(worst, math.abs(gFast:get({ 1, j }) - want[j]))
        end
        expect(worst < 1e-6, "cross_entropy: valid-row grad matches (p - onehot)/validRows, worst " .. tostring(worst))
        local ignoredSum = 0
        for j = 1, 3 do
            ignoredSum += math.abs(gFast:get({ 2, j }))
        end
        expect(ignoredSum == 0, "cross_entropy: ignore_index rows carry exactly zero grad")

        -- 276: the fallback must honour label_smoothing/ignore_index on NON-CONTIGUOUS logits
        -- (the fused kernel declines those, and the old fallback simply errored).
        local lxt = lx:t()
        local lxc = Tensor.new({ 3, 3 })
        for pi = 1, 3 do
            for pj = 1, 3 do
                lxc:set_({ pi, pj }, lxt:get({ pi, pj }))
            end
        end

        local optS = { label_smoothing = 0.1, ignore_index = 99 }
        local okS, sloss = pcall(function()
            return FuncPins.cross_entropy(lxt, tg, optS)
        end)

        expect(okS, "cross_entropy: non-contiguous logits honour label_smoothing/ignore_index (" .. tostring(sloss) .. ")")
        if okS then
            local closs = FuncPins.cross_entropy(lxc, tg, optS)

            expect(
                math.abs(sloss:item() - closs:item()) < 1e-6,
                "cross_entropy: strided loss matches contiguous, " .. tostring(sloss:item()) .. " vs " .. tostring(closs:item())
            )

            local gs = Tensor.new({ 1 })
            gs:fill_(1)

            local xv = lx:t()
            xv.requires_grad = true
            FuncPins.cross_entropy(xv, tg, optS):backward(gs)

            local xcc = lxc:clone()
            xcc.requires_grad = true
            FuncPins.cross_entropy(xcc, tg, optS):backward(gs)

            local gWorst, gIgnored = 0, 0
            for pi = 1, 3 do
                for pj = 1, 3 do
                    local a = xv.grad:get({ pi, pj })
                    local b = xcc.grad:get({ pi, pj })
                    gWorst = math.max(gWorst, math.abs(a - b))
                    if pi == 2 then
                        gIgnored = math.max(gIgnored, math.abs(a), math.abs(b))
                    end
                end
            end

            expect(gWorst < 1e-6, "cross_entropy: strided grad matches contiguous, worst " .. tostring(gWorst))
            expect(gIgnored == 0, "cross_entropy: strided ignore_index row carries exactly zero grad")
        end

        -- 277: an invalid option must be rejected on BOTH paths. The fused kernel
        -- declines it (falling back); the fallback must raise rather than compute.
        local okBadFused = pcall(function()
            return FuncPins.cross_entropy(lx, tg, { label_smoothing = 2 })
        end)
        local okBadSlow = pcall(function()
            return FuncPins.cross_entropy(lx:t(), tg, { label_smoothing = 2 })
        end)

        expect(not okBadFused, "cross_entropy: rejects label_smoothing >= 1 (contiguous)")
        expect(not okBadSlow, "cross_entropy: rejects label_smoothing >= 1 (non-contiguous)")

        -- Every row ignored: the valid count is zero, so the loss is zero (no 0/0).
        local tgAll = Tensor.new({ 3 }, { dtype = EnumsPins.DType.Int64 })
        for pi = 1, 3 do
            tgAll:set_({ pi }, 99)
        end

        local okAll, allLoss = pcall(function()
            return FuncPins.cross_entropy(lx:t(), tgAll, { ignore_index = 99 })
        end)

        expect(okAll and allLoss:item() == 0, "cross_entropy: all rows ignored gives exactly 0 on the slow path")

        -- 275/271: the Embedding cache contract. A repeated forward over the same
        -- tensor hits the cache and is identical; a write through a VIEW leaves
        -- _version alone but bumps the storage handle's _hver, so the next forward
        -- recomputes; the NoCache kill switch returns the same values and never
        -- counts a hit.
        local MInit = require(script.Parent.Modules.init)
        local E = MInit.Embedding.new(8, 4)
        local idx = Tensor.new({ 4 })
        for i = 1, 4 do
            idx:set_({ i }, i)
        end
        local o1 = E:forward(idx)
        local hits0 = rawget(_G, "__lewaTorchEmbeddingCacheHits") or 0
        local o2 = E:forward(idx)
        local hits1 = rawget(_G, "__lewaTorchEmbeddingCacheHits") or 0
        expect(hits1 == hits0 + 1, "Embedding: a repeated forward over the same tensor hits the index cache")
        expect(o1:sub(o2):abs():max():item() == 0, "Embedding: a repeated forward over the same tensor is identical")
        local idxAny = idx :: TypesMod.RuntimeValue
        local v0 = idxAny._version
        local h0 = idxAny._storageHandle._hver or 0
        local view = idx:narrow(1, 1, 1)
        view:set_({ 1 }, 8)
        local v1 = idxAny._version
        local h1 = idxAny._storageHandle._hver or 0
        expect(v1 == v0, "Embedding: a write through a view leaves the tensor's _version unchanged")
        expect(h1 > h0, "Embedding: a write through a view bumps the storage handle's _hver")
        local o3 = E:forward(idx)
        expect(o3:sub(o1):abs():max():item() > 0, "Embedding: a write through a view invalidates the index cache")
        local hits2 = rawget(_G, "__lewaTorchEmbeddingCacheHits") or 0
        expect(hits2 == hits1, "Embedding: the forward after a view write recomputes instead of hitting the cache")
        local prevNoCache = rawget(_G, "__lewaTorchEmbeddingNoCache")
        rawset(_G, "__lewaTorchEmbeddingNoCache", true)
        local okNoCache, o4 = pcall(function()
            return E:forward(idx)
        end)
        rawset(_G, "__lewaTorchEmbeddingNoCache", prevNoCache)
        expect(okNoCache and o4:sub(o3):abs():max():item() == 0, "Embedding: NoCache returns the same values as the cached path")
        local hits3 = rawget(_G, "__lewaTorchEmbeddingCacheHits") or 0
        expect(hits3 == hits2, "Embedding: NoCache never increments the cache hit counter")

        -- 274: reshape on a contiguous Int64 tensor is a VIEW (same storage handle,
        -- same offset and dtype; a write through it is visible in the base). A
        -- transposed Int64 view is non-contiguous, so reshape materialises a copy
        -- that never shares storage with the base.
        local i64 = Tensor.new({ 2, 3 }, { dtype = Enums.DType.Int64 })
        for i = 1, 6 do
            i64:set_({ math.floor((i - 1) / 3) + 1, ((i - 1) % 3) + 1 }, i * 10)
        end
        local i64Any = i64 :: TypesMod.RuntimeValue
        local flat64 = i64:reshape({ 6 })
        local flatAny = flat64 :: TypesMod.RuntimeValue
        expect(rawequal(i64Any._storageHandle, flatAny._storageHandle), "reshape Int64: a contiguous reshape is a view (same storage handle)")
        expect(flatAny.dtype == Enums.DType.Int64 and flatAny.offset == i64Any.offset, "reshape Int64: the view keeps dtype and offset")
        flat64:set_({ 1 }, 99)
        expect(i64:get({ 1, 1 }) == 99, "reshape Int64: a write through the view is visible in the base tensor")
        local tr64 = i64:t()
        local trAny = tr64 :: TypesMod.RuntimeValue
        local trFlat = tr64:reshape({ 6 })
        local trFlatAny = trFlat :: TypesMod.RuntimeValue
        expect(not rawequal(trAny._storageHandle, trFlatAny._storageHandle), "reshape Int64: a transposed reshape does not share storage")
        expect(trFlat:is_contiguous() and trFlat:get({ 1 }) == 99 and trFlat:get({ 2 }) == 40, "reshape Int64: a transposed reshape materialises logical order")
        trFlat:set_({ 1 }, 7)
        expect(i64:get({ 1, 1 }) == 99, "reshape Int64: a write through a transposed reshape does not touch the base")

        -- 279: fill_(0)'s memset path claims every dtype's zero is all-zero bytes.
        -- Bool false is 0x00 and Int64 0 is eight zero bytes; numel 16 keeps the
        -- tensors above the <= 8 direct-writer branch so the dense memset runs.
        local bz = Tensor.new({ 16 }, { dtype = Enums.DType.Bool })
        bz:fill_(1)
        local bOne = true
        for i = 1, 16 do
            if bz:get({ i }) ~= 1 then bOne = false end
        end
        bz:fill_(0)
        local bZero = true
        for i = 1, 16 do
            if bz:get({ i }) ~= 0 then bZero = false end
        end
        expect(bOne and bZero, "fill_ Bool: fill_(1) reads 1, fill_(0) memset reads false (0)")
        local qz = Tensor.new({ 16 }, { dtype = Enums.DType.Int64 })
        qz:fill_(7)
        local qSeven = true
        for i = 1, 16 do
            if qz:get({ i }) ~= 7 then qSeven = false end
        end
        qz:fill_(0)
        local qZero = true
        for i = 1, 16 do
            if qz:get({ i }) ~= 0 then qZero = false end
        end
        expect(qSeven and qZero, "fill_ Int64: fill_(7) reads 7, fill_(0) memset reads 0")

        -- 279: a strided view with holes (stride 2 -> CoversWholeRange false) must
        -- take the per-element loop, not memset the superset byte range: the
        -- unviewed siblings keep their values.
        local StrideMod = require(script.Parent.Core.Tensor.Stride)
        local bv = Tensor.new({ 16 }, { dtype = Enums.DType.Bool })
        bv:fill_(1)
        local bView = bv[{ 1, 16, 2 }]
        expect(bView.numel == 8 and not bView:is_contiguous() and not StrideMod.CoversWholeRange(bView), "fill_ strided Bool view: stride 2, holes (CoversWholeRange false)")
        bView:fill_(0)
        local bViewZero, bSibOne = true, true
        for i = 1, 16 do
            local v = bv:get({ i })
            if i % 2 == 1 then
                if v ~= 0 then bViewZero = false end
            elseif v ~= 1 then
                bSibOne = false
            end
        end
        expect(bViewZero and bSibOne, "fill_ strided Bool view: loop zeroes only the viewed elements, siblings stay 1")
        local qv = Tensor.new({ 16 }, { dtype = Enums.DType.Int64 })
        qv:fill_(5)
        local qView = qv[{ 1, 16, 2 }]
        expect(qView.numel == 8 and not qView:is_contiguous() and not StrideMod.CoversWholeRange(qView), "fill_ strided Int64 view: stride 2, holes (CoversWholeRange false)")
        qView:fill_(0)
        local qViewZero, qSibFive = true, true
        for i = 1, 16 do
            local v = qv:get({ i })
            if i % 2 == 1 then
                if v ~= 0 then qViewZero = false end
            elseif v ~= 5 then
                qSibFive = false
            end
        end
        expect(qViewZero and qSibFive, "fill_ strided Int64 view: loop zeroes only the viewed elements, siblings stay 5")

        -- 291: the two readFlat reason codes recorded but never asserted on.
        -- `strided`: a 2-D strided target on the ignore_index slow path, with
        -- strided logits forcing the fallback. `error`: a fake storage whose
        -- GetSpans raises -> __lewaTorchCEFlatErr holds the message.
        local CEL291 = require(script.Parent.NN.Losses)
        local XS291 = Tensor.new({ 2, 4, 3 })
        for pi = 1, 2 do
            for pj = 1, 4 do
                for pk = 1, 3 do
                    XS291:set_({ pi, pj, pk }, (pi + pj + pk) * 0.01)
                end
            end
        end
        local XP291 = XS291:permute({ 1, 3, 2 })
        local TBase291 = Tensor.new({ 3, 2 }, { dtype = Enums.DType.Int64 })
        for pi = 1, 3 do
            for pj = 1, 2 do
                TBase291:set_({ pi, pj }, ((pi + pj) % 4) + 1)
            end
        end
        local T291s = TBase291:t()
        local okS291, lossS291 = pcall(function()
            return CEL291.cross_entropy(XP291, T291s, { ignore_index = 99 })
        end)
        local reasonsS291 = rawget(_G, "__lewaTorchCEFlatReasons")
        expect(okS291 and lossS291 ~= nil, "cross_entropy: strided 2-D target on the ignore_index slow path returns a loss (task 291)")
        expect(rawget(_G, "__lewaTorchCEFlatLast") == "strided", "cross_entropy: strided target records the strided reason (task 291), got=" .. tostring(rawget(_G, "__lewaTorchCEFlatLast")))
        expect(type(reasonsS291) == "table" and (reasonsS291.strided or 0) >= 1, "cross_entropy: __lewaTorchCEFlatReasons counts strided (task 291)")
        local TE291 = Tensor.new({ 2, 3 })
        for pi = 1, 2 do
            for pj = 1, 3 do
                TE291:set_({ pi, pj }, ((pi + pj) % 4) + 1)
            end
        end
        local hErr291 = (TE291 :: TypesMod.RuntimeValue)._storageHandle
        local savedStorage291 = hErr291.storage
        hErr291.storage = { GetSpans = function() error("fake storage: GetSpans raised (task 291)") end }
        rawset(_G, "__lewaTorchCEFlatErr", nil)
        local okE291 = pcall(function()
            return CEL291.cross_entropy(XP291, TE291, { ignore_index = 99 })
        end)
        hErr291.storage = savedStorage291
        local reasonsE291 = rawget(_G, "__lewaTorchCEFlatReasons")
        local err291 = tostring(rawget(_G, "__lewaTorchCEFlatErr"))
        expect(not okE291, "cross_entropy: the fake-storage call fails after readFlat declines with error (task 291)")
        expect(type(reasonsE291) == "table" and (reasonsE291.error or 0) >= 1, "cross_entropy: __lewaTorchCEFlatReasons counts error (task 291)")
        expect(string.find(err291, "fake storage", 1, true) ~= nil, "cross_entropy: __lewaTorchCEFlatErr holds the GetSpans message (task 291), got=" .. err291)
        expect(rawget(_G, "__lewaTorchCEFlatLast") == "error", "cross_entropy: the last reason after the failing readFlat is error (task 291), got=" .. tostring(rawget(_G, "__lewaTorchCEFlatLast")))

        -- 328: pin Diagnostics.Reindent itself: convert, the two refusals and the
        -- convertReport accounting, so a future edit cannot silently break the tool.
        local RD328 = require(script.Parent.Diagnostics.Reindent)
        local src328 = "local a = 1\nif a then\n    local b = 2\n\n        local c = 3\n\tlocal d = 4\nend\n"
        local want328 = "local a = 1\nif a then\n\tlocal b = 2\n\n\t\tlocal c = 3\n\tlocal d = 4\nend\n"
        local conv328 = RD328.convert(src328)
        expect(conv328 == want328, "Reindent.convert: 4/8-space runs become 1/2 tabs, blank line and existing tab kept, trailing newline kept")
        expect(RD328.convert(conv328) == conv328, "Reindent.convert: round-trip is idempotent")
        local rep328 = RD328.convertReport(src328)
        expect(rep328.ok and rep328.source == want328 and rep328.before == #src328 and rep328.after == #want328 and rep328.saved == #src328 - #want328, "Reindent.convertReport: ok report carries source, before, after and saved")
        local lb328 = "local s = [[\n    keep these spaces\n]]\n"
        local rlb328 = RD328.convertReport(lb328)
        expect(not rlb328.ok and rlb328.reason == "source contains a long-bracket string; indentation inside it is significant" and rlb328.source == lb328 and rlb328.saved == 0, "Reindent.convertReport: refuses a long-bracket source with its pinned reason, source unchanged")
        local rlb2_328 = RD328.convertReport("local s = [=[\n    keep\n]=]\n")
        expect(not rlb2_328.ok and rlb2_328.reason == "source contains a long-bracket string; indentation inside it is significant", "Reindent.convertReport: refuses a level-1 long bracket too")
        local bad328 = "local ok = 1\n    local bad = = 2\n"
        local rbad328 = RD328.convertReport(bad328)
        expect(not rbad328.ok and string.find(rbad328.reason, "reindented source does not compile: ", 1, true) == 1 and rbad328.source == bad328 and rbad328.saved == 0, "Reindent.convertReport: refuses a non-compiling result and names the compile error")

        -- 268: cross_entropy with NO options on a non-contiguous [B,C] logits
        -- view takes the fallback (log_softmax -> nll_loss); it must equal the
        -- fused path numerically, loss and gradient.
        local base268 = Tensor.new({ 16, 8 })
        for i = 1, 16 do
            for j = 1, 8 do
                base268:set_({ i, j }, ((i * 5 + j * 3) % 11) * 0.07 - 0.3)
            end
        end
        local xB268 = base268:t()
        local xF268 = xB268:contiguous()
        local t268 = Tensor.new({ 8 }, { dtype = Enums.DType.Int64 })
        for i = 1, 8 do
            t268:set_({ i }, ((i * 3) % 16) + 1)
        end
        expect(not xB268:is_contiguous() and xF268:is_contiguous() and xB268.shape[1] == 8 and xB268.shape[2] == 16, "cross_entropy: fallback input is a non-contiguous [B,C] view and fused input is its contiguous copy")
        local lF268 = CEL291.cross_entropy(xF268, t268)
        local lB268 = CEL291.cross_entropy(xB268, t268)
        expect(math.abs(lF268:item() - lB268:item()) < 1e-5, "cross_entropy: no-options fallback equals the fused path (loss), d=" .. tostring(math.abs(lF268:item() - lB268:item())))
        local gF268 = xF268:clone()
        gF268.requires_grad = true
        local base2_268 = base268:clone()
        local gB268 = base2_268:t()
        gB268.requires_grad = true
        CEL291.cross_entropy(gF268, t268):backward()
        CEL291.cross_entropy(gB268, t268):backward()
        local dGrad268 = -1
        if gF268.grad ~= nil and gB268.grad ~= nil then
            dGrad268 = gF268.grad:sub(gB268.grad):abs():max():item()
        end
        expect(dGrad268 >= 0 and dGrad268 < 1e-5, "cross_entropy: no-options fallback equals the fused path (gradient), d=" .. tostring(dGrad268))

        -- 356: IsContiguous edge cases.
        local Stride356 = require(script.Parent.Core.Tensor.Stride)
        do
            local vals356 = {}
            for i = 1, 12 do vals356[i] = i end
            local a356 = LewaTorch.tensor(vals356, { 4, 1, 3 })
            local v356 = a356:permute({ 1, 3, 2 })
            local flat356 = v356:reshape({ 12 })
            local sameVals = true
            for i = 1, 12 do
                if flat356:get({ i }) ~= i then sameVals = false end
            end
            expect(Stride356.IsContiguous({ 4, 3, 1 }, { 3, 1, 3 }), "IsContiguous: a size-1 dim carries an arbitrary stride and is ignored (task 356)")
            expect(v356:is_contiguous() and v356:contiguous() == v356 and sameVals, "IsContiguous: permuted {4,1,3} view with size-1 stride 3 is contiguous and contiguous() returns itself (task 356)")
            local z1_356 = LewaTorch.zeros({ 2, 0 })
            local z2_356 = LewaTorch.zeros({ 0, 3 }):t()
            expect(Stride356.IsContiguous({ 2, 0 }, { 0, 1 }) and Stride356.IsContiguous({ 3, 0 }, { 1, 3 }) and Stride356.IsContiguous({ 0, 2 }, { 1, 0 }), "IsContiguous: an empty tensor is contiguous for any strides, including a transposed empty view (task 356)")
            expect(z1_356:is_contiguous() and z2_356:is_contiguous(), "IsContiguous: zero-element tensor and its transpose report contiguous (task 356)")
            local base356 = LewaTorch.tensor({ 10, 20, 30, 40, 50, 60, 70, 80 }, { 8 })
            local nv356 = base356:narrow(1, 3, 4)
            local c356 = nv356:contiguous()
            local cv = c356:to_table()
            expect(Stride356.IsContiguous({ 4 }, { 1 }) and nv356:is_contiguous() and nv356.offset ~= 0, "IsContiguous: an offset slice with unit strides is contiguous, contiguity is a strides question (task 356)")
            expect(c356 ~= nv356 and c356.offset == 0 and cv[1] == 30 and cv[4] == 60, "contiguous(): an offset slice still copies to offset 0 with the same values (task 356)")
            -- 356a: CoversWholeRange shares IsContiguous's density rules.
            local dense356a = { shape = { 2, 4, 1 }, strides = { 4, 1, 4 }, numel = 8 }
            expect(Stride356.IsContiguous({ 2, 4, 1 }, { 4, 1, 4 }) and Stride356.CoversWholeRange(dense356a), "CoversWholeRange: skips size-1 dims like IsContiguous (task 356a)")
            local empty356a = { shape = { 2, 0 }, strides = { 0, 1 }, numel = 0 }
            expect(Stride356.CoversWholeRange(empty356a), "CoversWholeRange: an empty tensor is dense like IsContiguous (task 356a)")
            -- 312a: a permuted 3-D dense view uses the generalized dense-block walk.
            local base312a = LewaTorch.zeros({ 16, 32, 64 })
            local flat312a = base312a:reshape({ 32768 })
            for i = 1, 32768 do flat312a:set_({ i }, ((i * 37) % 101) / 7 - 3) end
            local view312a = base312a:permute({ 2, 3, 1 })
            local h0 = rawget(_G, "__lewaTorchCloneFastHits") or 0
            local fast312a = view312a:clone()
            local h1 = rawget(_G, "__lewaTorchCloneFastHits") or 0
            expect(h1 == h0 + 1, "permuted 3-D clone takes the generalized dense fast path (task 312a)", tostring(h0) .. "->" .. tostring(h1))
            rawset(_G, "__lewaTorchCloneNoFast", true)
            local slow312a = view312a:clone()
            rawset(_G, "__lewaTorchCloneNoFast", nil)
            local bad312a = 0
            local ff312a, ss312a = fast312a:reshape({ 32768 }), slow312a:reshape({ 32768 })
            for i = 1, 32768 do
                local d = math.abs(ff312a:get({ i }) - ss312a:get({ i }))
                if d > bad312a then bad312a = d end
            end
            expect(bad312a == 0, "permuted 3-D fast clone agrees with the generic kill-switch path (task 312a)", tostring(bad312a))
            expect(fast312a:is_contiguous() and fast312a.shape[1] == 32 and fast312a.shape[2] == 64 and fast312a.shape[3] == 16, "permuted 3-D clone keeps contiguous shape (task 312a)", "")
        end
end

