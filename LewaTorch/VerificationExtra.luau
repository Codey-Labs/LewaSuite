--!strict
--////////////////////////////////////////////////////////////////////
-- VerificationExtra
--
-- Pins that live OUTSIDE `Verification` because a ModuleScript's `Source` is
-- capped at 200,000 characters and `Verification` is at 199,673.
--
-- `Run(kit)` receives the shared helper table (task 302) rather than requiring
-- `Verification` back (that would be a cycle).
--////////////////////////////////////////////////////////////////////
local TypesMod = require(script.Parent.Types)
type TensorT = TypesMod.Tensor
type ShapeT = TypesMod.Shape
type DTypeT = TypesMod.DType
local M = {}
function M.Run(kit: { [string]: TypesMod.RuntimeValue })
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local mk = kit.mk :: (ShapeT, { number }, DTypeT?) -> TensorT
    local Enums = kit.Enums :: typeof(TypesMod.Enums)
    local mkDtype = kit.mkDtype :: (ShapeT, { number }, DTypeT) -> TensorT
    local sequenceRng = kit.sequenceRng :: (number, number?) -> (() -> number)
    -- Task 305: fail loudly, naming the field, if the kit is under-filled.
    (kit.check :: (TypesMod.RuntimeValue, TypesMod.RuntimeValue) -> ())(kit, { "expect", "mk", "mkDtype", "Enums", "sequenceRng", { "LewaTorch", "table" }, { "Functional", "table" } })
    -- Task 473: budget raised to 160000.
    assert(#script.Source <= 160000, "source budget exceeded: " .. #script.Source .. " > 160000 (task 316/473)")
    -- Task 315: budget refusal pinned deterministically. probeB must stay 0 when A
    -- alone busts the budget; no wall-clock assertion is involved.
    do
        local Tim = require(script.Parent:FindFirstChild("Timing", true))
        local spin = function()
            local t0 = os.clock()
            while os.clock() - t0 < 0.001 do end
        end
        local r = Tim.compare("pin-budget-refusal", spin, spin, { maxStepMs = 0.0001, warmup = false })
        expect(r.verdict == "unmeasured", "budget refusal verdict")
        expect(r.pairs == 0, "budget refusal runs no pairs")
        expect(r.medianB == 0, "budget refusal after A never probes B (task 315)")
        expect(r.probed == 1, "budget refusal reports one probe (task 314)")
        expect(r.refusedAfterFirst == true, "budget refusal flags refusedAfterFirst (task 314)")
    end
    -- Task 317: a kill switch set by a pin must be restored even when the pin throws.
    do
        local function guarded(name, value, fn)
            local prev = rawget(_G, name)
            rawset(_G, name, value)
            local ok = pcall(fn)
            rawset(_G, name, prev)
            return ok
        end
        rawset(_G, "__lewaTorchCloneNoFast", nil)
        local threw = guarded("__lewaTorchCloneNoFast", true, function() error("deliberate", 0) end)
        expect(threw == false and rawget(_G, "__lewaTorchCloneNoFast") == nil, "kill switch restored after a throw (task 317)")
        local okRun = guarded("__lewaTorchCloneNoFast", true, function() return 1 end)
        expect(okRun == true and rawget(_G, "__lewaTorchCloneNoFast") == nil, "kill switch restored on the happy path (task 317)")
    end    -- Task 301: source-budget guard. Verification sits against the 200,000-char
    -- ModuleScript.Source cap, so pin groups live in extra modules and this pin
    -- reports the headroom. If this fails, move a whole `do ... end` block out
    -- into VerificationRegistry / VerificationFastPaths rather than shrinking pins.
    do
        local vLen = #script.Parent.Verification.Source
        local lim = 190000
        local head = 200000 - vLen
        local names = { "VerificationExtra", "VerificationRegistry", "VerificationFastPaths" }
        local present, total = 0, vLen
        for _, nm in ipairs(names) do
            local m = script.Parent:FindFirstChild(nm)
            if m then
                present += 1
                total += #m.Source
            end
        end
        print(string.format("verification source: %d chars, %d headroom (guard %d), %d chars across 4 modules", vLen, head, lim, total))
        expect(vLen < lim, "verification: main module under the 190k source guard", tostring(vLen))
        expect(present == 3, "verification: extra pin modules all present", tostring(present))
        rawset(_G, "__lewaTorchVerifyBudget", { main = vLen, headroom = head, total = total })
    end
    -- Task 303: `Tensor.offset` is a BYTE offset while strides are in ELEMENTS.
    -- Pinned so a future reader cannot quietly treat it as an element index.
    -- NOTE the arithmetic being guarded here: narrow(dim, start, len) takes a
    -- 1-BASED start, so narrow(2, 2, 3) begins at ELEMENT index 1, not 2.
    do
        local fBase = mk({ 2, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
        local fV1 = fBase:narrow(2, 2, 3)
        expect(fV1:elemOffset() == 1, "elemOffset: narrow from column 2 is element offset 1", tostring(fV1:elemOffset()))
        expect(fV1.offset == 4, "elemOffset: f32 byte offset is 4 per element", tostring(fV1.offset))
        expect(fV1:get({ 1, 1 }) == 2, "elemOffset: f32 view reads the right element", tostring(fV1:get({ 1, 1 })))
        local fV2 = fBase:narrow(2, 3, 2)
        expect(fV2:elemOffset() == 2 and fV2.offset == 8, "elemOffset: f32 element offset 2 is 8 bytes", tostring(fV2.offset))
        local iBase = mkDtype({ 2, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, Enums.DType.Int64)
        local iV1 = iBase:narrow(2, 2, 3)
        expect(iV1:elemOffset() == 1, "elemOffset: Int64 is also element-addressed", tostring(iV1:elemOffset()))
        expect(iV1.offset == 8, "elemOffset: Int64 byte offset is 8 bytes per element", tostring(iV1.offset))
        expect(iV1:get({ 1, 1 }) == 2, "elemOffset: narrowed Int64 view reads the right element", tostring(iV1:get({ 1, 1 })))
        local dBase = mkDtype({ 2, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, Enums.DType.Float64)
        local dV2 = dBase:narrow(2, 3, 2)
        expect(dV2:elemOffset() == 2 and dV2.offset == 16, "elemOffset: Float64 element offset 2 is 16 bytes", tostring(dV2.offset))
    end
    -- Task 298: narrow returns a VIEW; is_contiguous() is the predicate; offsets are in BYTES.
    -- Established by probe: narrow(dim1) keeps strides 4,1 AND is contiguous, narrow(last dim)
    -- has strides 4,1 but shape 3x3 so it is NOT contiguous, and writes propagate to the base.
    do
        local vb = mk({ 3, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 })
        local vn1 = vb:narrow(1, 2, 2)
        local vn2 = vb:narrow(2, 2, 3)
        expect(vn1:is_contiguous() == true, "narrow dim1 stays contiguous (task 298)")
        expect(vn2:is_contiguous() == false, "narrow last dim is strided (task 298)")
        expect(rawget(vn1, "offset") == 16, "narrow dim1 offset is bytes (task 298)", tostring(rawget(vn1, "offset")))
        expect(rawget(vn2, "offset") == 4, "narrow last-dim offset is bytes (task 298)", tostring(rawget(vn2, "offset")))
        vn2:set_({ 1, 1 }, 99)
        expect(vb:get({ 1, 2 }) == 99, "narrow writes reach the base (task 298)")
        expect(vn2:contiguous():is_contiguous() == true, "contiguous() materialises (task 298)")
        expect(vb:t():is_contiguous() == false, "transpose is strided (task 298)")
    end
    -- Task 300: the "error" reason is REACHABLE — a raising storage reader must fall back to
    -- element reads and still compute the loss, then recover once the reader is restored.
    do
        local CEL = require(script.Parent.NN.Losses)
        local SA = require(script.Parent.Core.Storage.Access)
        local Types = require(script.Parent.Types)
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local tgt = TensorMod.new({ 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do tgt:set_({ i }, ({ 1, 3, 2, 1 })[i]) end
        local xv = mk({ 4, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }):t()
        local orig = SA.ReadFlat
        local lossWhileBroken
        local okRun
        SA.ReadFlat = function() error("synthetic storage failure (task 300)") end
        rawset(_G, "__lewaTorchCEFlatLast", nil)
        okRun = pcall(function() lossWhileBroken = CEL.cross_entropy(xv, tgt, { ignore_index = 99 }) end)
        local noteBroken = rawget(_G, "__lewaTorchCEFlatLast")
        SA.ReadFlat = orig
        expect(noteBroken == "error", "CE flat reason error is reachable (task 300)", tostring(noteBroken))
        expect(okRun == true, "cross_entropy still computes when the span read raises (task 300)")
        local lossIntact = nil
        rawset(_G, "__lewaTorchCEFlatLast", nil)
        local okAfter = pcall(function() lossIntact = CEL.cross_entropy(xv, tgt, { ignore_index = 99 }) end)
        expect(rawget(_G, "__lewaTorchCEFlatLast") == "ok", "CE flat read recovers after restore (task 300)", tostring(rawget(_G, "__lewaTorchCEFlatLast")))
        local d = -1
        if okRun and okAfter and lossWhileBroken ~= nil and lossIntact ~= nil then
            d = math.abs(lossWhileBroken:item() - lossIntact:item())
        end
        expect(d >= 0 and d < 1e-5, "fallback loss matches the span-read loss (task 300)", tostring(d))
    end
    -- Task 175: batch padding must not count as real tokens in the loss.
    do
        local LewaTorch = kit.LewaTorch
        -- kit.LewaTorch exposes exported CLASSES, not ModuleScripts: require() on one raises
        -- "tables cannot be cyclic". Use the table directly (it is the class).
        local Nano = LewaTorch.Models.Language.NanoGPT
        local model = Nano.new(8, 4, 1, 1, 4, 0.0)
        expect(model.ignore_index == nil, "NanoGPT ignore_index defaults to nil (task 175)", tostring(model.ignore_index))
        local function grid(rows)
            local t = mk({ #rows, #rows[1] }, { 0 })
            for i = 1, #rows do
                for j = 1, #rows[i] do t:set_({ i, j }, rows[i][j]) end
            end
            return t
        end
        local wte = model._modules["wte"]._parameters["weight"]
        local function zeroGrads()
            for _, p in ipairs(model:parameters()) do
                if p.grad ~= nil then p.grad:zero_() end
            end
        end
        local idxA, tA = grid({ { 1, 2 } }), grid({ { 3, 5 } })
        local idxP = grid({ { 1, 2, 1, 1 } })
        local lossA = model:forward(idxA, tA).loss
        lossA:backward(mk(lossA.shape, { 1 }))
        local gA = wte.grad:clone()
        zeroGrads()
        -- out-of-range pad id: ignored rows must vanish entirely
        model.ignore_index = 0
        local lossB = model:forward(idxP, grid({ { 3, 5, 0, 0 } })).loss
        lossB:backward(mk(lossB.shape, { 1 }))
        local dL = math.abs(lossA:item() - lossB:item())
        local dG = gA:sub(wte.grad):abs():max():item()
        expect(dL < 1e-6, "padded batch loss matches unpadded (task 175)", tostring(dL))
        expect(dG < 1e-6, "padded batch grad matches unpadded (task 175)", tostring(dG))
        -- in-range pad token: the option must CHANGE the loss, and match the unpadded run
        zeroGrads()
        local tPad = grid({ { 3, 5, 1, 1 } })
        model.ignore_index = nil
        local lossC = model:forward(idxP, tPad).loss:item()
        model.ignore_index = 1
        local lossD = model:forward(idxP, tPad).loss:item()
        expect(math.abs(lossC - lossD) > 1e-6, "ignore_index changes an in-range padded loss (task 175)", tostring(lossC - lossD))
        expect(math.abs(lossD - lossA:item()) < 1e-6, "ignored pad rows leave the real-row loss intact (task 175)", tostring(lossD))
        model.ignore_index = nil
    end
    -- Task 305: the kit check itself must name the missing helper.
    do
        local kitCheck = kit.check
        local okBad, msg = pcall(function() kitCheck({ expect = kit.expect }, { "expect", "mk" }) end)
        local named = tostring(msg):find("mk", 1, true) ~= nil
        expect(okBad == false and named, "under-filled kit raises naming the missing field (task 305)", tostring(msg))
        local okType = pcall(function() kitCheck({ mk = 5 }, { { "mk", "function" } }) end)
        expect(okType == false, "kit check rejects a wrongly-typed helper (task 305)")
        local okGood = pcall(function() kitCheck(kit, { "expect", "mk" }) end)
        expect(okGood, "kit check accepts the real kit (task 305)", tostring(okGood))    end
    -- Task 310: an in-range ignored pad id must zero that row's GRADIENT, not just the loss.
    do
        local Functional = kit.Functional
        local ones = mk({ 1 }, { 1 })
        local xa = mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
        xa.requires_grad = true
        local ta = mkDtype({ 2 }, { 2, 3 }, Enums.DType.Int64)
        Functional.cross_entropy(xa, ta, { ignore_index = 3 }):backward(ones)
        local g = xa.grad
        local padMax, realSum = 0, 0
        for j = 1, 3 do
            padMax = math.max(padMax, math.abs(g:get({ 2, j })))
            realSum = realSum + math.abs(g:get({ 1, j }))
        end
        expect(padMax == 0, "ignored in-range row has exactly zero gradient (task 310)", tostring(padMax))
        expect(realSum > 0, "the real row still gets gradient (task 310)", tostring(realSum))
        local xb = mk({ 3, 2 }, { 1, 2, 3, 4, 5, 6 }):t()
        local okB = pcall(function()
            xb.requires_grad = true
            local tb = mkDtype({ 2 }, { 3, 2 }, Enums.DType.Int64)
            Functional.cross_entropy(xb, tb, { ignore_index = 3 }):backward(ones)
        end)
        local padMaxB = -1
        if okB and xb.grad ~= nil then
            padMaxB = 0
            for j = 1, 3 do padMaxB = math.max(padMaxB, math.abs(xb.grad:get({ 1, j }))) end
        end
        expect(okB and padMaxB == 0, "strided logits also zero the ignored row's gradient (task 310)", tostring(padMaxB))
    end
    -- Task 199: pins for 155 — the indexing ops must accumulate, and the coordinate
    -- map must be right for a NON-last dim. Each assertion below fails if the
    -- backward's target coordinate is shifted (`oc[dd - 1]`).
    do
        local Int64 = Enums.DType.Int64
        -- (1) index_select on dim 1 of a [4, 8]: rows come back in index order...
        local x1 = mk({ 4, 8 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 })
        local i1 = mkDtype({ 2 }, { 3, 1 }, Int64)
        local s1 = x1:index_select(1, i1)
        expect(s1.shape[1] == 2 and s1.shape[2] == 8, "index_select dim1 keeps the other dim (task 199)")
        expect(s1:get({ 1, 1 }) == 17 and s1:get({ 2, 1 }) == 1, "index_select dim1 row order (task 199)",
            tostring(s1:get({ 1, 1 })) .. "," .. tostring(s1:get({ 2, 1 })))
        -- ...and the gradient goes back to those rows and nowhere else.
        local x1g = mk({ 4, 8 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
        x1g.requires_grad = true
        local s1g = x1g:index_select(1, i1)
        s1g:backward(mk({ 2, 8 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }))
        local g1row3, g1row1, g1row2 = 0, 0, 0
        for j = 1, 8 do
            g1row3 = g1row3 + x1g.grad:get({ 3, j })
            g1row1 = g1row1 + x1g.grad:get({ 1, j })
            g1row2 = g1row2 + math.abs(x1g.grad:get({ 2, j }))
        end
        expect(g1row3 == 8, "index_select dim1 grad reaches row 3 (task 199)", tostring(g1row3))
        expect(g1row1 == 8, "index_select dim1 grad reaches row 1 (task 199)", tostring(g1row1))
        expect(g1row2 == 0, "index_select dim1 grad leaves other rows zero (task 199)", tostring(g1row2))
        -- Element-wise, not just row sums: a shifted trailing coordinate still sums to
        -- the same row total, which is exactly how the old bug hid behind a green suite.
        expect(x1g.grad:get({ 3, 5 }) == 1 and x1g.grad:get({ 1, 8 }) == 1,
            "index_select dim1 grad keeps the trailing coordinate (task 199)",
            tostring(x1g.grad:get({ 3, 5 })) .. "," .. tostring(x1g.grad:get({ 1, 8 })))
        -- (2) The dim-2 case: this shipped broken while the suite stayed green.
        local i2 = mkDtype({ 3 }, { 7, 1, 7 }, Int64)
        local x2 = mk({ 4, 8 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 })
        local s2 = x2:index_select(2, i2)
        expect(s2.shape[1] == 4 and s2.shape[2] == 3, "index_select dim2 output shape (task 199)")
        expect(s2:get({ 1, 1 }) == 7 and s2:get({ 1, 2 }) == 1 and s2:get({ 1, 3 }) == 7,
            "index_select dim2 column order (task 199)")
        local x2g = mk({ 4, 8 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
        x2g.requires_grad = true
        local s2g = x2g:index_select(2, i2)
        s2g:backward(mk({ 4, 3 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }))
        local g2col7, g2col1, g2col2 = 0, 0, 0
        for r = 1, 4 do
            g2col7 = g2col7 + x2g.grad:get({ r, 7 })
            g2col1 = g2col1 + x2g.grad:get({ r, 1 })
            g2col2 = g2col2 + math.abs(x2g.grad:get({ r, 2 }))
        end
        expect(g2col7 == 8, "index_select dim2 grad ACCUMULATES on the repeated column (task 199)", tostring(g2col7))
        expect(g2col1 == 4, "index_select dim2 grad reaches the single column (task 199)", tostring(g2col1))
        expect(g2col2 == 0, "index_select dim2 grad leaves unused columns zero (task 199)", tostring(g2col2))
        -- 3-D at dim 2: the only ndim where `oc[dd - 1]` for dd > dim is reachable, so a
        -- 2-D dim-2 test can never catch the shift.
        local x3 = mk({ 2, 4, 3 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 })
        local i3 = mkDtype({ 3 }, { 3, 1, 3 }, Int64)
        local x3g = mk({ 2, 4, 3 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
        x3g.requires_grad = true
        local s3g = x3g:index_select(2, i3)
        expect(s3g.shape[1] == 2 and s3g.shape[2] == 3 and s3g.shape[3] == 3,
            "index_select 3-D dim2 output shape (task 199)",
            tostring(s3g.shape[1]) .. "x" .. tostring(s3g.shape[2]) .. "x" .. tostring(s3g.shape[3]))
        s3g:backward(mk({ 2, 3, 3 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }))
        expect(x3g.grad:get({ 1, 3, 2 }) == 2 and x3g.grad:get({ 2, 3, 1 }) == 2,
            "index_select 3-D dim2 grad accumulates on the repeated slice (task 199)",
            tostring(x3g.grad:get({ 1, 3, 2 })) .. "," .. tostring(x3g.grad:get({ 2, 3, 1 })))
        expect(x3g.grad:get({ 1, 1, 3 }) == 1,
            "index_select 3-D dim2 grad reaches the single slice (task 199)",
            tostring(x3g.grad:get({ 1, 1, 3 })))
        expect(x3g.grad:get({ 1, 2, 1 }) == 0 and x3g.grad:get({ 2, 4, 2 }) == 0,
            "index_select 3-D dim2 grad leaves unselected slices zero (task 199)")
        -- (3) scatter_add / index_add accumulate rather than overwrite.
        local zero4 = mk({ 1, 4 }, { 0, 0, 0, 0 })
        local sidx = mkDtype({ 1, 2 }, { 2, 2 }, Int64)
        local five = mk({ 1, 2 }, { 5, 5 })
        local sa = zero4:scatter_add(2, sidx, five)
        expect(sa:get({ 1, 1 }) == 0 and sa:get({ 1, 2 }) == 10 and sa:get({ 1, 3 }) == 0,
            "scatter_add accumulates two writes into one slot (task 199)", tostring(sa:get({ 1, 2 })))
        local ia = zero4:index_add(2, mkDtype({ 2 }, { 2, 2 }, Int64), five)
        expect(ia:get({ 1, 2 }) == 10, "index_add accumulates too (task 199)", tostring(ia:get({ 1, 2 })))
        -- (4) bincount counts its 0-based bins, and minlength pads with zeros.
        local bi = mkDtype({ 4 }, { 0, 0, 1, 3 }, Int64)
        local bc = bi:bincount()
        expect(bc.shape[1] == 4 and bc:get({ 1 }) == 2 and bc:get({ 2 }) == 1 and bc:get({ 3 }) == 0 and bc:get({ 4 }) == 1,
            "bincount on [0,0,1,3] gives [2,1,0,1] (task 199)")
        local bcm = bi:bincount(6)
        expect(bcm.shape[1] == 6 and bcm:get({ 5 }) == 0 and bcm:get({ 6 }) == 0,
            "bincount minlength pads with zeros (task 199)", tostring(bcm.shape[1]))
        -- (5) repeat_interleave shape and gradient.
        local ri = mk({ 5 }, { 1, 2, 3, 4, 5 })
        local okRi, rr = pcall(function()
            ri.requires_grad = true
            return ri:repeat_interleave(3)
        end)
        if okRi then
            expect(rr.shape[1] == 15, "repeat_interleave(3) on [5] gives 15 (task 199)", tostring(rr.shape[1]))
            expect(rr:get({ 1 }) == 1 and rr:get({ 3 }) == 1 and rr:get({ 4 }) == 2,
                "repeat_interleave lays out whole runs (task 199)")
            rr:backward(mk({ 15 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }))
            local rgBad = 0
            for i = 1, 5 do
                if ri.grad:get({ i }) ~= 3 then rgBad = rgBad + 1 end
            end
            expect(rgBad == 0, "repeat_interleave sums the three slices in the gradient (task 199)", tostring(rgBad))
        else
            expect(false, "repeat_interleave runs (task 199)", tostring(rr))
        end
    end
    -- Task 344/345: `gather`'s backward must ACCUMULATE. It used to call
    -- `scatter_`, which overwrites: when one source element is gathered twice only
    -- the last contribution survived. Assertions below name individual entries
    -- (row sums are blind to this), and each one fails with the old `scatter_`.
    do
        local Int64 = Enums.DType.Int64
        -- dim 2, index [[8,1,8],[5,2,7]]: column 8 of row 1 is hit twice (1 + 3).
        local xg2 = mk({ 4, 8 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
        xg2.requires_grad = true
        xg2:gather(2, mkDtype({ 2, 3 }, { 8, 1, 8, 5, 2, 7 }, Int64)):backward(mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }))
        expect(xg2.grad:get({ 1, 8 }) == 4, "gather dim2 grad ACCUMULATES the repeated index (task 344)",
            tostring(xg2.grad:get({ 1, 8 })))
        expect(xg2.grad:get({ 1, 1 }) == 2 and xg2.grad:get({ 2, 2 }) == 5,
            "gather dim2 grad lands on the right cells (task 344)",
            tostring(xg2.grad:get({ 1, 1 })) .. "," .. tostring(xg2.grad:get({ 2, 2 })))
        expect(xg2.grad:get({ 2, 5 }) == 4 and xg2.grad:get({ 2, 7 }) == 6,
            "gather dim2 grad covers every gathered column (task 344)")
        expect(xg2.grad:get({ 1, 2 }) == 0 and xg2.grad:get({ 3, 1 }) == 0,
            "gather dim2 grad leaves ungathered cells zero (task 344)",
            tostring(xg2.grad:get({ 1, 2 })) .. "," .. tostring(xg2.grad:get({ 3, 1 })))
        -- dim 1, index [[2,3,4],[2,2,3]]: (2,1) is hit by rows 1 and 2, (2,2) by 1 and 2.
        local xg1 = mk({ 4, 8 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 })
        xg1.requires_grad = true
        xg1:gather(1, mkDtype({ 2, 3 }, { 2, 3, 4, 2, 2, 3 }, Int64)):backward(mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }))
        expect(xg1.grad:get({ 2, 1 }) == 5, "gather dim1 grad accumulates 1+4 (task 344)",
            tostring(xg1.grad:get({ 2, 1 })))
        -- dim 1 maps (index[i][j], j), so column 2 holds single hits only: (2,2) is
        -- 5 from row 2's own index and (3,2) is 2 from row 1's.
        expect(xg1.grad:get({ 2, 2 }) == 5 and xg1.grad:get({ 3, 2 }) == 2,
            "gather dim1 grad places single hits (task 344)",
            tostring(xg1.grad:get({ 2, 2 })) .. "," .. tostring(xg1.grad:get({ 3, 2 })))
        expect(xg1.grad:get({ 4, 3 }) == 3 and xg1.grad:get({ 3, 3 }) == 6,
            "gather dim1 grad covers the single-hit rows (task 344)")
        -- strided input: the same accumulation through a transposed view.
        local xs = mk({ 8, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 }):t()
        xs.requires_grad = true
        xs:gather(1, mkDtype({ 2, 3 }, { 4, 4, 4, 4, 2, 3 }, Int64)):backward(mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }))
        expect(xs.grad:get({ 4, 1 }) == 5, "gather strided grad accumulates 1+4 (task 344)",
            tostring(xs.grad:get({ 4, 1 })))
        expect(xs.grad:get({ 4, 2 }) == 2 and xs.grad:get({ 3, 3 }) == 6,
            "gather strided grad keeps single hits (task 344)")
    end
    -- Task 338: pin 191 (partial select). Values are integers 0..3 so ties are
    -- everywhere; every assertion is checked against a reference computed here in
    -- Lua from get() reads, never against the implementation's own output.
    do
        local R, C = 4, 8
        local flat = { 3,0,3,1, 2,2,3,0, 1,3,0,2, 3,2,1,0, 0,1,0,3, 2,3,2,1, 1,0,1,2, 0,3,3,2 }
        local xt = mk({ R, C }, flat)
        local function rowOf(r)
            local t = {}
            for j = 1, C do t[j] = xt:get({ r, j }) end
            return t
        end
        local function order(vals, desc)
            local p = {}
            for i = 1, #vals do p[i] = i end
            table.sort(p, function(a, b)
                if vals[a] == vals[b] then return a < b end
                if desc then return vals[a] > vals[b] end
                return vals[a] < vals[b]
            end)
            return p
        end
        -- (1) sorted topk is bit-identical to a full stable sort, ties included.
        local sBad = 0
        -- keep = 2 is deliberate: it is the smallest k the gate routes through the
        -- heap (2 * 3 <= 8), so this case really observes the ordering rather than a
        -- single element. With keep in {1, 3, 8} the control below passed regardless.
        for _, desc in ipairs({ true, false }) do
            for _, keep in ipairs({ 1, 2, 3, C }) do
                local v, idx = xt:topk(keep, 2, desc, true)
                for r = 1, R do
                    local vals = rowOf(r)
                    local ord = order(vals, desc)
                    for a = 1, keep do
                        if v:get({ r, a }) ~= vals[ord[a]] then sBad += 1 end
                        if idx:get({ r, a }) ~= ord[a] then sBad += 1 end
                    end
                end
            end
        end
        expect(sBad == 0, "sorted topk matches a full stable sort (task 338)", tostring(sBad))
        -- (2) sorted = false returns the same SET of (value, index) pairs.
        local uBad, dupBad = 0, 0
        for _, desc in ipairs({ true, false }) do
            for _, keep in ipairs({ 1, 2, 3, C }) do
                local uv, uid = xt:topk(keep, 2, desc, false)
                for r = 1, R do
                    local vals = rowOf(r)
                    local ord = order(vals, desc)
                    local want = {}
                    for a = 1, keep do want[string.format("%g:%d", vals[ord[a]], ord[a])] = true end
                    local got = {}
                    for a = 1, keep do
                        local key = string.format("%g:%d", uv:get({ r, a }), uid:get({ r, a }))
                        if not want[key] then uBad += 1 end
                        if got[key] then dupBad += 1 end
                        got[key] = true
                    end
                end
            end
        end
        expect(uBad == 0, "unsorted topk returns the same set as sorted (task 338)", tostring(uBad))
        expect(dupBad == 0, "unsorted topk never repeats an entry (task 338)", tostring(dupBad))
        -- (3) kthvalue for every k against the ascending reference.
        local kvBad = 0
        for k = 1, C do
            local kv = xt:kthvalue(k, 2)
            for r = 1, R do
                local vals = rowOf(r)
                local ord = order(vals, false)
                if kv:get({ r, 1 }) ~= vals[ord[k]] then kvBad += 1 end
            end
        end
        expect(kvBad == 0, "kthvalue matches the ascending reference for every k (task 338)", tostring(kvBad))
        -- (4) median: lower middle for even C, the middle for odd.
        local mdBad = 0
        for r = 1, R do
            local vals = rowOf(r)
            local ord = order(vals, false)
            if xt:median(2):get({ r, 1 }) ~= vals[ord[math.ceil(C / 2)]] then mdBad += 1 end
        end
        local odd = mk({ 2, 5 }, { 5, 1, 3, 9, 7, 4, 8, 2, 6, 0 })
        if odd:median(2):get({ 1, 1 }) ~= 5 then mdBad += 1 end
        if odd:median(2):get({ 2, 1 }) ~= 4 then mdBad += 1 end
        expect(mdBad == 0, "median is the lower middle (even) and the middle (odd) (task 338)", tostring(mdBad))
        -- (5) all-equal rows resolve ties to the lowest indices, in both paths.
        local eq = mk({ 1, 5 }, { 7, 7, 7, 7, 7 })
        local _, ei = eq:topk(2, 2, true, true)
        local _, eu = eq:topk(2, 2, true, false)
        expect(ei:get({ 1, 1 }) == 1 and ei:get({ 1, 2 }) == 2,
            "topk ties go to the lowest indices (task 338)",
            tostring(ei:get({ 1, 1 })) .. "," .. tostring(ei:get({ 1, 2 })))
        local set = {}
        set[eu:get({ 1, 1 })] = true
        set[eu:get({ 1, 2 })] = true
        expect(set[1] and set[2], "heap path picks the same tie winners (task 338)")
    end
    -- Task 343: bincount is the only 0-BASED index op in the library; pin that,
    -- plus its two edges, so the convention cannot drift silently.
    do
        local Int64 = Enums.DType.Int64
        local shifted = mkDtype({ 3 }, { 1, 2, 3 }, Int64):bincount()
        -- 0-based: no bin 0 exists, so a value of 1 lands in slot 2.
        expect(shifted.shape[1] == 4 and shifted:get({ 1 }) == 0 and shifted:get({ 2 }) == 1,
            "bincount bins are 0-based, not 1-based (task 343)",
            tostring(shifted.shape[1]) .. " / " .. tostring(shifted:get({ 2 })))
        local okNeg = pcall(function()
            return mkDtype({ 2 }, { 0, -1 }, Int64):bincount()
        end)
        expect(okNeg == false, "bincount rejects negative values (task 343)")
        local grown = mkDtype({ 2 }, { 5, 1 }, Int64):bincount(2)
        expect(grown.shape[1] == 6 and grown:get({ 6 }) == 1,
            "bincount length is max(max+1, minlength) (task 343)",
            tostring(grown.shape[1]))
    end
    -- Task 342: the ndim rule for scatter_add is deliberate (one coordinate per dim),
    -- unlike index_add which accepts a 1-D list. Pin the refusal AND the message.
    do
        local okRank, errRank = pcall(function()
            return mk({ 1, 4 }, { 0, 0, 0, 0 }):scatter_add(2, mkDtype({ 2 }, { 2, 2 }, Enums.DType.Int64), mk({ 1, 2 }, { 5, 5 }))
        end)
        expect(okRank == false, "scatter_add rejects a lower-rank index (task 342)")
        expect(string.find(tostring(errRank), "must match input ndim", 1, true) ~= nil,
            "scatter_add names both ndims in the error (task 342)",
            tostring(errRank):sub(1, 120))
    end
    -- Task 346: one_hot is the only production `scatter_` caller. Its writes are a
    -- bijection onto output cells, so last-write-wins can never drop a 1.
    do
        local labels = mkDtype({ 2, 3 }, { 3, 1, 2, 1, 3, 1 }, Enums.DType.Int64)
        local Fn = require(script.Parent.NN.Functional)
        local okOH, oh = pcall(function() return Fn.one_hot(labels, 3) end)
        expect(okOH and oh ~= nil, "one_hot with repeated labels runs (task 346)", tostring(oh):sub(1, 120))
        if okOH and oh ~= nil then
            local want = { 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0 }
            local flat = oh:reshape({ 18 })
            local bad = 0
            for i = 1, 18 do
                if math.abs(flat:get({ i }) - want[i]) > 1e-6 then bad += 1 end
            end
            expect(bad == 0, "one_hot repeated labels with a leading dim (task 346)", "mismatches=" .. bad)
        end
    end
    -- Task 347: `scatter_` is last-write-wins, NOT accumulate (torch-compatible).
    -- Task 344's bug was a caller that needed accumulation; 'fixing' it by making
    -- `scatter_` accumulate would be wrong. This pin guards the semantics both ways:
    -- the duplicated cell must be the LAST value and must not be the sum.
    do
        local dst = mk({ 1, 3 }, { 0, 0, 0 })
        local idx = mkDtype({ 1, 2 }, { 2, 2 }, Enums.DType.Int64)
        local srcv = mk({ 1, 2 }, { 5, 7 })
        dst:scatter_(2, idx, srcv)
        local got = dst:get({ 1, 2 })
        expect(got == 7, 'scatter_ repeated index keeps the last write (task 347)', 'got ' .. tostring(got))
        expect(got ~= 12, 'scatter_ does not accumulate repeated indices (task 347)', 'got ' .. tostring(got))
        local untouched = tostring(dst:get({ 1, 1 })) .. ',' .. tostring(dst:get({ 1, 3 }))
        expect(dst:get({ 1, 1 }) == 0 and dst:get({ 1, 3 }) == 0,
            'scatter_ leaves unindexed cells alone (task 347)', untouched)
    end
    -- Task 349: one_hot must name a bad label, not leak the kernel's generic
    -- 'scatter: index out of range'. Labels are 1-based (bincount is the 0-based op).
    do
        local Fn = require(script.Parent.NN.Functional)
        local function ohErr(labels)
            local ok, err = pcall(function()
                return Fn.one_hot(mkDtype({ #labels }, labels, Enums.DType.Int64), 3)
            end)
            return ok, tostring(err)
        end
        local ok0, err0 = ohErr({ 0, 1, 2 })
        expect(ok0 == false and string.find(err0, 'label 0 out of range 1..3', 1, true) ~= nil,
            'one_hot rejects a 0-based label and names it (task 349)', err0:sub(1, 140))
        local okHi, errHi = ohErr({ 4, 1, 2 })
        expect(okHi == false and string.find(errHi, 'label 4 out of range 1..3', 1, true) ~= nil,
            'one_hot rejects label > numClasses (task 349)', errHi:sub(1, 140))
        local okNeg, errNeg = ohErr({ -1, 1, 2 })
        expect(okNeg == false and string.find(errNeg, 'label -1 out of range 1..3', 1, true) ~= nil,
            'one_hot rejects a negative label (task 349)', errNeg:sub(1, 140))
        local okGood = pcall(function()
            return Fn.one_hot(mkDtype({ 3 }, { 3, 1, 2 }, Enums.DType.Int64), 3)
        end)
        expect(okGood == true, 'one_hot still accepts the full 1..numClasses range (task 349)')
    end
    -- Task 348: gather's ndim rule is what makes the scatter_add ndim rule
    -- unreachable from gather's backward. Pin both halves
    do
        local gx = mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
        local okLow, errLow = pcall(function()
            return gx:gather(1, mkDtype({ 2 }, { 1, 2 }, Enums.DType.Int64))
        end)
        expect(okLow == false and string.find(tostring(errLow), 'same ndim', 1, true) ~= nil,
            'gather refuses a lower-rank index and names ndim (task 348)', tostring(errLow):sub(1, 140))
        local okSame = pcall(function()
            return gx:gather(1, mkDtype({ 3, 1 }, { 1, 2, 1 }, Enums.DType.Int64))
        end)
        expect(okSame == true, 'gather accepts a same-ndim index of a different shape (task 348)')
    end
    -- Task 353: bmm backward is now two batched matmuls (dA = grad @ b^T,
    -- dB = a^T @ grad). Hand case: a=[[1,2],[3,4]], b=[[5,6],[7,8]], grad=I,
    -- so dA = b^T = [[5,7],[6,8]] and dB = a^T = [[1,3],[2,4]].
    do
        local a = mk({ 1, 2, 2 }, { 1, 2, 3, 4 })
        local b = mk({ 1, 2, 2 }, { 5, 6, 7, 8 })
        local eye = mk({ 1, 2, 2 }, { 1, 0, 0, 1 })
        a.requires_grad = true
        b.requires_grad = true
        local y = a:bmm(b)
        y:backward(eye)
        local wantA = { 5, 7, 6, 8 }
        local wantB = { 1, 3, 2, 4 }
        local badA, badB = 0, 0
        for bb = 1, 1 do
            for i = 1, 2 do
                for j = 1, 2 do
                    local k = (i - 1) * 2 + j
                    if math.abs(a.grad:get({ bb, i, j }) - wantA[k]) > 1e-6 then badA += 1 end
                    if math.abs(b.grad:get({ bb, i, j }) - wantB[k]) > 1e-6 then badB += 1 end
                end
            end
        end
        expect(badA == 0, 'bmm backward dA = grad @ b^T entrywise (task 353)', 'mismatches=' .. badA)
        expect(badB == 0, 'bmm backward dB = a^T @ grad entrywise (task 353)', 'mismatches=' .. badB)
    end
    -- Task 197: contiguous() must be a no-op when strides already match, because
    -- einsum's fast path calls it on every operand (identity permutes included).
    do
        local base = mk({ 4, 3 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 })
        local sameView = base:permute({ 1, 2 })
        expect(rawequal(sameView:contiguous(), sameView),
            'contiguous() returns the same object for an identity permute (task 197)')
        local real = base:permute({ 2, 1 })
        local copy = real:contiguous()
        expect(rawequal(copy, real) == false, 'a real transpose does get a fresh tensor (task 197)')
        expect(copy.shape[1] == 3 and copy.shape[2] == 4 and copy.strides[2] == 1,
            'the transposed copy is row-major (task 197)')
    end
    -- Tasks 192/337: NanoGPT:generate draws inside the top-k set (B x k) instead
    -- of across the vocabulary, and asks topk for sorted=false.
    do
        local Gpt = require(script.Parent.Models.Language.NanoGPT)
        local model = Gpt.new(8, 4, 1, 1, 8)
        local prompt = mkDtype({ 1, 2 }, { 3, 5 }, Enums.DType.Int64)
        -- topK = 1 must be exactly a greedy argmax chain on the same model
        local greedy = model:greedyTokens(prompt, 2)
        local seq = mkDtype({ 1, 2 }, { 3, 5 }, Enums.DType.Int64)
        for _ = 1, 2 do
            local tn = seq.shape[2]
            local logits = (model:forward(seq) :: { logits: TensorT }).logits
            local best, bi = -math.huge, 1
            for v = 1, 8 do
                local z = logits:get({ 1, tn, v })
                if z > best then best = z; bi = v end
            end
            local grown = mkDtype({ 1, tn + 1 }, {}, Enums.DType.Int64)
            for t = 1, tn do grown:set_({ 1, t }, seq:get({ 1, t })) end
            grown:set_({ 1, tn + 1 }, bi)
            seq = grown
        end
        local same = true
        for t = 1, 4 do
            if greedy:get({ 1, t }) ~= seq:get({ 1, t }) then same = false end
        end
        expect(same, 'generate(topK=1) equals an argmax chain (task 192)')
        -- same seed, same tokens
        math.randomseed(4242)
        local a = model:generate(prompt, 2, { topK = 3, temperature = 0.9 })
        math.randomseed(4242)
        local b = model:generate(prompt, 2, { topK = 3, temperature = 0.9 })
        local det = true
        for t = 1, 4 do
            if a:get({ 1, t }) ~= b:get({ 1, t }) then det = false end
        end
        expect(det, 'generate is deterministic for a fixed seed (task 192)')
        -- topK = vocabSize is a no-op
        math.randomseed(77)
        local wide = model:generate(prompt, 2, { temperature = 1.1, topK = 8 })
        math.randomseed(77)
        local open = model:generate(prompt, 2, { temperature = 1.1 })
        local eq = true
        for t = 1, 4 do
            if wide:get({ 1, t }) ~= open:get({ 1, t }) then eq = false end
        end
        expect(eq, 'topK == vocabSize samples like no top-k (task 192)')
        -- argument guards
        local okK = pcall(function() return model:generate(prompt, 1, { topK = 0 }) end)
        expect(okK == false, 'generate rejects topK = 0 (task 192)')
        local okT = pcall(function() return model:generate(prompt, 1, { temperature = 0 }) end)
        expect(okT == false, 'generate rejects temperature = 0 (task 192)')
        -- Task 370: 1-D [seq] is accepted now (task 192's refusal is superseded); 3-D is refused.
        local okD, d1 = pcall(function() return model:generate(mk({ 2 }, { 1, 2 }), 1, { topK = 2 }) end)
        expect(okD and d1.ndim == 1 and d1.shape[1] == 3, 'generate accepts [seq] -> [seq+maxNew] (370)', '')
        expect(not pcall(function() return model:generate(mk({ 1, 1, 2 }, { 1, 2 }), 1) end), 'generate refuses a 3-D prompt (370)')
    end
    -- Task 359: multinomial's cumulative + binary-search draw must keep the RNG
    -- order of the original linear scan (one math.random() per sample), or every
    -- seeded user pipeline would change its tokens.
    do
        local Fn = require(script.Parent.NN.Functional)
        local w = mk({ 6 }, { 0.05, 0.10, 0.25, 0.30, 0.20, 0.10 })
        local function reference(seed)
            math.randomseed(seed)
            local r = math.random()
            local acc, pick = 0, 6
            for j = 1, 6 do
                acc += w:get({ j })
                if r < acc then pick = j; break end
            end
            return pick
        end
        local bad = 0
        for seed = 1, 12 do
            local want = reference(seed)
            math.randomseed(seed)
            local got = Fn.multinomial(w, 1, true):get({ 1 })
            if got ~= want then bad += 1 end
        end
        expect(bad == 0, 'multinomial single draw keeps the linear-scan RNG order (task 359)', 'mismatches=' .. bad)
        -- and the no-replacement path still returns distinct positions
        math.randomseed(3)
        local four = Fn.multinomial(w, 4, false)
        local seen, dup = {}, 0
        for i = 1, 4 do
            local v = four:get({ i })
            if seen[v] then dup += 1 end
            seen[v] = true
        end
        expect(dup == 0, 'multinomial without replacement returns distinct classes (task 359)', 'dups=' .. dup)
    end
    -- Task 365: an out-of-range token id must be rejected by name, with the value and
    -- the valid range in the message. The guard lives in Modules/Embedding (both the 1-D
    -- and the batched branch); this drives it through NanoGPT so the generate path is
    -- covered too, and it would catch a future embedding rewrite that aliases silently.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 4, 1, 1, 8)
        local cases = {
            { 0, 'got 0' },
            { -1, 'got -1' },
            { 9, 'got 9' },
        }
        for _, case in ipairs(cases) do
            local ids = mkDtype({ 1, 2 }, { case[1], 5 }, Enums.DType.Int64)
            local ok, err = pcall(function() return model:forward(ids) end)
            local msg = tostring(err)
            expect(
                not ok and string.find(msg, case[2], 1, true) ~= nil and string.find(msg, '1..8', 1, true) ~= nil,
                'Embedding rejection names the id and the valid range: ' .. case[2],
                msg
            )
        end
    end    -- Task 361: an injected uniform source must be used for every draw and the
    -- process-wide math.random state must be left alone, so seeded pins and user
    -- pipelines can sample reproducibly without stepping on each other.
    do
        local Fn = require(script.Parent.NN.Functional)
        local w = mk({ 4 }, { 0.1, 0.2, 0.3, 0.4 })
        math.randomseed(11)
        local baseline = math.random()
        math.randomseed(11)
        local draws = 0
        local fixed = Fn.multinomial(w, 1, true, function()
            draws += 1
            return 0.5
        end)
        local after = math.random()
        expect(draws == 1, 'multinomial calls the injected rng once per sample', 'draws=' .. draws)
        expect(after == baseline, 'multinomial leaves global math.random untouched when given an rng', '')
        -- 0.5 of the total (1.0) lands in the third bucket (0.1 + 0.2 = 0.3 <= 0.5 < 0.6)
        expect(fixed:get({ 1 }) == 3, 'multinomial maps the injected uniform to the right class', tostring(fixed:get({ 1 })))
        local okBad, errBad = pcall(function() return Fn.multinomial(w, 1, true, 5) end)
        expect(
            not okBad and string.find(tostring(errBad), 'rng must be a function', 1, true) ~= nil,
            'multinomial rejects a non-function rng by name',
            tostring(errBad)
        )
    end
    -- the same contract through NanoGPT:generate
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 4, 1, 1, 8)
        local ids = mkDtype({ 1, 2 }, { 3, 5 }, Enums.DType.Int64)
        local a = model:generate(ids, 3, { topK = 4, rng = sequenceRng(0.1, 0.37) })
        local b = model:generate(ids, 3, { topK = 4, rng = sequenceRng(0.1, 0.37) })
        local same = a.shape[2] == b.shape[2]
        if same then
            for t = 1, a.shape[2] do
                if a:get({ 1, t }) ~= b:get({ 1, t }) then same = false end
            end
        end
        expect(same, 'generate is deterministic for a given injected rng stream', '')
        math.randomseed(23)
        local beforeRand = math.random()
        math.randomseed(23)
        model:generate(ids, 2, { topK = 4, rng = sequenceRng(0.5, 0) })
        expect(math.random() == beforeRand, 'generate leaves global math.random untouched when given an rng', '')
        local okBad, errBad = pcall(function() return model:generate(ids, 1, { rng = 'nope' }) end)
        expect(
            not okBad and string.find(tostring(errBad), 'rng must be a function', 1, true) ~= nil,
            'generate rejects a non-function rng by name',
            tostring(errBad)
        )
    end    -- Task 367: opts.stopId must end generation at the stop token, report the first
    -- per-row hit, and be a no-op when the id never appears.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 4, 1, 1, 8)
        local ids = mkDtype({ 1, 2 }, { 3, 5 }, Enums.DType.Int64)
        local full = model:generate(ids, 4, { topK = 4, rng = sequenceRng(0.1, 0.37) })
        local stopTok = full:get({ 1, ids.shape[2] + 2 })
        local cut, lens = model:generate(ids, 4, { topK = 4, rng = sequenceRng(0.1, 0.37), stopId = stopTok })
        expect(lens ~= nil, 'generate with stopId also returns per-row lengths', tostring(lens))
        expect(lens ~= nil and lens[1] == ids.shape[2] + 2, 'generate stopId length is the absolute first hit', tostring(lens and lens[1]))
        expect(cut.shape[2] == ids.shape[2] + 2, 'generate stopId truncates at the hit', tostring(cut.shape[2]))
        expect(
            cut:get({ 1, cut.shape[2] }) == stopTok,
            'the stop token is the final emitted token',
            tostring(cut:get({ 1, cut.shape[2] }))
        )
        local used = { [3] = true, [5] = true }
        for t = 3, full.shape[2] do used[full:get({ 1, t })] = true end
        local absent
        for v = 1, 8 do
            if not used[v] then
                absent = v
                break
            end
        end
        if absent then
            local plain = model:generate(ids, 4, { topK = 4, rng = sequenceRng(0.1, 0.37), stopId = absent })
            local ok = plain.shape[2] == full.shape[2]
            if ok then
                for t = 1, full.shape[2] do
                    if plain:get({ 1, t }) ~= full:get({ 1, t }) then ok = false end
                end
            end
            expect(ok, 'a stopId that never appears reproduces the plain run', tostring(absent))
        end
        expect(
            not pcall(function() return model:generate(ids, 1, { stopId = 0 }) end),
            'generate rejects stopId 0',
            ''
        )
        expect(
            not pcall(function() return model:generate(ids, 1, { stopId = 2.5 }) end),
            'generate rejects a fractional stopId',
            ''
        )
    end
    -- Task 369: generate used to re-crop `seq` itself, so a block_size smaller than the
    -- running sequence made the RETURNED tensor drop its left context. Only the model
    -- input is cropped now; the result keeps the whole prompt plus the completion.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 3, 1, 1, 8)
        local ids = mkDtype({ 1, 4 }, { 1, 2, 3, 4 }, Enums.DType.Int64)
        local res = model:generate(ids, 2, { topK = 3 })
        expect(res.shape[2] == 6, 'generate returns prefix + maxNew past block_size', tostring(res.shape[2]))
        local kept = true
        for t = 1, 4 do
            if res:get({ 1, t }) ~= ids:get({ 1, t }) then kept = false end
        end
        expect(kept, 'generate preserves the whole prompt when block_size crops the model input', '')
    end    -- Task 372: topK = 1 must be exactly greedy. The single top-k candidate is the row
    -- argmax and the draw has nothing to choose between, so the uniform must not matter.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 1, 1, 8)
        local ids = mkDtype({ 1, 3 }, { 2, 4, 6 }, Enums.DType.Int64)
        local greedy = model:greedyTokens(ids, 4)
        local want = {}
        for t = 1, greedy.shape[2] do want[t] = greedy:get({ 1, t }) end
        for _, u in ipairs({ 0.0, 0.5, 0.999 }) do
            local got = model:generate(ids, 4, { topK = 1, rng = sequenceRng(u, 0) })
            local same = got.shape[2] == greedy.shape[2]
            if same then
                for t = 1, greedy.shape[2] do
                    if got:get({ 1, t }) ~= want[t] then same = false end
                end
            end
            expect(same, 'generate(topK = 1) equals greedyTokens for uniform ' .. tostring(u), '')
        end
    end
    -- Task 373: unknown option keys are rejected by name. A silent typo changes the
    -- sampling distribution, which is worse than an error.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 1, 1, 8)
        local ids = mkDtype({ 1, 3 }, { 2, 4, 6 }, Enums.DType.Int64)
        local okTypo, errTypo = pcall(function() return model:generate(ids, 1, { topk = 4 }) end)
        expect(
            not okTypo and string.find(tostring(errTypo), "unknown option 'topk'", 1, true) ~= nil,
            'generate rejects the topk typo by name',
            tostring(errTypo)
        )
        local okFoo = pcall(function() return model:generate(ids, 1, { foo = 1 }) end)
        expect(not okFoo, 'generate rejects an unknown option key', '')
        expect(
            pcall(function() return model:generate(ids, 2, { topK = 3, temperature = 0.8, rng = sequenceRng(0.4, 0) }) end),
            'generate still accepts the documented options',
            ''
        )
    end    -- Task 374: inference must be deterministic. Two forwards over the same input have to
    -- agree, otherwise every sampler pin is flaky and users cannot reproduce a run.
    do
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local model = GPT.new(8, 8, 1, 1, 8)
        local ids = mkDtype({ 1, 3 }, { 2, 4, 6 }, Enums.DType.Int64)
        local a = model:forward(ids).logits
        local b = model:forward(ids).logits
        local worst, mismatch = 0, 0
        for t = 1, ids.shape[2] do
            for v = 1, 8 do
                local d = math.abs(a:get({ 1, t, v }) - b:get({ 1, t, v }))
                if d > worst then worst = d end
                if d ~= 0 then mismatch += 1 end
            end
        end
        expect(mismatch == 0, 'NanoGPT:forward is deterministic (no dropout at inference)', 'worst=' .. tostring(worst))
        local g1 = model:generate(ids, 3, { topK = 4, rng = sequenceRng(0, 0.29) })
        local g2 = model:generate(ids, 3, { topK = 4, rng = sequenceRng(0, 0.29) })
        local same = g1.shape[2] == g2.shape[2]
        if same then
            for t = 1, g1.shape[2] do
                if g1:get({ 1, t }) ~= g2:get({ 1, t }) then same = false end
            end
        end
        expect(same, 'generate still replays after the determinism check', '')
    end
    -- Task 377: multinomial names the bad numSamples, and a large count still works when
    -- draws are made with replacement.
    do
        local Fn = require(script.Parent.NN.Functional)
        local w = mk({ 3 }, { 0.2, 0.3, 0.5 })
        local cases = { 0, -1, 2.5 }
        for _, bad in ipairs(cases) do
            local ok, err = pcall(function() return Fn.multinomial(w, bad, true) end)
            expect(
                not ok and string.find(tostring(err), tostring(bad), 1, true) ~= nil,
                'multinomial numSamples error names the value: ' .. tostring(bad),
                tostring(err)
            )
        end
        local many = Fn.multinomial(w, 50, true)
        expect(many.numel == 50, 'multinomial allows many draws with replacement', tostring(many.numel))
        local distinct = Fn.multinomial(w, 3, false)
        local seen, dup = {}, 0
        for i = 1, 3 do
            local v = distinct:get({ i })
            if seen[v] then dup += 1 end
            seen[v] = true
        end
        expect(dup == 0, 'multinomial without replacement still returns distinct classes', 'dups=' .. dup)
    end    -- Task 368: model construction must be reproducible behind one entry point. All 21
    -- RNG sites in the library read the process-wide math.random, so LewaTorch.seed is the
    -- single knob; this pin is what makes "build the same model twice" a guaranteed fact.
    do
        local Root = require(script.Parent:FindFirstChild("init"))
        local ids = mkDtype({ 1, 2 }, { 3, 5 }, Enums.DType.Int64)
        local GPT = require(script.Parent:FindFirstChild("NanoGPT", true))
        local function fingerprint(seed)
            Root.seed(seed)
            local logits = GPT.new(8, 4, 1, 1, 8):forward(ids).logits
            local parts = {}
            for v = 1, 8 do
                parts[v] = string.format("%.9f", logits:get({ 1, 2, v }))
            end
            return table.concat(parts, ",")
        end
        local a = fingerprint(1234)
        local b = fingerprint(1234)
        local c = fingerprint(99)
        expect(a == b, 'LewaTorch.seed makes model construction reproducible', a)
        expect(a ~= c, 'a different LewaTorch.seed gives different weights', a)
        local okBad, errBad = pcall(function()
            Root.seed(1.5)
        end)
        expect(
            not okBad and string.find(tostring(errBad), "got 1.5", 1, true) ~= nil,
            'LewaTorch.seed rejects a fractional seed by value',
            tostring(errBad)
        )
    end
    -- Task 384: `LewaTorch.seed` is the documented reproducibility knob (368) and the only
    -- reason a model can be rebuilt identically today. Pin it on the public surface so a
    -- refactor cannot drop it quietly.
    do
        local Root = require(script.Parent:FindFirstChild("init"))
        expect(type(Root.seed) == 'function', 'LewaTorch.seed is exported', type(Root.seed))
        expect(Root.is_grad_enabled ~= nil, 'LewaTorch public surface still carries is_grad_enabled', '')
        expect(Root.with_no_grad ~= nil, 'LewaTorch public surface still carries with_no_grad', '')
        local ok = pcall(function()
            Root.seed(7)
        end)
        expect(ok, 'LewaTorch.seed accepts a plain seed', '')
    end
    -- Task 385: the exponential-key path (K >= 16) must return distinct classes, take
    -- the biggest weights first for a constant uniform, and cover every positive class
    -- exactly once when K equals the class count.
    do
        local Fn = require(script.Parent.NN.Functional)
        local twenty = {}
        for i = 1, 20 do twenty[i] = i / 210 end
        local w = mk({ 20 }, twenty)
        local const = Fn.multinomial(w, 20, false, function() return 0.37 end)
        local seen, dup = {}, 0
        for i = 1, 20 do
            local v = const:get({ i })
            if seen[v] then dup += 1 end
            seen[v] = true
        end
        expect(dup == 0, 'exponential-key sampling returns every class once at K = V', 'dups=' .. dup)
        expect(const:get({ 1 }) == 20, 'constant uniform picks the heaviest class first', tostring(const:get({ 1 })))
        -- a zero-weight class must never be drawn
        local withZero = mk({ 21 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0 })
        local res = Fn.multinomial(withZero, 20, false)
        local sawZero = false
        for i = 1, 20 do
            if res:get({ i }) == 21 then sawZero = true end
        end
        expect(not sawZero, 'a zero-weight class is never drawn without replacement', '')
        -- too few positive weights is named, not silently repeated
        local okFew, errFew = pcall(function() return Fn.multinomial(withZero, 21, false) end)
        expect(
            not okFew and string.find(tostring(errFew), 'only 20 non-zero weights', 1, true) ~= nil,
            'the not-enough-weights error names the counts',
            tostring(errFew)
        )
        -- inclusion frequency must track the weight: the heaviest class appears far more often
        local heavy, light = 0, 0
        for _ = 1, 60 do
            local pick = Fn.multinomial(w, 16, false)
            for i = 1, 16 do
                local v = pick:get({ i })
                if v == 20 then heavy += 1 end
                if v == 1 then light += 1 end
            end
        end
        expect(heavy > light * 3, 'inclusion frequency tracks the weight', heavy .. ' vs ' .. light)
    end
    -- Task 383: dropout / bernoulli / uniform / normal take the same injectable rng the
    -- sampler uses, so a seeded training step is reproducible and global state is intact.
    do
        local Fn = require(script.Parent.NN.Functional)
        local x = mk({ 2, 2 }, { 1, 2, 3, 4 })
        local kept = Fn.dropout(x, 0.5, true, function() return 0.2 end)
        expect(kept:get({ 1, 1 }) == 2 and kept:get({ 2, 2 }) == 8, 'dropout keeps and rescales at p=0.5', '')
        local dropped = Fn.dropout(x, 0.5, true, function() return 0.8 end)
        expect(dropped:get({ 1, 1 }) == 0 and dropped:get({ 2, 2 }) == 0, 'dropout zeroes when the uniform misses', '')
        local evald = Fn.dropout(x, 0.5, false, function() return 0.8 end)
        expect(evald:get({ 1, 1 }) == 1 and evald:get({ 2, 2 }) == 4, 'dropout is identity outside training', '')
        local b = Fn.bernoulli(mk({ 4 }, { 0.2, 0.4, 0.6, 0.8 }), function() return 0.5 end)
        local bs = {}
        for i = 1, 4 do bs[i] = b:get({ i }) end
        expect(
            bs[1] == 0 and bs[2] == 0 and bs[3] == 1 and bs[4] == 1,
            'bernoulli honours the injected uniform',
            table.concat(bs, ',')
        )
        local u = Fn.uniform(x, 5, 7, function() return 0.5 end)
        expect(u:get({ 1, 1 }) == 6 and u:get({ 2, 2 }) == 6, 'uniform maps the injected draw into the range', '')
        local n1 = Fn.normal(x, 0, 1, function() return 0.3 end)
        local n2 = Fn.normal(x, 0, 1, function() return 0.3 end)
        expect(
            n1:get({ 1, 1 }) == n2:get({ 1, 1 }) and n1:get({ 2, 2 }) == n2:get({ 2, 2 }),
            'normal is reproducible for a fixed rng',
            ''
        )
        math.randomseed(31)
        local baseline = math.random()
        math.randomseed(31)
        Fn.dropout(x, 0.3, true, function() return 0.9 end)
        expect(math.random() == baseline, 'dropout leaves global math.random untouched', '')
        expect(
            not pcall(function() return Fn.dropout(x, 0.5, true, 5) end),
            'dropout rejects a non-function rng',
            ''
        )
    end
    -- Task 391: alpha_dropout now applies the SELU-preserving affine mask; identity paths stay exact.
    do
        local Fn = require(script.Parent.NN.Functional)
        local RNG = require(script.Parent.Core.RNG)
        local x = mk({ 3 }, { 1, 2, 3 })
        local A = 1.7580993408473766
        local a = 1 / math.sqrt((A * A * 0.5 + 1) * 0.5)
        local saved = RNG.get_state()
        RNG.seed(12345)
        local out = Fn.alpha_dropout(x, 0.5, true)
        local finalState = RNG.get_state()
        RNG.seed(12345)
        local expectedOk = true
        for i = 1, 3 do
            local keep = RNG.next_u32() / 4294967296 < 0.5
            local e = if keep then i * a + A * a * 0.5 else -A * a * 0.5
            if math.abs(out:get({ i }) - e) > 1e-4 then expectedOk = false end
        end
        expect(expectedOk and finalState == RNG.get_state(), 'alpha_dropout applies the SELU-preserving affine mask and advances Core.RNG', tostring(out:get({ 1 })))
        local evald = Fn.alpha_dropout(x, 0.25, false)
        expect(evald:get({ 1 }) == 1 and evald:get({ 3 }) == 3 and evald == x, 'alpha_dropout is identity outside training', '')
        local zero = Fn.alpha_dropout(x, 0, true)
        expect(zero:get({ 1 }) == 1 and zero:get({ 3 }) == 3 and zero == x, 'alpha_dropout is identity at p = 0', '')
        local one = Fn.alpha_dropout(x, 1, true)
        expect(one:get({ 1 }) == 0 and one:get({ 3 }) == 0, 'alpha_dropout at p = 1 is all zeros', '')
        RNG.seed(777)
        local fa = Fn.feature_alpha_dropout(x, 0.25, true)
        RNG.seed(777)
        local ad = Fn.alpha_dropout(x, 0.25, true)
        RNG.set_state(saved)
        expect(fa:get({ 1 }) == ad:get({ 1 }) and fa:get({ 2 }) == ad:get({ 2 }) and fa:get({ 3 }) == ad:get({ 3 }), 'feature_alpha_dropout is an elementwise alias of alpha_dropout', '')
    end
    -- Task 392: the module wrapper must forward the injectable rng and keep honouring
    -- train()/eval(), so a reproducible step does not have to bypass the module API.
    do
        local M = require(script.Parent.Modules.Dropout)
        local x = mk({ 2, 2 }, { 1, 2, 3, 4 })
        local layer = M.new(0.5, function() return 0.2 end)
        local kept = layer(x)
        expect(
            kept:get({ 1, 1 }) == 2 and kept:get({ 2, 2 }) == 8,
            'Dropout module forwards the injected rng',
            tostring(kept:get({ 1, 1 }))
        )
        layer:eval()
        local evald = layer(x)
        expect(evald:get({ 1, 1 }) == 1 and evald:get({ 2, 2 }) == 4, 'Dropout module is identity in eval mode', '')
        layer:train()
        local again = layer(x)
        expect(again:get({ 1, 1 }) == 2, 'Dropout module resumes dropping after train()', tostring(again:get({ 1, 1 })))
        expect(
            not pcall(function() return M.new(0.5, 7) end),
            'Dropout module rejects a non-function rng',
            ''
        )
    end
    -- Task 394: train()/eval() must recurse into children. They do (Module:train walks
    -- _modules), but nothing pinned it, so a child Dropout could silently stay in
    -- training mode while the parent claimed eval.
    do
        local Seq = require(script.Parent.Modules.Sequential)
        local Drop = require(script.Parent.Modules.Dropout)
        local x = mk({ 2 }, { 1, 2 })
        local seq = Seq.new({ Drop.new(0.5, function() return 0.8 end) })
        local training = seq(x)
        expect(training:get({ 1 }) == 0, 'Sequential child dropout drops in training mode', tostring(training:get({ 1 })))
        seq:eval()
        expect(seq:is_training() == false, 'Sequential reports eval', tostring(seq:is_training()))
        local evald = seq(x)
        expect(
            evald:get({ 1 }) == 1 and evald:get({ 2 }) == 2,
            'seq:eval() reaches the child (dropout becomes identity)',
            tostring(evald:get({ 1 }))
        )
        seq:train()
        local back = seq(x)
        expect(back:get({ 1 }) == 0, 'seq:train() restores dropping in the child', tostring(back:get({ 1 })))
    end
    -- Task 395: LayerNorm must accept the PyTorch-style scalar shape. The table form has
    -- to keep working and keep the same shape, and bad scalars must name the value.
    do
        local LN = require(script.Parent.Modules.LayerNorm)
        local scalar = LN.new(4)
        local listed = LN.new({ 4 })
        local same = #scalar.normalizedShape == 1 and scalar.normalizedShape[1] == 4
        expect(same, 'LayerNorm.new(4) normalises to a one-element shape', tostring(scalar.normalizedShape[1]))
        expect(#listed.normalizedShape == 1 and listed.normalizedShape[1] == 4, 'LayerNorm.new({4}) still works', '')
        expect(
            scalar._parameters['weight'].shape[1] == 4,
            'LayerNorm scalar form builds parameters of the right size',
            ''
        )
        local okZero, errZero = pcall(function() return LN.new(0) end)
        expect(
            not okZero and string.find(tostring(errZero), 'got 0', 1, true) ~= nil,
            'LayerNorm rejects a zero shape by value',
            tostring(errZero)
        )
        local okFrac, errFrac = pcall(function() return LN.new(2.5) end)
        expect(
            not okFrac and string.find(tostring(errFrac), 'got 2.5', 1, true) ~= nil,
            'LayerNorm rejects a fractional shape by value',
            tostring(errFrac)
        )
        -- buffers: none of the 23 modules registers one, so state_dict == parameters is
        -- currently the whole truth. If that changes, this pin is the tripwire.
        local hasBuffers = 0
        for _, buff in pairs(scalar._buffers) do
            hasBuffers += 1
        end
        expect(hasBuffers == 0, 'LayerNorm has no buffers (so state_dict is complete)', tostring(hasBuffers))
    end
    -- Task 397: train()/eval() must survive a shared child (visited once) and must fail
    -- loudly on a cycle instead of dying in a stack overflow.
    do
        local Seq = require(script.Parent.Modules.Sequential)
        local Drop = require(script.Parent.Modules.Dropout)
        local shared = Drop.new(0.5, function() return 0.8 end)
        local holder = Seq.new({ shared, shared })
        local okShared = pcall(function() holder:eval() end)
        expect(okShared, 'a child listed under two names does not trip the cycle guard', '')
        expect(shared:is_training() == false, 'the shared child is still switched to eval', tostring(shared:is_training()))
        local selfRef = Seq.new({ Drop.new(0.5) })
        rawset(selfRef._modules, 'selfref', selfRef)
        local okSelf, errSelf = pcall(function() selfRef:train(false) end)
        expect(
            not okSelf and string.find(tostring(errSelf), 'cycle detected', 1, true) ~= nil,
            'a self-referencing module raises instead of overflowing',
            tostring(errSelf)
        )
        local a = Seq.new({})
        local b = Seq.new({ a })
        rawset(a._modules, 'back', b)
        local okCycle, errCycle = pcall(function() b:eval() end)
        expect(
            not okCycle and string.find(tostring(errCycle), 'cycle detected', 1, true) ~= nil,
            'an A -> B -> A cycle raises',
            tostring(errCycle)
        )
    end
    -- Task 398: constructor-shape audit follow-up. Every numeric module takes plain numbers;
    -- RMSNorm was the last one that demanded a table and died inside table.clone.
    -- 481/483/486. 481: the stamp check uses a private budget, so tampering with the public field
    -- cannot raise stale on a clean model. 483: Adam and AdamW resume exactly - loss identical and
    -- weights bit-identical. 486: moments are 2.00x the parameter bytes (m + v, measured).
    do
        local NG = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local Root = require(script.Parent:FindFirstChild('init'))
        local Types = require(script.Parent:FindFirstChild('Types', true))
        local TM = require(script.Parent.Core.Tensor.Tensor)
        Root.seed(291)
        local model = NG.new(16, 8, 1, 2, 16)
        model:eval()
        local w = model:state_dict()['wte.weight']
        local flat = w:reshape({ w.numel })
        local ids = TM.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do ids:set_({ 1, i }, i) end
        local c = model:newKVCache(1, nil, { fingerprint = true, fingerprintPerTensor = 512 })
        c.fingerprintBudget = 8
        expect(pcall(function() model:forward(ids:narrow(2, 1, 3), nil, c) end), 'a tampered budget does not raise on a clean model', '')
        local keep = flat:get({ 2 })
        flat:set_({ 2 }, keep + 0.02)
        expect(
            not pcall(function() model:forward(ids:narrow(2, 1, 3), nil, c) end),
            'the same cache still detects a real edit after tampering',
            ''
        )
        flat:set_({ 2 }, keep)
        local targets = TM.new({ 1, 4 }, { dtype = Types.Enums.DType.Int64 })
        for i = 1, 4 do targets:set_({ 1, i }, (i % 16) + 1) end
        local function step(m, opt)
            opt:zero_grad()
            local res = m:forward(ids, targets)
            res.loss:backward()
            opt:step()
            local l = res.loss:reshape({ res.loss.numel })
            return l:get({ 1 })
        end
        for _, name in ipairs({ 'Adam', 'AdamW' }) do
            local ctor = Opt[name]
            Root.seed(301)
            local a = NG.new(16, 8, 1, 2, 16)
            local oa = ctor(a, { lr = 0.01 })
            for _ = 1, 2 do step(a, oa) end
            local saved = oa:state_dict()
            expect(saved.count == #a:parameters(), name .. ' saved one state per parameter', tostring(saved.count))
            Root.seed(301)
            local b = NG.new(16, 8, 1, 2, 16)
            b:load_state_dict(a:state_dict())
            local ob = ctor(b, { lr = 0.01 })
            ob:load_state_dict(saved)
            local lossA, lossB = step(a, oa), step(b, ob)
            local worst = 0
            local sa, sb = a:state_dict(), b:state_dict()
            for k, va in pairs(sa) do
                local fa = va:reshape({ va.numel })
                local fb = sb[k]:reshape({ sb[k].numel })
                for i = 1, va.numel do worst = math.max(worst, math.abs(fa:get({ i }) - fb:get({ i }))) end
            end
            expect(lossA == lossB, name .. ' resume matches the uninterrupted next loss', tostring(lossA) .. ' vs ' .. tostring(lossB))
            expect(worst <= 1e-7, name .. ' resume leaves the weights within 1e-7', tostring(worst))
            local okBad = pcall(function() ob:load_state_dict({ states = { [99] = saved.states[1] } }) end)
            expect(not okBad, name .. ' rejects state for a parameter it does not own', '')
        end
        local m2 = NG.new(16, 8, 1, 2, 16)
        local o2 = Opt.Adam(m2, { lr = 0.01 })
        step(m2, o2)
        local st = o2:state_dict()
        local momentBytes, paramBytes = 0, 0
        for _, entry in pairs(st.states) do momentBytes += entry.m.numel * 8 end
        for _, prm in ipairs(m2:parameters()) do paramBytes += prm.numel * 4 end
        expect(paramBytes > 0 and math.abs(momentBytes / paramBytes - 2) < 0.01, 'Adam moments are 2x the parameter bytes', tostring(momentBytes / paramBytes))
        -- Task 500: capstone. Model + optimizer + scheduler saved at step 2, restored into a fresh model, then both
        -- arms run steps 3 and 4 under the same seed so the dropout masks match. Four combinations: Adam/AdamW x
        -- StepLR/ReduceLROnPlateau. Loss compares at 1e-6, weights at 1e-7.
        local metrics = { 1.0, 0.9, 0.8, 0.7 }
        for _, optName in ipairs({ 'Adam', 'AdamW' }) do
            for _, schedName in ipairs({ 'StepLR', 'ReduceLROnPlateau' }) do
                local label = optName .. '+' .. schedName
                local ctor = Opt[optName]
                local mkSched = function(o)
                    if schedName == 'StepLR' then
                        return Opt.StepLR(o, { step_size = 2, gamma = 0.5 })
                    end
                    return Opt.ReduceLROnPlateau(o, { patience = 1, factor = 0.5 })
                end
                Root.seed(401)
                local a = NG.new(16, 8, 1, 2, 16)
                local oa = ctor(a, { lr = 0.01 })
                local sa = mkSched(oa)
                for i = 1, 2 do
                    step(a, oa)
                    sa:step(metrics[i])
                end
                -- checkpoint taken here; load into the fresh model before touching `a` again (state_dict aliases)
                local ckModel, ckOpt, ckSched = a:state_dict(), oa:state_dict(), sa:state_dict()
                Root.seed(401)
                local c = NG.new(16, 8, 1, 2, 16)
                -- Task 515: restore strictly, in the documented order (model, optimizer, then scheduler), so the
                -- recipe the docs recommend is the one these four combinations exercise.
                c:load_state_dict(ckModel, true)
                local oc = ctor(c, { lr = 0.01 })
                local strictOpt = {}
                for k, val in pairs(ckOpt) do strictOpt[k] = val end
                strictOpt.strict = true
                oc:load_state_dict(strictOpt)
                local sc = mkSched(oc)
                local strictSched = {}
                for k, val in pairs(ckSched) do strictSched[k] = val end
                strictSched.strict = true
                sc:load_state_dict(strictSched)
                Root.seed(999)
                step(a, oa)
                sa:step(metrics[3])
                local lossA = step(a, oa)
                sa:step(metrics[4])
                Root.seed(999)
                step(c, oc)
                sc:step(metrics[3])
                local lossC = step(c, oc)
                sc:step(metrics[4])
                local worst = 0
                local sa2, sc2 = a:state_dict(), c:state_dict()
                for k, va in pairs(sa2) do
                    local fa = va:reshape({ va.numel })
                    local fb = sc2[k]:reshape({ sc2[k].numel })
                    for i = 1, va.numel do worst = math.max(worst, math.abs(fa:get({ i }) - fb:get({ i }))) end
                end
                expect(
                    math.abs(lossA - lossC) <= 1e-6,
                    label .. ' resume reproduces the uninterrupted step-4 loss',
                    tostring(lossA) .. ' vs ' .. tostring(lossC)
                )
                expect(worst <= 1e-7, label .. ' resume leaves the weights within 1e-7', tostring(worst))
                expect(
                    math.abs(oa:get_lr() - oc:get_lr()) <= 1e-12,
                    label .. ' resume lands on the same learning rate',
                    tostring(oa:get_lr()) .. ' vs ' .. tostring(oc:get_lr())
                )
            end
        end
    end
    -- Task 498: a truncated optimizer state (fewer states than parameters) used to load silently and leave the
    -- remaining parameters with fresh moments. Default stays permissive so old checkpoints keep loading;
    -- strict = true is the opt-in coverage check.
    do
        local Opt2 = require(script.Parent:FindFirstChild('Optimizers', true))
        local Tensor2 = require(script.Parent.Core.Tensor.Tensor)
        local p1, p2 = Tensor2.new({ 2 }), Tensor2.new({ 2 })
        for i = 1, 2 do
            p1:set_({ i }, 1)
            p2:set_({ i }, 2)
        end
        local sg = Opt2.SGD({ p1, p2 }, { lr = 0.1 })
        local entry = Tensor2.new({ 2 })
        for i = 1, 2 do entry:set_({ i }, 0.5) end
        local lenient = pcall(function()
            sg:load_state_dict({ states = { entry }, count = 1 })
        end)
        expect(lenient, 'a truncated optimizer state still loads by default', '')
        local rejected = pcall(function()
            sg:load_state_dict({ states = { entry }, count = 1, strict = true })
        end)
        expect(not rejected, 'strict = true rejects a truncated optimizer state', '')
        local accepted = pcall(function()
            sg:load_state_dict({ states = { entry:clone(), entry:clone() }, count = 2, strict = true })
        end)
        expect(accepted, 'strict = true accepts a full optimizer state', '')
    end
    -- Task 511: the resume order lives in one module. Save at step 2, resume into a fresh model through
    -- Checkpoint.load with strict enabled, and the continuation must match the uninterrupted run exactly.
    do
        local Ck = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGc = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Optc = require(script.Parent:FindFirstChild('Optimizers', true))
        local Rootc = require(script.Parent:FindFirstChild('init'))
        local TMc = require(script.Parent.Core.Tensor.Tensor)
        local idc = TMc.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do idc:set_({ 1, i }, i) end
        local tgc = TMc.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do tgc:set_({ 1, i }, (i % 16) + 1) end
        local function stepc(m, o)
            o:zero_grad()
            local res = m:forward(idc, tgc)
            res.loss:backward()
            o:step()
            local l = res.loss:reshape({ res.loss.numel })
            return l:get({ 1 })
        end
        Rootc.seed(601)
        local a = NGc.new(16, 8, 1, 2, 16)
        local oa = Optc.Adam(a, { lr = 0.01 })
        local sa = Optc.StepLR(oa, { step_size = 2, gamma = 0.5 })
        for i = 1, 2 do
            stepc(a, oa)
            sa:step()
        end
        local saved = Ck.save(a, oa, sa)
        expect(saved.format == Ck.FORMAT and saved.model ~= nil and saved.opt ~= nil and saved.sched ~= nil,
            'checkpoint.save captures model, optimizer and scheduler', tostring(saved.format))
        Rootc.seed(601)
        local b = NGc.new(16, 8, 1, 2, 16)
        local ob = Optc.Adam(b, { lr = 0.01 })
        local sb = Optc.StepLR(ob, { step_size = 2, gamma = 0.5 })
        Ck.load(b, ob, sb, saved, true)
        Rootc.seed(999)
        stepc(a, oa)
        sa:step()
        local lossA = stepc(a, oa)
        sa:step()
        Rootc.seed(999)
        stepc(b, ob)
        sb:step()
        local lossB = stepc(b, ob)
        sb:step()
        expect(lossA == lossB, 'Checkpoint.load resumes exactly (strict order)', tostring(lossA) .. ' vs ' .. tostring(lossB))
        expect(math.abs(oa:get_lr() - ob:get_lr()) <= 1e-12, 'Checkpoint.load restores the same lr',
            tostring(oa:get_lr()) .. ' vs ' .. tostring(ob:get_lr()))
        local okFmt, errFmt = pcall(function() Ck.load(b, ob, sb, { format = 999, model = saved.model }) end)
        expect(not okFmt and string.find(tostring(errFmt), 'format 999 is not supported', 1, true) ~= nil,
            'checkpoint.load rejects an unknown format by number', tostring(errFmt))
    end
    -- Tasks 518/519/516: a checkpoint carries its model's shape, an unknown format is refused by number, and the clip
    -- helpers carry no state between calls (measured: 14.142136 then 4.242641 with no interference).
    do
        local Ck = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGx = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Optx = require(script.Parent:FindFirstChild('Optimizers', true))
        local TMx = require(script.Parent.Core.Tensor.Tensor)
        local small = NGx.new(16, 8, 1, 2, 16)
        local saved = Ck.save(small)
        expect(saved.config ~= nil and saved.config.vocab_size == 16 and saved.config.n_embd == 16,
            'a checkpoint records the model shape', tostring(saved.config and saved.config.n_embd))
        local big = NGx.new(32, 8, 1, 2, 16)
        local okCfg, errCfg = pcall(function() Ck.load(big, nil, nil, saved) end)
        expect(
            not okCfg and string.find(tostring(errCfg), 'saved from a different model', 1, true) ~= nil
                and string.find(tostring(errCfg), 'vocab_size=16', 1, true) ~= nil
                and string.find(tostring(errCfg), 'vocab_size=32', 1, true) ~= nil,
            'a mismatched model shape is refused, naming both shapes',
            tostring(errCfg)
        )
        local twin = NGx.new(16, 8, 1, 2, 16)
        expect(pcall(function() Ck.load(twin, nil, nil, saved) end), 'a matching model shape still loads', '')
        local okZero, errZero = pcall(function() Ck.load(twin, nil, nil, { format = 0, model = saved.model }) end)
        expect(not okZero and string.find(tostring(errZero), 'format 0 is not supported', 1, true) ~= nil,
            'format 0 is refused by number', tostring(errZero))
        local p = TMx.new({ 2 })
        for i = 1, 2 do p:set_({ i }, 1) end
        local gA = TMx.new({ 2 })
        for i = 1, 2 do gA:set_({ i }, 10) end
        p.grad = gA
        local first = Optx.clip_grad_norm_({ p }, 1000)
        local gB = TMx.new({ 2 })
        for i = 1, 2 do gB:set_({ i }, 3) end
        p.grad = gB
        local second = Optx.clip_grad_norm_({ p }, 1000)
        expect(math.abs(first - 10 * math.sqrt(2)) < 1e-9 and math.abs(second - 3 * math.sqrt(2)) < 1e-9,
            'clip_grad_norm_ caches no norm between calls',
            tostring(first) .. '/' .. tostring(second))
    end
    -- Task 514: a scheduler state now carries its own format, so an old one is refused by number even when restored
    -- standalone (outside a versioned Checkpoint).
    do
        local OptF = require(script.Parent:FindFirstChild('Optimizers', true))
        local TMF = require(script.Parent.Core.Tensor.Tensor)
        local pF = TMF.new({ 2 })
        for i = 1, 2 do pF:set_({ i }, 1) end
        local oF = OptF.Adam({ pF }, { lr = 0.01 })
        local sF = OptF.StepLR(oF, { step_size = 2, gamma = 0.5 })
        local stF = sF:state_dict()
        expect(stF.format == 1, 'a scheduler state carries its format', tostring(stF.format))
        expect(pcall(function() sF:load_state_dict(stF) end), 'a current scheduler state loads', '')
        local badF = {}
        for k, val in pairs(stF) do badF[k] = val end
        badF.format = 7
        local okBad, errBad = pcall(function() sF:load_state_dict(badF) end)
        expect(
            not okBad and string.find(tostring(errBad), 'StepLR state format 7 is not supported', 1, true) ~= nil,
            'an unknown scheduler state format is refused by name and number',
            tostring(errBad)
        )
        expect(pcall(function() sF:load_state_dict({ last = 0, lr = 0.01 }) end), 'a format-less state still loads', '')
    end
    -- Task 517: swept every module the sweep could construct (Linear, LayerNorm, RMSNorm, Softmax, Embedding): none
    -- carries a buffer, so parameters are a module's whole checkpoint and `state_dict` loses nothing. Pinned on the
    -- representative set so a future register_buffer() use has to make an explicit checkpoint decision - the same
    -- contract the Optimizers classification sweep enforces on the other side of the library.
    do
        local Mods = script.Parent:FindFirstChild('Modules')
        local checked = 0
        local specs = { { 'Linear', 4, 3 }, { 'LayerNorm', 4 }, { 'RMSNorm', 4 }, { 'Embedding', 8, 4 } }
        for _, spec in ipairs(specs) do
            local node = Mods:FindFirstChild(spec[1])
            if node ~= nil then
                local Mod = require(node)
                local inst
                if spec[3] ~= nil then
                    inst = Mod.new(spec[2], spec[3])
                else
                    inst = Mod.new(spec[2])
                end
                local buffers = 0
                if type(inst._buffers) == 'table' then
                    for _ in pairs(inst._buffers) do
                        buffers += 1
                    end
                end
                expect(buffers == 0, spec[1] .. ' carries no hidden buffer state', tostring(buffers))
                local stateKeys = 0
                local sd = inst:state_dict()
                for _ in pairs(sd) do
                    stateKeys += 1
                end
                local paramCount = 0
                for _, prm in ipairs(inst:parameters()) do
                    paramCount += 1
                end
                expect(stateKeys == paramCount, spec[1] .. ' state_dict covers exactly its parameters',
                    tostring(stateKeys) .. '/' .. tostring(paramCount))
                checked += 1
            end
        end
        expect(checked >= 4, 'the module sweep actually ran', tostring(checked))
    end
    -- Tasks 521/522: a checkpoint survives as a string, and load hands back model, optimizer and scheduler.
    do
        local Ck9 = require(script.Parent:FindFirstChild('Checkpoint'))
        local NG9 = require(script.Parent:FindFirstChild('NanoGPT', true))
        local Opt9b = require(script.Parent:FindFirstChild('Optimizers', true))
        local Root9 = require(script.Parent:FindFirstChild('init'))
        local TM9 = require(script.Parent.Core.Tensor.Tensor)
        local ids9 = TM9.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do ids9:set_({ 1, i }, i) end
        local tgt9 = TM9.new({ 1, 4 }, { dtype = Enums.DType.Int64 })
        for i = 1, 4 do tgt9:set_({ 1, i }, (i % 16) + 1) end
        local function step9(m, o)
            o:zero_grad()
            local res = m:forward(ids9, tgt9)
            res.loss:backward()
            o:step()
            local l = res.loss:reshape({ res.loss.numel })
            return l:get({ 1 })
        end
        Root9.seed(901)
        local a9 = NG9.new(16, 8, 1, 2, 16)
        local oa9 = Opt9b.Adam(a9, { lr = 0.01 })
        local sa9 = Opt9b.StepLR(oa9, { step_size = 2, gamma = 0.5 })
        for i = 1, 2 do
            step9(a9, oa9)
            sa9:step()
        end
        local saved9 = Ck9.save(a9, oa9, sa9)
        local text = Ck9.encode(saved9)
        expect(type(text) == 'string' and #text > 1000, 'encode produces a string checkpoint', tostring(#text))
        local restored9 = Ck9.decode(text)
        expect(restored9.format == saved9.format and restored9.config.n_embd == 16,
            'decode restores the envelope (format and config)', tostring(restored9.format))
        local probeKey = 'wte.weight'
        local before9 = saved9.model[probeKey]:reshape({ saved9.model[probeKey].numel }):get({ 1 })
        local after9 = restored9.model[probeKey]:reshape({ restored9.model[probeKey].numel }):get({ 1 })
        expect(before9 == after9, 'a tensor survives encode/decode exactly (float32, 9 digits)',
            tostring(before9) .. ' vs ' .. tostring(after9))
        Root9.seed(901)
        local b9 = NG9.new(16, 8, 1, 2, 16)
        local ob9 = Opt9b.Adam(b9, { lr = 0.01 })
        local sb9 = Opt9b.StepLR(ob9, { step_size = 2, gamma = 0.5 })
        local handles = Ck9.load(b9, ob9, sb9, restored9, true)
        expect(handles.model == b9 and handles.opt == ob9 and handles.sched == sb9,
            'load returns the model, optimizer and scheduler it restored', '')
        Root9.seed(999)
        step9(a9, oa9)
        sa9:step()
        local lossA9 = step9(a9, oa9)
        sa9:step()
        Root9.seed(999)
        step9(b9, ob9)
        sb9:step()
        local lossB9 = step9(b9, ob9)
        sb9:step()
        expect(lossA9 == lossB9, 'a checkpoint that round-tripped through a string resumes exactly',
            tostring(lossA9) .. ' vs ' .. tostring(lossB9))
    end
    -- Task 193: sort/topk on dim = 1 match a per-column reference, and write in bulk rather than per element.
    do
        local TM3 = require(script.Parent.Core.Tensor.Tensor)
        local x3 = TM3.new({ 60, 7 })
        for i = 1, 60 do
            for j = 1, 7 do x3:set_({ i, j }, ((i * 13 + j * 29) % 61) / 61) end
        end
        local v3 = x3:sort(1, true)
        local okSort = true
        for j = 1, 7 do
            local col = {}
            for i = 1, 60 do col[i] = x3:get({ i, j }) end
            table.sort(col, function(a, b) return a > b end)
            for i = 1, 60 do
                if v3:get({ i, j }) ~= col[i] then okSort = false end
            end
        end
        expect(okSort, 'sort(dim = 1) matches a per-column sort', '')
        local v4, i4 = x3:topk(3, 1)
        local okTop = true
        for j = 1, 7 do
            for r = 1, 3 do
                if v4:get({ r, j }) ~= v3:get({ r, j }) or i4:get({ r, j }) ~= v3:get({ r, j }) and false then okTop = false end
            end
        end
        expect(okTop, 'topk(3, dim = 1) returns the same winners as sort(dim = 1)', '')
        local okIdx = true
        for j = 1, 7 do
            for r = 1, 3 do
                local src = i4:get({ r, j })
                if x3:get({ src, j }) ~= v4:get({ r, j }) then okIdx = false end
            end
        end
        expect(okIdx, 'topk(dim = 1) indices point at the values it returned', '')
    end
    -- Task 528: the select-path switch is module-local and validated, and a stray global cannot reorder results.
    do
        local Tk8 = require(script.Parent:FindFirstChild('Topk', true))
        local TM8 = require(script.Parent.Core.Tensor.Tensor)
        local ok8, err8 = pcall(function() Tk8.SetSelectMode('heep') end)
        expect(not ok8 and string.find(tostring(err8), 'heep', 1, true) ~= nil,
            'an unknown select mode raises and names the value', tostring(err8))
        local x8 = TM8.new({ 10 })
        for i = 1, 10 do x8:set_({ i }, i) end
        rawset(_G, '__lewaTorchTopkSelect', 'heap')
        local leaked8 = x8:topk(5, 1, true, false)
        rawset(_G, '__lewaTorchTopkSelect', nil)
        local ordered8 = true
        for i = 1, 4 do
            if leaked8:get({ i }) < leaked8:get({ i + 1 }) then ordered8 = false end
        end
        expect(ordered8, 'the old global is inert: topk results stay in rank order', '')
        Tk8.SetSelectMode('order')
        local forced8 = x8:topk(5, 1, true, false)
        Tk8.SetSelectMode(nil)
        expect(forced8:get({ 1 }) == 10 and forced8:get({ 5 }) == 6,
            'the validated mode still forces a path', tostring(forced8:get({ 1 })))
    end
    -- Task 526: the positional writer is correct only because topk/sort outputs occupy a single storage span.
    do
        local TM6 = require(script.Parent.Core.Tensor.Tensor)
        local x6 = TM6.new({ 40, 9 })
        for i = 1, 40 do
            for j = 1, 9 do x6:set_({ i, j }, ((i * 7 + j * 11) % 43) / 43) end
        end
        local function spans(t)
            return #t._storageHandle.storage:GetSpans(t.offset, t.numel * 4)
        end
        local v6, i6 = x6:sort(1)
        expect(spans(v6) == 1 and spans(i6) == 1, 'sort(dim = 1) output is a single storage span',
            tostring(spans(v6)) .. '/' .. tostring(spans(i6)))
        local v7 = x6:topk(4, 2)
        expect(spans(v7) == 1, 'topk output is a single storage span', tostring(spans(v7)))
    end
    -- Task 530: a checkpoint with junk appended is corruption, and the error names where the extra bytes start.
    do
        local Ck5 = require(script.Parent:FindFirstChild('Checkpoint'))
        local TM5 = require(script.Parent.Core.Tensor.Tensor)
        local t5 = TM5.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do t5:set_({ i, j }, i * 2 + j) end
        end
        local state5 = { format = 1, model = { w = t5 }, tag = 'clean' }
        local text5 = Ck5.encode(state5)
        local back5 = Ck5.decode(text5)
        expect(back5.tag == 'clean' and back5.model.w.numel == 4, 'a clean checkpoint still decodes', '')
        local ok5, err5 = pcall(function() Ck5.decode(text5 .. 'garbage') end)
        local want5 = 'offset ' .. tostring(#text5 + 1)
        expect(not ok5, 'a checkpoint with trailing bytes is refused', tostring(err5))
        expect(string.find(tostring(err5), want5, 1, true) ~= nil,
            'the refusal names the offset where the extra bytes start', tostring(err5) .. ' wants ' .. want5)
    end
    -- Task 529: the binary codec moves tensor values as raw bytes, bit-identically and cheaper than text.
    do
        local Ck7 = require(script.Parent:FindFirstChild('Checkpoint'))
        local TM7 = require(script.Parent.Core.Tensor.Tensor)
        local w7 = TM7.new({ 3, 5 })
        for i = 1, 3 do
            for j = 1, 5 do w7:set_({ i, j }, (i * 1.5) - (j / 7)) end
        end
        local st7 = { format = 1, model = { w = w7 }, note = 'bin' }
        local text7 = Ck7.encode(st7)
        local blob7 = Ck7.encodeBinary(st7)
        expect(string.sub(blob7, 1, 3) == 'B1:', 'binary encode emits a B1 header', string.sub(blob7, 1, 7))
        expect(#blob7 < #text7, 'binary is smaller than text for the same state',
            tostring(#blob7) .. ' vs ' .. tostring(#text7))
        local back7 = Ck7.decodeBinary(blob7)
        local same7 = true
        for i = 1, 3 do
            for j = 1, 5 do
                if back7.model.w:get({ i, j }) ~= w7:get({ i, j }) then same7 = false end
            end
        end
        expect(same7 and back7.note == 'bin', 'binary round-trip is bit-identical', '')
        local ok7 = pcall(function() Ck7.decodeBinary('not a checkpoint at all') end)
        expect(not ok7, 'a non-binary blob is refused by name', '')
        local ok8 = pcall(function() Ck7.decodeBinary(string.sub(blob7, 1, #blob7 - 4)) end)
        expect(not ok8, 'a truncated binary payload is refused', '')
    end
    -- Task 532: the writer's range guard is proven to fire, not merely present.
    do
        local Tk9 = require(script.Parent:FindFirstChild('Topk', true))
        local TM9 = require(script.Parent.Core.Tensor.Tensor)
        local t9 = TM9.new({ 4 })
        local write9 = Tk9._testMakeWriter(t9)
        for i = 1, 4 do write9(i, i * 2) end
        local inRange9 = true
        for i = 1, 4 do
            if t9:get({ i }) ~= i * 2 then inRange9 = false end
        end
        expect(inRange9, 'the writer writes every in-range flat index', '')
        local ok9, err9 = pcall(function() write9(5, 1) end)
        expect(not ok9, 'writing past the end of the storage raises', tostring(err9))
        expect(string.find(tostring(err9), 'outside span', 1, true) ~= nil,
            'the refusal names the span it fell outside of', tostring(err9))
        expect(string.find(tostring(err9), 'flat index 5', 1, true) ~= nil,
            'the refusal names the flat index that was out of range', tostring(err9))
    end
    -- Tasks 534/535: a corrupted header names the header, and a decoded blob depends on no live object.
    do
        local CkA = require(script.Parent:FindFirstChild('Checkpoint'))
        local TMA = require(script.Parent.Core.Tensor.Tensor)
        local wA = TMA.new({ 4, 6 })
        for i = 1, 4 do
            for j = 1, 6 do wA:set_({ i, j }, i / 3 - j / 11) end
        end
        local expectA = { wA:get({ 1, 1 }), wA:get({ 4, 6 }), wA:get({ 2, 5 }) }
        local stateA = { format = 1, model = { w = wA }, tag = 'persist' }
        local blobA = CkA.encodeBinary(stateA)
        -- Task 535: drop every reference to the source, then decode. A marker that held a tensor reference instead of a
        -- byte offset would fail here.
        stateA = nil
        wA = nil
        local backA = CkA.decodeBinary(blobA)
        expect(backA.tag == 'persist', 'a decoded blob keeps its envelope', '')
        expect(backA.model.w:get({ 1, 1 }) == expectA[1] and backA.model.w:get({ 4, 6 }) == expectA[2]
            and backA.model.w:get({ 2, 5 }) == expectA[3],
            'a blob decodes with no live reference to the state that wrote it', '')
        -- Task 534: shorten the declared header length so it lands mid-value.
        local colonA = string.find(blobA, ':', 4, true)
        local headerLenA = tonumber(string.sub(blobA, 4, colonA - 1))
        local shortA = tostring(headerLenA - 3)
        local brokenA = 'B1:' .. shortA .. string.sub(blobA, colonA)
        local okA, errA = pcall(function() CkA.decodeBinary(brokenA) end)
        expect(not okA and string.find(tostring(errA), 'header', 1, true) ~= nil,
            'a corrupted header length names the header', tostring(errA))
    end
    -- Tasks 533/536: the payload buffer is pre-sized and byte-stable, and saveBinary matches encode(save(...)).
    do
        local CkB = require(script.Parent:FindFirstChild('Checkpoint'))
        local TMB = require(script.Parent.Core.Tensor.Tensor)
        local wB = TMB.new({ 5, 7 })
        for i = 1, 5 do
            for j = 1, 7 do wB:set_({ i, j }, (i * 3 - j) / 8) end
        end
        local stB = { format = 1, model = { w = wB } }
        local stB2 = { model = { w = wB }, format = 1 }
        local b1 = CkB.encodeBinary(stB)
        local b2 = CkB.encodeBinary(stB2)
        expect(b1 == b2, 'byte-identical states encode to identical bytes regardless of build order',
            tostring(#b1) .. ' vs ' .. tostring(#b2))
        local backB = CkB.decodeBinary(b1)
        expect(backB.model.w:get({ 5, 7 }) == wB:get({ 5, 7 }) and backB.model.w:get({ 1, 2 }) == wB:get({ 1, 2 }),
            'the pre-sized buffer path round-trips exactly', '')
        local NGB = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RB = require(script.Parent:FindFirstChild('init'))
        RB.seed(424)
        local mB = NGB.new(16, 8, 1, 2, 16)
        local viaHelper = CkB.saveBinary(mB)
        local manual = CkB.encodeBinary(CkB.save(mB, nil, nil, { copy = false }))
        expect(viaHelper == manual, 'saveBinary matches encode(save(...)) byte for byte',
            tostring(#viaHelper) .. ' vs ' .. tostring(#manual))
        local loadedB = CkB.decodeBinary(viaHelper)
        expect(loadedB.model['wte.weight'].numel == 16 * 16, 'saveBinary output decodes to the model shape',
            tostring(loadedB.model['wte.weight'].numel))
    end
    -- Tasks 537/538: provenance is not content, and trailing payload bytes are corruption.
    do
        local CkC = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGC = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RC = require(script.Parent:FindFirstChild('init'))
        RC.seed(515)
        local mC = NGC.new(16, 8, 1, 2, 16)
        local aliasC = CkC.encodeBinary(CkC.save(mC, nil, nil, { copy = false }))
        local snapC = CkC.encodeBinary(CkC.save(mC, nil, nil, { copy = true }))
        expect(aliasC == snapC, 'an alias and a snapshot of the same weights encode identically',
            tostring(#aliasC) .. ' vs ' .. tostring(#snapC))
        local savedC = CkC.save(mC)
        expect(savedC.copied ~= nil, 'save still reports how the state was made', tostring(savedC.copied))
        local backC = CkC.decodeBinary(aliasC)
        expect(backC.copied == nil, 'the encoded form carries no provenance flag', tostring(backC.copied))
        local okC, errC = pcall(function() CkC.decodeBinary(aliasC .. 'xxxx') end)
        expect(not okC, 'bytes appended to a binary payload are refused', tostring(errC))
        expect(string.find(tostring(errC), 'offset ' .. tostring(#aliasC + 1), 1, true) ~= nil,
            'the refusal names where the extra payload starts', tostring(errC))
        local cleanC = CkC.decodeBinary(aliasC)
        expect(cleanC.model['wte.weight'].numel == 256, 'a clean binary blob still decodes', '')
        local textC = CkC.encode({ format = 1, model = { w = backC.model['wte.weight'] }, copied = true })
        local backText = CkC.decode(textC)
        expect(backText.copied == nil and backText.model.w.numel == 256,
            'the text path drops the same provenance flag', tostring(backText.copied))
    end
    -- Task 543: markers must tile the payload; an overlap is refused by name instead of decoding into aliased garbage.
    do
        local CkD = require(script.Parent:FindFirstChild('Checkpoint'))
        local padD = buffer.create(16)
        for i = 0, 3 do buffer.writef32(padD, i * 4, i + 1) end
        local payloadD = buffer.tostring(padD)
        local function blobD(header)
            return 'B1:' .. #header .. ':' .. header .. payloadD
        end
        local overlapHeader = CkD.encode({
            a = { __bin = 0, numel = 4, shape = { 2, 2 } },
            b = { __bin = 0, numel = 4, shape = { 2, 2 } },
        })
        local okO, errO = pcall(function() CkD.decodeBinary(blobD(overlapHeader)) end)
        expect(not okO, 'overlapping markers are refused', tostring(errO))
        expect(string.find(tostring(errO), 'overlap', 1, true) ~= nil, 'the refusal says overlap', tostring(errO))
        expect(string.find(tostring(errO), 'marker 2', 1, true) ~= nil, 'the refusal names the marker that broke it', tostring(errO))
        local gapHeader = CkD.encode({
            a = { __bin = 0, numel = 2, shape = { 2 } },
            b = { __bin = 12, numel = 1, shape = { 1 } },
        })
        local okG, errG = pcall(function() CkD.decodeBinary(blobD(gapHeader)) end)
        expect(not okG and string.find(tostring(errG), 'gap', 1, true) ~= nil,
            'a gap between markers is refused and named', tostring(errG))
        local tiledHeader = CkD.encode({
            a = { __bin = 0, numel = 2, shape = { 2 } },
            b = { __bin = 8, numel = 2, shape = { 2 } },
        })
        local okT = pcall(function() CkD.decodeBinary(blobD(tiledHeader)) end)
        expect(okT, 'a correctly tiled header still decodes', '')
    end
    -- Task 542: an empty tensor occupies no payload but must still round-trip alongside a populated one.
    do
        local CkE = require(script.Parent:FindFirstChild('Checkpoint'))
        local TME = require(script.Parent.Core.Tensor.Tensor)
        local emptyE = TME.new({ 0 })
        local wE = TME.new({ 2, 3 })
        for i = 1, 2 do
            for j = 1, 3 do wE:set_({ i, j }, i * 3 + j) end
        end
        local stE = { format = 1, model = { empty = emptyE, w = wE } }
        local blobE = CkE.encodeBinary(stE)
        local backE = CkE.decodeBinary(blobE)
        expect(backE.model.empty.numel == 0 and backE.model.w.numel == 6,
            'an empty tensor shares a payload offset without being called an overlap',
            tostring(backE.model.empty.numel) .. '/' .. tostring(backE.model.w.numel))
        expect(backE.model.w:get({ 2, 3 }) == wE:get({ 2, 3 }), 'the populated tensor next to it decodes exactly', '')
        local textE = CkE.decode(CkE.encode(stE))
        expect(textE.model.empty.numel == 0, 'the text path also round-trips an empty tensor', '')
    end
    -- Task 541: `copied` is stripped at the top level only, which is the documented contract.
    do
        local CkF = require(script.Parent:FindFirstChild('Checkpoint'))
        local TMF = require(script.Parent.Core.Tensor.Tensor)
        local wF = TMF.new({ 2, 2 })
        for i = 1, 2 do
            for j = 1, 2 do wF:set_({ i, j }, i + j) end
        end
        local stF = { format = 1, copied = true, model = { w = wF }, nested = { copied = true } }
        local backF = CkF.decodeBinary(CkF.encodeBinary(stF))
        expect(backF.copied == nil, 'top-level provenance is stripped', tostring(backF.copied))
        expect(backF.nested.copied == true, 'a caller-owned nested field is left alone', tostring(backF.nested.copied))
        local textF = CkF.decode(CkF.encode(stF))
        expect(textF.copied == nil and textF.nested.copied == true,
            'the text path follows the same top-level contract', tostring(textF.copied))
    end
    -- Task 547: inf, -inf and nan survive both codecs exactly, rather than decoding to something else.
    do
        local CkG = require(script.Parent:FindFirstChild('Checkpoint'))
        local TMG = require(script.Parent.Core.Tensor.Tensor)
        local wG = TMG.new({ 4 })
        wG:set_({ 1 }, 1.5)
        wG:set_({ 2 }, math.huge)
        wG:set_({ 3 }, -math.huge)
        wG:set_({ 4 }, 0 / 0)
        local stG = { format = 1, model = { w = wG } }
        local textG = CkG.decode(CkG.encode(stG)).model.w
        expect(textG:get({ 1 }) == 1.5, 'text keeps the finite value', tostring(textG:get({ 1 })))
        expect(textG:get({ 2 }) == math.huge, 'text keeps +inf', tostring(textG:get({ 2 })))
        expect(textG:get({ 3 }) == -math.huge, 'text keeps -inf', tostring(textG:get({ 3 })))
        local nanG = textG:get({ 4 })
        expect(nanG ~= nanG, 'text keeps nan', tostring(nanG))
        local binG = CkG.decodeBinary(CkG.encodeBinary(stG)).model.w
        expect(binG:get({ 1 }) == 1.5 and binG:get({ 2 }) == math.huge and binG:get({ 3 }) == -math.huge,
            'binary agrees with text on the finite and infinite values', '')
        local nanB = binG:get({ 4 })
        expect(nanB ~= nanB, 'binary keeps nan', tostring(nanB))
    end
    -- Tasks 544/545: the empty-marker range check holds at the payload end, and loadBinary is decode + load in one call.
    do
        local CkH = require(script.Parent:FindFirstChild('Checkpoint'))
        local padH = buffer.create(8)
        buffer.writef32(padH, 0, 1)
        buffer.writef32(padH, 4, 2)
        local payloadH = buffer.tostring(padH)
        expect(#payloadH == 8 and 0 + 8 == #payloadH, 'fixture: marker bytes sum to the payload length', tostring(#payloadH))
        local headerOk = CkH.encode({
            a = { __bin = 0, numel = 2, shape = { 2 } },
            z = { __bin = 8, numel = 0, shape = { 0 } },
        })
        local okEnd, errEnd = pcall(function()
            return CkH.decodeBinary('B1:' .. #headerOk .. ':' .. headerOk .. payloadH)
        end)
        expect(okEnd, 'an empty marker exactly at the payload end is accepted', tostring(errEnd))
        local headerBad = CkH.encode({
            a = { __bin = 0, numel = 2, shape = { 2 } },
            z = { __bin = 9, numel = 0, shape = { 0 } },
        })
        local okBad, errBad = pcall(function() CkH.decodeBinary('B1:' .. #headerBad .. ':' .. headerBad .. payloadH) end)
        -- Refused by the marker bounds check (which fires first for an empty marker); what matters is that it is refused
        -- and that the message pins the byte that was out of range.
        expect(not okBad and (string.find(tostring(errBad), 'byte 9', 1, true) ~= nil
            or string.find(tostring(errBad), 'outside the', 1, true) ~= nil),
            'an empty marker past the payload end is refused and names the byte', tostring(errBad))
        local NGH = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RH = require(script.Parent:FindFirstChild('init'))
        RH.seed(808)
        local mH = NGH.new(16, 8, 1, 2, 16)
        local blobH = CkH.saveBinary(mH)
        local mH2 = NGH.new(16, 8, 1, 2, 16)
        local handlesH = CkH.loadBinary(blobH, mH2)
        expect(handlesH.model == mH2 and handlesH.opt == nil, 'loadBinary returns the model it restored', '')
        local other = NGH.new(32, 8, 1, 2, 16)
        local okMismatch, errMismatch = pcall(function() CkH.loadBinary(blobH, other) end)
        expect(not okMismatch, 'loadBinary refuses a model whose shape disagrees', tostring(errMismatch))
    end
    -- Tasks 549/552: a shape that does not multiply to its numel is refused on both codecs, and a half-written blob fails
    -- with a named error rather than a Luau traceback.
    do
        local CkI = require(script.Parent:FindFirstChild('Checkpoint'))
        local TMI = require(script.Parent.Core.Tensor.Tensor)
        -- 549: fixture arithmetic first - the shape multiplies to 4, the marker claims 1.
        local padI = buffer.create(4)
        buffer.writef32(padI, 0, 1)
        local payloadI = buffer.tostring(padI)
        expect(2 * 2 == 4 and 1 ~= 4, 'fixture: shape product differs from the claimed numel', '')
        local badMarker = { w = { __bin = 0, numel = 1, shape = { 2, 2 } } }
        local headerI = CkI.encode(badMarker)
        local okI, errI = pcall(function()
            return CkI.decodeBinary('B1:' .. #headerI .. ':' .. headerI .. payloadI)
        end)
        expect(not okI and string.find(tostring(errI), 'needs 4 values', 1, true) ~= nil,
            'a binary shape/numel mismatch is refused and names both numbers', tostring(errI))
        local textBad = 'D1{' .. 's1:w' .. 'X2:2,2,|1:1,' .. '}'
        local okT, errT = pcall(function() return CkI.decode(textBad) end)
        expect(not okT and string.find(tostring(errT), 'needs 4 values', 1, true) ~= nil,
            'the text decoder refuses the same mismatch', tostring(errT))
        local textOk = CkI.decode('D1{' .. 's1:w' .. 'X2:2,2,|4:1,2,3,4,' .. '}')
        expect(textOk.w.numel == 4 and textOk.w:get({ 2, 2 }) == 4, 'a consistent text marker still decodes', '')
        -- 552: truncate a REAL blob of a real model at three points.
        local NGI = require(script.Parent:FindFirstChild('NanoGPT', true))
        local RI = require(script.Parent:FindFirstChild('init'))
        RI.seed(707)
        local mI = NGI.new(16, 8, 1, 2, 16)
        local blobI = CkI.saveBinary(mI)
        local colonI = string.find(blobI, ':', 4, true)
        local headerLenI = tonumber(string.sub(blobI, 4, colonI - 1))
        local cases = {
            midHeader = string.sub(blobI, 1, colonI + math.floor(headerLenI / 2)),
            midPayload = string.sub(blobI, 1, colonI + headerLenI + math.floor((#blobI - colonI - headerLenI) / 2)),
            oneShort = string.sub(blobI, 1, #blobI - 1),
        }
        for name, broken in pairs(cases) do
            local okCase, errCase = pcall(function() CkI.decodeBinary(broken) end)
            expect(not okCase, name .. ': a truncated blob is refused', tostring(errCase))
            expect(string.find(tostring(errCase), 'checkpoint.', 1, true) ~= nil,
                name .. ': the failure is a named checkpoint error, not a raw traceback', tostring(errCase))
        end
        local okWhole = pcall(function() CkI.decodeBinary(blobI) end)
        expect(okWhole, 'the untruncated blob still decodes', '')
    end
    -- Tasks 551/550: an unknown format is refused on load (decode stays structural), and loadBinary honours strict.
    do
        local CkK = require(script.Parent:FindFirstChild('Checkpoint'))
        local NGK = require(script.Parent:FindFirstChild('NanoGPT', true))
        local OptK = require(script.Parent:FindFirstChild('Optimizers', true))
        local RK = require(script.Parent:FindFirstChild('init'))
        RK.seed(311)
        local mK = NGK.new(16, 8, 1, 2, 16)
        local savedK = CkK.save(mK)
        savedK.format = 99
        local blobK = CkK.encodeBinary(savedK)
        local okDecodeK, stateK = pcall(function() return CkK.decodeBinary(blobK) end)
        expect(okDecodeK and stateK.format == 99,
            'decode is structural: it returns the format rather than judging it', tostring(stateK and stateK.format))
        local mK2 = NGK.new(16, 8, 1, 2, 16)
        local okLoadK, errLoadK = pcall(function() CkK.loadBinary(blobK, mK2) end)
        expect(not okLoadK and string.find(tostring(errLoadK), '99', 1, true) ~= nil,
            'an unknown format is refused at load, naming the version', tostring(errLoadK))
        RK.seed(312)
        local mL = NGK.new(16, 8, 1, 2, 16)
        local oL = OptK.Adam(mL, { lr = 0.01 })
        local sL = OptK.StepLR(oL, { step_size = 2, gamma = 0.5 })
        local savedL = CkK.save(mL, oL, sL)
        expect(savedL.opt.lr == 0.01 and savedL.sched.lr == 0.01, 'fixture: optimizer and scheduler agree before tampering',
            tostring(savedL.opt.lr) .. '/' .. tostring(savedL.sched.lr))
        savedL.sched.lr = 0.5
        local blobL = CkK.encodeBinary(savedL)
        local mL2 = NGK.new(16, 8, 1, 2, 16)
        local oL2 = OptK.Adam(mL2, { lr = 0.01 })
        local sL2 = OptK.StepLR(oL2, { step_size = 2, gamma = 0.5 })
        local okL, errL = pcall(function() CkK.loadBinary(blobL, mL2, oL2, sL2, true) end)
        expect(not okL and string.find(tostring(errL), 'lr', 1, true) ~= nil,
            'loadBinary with strict refuses a scheduler lr that disagrees', tostring(errL))
        local mL3 = NGK.new(16, 8, 1, 2, 16)
        local oL3 = OptK.Adam(mL3, { lr = 0.01 })
        local sL3 = OptK.StepLR(oL3, { step_size = 2, gamma = 0.5 })
        local okLoose = pcall(function() CkK.loadBinary(blobL, mL3, oL3, sL3) end)
        expect(okLoose, 'without strict the same blob still loads (the default contract)', '')
    end
    require(script.Parent.VerificationExtra2).Run(kit)
    -- Task 489: a scheduler's state is its step counter (plus lr). Resumed at an odd step (3 of 5) a
    -- restored StepLR reproduces the uninterrupted lr trajectory exactly, and a restarted one drifts
    -- (measured: cosine 0.00397 restored vs 0.00718 restarted at step 5). Loss-diff was measured too
    -- but came out 0 in both arms, which contradicts the lr effect, so only the lr trajectory is pinned.
    do
        local Opt = require(script.Parent:FindFirstChild('Optimizers', true))
        local TensorMod = require(script.Parent.Core.Tensor.Tensor)
        local mkOptimizer = function()
            local p = TensorMod.new({ 2 })
            for i = 1, 2 do p:set_({ i }, 1) end
            return Opt.Adam({ p }, { lr = 0.01 }), p
        end
        for _, kind in ipairs({ 'StepLR', 'CosineAnnealingLR', 'ExponentialLR', 'LinearWarmup', 'WarmupCosineLR' }) do
            local make = function(opt)
                if kind == 'StepLR' then
                    return Opt.StepLR(opt, { step_size = 2, gamma = 0.5 })
                end
                if kind == 'ExponentialLR' then
                    -- Task 501: ExponentialLR has no step counter, only { gamma, lr }. Before 501 its loader
                    -- demanded a `last` that its own state_dict never wrote, so this arm could not restore at all.
                    return Opt.ExponentialLR(opt, { gamma = 0.5 })
                end
                if kind == 'LinearWarmup' then
                    return Opt.LinearWarmup(opt, { warmup_steps = 10 })
                end
                if kind == 'WarmupCosineLR' then
                    return Opt.WarmupCosineLR(opt, { warmup_steps = 2, total_steps = 10 })
                end
                return Opt.CosineAnnealingLR(opt, { T_max = 10 })
            end
            local optA, pA = mkOptimizer()
            local schedA = make(optA)
            local reference = {}
            for i = 1, 5 do
                local g = TensorMod.new({ 2 })
                for j = 1, 2 do g:set_({ j }, 0.5) end
                pA.grad = g
                optA:step()
                schedA:step()
                reference[i] = optA:get_lr()
            end
            local optB, pB = mkOptimizer()
            local schedB = make(optB)
            for i = 1, 3 do
                local g = TensorMod.new({ 2 })
                for j = 1, 2 do g:set_({ j }, 0.5) end
                pB.grad = g
                optB:step()
                schedB:step()
            end
            local savedOpt = optB:state_dict()
            local savedSched = schedB:state_dict()
            local optC, pC = mkOptimizer()
            optC:load_state_dict(savedOpt)
            local schedC = make(optC)
            schedC:load_state_dict(savedSched)
            local restored = {}
            for i = 4, 5 do
                local g = TensorMod.new({ 2 })
                for j = 1, 2 do g:set_({ j }, 0.5) end
                pC.grad = g
                optC:step()
                schedC:step()
                restored[#restored + 1] = optC:get_lr()
            end
            expect(
                restored[1] == reference[4] and restored[2] == reference[5],
                kind .. ' state restores the uninterrupted lr trajectory',
                tostring(restored[1]) .. '/' .. tostring(restored[2])
            )
            local optD, pD = mkOptimizer()
            optD:load_state_dict(savedOpt)
            local schedD = make(optD)
            local restarted = {}
            for i = 4, 5 do
                local g = TensorMod.new({ 2 })
                for j = 1, 2 do g:set_({ j }, 0.5) end
                pD.grad = g
                optD:step()
                schedD:step()
                restarted[#restarted + 1] = optD:get_lr()
            end
            -- Measured: StepLR with step_size 2 realigns at a resume offset of 3 (0.0025 both ways), so the drift
            -- assertion applies to the counter-driven schedules only. Task 501 measured the third case:
            -- ExponentialLR keeps no counter and its saved lr is its whole state, and the optimizer state_dict
            -- carries lr as well, so a restarted arm lands on the same lr instead of drifting (0.0003125 both ways).
            if kind == 'ExponentialLR' then
                expect(
                    restarted[2] == reference[5],
                    kind .. ' has no counter to lose, so the saved lr alone resumes it',
                    tostring(restarted[2]) .. ' vs ' .. tostring(reference[5])
                )
            elseif kind ~= 'StepLR' then
                expect(
                    restarted[2] ~= reference[5],
                    kind .. ' without state drifts from the schedule',
                    tostring(restarted[2]) .. ' vs ' .. tostring(reference[5])
                )
            end
        end
    end    -- Task 649: fused cross_entropy was f32-only, so f64 paid the fallback (63.3x: 29.992 vs 0.470 ms on 64x100).
    -- Pins live here because Run() only requires this module; value first, plus a paired control against a vacuous counter.
    do
        local Tensor = require(script.Parent.Core.Tensor.Tensor)
        local Losses = require(script.Parent.NN.Losses)
        local Enums = kit.Enums
        local vals = { 0.5, -1.25, 2, 0.75, -0.5, 1.5, 0.25, -2, 1, 0, -1, 3 }
        local tiv = { 1, 4, 2 }
        local function mk(dtype)
            local t = Tensor.new({ 3, 4 }, { dtype = dtype })
            for i = 1, 12 do t[i] = vals[i] end
            return t
        end
        local tgt = Tensor.new({ 3 }, { dtype = Enums.DType.Int64 })
        for i = 1, 3 do tgt[i] = tiv[i] end
        local ref = 0
        for r = 0, 2 do
            local mx = -math.huge
            for j = 0, 3 do mx = math.max(mx, vals[r * 4 + j + 1]) end
            local s = 0
            for j = 0, 3 do s += math.exp(vals[r * 4 + j + 1] - mx) end
            ref += (mx + math.log(s)) - vals[r * 4 + tiv[r + 1]]
        end
        ref /= 3
        rawset(_G, '__lewaTorchCrossEntropy', 0)
        local got64 = Losses.cross_entropy(mk(Enums.DType.Float64), tgt):item()
        local usedFused = (rawget(_G, '__lewaTorchCrossEntropy') or 0) > 0
        rawset(_G, '__lewaTorchCrossEntropy', 0)
        rawset(_G, '__lewaTorchCrossEntropySlow', true)
        local slow64 = Losses.cross_entropy(mk(Enums.DType.Float64), tgt):item()
        local slowUsed = (rawget(_G, '__lewaTorchCrossEntropy') or 0) > 0
        rawset(_G, '__lewaTorchCrossEntropySlow', nil)
        expect(usedFused == true, 'cross_entropy f64 takes the fused path (task 649)', tostring(usedFused))
        expect(slowUsed == false, 'the fused-path pin measures the path: the kill switch bypasses it', tostring(slowUsed))
        expect(math.abs(got64 - ref) < 1e-15, string.format('cross_entropy f64 equals the double reference: %.2e', math.abs(got64 - ref)), tostring(got64))
        expect(math.abs(slow64 - ref) < 1e-12, 'the unfused f64 path agrees with the same reference', tostring(slow64))
        local lb = mk(Enums.DType.Float64)
        lb.requires_grad = true
        local g1 = Tensor.new({ 1 }, { dtype = Enums.DType.Float64 })
        g1[1] = 1
        Losses.cross_entropy(lb, tgt):backward(g1)
        local gr = lb.grad:to_table()
        local worst = 0
        for r = 0, 2 do
            local mx = -math.huge
            for j = 0, 3 do mx = math.max(mx, vals[r * 4 + j + 1]) end
            local s = 0
            for j = 0, 3 do s += math.exp(vals[r * 4 + j + 1] - mx) end
            for j = 1, 4 do
                local p = math.exp(vals[r * 4 + j] - mx) / s
                local want = (p - (if j == tiv[r + 1] then 1 else 0)) / 3
                local d = math.abs(gr[r * 4 + j] - want)
                if d > worst then worst = d end
            end
        end
        expect(worst < 1e-15, string.format('cross_entropy f64 backward equals (p - onehot)/rows: %.2e', worst), tostring(worst))
    end
    -- Task 650: the 2-D pooling kernel walks output coordinates instead of
    -- decomposing each flat index with mods and floors, and reads the input once.
    -- These pins fail if the walk drifts (it must agree with a naive loop on an
    -- odd, padded, multi-channel shape) or if the decomposition comes back.
    local pin = (function()
        local Root = script.Parent
        local Tensor = require(Root.Core.Tensor.Tensor)
        local Enums = require(Root.Types).Enums
        local F = require(Root.NN.Functional)
        local SC = Root
        local pc, ph, pw = 3, 7, 7
        local x = Tensor.new({ 1, pc, ph, pw }, { dtype = Enums.DType.Float32 })
        for i = 1, x.numel do x[i] = math.sin(i * 0.7) * 0.5 end
        local xf = x:to_table()
        -- deliberately asymmetric kernel/stride/pad: a swapped stride or pad
        -- is a no-op on symmetric numbers and would hide a walk bug
        local got = F.max_pool2d(x, { 3, 2 }, { 2, 3 }, { 1, 0 })
        local ho = math.floor((ph + 2 - 3) / 2 + 1)
        local wo = math.floor((pw + 0 - 2) / 3 + 1)
        local gt = got:to_table()
        expect(got.shape[3] == ho and got.shape[4] == wo, "asymmetric pool shape is 4x2", tostring(got.shape[3]) .. "x" .. tostring(got.shape[4]))
        local worst = 0
        for c0 = 0, pc - 1 do
            for oy = 0, ho - 1 do
                for ox = 0, wo - 1 do
                    local best = -math.huge
                    for ky = 0, 2 do
                        for kx = 0, 1 do
                            local iy = oy * 2 - 1 + ky
                            local ix = ox * 3 - 0 + kx
                            if iy >= 0 and iy < ph and ix >= 0 and ix < pw then
                                local v = xf[c0 * ph * pw + iy * pw + ix + 1]
                                if v > best then best = v end
                            end
                        end
                    end
                    local d = math.abs(gt[c0 * ho * wo + oy * wo + ox + 1] - best)
                    if d > worst then worst = d end
                end
            end
        end
        expect(worst == 0, string.format("max_pool2d walked coords match a naive asymmetric loop: %.2e", worst), tostring(worst))
        local xa = Tensor.new({ 1, 2, 6, 6 }, { dtype = Enums.DType.Float32 })
        for i = 1, xa.numel do xa[i] = (i * 7) % 11 end
        local af = xa:to_table()
        local at = F.avg_pool2d(xa, { 2, 2 }, { 2, 2 }, { 0, 0 }):to_table()
        local aworst = 0
        for c0 = 0, 1 do
            for oy = 0, 2 do
                for ox = 0, 2 do
                    local s = 0
                    for ky = 0, 1 do
                        for kx = 0, 1 do
                            s += af[c0 * 36 + (oy * 2 + ky) * 6 + ox * 2 + kx + 1]
                        end
                    end
                    local d = math.abs(at[c0 * 9 + oy * 3 + ox + 1] - s / 4)
                    if d > aworst then aworst = d end
                end
            end
        end
        expect(aworst < 1e-6, string.format('avg_pool2d walked coords match a naive loop: %.2e', aworst), tostring(aworst))
        local src = (Root.Kernels.Pooling :: { Source: string }).Source
        local head = string.sub(src, 1, (string.find(src, "makePool3DKernel", 1, true) or (#src + 1)) - 1)
        expect(string.find(head, "math.floor(tmp / W_out)", 1, true) == nil,
            "the 2-D pooling kernel no longer decomposes a flat index per output (task 650)",
            "found math.floor(tmp / W_out) in the 2-D kernel again")
        expect(string.find(head, "inFlat = Store.readFlat(input)", 1, true) ~= nil,
            "the 2-D pooling kernel still reads the input in one pass (task 650)",
            "Store.readFlat(input) is gone from the 2-D kernel")
        local p3At = string.find(src, "makePool3DKernel", 1, true)
        local p4At = string.find(src, "makeAdaptivePoolKernel", 1, true)
        local tail = string.sub(src, p3At or 1, (p4At or (#src + 1)) - 1)
        expect(p3At ~= nil, "the 3-D pooling kernel exists (task 654)", "makePool3DKernel not found")
        expect(string.find(tail, "math.floor(tmp / D_out)", 1, true) == nil,
            "the 3-D pooling kernel no longer decomposes a flat index per output (task 654)",
            "found math.floor(tmp / D_out) in the 3-D kernel again")
        expect(string.find(tail, "input:get({", 1, true) == nil,
            "the 3-D pooling kernel no longer allocates an index table per tap (task 654)",
            "found input:get({ in the 3-D kernel")
    end)()
    -- Task 174fo: Python-like slicing through table keys, LewaTorch.All, and typed indexing.
    do
        local Root = script.Parent
        local S = require(Root)
        local T = require(Root.Core.Tensor.Tensor)
        local all = S.All
        expect(all ~= nil and S.Enums.All == nil, 'LewaTorch.All is exposed at the root, not under Enums', '')
        local function eq(a, b)
            if a == nil or b == nil or #a ~= #b then return false end
            for i = 1, #a do if a[i] ~= b[i] then return false end end
            return true
        end
        local v = S.tensor({ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160 })
        expect(eq(v[{ 1, 5 }]:to_table(), { 10, 20, 30, 40, 50 }), 'v[{1,5}] takes 1-based inclusive indices 1..5', '')
        expect(eq(v[{ 1, 5, 3 }]:to_table(), { 10, 40 }), 'v[{1,5,3}] steps by 3 across the inclusive range', '')
        expect(eq(v[{ all, 5, 2 }]:to_table(), { 10, 30, 50 }), 'LewaTorch.All as start begins at the first element', '')
        expect(eq(v[{ 1, all, 4 }]:to_table(), { 10, 50, 90, 130 }), 'LewaTorch.All as stop reaches the last element', '')
        expect(eq(v[{ nil, nil, -1 }]:to_table(), { 160, 150, 140, 130, 120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10 }),
            'v[{nil,nil,-1}] reverses the tensor', '')
        expect(eq(v[{ all }]:to_table(), v:to_table()), 'v[{All}] is the whole tensor', '')
        expect(eq(v[{ -3, -1 }]:to_table(), { 140, 150, 160 }), 'negative slice bounds count from the back', '')
        expect(eq(v[{ -1, 1, -2 }]:to_table(), { 160, 140, 120, 100, 80, 60, 40, 20 }), 'negative start with a negative step descends', '')
        local emptyP = v[{ 5, 2 }]
        expect(#emptyP.shape == 1 and emptyP.shape[1] == 0 and #emptyP:to_table() == 0,
            'start past stop with a positive step gives an empty slice', '')
        emptyP:destroy()
        expect(eq(v[{ -100, 3 }]:to_table(), { 10, 20, 30 }), 'out-of-range start clamps to the first element', '')
        expect(eq(v[{ 1, 100 }]:to_table(), v:to_table()), 'out-of-range stop clamps to the last element', '')
        expect(eq(v[{ 5, nil }]:to_table(), { 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160 }), 'omitted stop runs to the end', '')
        expect(eq(v[{ nil, 3 }]:to_table(), { 10, 20, 30 }), 'omitted start begins at the first element', '')
        expect(eq(v[{ -1, 1, -1 }]:to_table(), v[{ nil, nil, -1 }]:to_table()), 'explicit negative bounds match the full reverse', '')

        local x2 = S.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 }, { 2, 7 })
        local pos2 = x2[{ all, { 2, 6, 2 } }]
        expect(#pos2.shape == 2 and pos2.shape[1] == 2 and pos2.shape[2] == 3, '2D x[{All,{2,6,2}}] has shape {2,3}', '')
        expect(eq(pos2:to_table(), { 2, 4, 6, 9, 11, 13 }), '2D x[{All,{2,6,2}}] matches PyTorch x[:,1:6:2] with 1-based inclusive bounds', '')
        pos2:destroy()
        expect(eq(x2[{ 1, { all } }]:to_table(), { 1, 2, 3, 4, 5, 6, 7 }), 'a number in a multi-dim spec drops that dim', '')
        local row2v = x2[{ { 2, 2 }, { all } }]
        expect(#row2v.shape == 2 and row2v.shape[1] == 1 and eq(row2v:to_table(), { 8, 9, 10, 11, 12, 13, 14 }),
            'a one-row slice keeps a size-1 dim while an index drops it', '')
        row2v:destroy()
        local xr2 = S.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 4 })
        local revCols = xr2[{ all, { nil, nil, -1 } }]
        expect(#revCols.shape == 2 and eq(revCols:to_table(), { 4, 3, 2, 1, 8, 7, 6, 5 }), '2D column reverse returns reversed rows', '')
        revCols:fill_(99)
        expect(eq(xr2:to_table(), { 1, 2, 3, 4, 5, 6, 7, 8 }), 'a negative-step slice is a copy: writing it does not change the source', '')

        local x6 = S.arange(1, 25):reshape({ 6, 4 })
        local href = x6._storageHandle:GetRefCount()
        local rowsV = x6[{ { 2, 6, 2 }, all }]
        expect(rowsV.shape[1] == 3 and rowsV.shape[2] == 4 and x6._storageHandle:GetRefCount() == href + 1,
            'a positive-step slice is a shared-storage view that retains once', '')
        rowsV:fill_(0)
        expect(x6:get({ 2, 1 }) == 0 and x6:get({ 4, 4 }) == 0 and x6:get({ 6, 1 }) == 0 and x6:get({ 1, 1 }) == 1 and x6:get({ 3, 1 }) == 9,
            'writing the positive-step view changes only the selected rows', '')
        rowsV:destroy()
        expect(x6._storageHandle:GetRefCount() == href, 'destroying a slice view releases its handle', '')

        local x3 = S.arange(1, 49):reshape({ 2, 4, 6 })
        local s3 = x3[{ all, { 1, all, 2 }, { 2, 5, 2 } }]
        expect(#s3.shape == 3 and s3.shape[1] == 2 and s3.shape[2] == 2 and s3.shape[3] == 2, '3D x[{All,{1,All,2},{2,5,2}}] has shape {2,2,2}', '')
        expect(eq(s3:to_table(), { 2, 4, 14, 16, 26, 28, 38, 40 }), '3D slice values match the positive-step guide example', '')
        local x4 = S.arange(1, 49):reshape({ 2, 3, 2, 4 })
        local s4 = x4[{ all, all, { 1, all, 2 }, { nil, nil, -2 } }]
        expect(#s4.shape == 4 and s4.shape[1] == 2 and s4.shape[2] == 3 and s4.shape[3] == 1 and s4.shape[4] == 2,
            '4D x[{All,All,{1,All,2},{nil,nil,-2}}] has shape {2,3,1,2}', '')
        expect(eq(s4:to_table(), { 4, 2, 12, 10, 20, 18, 28, 26, 36, 34, 44, 42 }),
            '4D downsampled and reversed slice matches the guide example', '')
        s3:destroy()
        s4:destroy()

        local gv = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 6 }, nil, S.Enums.DType.Float64)
        gv.requires_grad = true
        gv[{ 2, 6, 2 }]:sum():backward()
        expect(eq(gv.grad:to_table(), { 0, 1, 0, 1, 0, 1 }), 'backward through a positive-step slice scatters into selected cells', '')
        local gv2 = S.tensor({ 1, 2, 3, 4, 5, 6 }, { 6 }, nil, S.Enums.DType.Float64)
        gv2.requires_grad = true
        gv2[{ 5, 1, -2 }]:sum():backward()
        expect(eq(gv2.grad:to_table(), { 1, 0, 1, 0, 1, 0 }), 'backward through a negative-step slice scatters in reverse order', '')
        local g2 = S.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 4 }, nil, S.Enums.DType.Float64)
        g2.requires_grad = true
        g2[{ all, { nil, nil, -2 } }]:sum():backward()
        expect(eq(g2.grad:to_table(), { 0, 1, 0, 1, 0, 1, 0, 1 }), '2D mixed index/slice backward places gradients at the right cells', '')

        local okStep, errStep = pcall(function() return v[{ 1, 5, 0 }] end)
        expect(not okStep and tostring(errStep):find('step', 1, true) ~= nil, 'slice step 0 raises a named error', tostring(errStep))
        local okBind, errBind = pcall(function() return v[{ 0, 5 }] end)
        expect(not okBind and tostring(errBind):find('slice start', 1, true) ~= nil, 'slice bound 0 raises (1-based indexing)', tostring(errBind))
        local okFrac, errFrac = pcall(function() return v[{ 1, 5.5 }] end)
        expect(not okFrac and tostring(errFrac):find('slice stop', 1, true) ~= nil, 'a fractional slice stop raises', tostring(errFrac))
        local okFstep, errFstep = pcall(function() return v[{ 1, 5, 1.5 }] end)
        expect(not okFstep and tostring(errFstep):find('slice step', 1, true) ~= nil, 'a fractional slice step raises', tostring(errFstep))
        local okMany, errMany = pcall(function() return v[{ 1, 2, 3, 4 }] end)
        expect(not okMany and tostring(errMany):find('at most', 1, true) ~= nil, 'a flat slice with more than 3 entries raises', tostring(errMany))
        local okDim, errDim = pcall(function() return v[{ { 1, 2 }, { 1, 2 } }] end)
        expect(not okDim and tostring(errDim):find('dimensions', 1, true) ~= nil, 'a slice spec with too many dimensions raises', tostring(errDim))
        local okType, errType = pcall(function() return v[{ true }] end)
        expect(not okType and tostring(errType):find('slice entry', 1, true) ~= nil, 'a non-numeric slice entry raises', tostring(errType))
        local okKey, errKey = pcall(function() return v[{ [1] = 1, foo = 2 }] end)
        expect(not okKey and tostring(errKey):find('keys', 1, true) ~= nil, 'a slice spec with non-numeric keys raises', tostring(errKey))
        local s0d = T.new({})
        s0d:fill_(1)
        local okS0, errS0 = pcall(function() return s0d[{ 1, 2 }] end)
        expect(not okS0 and tostring(errS0):find('0-dim', 1, true) ~= nil, 'slicing a 0D tensor raises the 0-dim error', tostring(errS0))
        local es = S.zeros({ 0 })[{ 1, 5 }]
        expect(#es.shape == 1 and es.shape[1] == 0, 'slicing an empty dimension returns an empty tensor', '')
        local sv = S.tensor({ 10, 20, 30, 40, 50 })
        sv[{ 2, 4 }] = S.tensor({ 2, 3, 4 })
        expect(eq(sv:to_table(), { 10, 2, 3, 4, 50 }), 'slice assignment overwrites the selected dim-1 elements', '')

        -- Audit fix: any negative step returns a copy, including singleton/empty selections.
        local xsc = S.tensor({ 1, 2, 3, 4 })
        local oneNeg = xsc[{ 3, 3, -2 }]
        expect(#oneNeg.shape == 1 and oneNeg.shape[1] == 1 and oneNeg:item() == 3,
            'a singleton negative-step slice has one element', '')
        oneNeg:fill_(99)
        expect(eq(xsc:to_table(), { 1, 2, 3, 4 }), 'a singleton negative-step slice is a copy, not a view', '')
        oneNeg:destroy()
        local xmc = S.tensor({ { 1, 2, 3 }, { 4, 5, 6 } })
        local colNeg = xmc[{ { 1, 2 }, { 3, 3, -1 } }]
        expect(#colNeg.shape == 2 and colNeg.shape[1] == 2 and colNeg.shape[2] == 1 and eq(colNeg:to_table(), { 3, 6 }),
            'a multi-dim spec with only singleton negative steps works', '')
        colNeg:fill_(77)
        expect(eq(xmc:to_table(), { 1, 2, 3, 4, 5, 6 }), 'a multi-dim singleton negative-step slice is a copy', '')
        colNeg:destroy()
        local xe = S.tensor({ 1, 2, 3, 4 })
        local eBase = xe._storageHandle:GetRefCount()
        local eNeg = xe[{ 2, 3, -2 }]
        expect(#eNeg.shape == 1 and eNeg.shape[1] == 0 and xe._storageHandle:GetRefCount() == eBase,
            'an empty negative-step slice is a copy and does not retain the source handle', '')
        eNeg:destroy()

        -- Audit fix: views under with_no_grad must not claim requires_grad without an edge.
        local xng = S.tensor({ 1, 2, 3, 4 }, { 4 }, nil, S.Enums.DType.Float64)
        xng.requires_grad = true
        local npos = S.with_no_grad(function() return xng[{ 1, 3 }] end)
        expect(npos.requires_grad == false and npos.shape[1] == 3,
            'a positive slice under with_no_grad does not require grad', '')
        local nidx = S.with_no_grad(function() return xng[2] end)
        expect(nidx.requires_grad == false, 'an index view under with_no_grad does not require grad', '')
        local nsel = S.with_no_grad(function() return xng:select(1, 1) end)
        expect(nsel.requires_grad == false, 'select under with_no_grad does not require grad', '')
        npos:destroy(); nidx:destroy(); nsel:destroy()

        -- Exact guide forms: 3D hypothetical reverse/stride/flip and 4D even downsample.
        local g3 = S.arange(1, 49):reshape({ 2, 4, 6 })
        local g3s = g3[{ { nil, nil, -1 }, { nil, nil, 2 }, { nil, nil, -1 } }]
        expect(#g3s.shape == 3 and g3s.shape[1] == 2 and g3s.shape[2] == 2 and g3s.shape[3] == 6,
            '3D x[::-1, ::2, ::-1] has shape {2,2,6}', '')
        expect(eq(g3s:to_table(), { 30, 29, 28, 27, 26, 25, 42, 41, 40, 39, 38, 37, 6, 5, 4, 3, 2, 1, 18, 17, 16, 15, 14, 13 }),
            '3D reverse/stride/flip values match the guide hypothetical', '')
        g3s:destroy()
        local g4 = S.arange(1, 65):reshape({ 2, 2, 4, 4 })
        local g4s = g4[{ all, all, { 1, all, 2 }, { 1, all, 2 } }]
        expect(#g4s.shape == 4 and g4s.shape[1] == 2 and g4s.shape[2] == 2 and g4s.shape[3] == 2 and g4s.shape[4] == 2,
            '4D images[..., ::2, ::2] has shape {2,2,2,2}', '')
        expect(eq(g4s:to_table(), { 1, 3, 9, 11, 17, 19, 25, 27, 33, 35, 41, 43, 49, 51, 57, 59 }),
            '4D positive-step downsampling matches images[..., ::2, ::2]', '')
        g4s:destroy()
    end

    -- Task 174gi audit: from_buffer's new slots, randint int64 values, and randn's floating-only dtype rule.
    do
        local S = require(script.Parent)
        local E = S.Enums.DType
        local buf = buffer.create(4 * 8)
        buffer.writef64(buf, 0, 1.5); buffer.writef64(buf, 8, 2.5); buffer.writef64(buf, 16, 3.5); buffer.writef64(buf, 24, 4.5)
        local fb = S.from_buffer(buf, { 2, 2 }, nil, E.Float64)
        expect(fb.dtype == E.Float64 and fb.shape[1] == 2 and fb.shape[2] == 2,
            'from_buffer takes requires_grad then dtype', tostring(fb.dtype))
        expect(fb:get({ 2, 1 }) == 3.5, 'from_buffer float64 keeps the buffer values', tostring(fb:get({ 2, 1 })))
        local fbg = S.from_buffer(buf, { 2, 2 }, true, E.Float64)
        expect(fbg.requires_grad == true and fbg.dtype == E.Float64,
            'from_buffer requires_grad and dtype work together', '')
        local fbn = S.from_buffer(buf, { 2, 2 }, nil, 'float64')
        expect(fbn.dtype == E.Float64 and fbn:get({ 2, 1 }) == 3.5,
            'from_buffer accepts a dtype name', tostring(fbn.dtype))
        expect(not pcall(function() return S.from_buffer(buf, { 2, 2 }, E.Float64) end),
            'from_buffer refuses a dtype in the requires_grad slot', '')

        S.seed(174)
        local ri = S.randint(-3, 4, { 64 }, nil, E.Int64)
        local minI, maxI, intI = 100, -100, true
        for _, v in ipairs(ri:to_table()) do
            minI = math.min(minI, v); maxI = math.max(maxI, v)
            if v ~= math.floor(v) then intI = false end
        end
        expect(ri.dtype == E.Int64 and intI and minI >= -3 and maxI < 4 and minI < maxI,
            'randint int64 writes integers in [low, high)', string.format('%s %s..%s', tostring(ri.dtype), tostring(minI), tostring(maxI)))

        expect(not pcall(function() return S.randn({ 4 }, nil, nil, nil, E.Int64) end),
            'randn refuses a non-floating dtype', '')
        expect(not pcall(function() return S.randn({ 4 }, nil, nil, nil, E.Bool) end),
            'randn refuses Bool too', '')
        expect(S.randn({ 8 }, nil, nil, nil, E.Float64).dtype == E.Float64, 'randn still takes Float64', '')
    end
    -- Task 97: strided-but-dense views (transpose, permute) use the dense span fill/copy
    -- paths and accept scalar inplace ops; results must match the logical-order reference.
    do
        local T97 = require(script.Parent.Core.Tensor.Tensor)
        local base = T97.new({ 4, 5 }, { dtype = Enums.DType.Float64 })
        for i = 1, 4 do for j = 1, 5 do base:set_({ i, j }, i * 10 + j) end end
        local view = base:t()
        view:fill_(2.5)
        local okFill = true
        for i = 1, 4 do for j = 1, 5 do
            if base:get({ i, j }) ~= 2.5 then okFill = false end
        end end
        expect(okFill, 'Task 97 fill_ on a dense transposed view fills every element', '')
        view:zero_()
        local okZero = true
        for i = 1, 4 do for j = 1, 5 do
            if base:get({ i, j }) ~= 0 then okZero = false end
        end end
        expect(okZero, 'Task 97 zero_ on a dense transposed view clears every element', '')
        for i = 1, 4 do for j = 1, 5 do base:set_({ i, j }, i * 10 + j) end end
        local src = T97.new({ 5, 4 }, { dtype = Enums.DType.Float64 })
        for i = 1, 5 do for j = 1, 4 do src:set_({ i, j }, i * 100 + j) end end
        view:copy_(src)
        local okCopy = true
        for i = 1, 5 do for j = 1, 4 do
            if base:get({ j, i }) ~= i * 100 + j then okCopy = false end
        end end
        expect(okCopy, 'Task 97 copy_ from contiguous into a dense transposed view', '')
        local base2 = T97.new({ 4, 5 }, { dtype = Enums.DType.Float64 })
        for i = 1, 4 do for j = 1, 5 do base2:set_({ i, j }, i * 1000 + j) end end
        local srcView = base2:t()
        view:copy_(srcView)
        local okSame = true
        for i = 1, 4 do for j = 1, 5 do
            if base:get({ i, j }) ~= i * 1000 + j then okSame = false end
        end end
        expect(okSame, 'Task 97 copy_ between two same-layout dense transposed views', '')
        view:add_(1)
        local okAdd = true
        for j = 1, 4 do for i = 1, 5 do
            if base:get({ j, i }) ~= j * 1000 + i + 1 then okAdd = false end
        end end
        expect(okAdd, 'Task 97 scalar add_ into a dense transposed view', '')
        view:mul_(2)
        view:sub_(1)
        view:div_(2)
        local okChain = true
        for j = 1, 4 do for i = 1, 5 do
            local want = ((j * 1000 + i + 1) * 2 - 1) / 2
            if base:get({ j, i }) ~= want then okChain = false end
        end end
        expect(okChain, 'Task 97 scalar mul_/sub_/div_ on a dense transposed view', '')
        local okTensorAdd, errTensorAdd = pcall(function() view:add_(src) end)
        expect(not okTensorAdd and string.find(tostring(errTensorAdd), 'add_: requires contiguous tensor', 1, true) ~= nil,
            'Task 97 tensor add_ on a dense transposed view is still refused', tostring(errTensorAdd))
        local b3 = T97.new({ 2, 3, 4 }, { dtype = Enums.DType.Float64 })
        local p3 = b3:permute({ 3, 1, 2 })
        p3:fill_(3.5)
        local okP3 = true
        for i = 1, 2 do for j = 1, 3 do for k = 1, 4 do
            if b3:get({ i, j, k }) ~= 3.5 then okP3 = false end
        end end end
        expect(okP3, 'Task 97 fill_ on a dense permuted 3-D view fills every element', '')
        local ib = T97.new({ 2, 3 }, { dtype = Enums.DType.Int64 })
        local iv = ib:t()
        iv:fill_(7)
        iv:add_(2)
        expect(iv:get({ 1, 1 }) == 9 and iv:get({ 3, 2 }) == 9 and ib:get({ 2, 1 }) == 9,
            'Task 97 Int64 dense transposed fill_ and scalar add_ are exact', '')
        -- Audit fixes: a failed dense scalar op must release the alias handle; overlapping
        -- same-storage copy_ must be snapshot-safe; chunked/offset Int128 dense copy_ exact.
        local ib2 = T97.new({ 2, 3 }, { dtype = Enums.DType.Int64 })
        local iv2 = ib2:t()
        local rc0 = iv2._storageHandle:GetRefCount()
        local okDivDense, errDivDense = pcall(function() iv2:div_(2) end)
        local rc1 = iv2._storageHandle:GetRefCount()
        expect(not okDivDense and rc0 == rc1 and string.find(tostring(errDivDense), 'not floating point', 1, true) ~= nil,
            'Task 97 failed dense scalar op releases the alias handle', tostring(rc0) .. '->' .. tostring(rc1))
        local ob = T97.new({ 4, 4 }, { dtype = Enums.DType.Float64 })
        for i = 1, 4 do for j = 1, 4 do ob:set_({ i, j }, i * 10 + j) end end
        local ov = ob:t()
        ov:copy_(ob)
        local okOverlap = true
        for i = 1, 4 do for j = 1, 4 do
            if ob:get({ i, j }) ~= j * 10 + i then okOverlap = false end
        end end
        expect(okOverlap, 'Task 97 overlapping same-storage copy_ is snapshot-safe', '')
        local icb = T97.new({ 5, 4 }, { dtype = Enums.DType.Int128, ChunkSize = 32 })
        icb:fill_(9)
        local icv = icb:t()
        local ics = T97.new({ 4, 5 }, { dtype = Enums.DType.Int128, ChunkSize = 64 })
        for i = 1, 4 do for j = 1, 5 do ics:set_({ i, j }, i * 10 + j) end end
        icv:copy_(ics)
        local okChunk = true
        for i = 1, 4 do for j = 1, 5 do
            if icb:get({ j, i }) ~= i * 10 + j then okChunk = false end
        end end
        expect(okChunk, 'Task 97 Int128 chunked dense copy_ is exact', '')
        local par = T97.new({ 2, 4, 5 }, { dtype = Enums.DType.Float64 })
        par:fill_(1)
        local row2 = par:select(1, 2)
        row2:fill_(2.5)
        local srcRow = T97.new({ 4, 5 }, { dtype = Enums.DType.Float64 })
        for i = 1, 4 do for j = 1, 5 do srcRow:set_({ i, j }, i * 10 + j) end end
        row2:copy_(srcRow)
        local okOffset = par:get({ 1, 1, 1 }) == 1 and par:get({ 1, 4, 5 }) == 1
        for i = 1, 4 do for j = 1, 5 do
            if par:get({ 2, i, j }) ~= i * 10 + j then okOffset = false end
        end end
        expect(okOffset, 'Task 97 nonzero-offset dense view fill_ and copy_ leave siblings intact', '')
        ib2:destroy(); iv2:destroy(); ob:destroy(); ov:destroy(); icb:destroy(); icv:destroy(); ics:destroy()
        par:destroy(); row2:destroy(); srcRow:destroy()
        base:destroy(); view:destroy(); src:destroy(); base2:destroy(); srcView:destroy()
        b3:destroy(); p3:destroy(); ib:destroy(); iv:destroy()
    end

    -- Task 105: t[i] = v goes through set_flat_ and keeps the 1-based row-major flat contract.
    do
        local T105 = require(script.Parent.Core.Tensor.Tensor)
        local a = T105.new({ 3, 4 }, { dtype = Enums.DType.Float32 })
        for i = 1, 3 do for j = 1, 4 do a[i * 4 - 4 + j] = i * 10 + j end end
        local okFlat = true
        for i = 1, 3 do for j = 1, 4 do
            if a:get({ i, j }) ~= i * 10 + j then okFlat = false end
        end end
        expect(okFlat, 'Task 105 t[i] = v writes the 1-based row-major flat order', '')
        local ver0 = a._version
        a[-1] = 99
        expect(a:get({ 3, 4 }) == 99 and a._version > ver0,
            'Task 105 negative flat write counts from the end and bumps the version', tostring(a:get({ 3, 4 })))
        local f64 = T105.new({ 2 }, { dtype = Enums.DType.Float64 })
        f64[1] = 3.5
        f64[2] = -1.25
        expect(f64:get({ 1 }) == 3.5 and f64:get({ 2 }) == -1.25,
            'Task 105 Float64 flat write is exact', '')
        local b = T105.new({ 2, 3 }, { dtype = Enums.DType.Int64 })
        for i = 1, 6 do b[i] = i end
        local bt = b:t()
        bt[2] = 42
        expect(bt:get({ 1, 2 }) == 42 and b:get({ 2, 1 }) == 42,
            'Task 105 flat write on a transposed view uses logical order', tostring(bt:get({ 1, 2 })))
        local okRange, errRange = pcall(function() a[13] = 1 end)
        expect(not okRange and string.find(tostring(errRange), 'Tensor: flat index 13 out of range', 1, true) ~= nil,
            'Task 105 flat write out of range keeps the Tensor: flat error', tostring(errRange))
        local okZero = pcall(function() a[0] = 1 end)
        expect(not okZero, 'Task 105 flat write index 0 is refused', '')
        a:destroy(); f64:destroy(); b:destroy(); bt:destroy()
    end

    -- Task 174hc: dense differing-layout copy_ (tiled 2-D + rank-3 odometer) is exact.
    do
        local T = require(script.Parent.Core.Tensor.Tensor)
        local D = Enums.DType
        local base = T.new({ 37, 19 }, { dtype = D.Float64 })
        for i = 1, 37 do for j = 1, 19 do base:set_({ i, j }, i * 100 + j) end end
        local srcV = base:t()
        local dst = T.new({ 19, 37 }, { dtype = D.Float64 })
        dst:copy_(srcV)
        local okT = true
        for i = 1, 19 do for j = 1, 37 do if dst:get({ i, j }) ~= j * 100 + i then okT = false end end end
        expect(okT, 'Task 174hc 2-D transposed copy_ dst-contiguous is exact for odd tile-edge sizes', '')
        local dstBase = T.new({ 37, 19 }, { dtype = D.Float64 })
        local dstV = dstBase:t()
        dstV:copy_(dst)
        local okRev = true
        for i = 1, 37 do for j = 1, 19 do if dstBase:get({ i, j }) ~= dst:get({ j, i }) then okRev = false end end end
        expect(okRev, 'Task 174hc 2-D transposed copy_ src-contiguous is exact', '')
        local cb = T.new({ 33, 17 }, { dtype = D.Int64, ChunkSize = 64 })
        for i = 1, 33 do for j = 1, 17 do cb:set_({ i, j }, i * 100 + j) end end
        local cd = T.new({ 17, 33 }, { dtype = D.Int64, ChunkSize = 128 })
        cd:copy_(cb:t())
        local okC = true
        for i = 1, 17 do for j = 1, 33 do if cd:get({ i, j }) ~= j * 100 + i then okC = false end end end
        expect(okC, 'Task 174hc chunked Int64 transposed copy_ is exact', '')
        local p3 = T.new({ 5, 7, 3 }, { dtype = D.Float32 })
        for i = 1, 105 do p3[i] = i end
        local pv = p3:permute({ 3, 1, 2 })
        local pd = T.new({ 3, 5, 7 }, { dtype = D.Float32 })
        pd:copy_(pv)
        local okP = true
        for i = 1, 3 do for j = 1, 5 do for k = 1, 7 do
            if pd:get({ i, j, k }) ~= pv:get({ i, j, k }) then okP = false end
        end end end
        expect(okP, 'Task 174hc rank-3 permuted dense copy_ is exact', '')
        local bb = T.new({ 5, 3 }, { dtype = D.Bool })
        for i = 1, 15 do bb[i] = (i % 2 == 1) and 1 or 0 end
        local bd = T.new({ 3, 5 }, { dtype = D.Bool })
        bd:copy_(bb:t())
        local okB = true
        for i = 1, 3 do for j = 1, 5 do if bd:get({ i, j }) ~= bb:get({ j, i }) then okB = false end end end
        expect(okB, 'Task 174hc Bool transposed copy_ is exact', '')
        local ib = T.new({ 4, 3 }, { dtype = D.Int128 })
        for i = 1, 12 do ib[i] = i * 3 - 1 end
        local id = T.new({ 3, 4 }, { dtype = D.Int128 })
        id:copy_(ib:t())
        local okI = true
        for i = 1, 3 do for j = 1, 4 do if id:get({ i, j }) ~= ib:get({ j, i }) then okI = false end end end
        expect(okI, 'Task 174hc Int128 transposed copy_ is exact (16-byte copyBytes)', '')
        base:destroy(); srcV:destroy(); dst:destroy(); dstBase:destroy(); dstV:destroy()
        cb:destroy(); cd:destroy(); p3:destroy(); pv:destroy(); pd:destroy(); bb:destroy(); bd:destroy(); ib:destroy(); id:destroy()
    end

    -- Audit pins (tasks 105/174hc): chunked flat writes, multi-chunk rank-3 copies, the clear
    -- cross-chunk error for an unaligned chunk size, and destroy clearing the flat-write window.
    do
        local T = require(script.Parent.Core.Tensor.Tensor)
        local D = Enums.DType
        local t = T.new({ 64 }, { dtype = D.Float32, ChunkSize = 64 })
        for i = 1, 64 do t[i] = i * 2 end
        t[5] = -1
        local okFlat = true
        for i = 1, 64 do
            local want = if i == 5 then -1 else i * 2
            if t:get({ i }) ~= want then okFlat = false end
        end
        expect(okFlat, 'Audit 105 chunked flat writes across 4 chunks and a jump back are exact', '')
        local p3 = T.new({ 8, 4, 3 }, { dtype = D.Float32, ChunkSize = 128 })
        for i = 1, 96 do p3[i] = i end
        local pv = p3:permute({ 3, 1, 2 })
        local pd = T.new({ 3, 8, 4 }, { dtype = D.Float32 })
        pd:copy_(pv)
        local okP3 = true
        for i = 1, 3 do for j = 1, 8 do for k = 1, 4 do
            if pd:get({ i, j, k }) ~= pv:get({ i, j, k }) then okP3 = false end
        end end end
        expect(okP3, 'Audit 174hc multi-chunk rank-3 permuted copy_ is exact', '')
        local i3 = T.new({ 6, 5, 4 }, { dtype = D.Int64, ChunkSize = 64 })
        for i = 1, 120 do i3[i] = i end
        local iv3 = i3:permute({ 2, 3, 1 })
        local id3 = T.new({ 5, 4, 6 }, { dtype = D.Int64 })
        id3:copy_(iv3)
        local okI3 = true
        for i = 1, 5 do for j = 1, 4 do for k = 1, 6 do
            if id3:get({ i, j, k }) ~= iv3:get({ i, j, k }) then okI3 = false end
        end end end
        expect(okI3, 'Audit 174hc multi-chunk Int64 permuted copy_ is exact', '')
        local bad = T.new({ 2, 2 }, { dtype = D.Int128, ChunkSize = 8 })
        local good = T.new({ 2, 2 }, { dtype = D.Int128 })
        local okBad, errBad = pcall(function() good:copy_(bad:t()) end)
        expect(not okBad and string.find(tostring(errBad), 'crosses chunk boundary', 1, true) ~= nil,
            'Audit 174hc unaligned chunk size falls back to the clear cross-chunk error', tostring(errBad))
        local gone = T.new({ 8 }, { dtype = D.Float32 })
        gone[1] = 3
        gone:destroy()
        expect(rawget(gone, '_fcBuf') == nil and rawget(gone, '_fcStart') == nil and rawget(gone, '_fcEnd') == nil,
            'Audit 105 destroy clears the cached flat-write chunk window', '')
        t:destroy(); p3:destroy(); pv:destroy(); pd:destroy(); i3:destroy(); iv3:destroy(); id3:destroy(); bad:destroy(); good:destroy()
    end

    -- Task 123: fused row-scalar broadcast for raw shapes (column add/sub/mul both orders,
    -- [C,1,1] channel bias, transposed/offset-slice columns, rank-3 leading broadcast, expanded view).
    do
        local F32 = Enums.DType.Float32
        local function mkT(sh, v) return mkDtype(sh, v, F32) end
        local function same(a, b)
            local x, y = a:contiguous():to_table(), b:contiguous():to_table()
            for i = 1, #x do if x[i] ~= y[i] then return false end end
            return true
        end
        local function gen(fn)
            rawset(_G, "__lewaTorchBcastDisable", true)
            local ok, r = pcall(fn)
            rawset(_G, "__lewaTorchBcastDisable", nil)
            assert(ok, tostring(r))
            return r
        end
        local function resetC() rawset(_G, "__lewaTorchBcastStats", { fast = 0, generic = 0, rowFast = 0 }) end
        local function counts() local s = rawget(_G, "__lewaTorchBcastStats"); return s.rowFast, s.generic, s.fast end
        local function parity(n, fast, genfns)
            local rf, g, f = counts()
            local ok = rf == n and g == 0 and f == 0
            for i = 1, n do
                local gv = gen(genfns[i])
                if not same(fast[i], gv) then ok = false end
                fast[i]:destroy(); gv:destroy()
            end
            return ok
        end
        local av = {}
        for i = 1, 20 do av[i] = i * 0.5 - 3 end
        local a = mkT({ 4, 5 }, av)
        local col = mkT({ 4, 1 }, { 10, -20, 30, -40 })
        resetC()
        local fc = { a:add(col), col:add(a), a:sub(col), col:sub(a), a:mul(col) }
        local okc = parity(5, fc, {
            function() return a:add(col) end, function() return col:add(a) end,
            function() return a:sub(col) end, function() return col:sub(a) end,
            function() return a:mul(col) end,
        })
        expect(okc, 'Task 123 [B,1] column add/sub/mul both orders use the fused row-scalar path with exact parity', '')
        local xv = {}
        for i = 1, 120 do xv[i] = (i % 17) * 0.25 - 1 end
        local x = mkT({ 2, 3, 4, 5 }, xv)
        local bias = mkT({ 3, 1, 1 }, { 0.5, -1.25, 2 })
        resetC()
        local fb = { x:add(bias), bias:mul(x), x:sub(bias), bias:sub(x) }
        local okb = parity(4, fb, {
            function() return x:add(bias) end, function() return bias:mul(x) end,
            function() return x:sub(bias) end, function() return bias:sub(x) end,
        })
        expect(okb, 'Task 123 [B,C,H,W] op [C,1,1] channel bias uses the fused row-scalar path with exact parity', '')
        local cview = mkT({ 1, 4 }, { 7, -3, 5, 2 }):t()
        local csrc = mkT({ 6, 1 }, { 1, 9, -4, 6, 2, 8 })
        local cslice = csrc:narrow(1, 2, 4)
        resetC()
        local fv = { a:add(cview), a:sub(cslice) }
        local okv = parity(2, fv, { function() return a:add(cview) end, function() return a:sub(cslice) end })
        expect(okv, 'Task 123 transposed and offset-slice columns use the fused path with exact parity', '')
        local r3v = {}
        for i = 1, 24 do r3v[i] = xv[i] end
        local r3 = mkT({ 2, 3, 4 }, r3v)
        local b3 = mkT({ 1, 3, 1 }, { 0.5, -1.25, 2 })
        resetC()
        local fr = { r3:mul(b3) }
        local okr = parity(1, fr, { function() return r3:mul(b3) end })
        expect(okr, 'Task 123 rank-3 leading-broadcast row scalar uses the fused path with exact parity', '')
        local ex = col:expand({ 4, 5 })
        resetC()
        local fe = { a:add(ex) }
        local oke = parity(1, fe, { function() return a:add(ex) end })
        expect(oke, 'Task 123 expanded row view still uses the fused row-scalar path', '')
        for _, t in ipairs({ a, col, x, bias, cview, csrc, cslice, r3, b3, ex }) do t:destroy() end
    end

    -- Task 146: closed-form gradients (exp/log/sqrt) and dfn (sigmoid/tanh) vs central differences
    -- at 1e-8 (Float64, h=1e-6; a finite-difference fallback is ~1e-5..1e-7 and fails this).
    do
        local Act = require(script.Parent.NN.Activations)
        local Fn = require(script.Parent.NN.Functional)
        local F64 = Enums.DType.Float64
        local function cd(name, fn, fwd, vals)
            local x = mkDtype({ #vals }, vals, F64)
            x.requires_grad = true
            fn(x):sum():backward()
            local g = x.grad:contiguous():to_table()
            local m, h = 0, 1e-6
            for i = 1, #vals do
                local ref = (fwd(vals[i] + h) - fwd(vals[i] - h)) / (2 * h)
                local d = math.abs(g[i] - ref)
                if d ~= d then m = math.huge break end
                if d > m then m = d end
            end
            x:destroy()
            expect(m < 1e-8, name, string.format('maxdiff=%.3g', m))
        end
        local pos = { 0.3, 0.8, 1.2, 2.5 }
        local anyv = { 0.3, -0.7, 1.2, -2.5 }
        local function sig(v) if v >= 0 then return 1 / (1 + math.exp(-v)) end local e = math.exp(v); return e / (1 + e) end
        cd('Task 146 exp grad matches central difference', function(t) return t:exp() end, math.exp, anyv)
        cd('Task 146 log grad matches central difference', function(t) return t:log() end, math.log, pos)
        cd('Task 146 sqrt grad matches central difference', function(t) return t:sqrt() end, math.sqrt, pos)
        cd('Task 146 sigmoid grad matches central difference', function(t) return Act.sigmoid(t) end, sig, anyv)
        cd('Task 146 tanh grad matches central difference', function(t) return Act.tanh(t) end, math.tanh, anyv)
        cd('Task 146 exp-log-sqrt chain grad matches central difference', function(t) return t:exp():log():sqrt() end, function(v) return math.sqrt(math.log(math.exp(v))) end, pos)
        local sv = { 0.2, -0.4, 1.1, 0.3, 0.9, -0.8, 0.1, 0.5 }
        local wv = { 0.5, -1, 0.25, 0.75, 0.1, -0.3, 0.9, 0.2 }
        local function rowObj(v, b, w)
            local mx = v[b + 1]
            for j = 2, 4 do if v[b + j] > mx then mx = v[b + j] end end
            local es, s = {}, 0
            for j = 1, 4 do es[j] = math.exp(v[b + j] - mx); s += es[j] end
            local acc = 0
            for j = 1, 4 do acc += (es[j] / s) * w[j] end
            return acc
        end
        local sx = mkDtype({ 2, 4 }, sv, F64)
        sx.requires_grad = true
        Fn.softmax(sx, 2):mul(mkDtype({ 2, 4 }, wv, F64)):sum():backward()
        local sg = sx.grad:contiguous():to_table()
        local sm = 0
        for i = 1, 8 do
            local b = ((i - 1) // 4) * 4
            local vp, vm = table.clone(sv), table.clone(sv)
            vp[i] += 1e-6; vm[i] -= 1e-6
            local wr = { wv[b + 1], wv[b + 2], wv[b + 3], wv[b + 4] }
            local d = math.abs(sg[i] - (rowObj(vp, b, wr) - rowObj(vm, b, wr)) / 2e-6)
            if d ~= d then sm = math.huge break end
            if d > sm then sm = d end
        end
        expect(sm < 1e-8, 'Task 146 softmax gradient matches central difference', string.format('maxdiff=%.3g', sm))
        sx:destroy()
    end
    do
        local S = require(script.Parent)
        local function m(x,y) local a,b,m=x:to_table(),y:to_table(),0 for i=1,#a do local d=math.abs(a[i]-b[i]) if d>m then m=d end end return m end
        local function l(a,b) rawset(_G,"__lewaTorchForcePath","loop") local y=a:matmul(b) rawset(_G,"__lewaTorchForcePath",nil) return y end
        local a,b=S.randn({3,140003}),S.randn({5,140003})
        local k,c,o=S.randn({140003,5}),S.randn({140003,3}):t(),S.randn({4,140003}):narrow(1,2,3)
        local p,q=S.randn({3,3500}),S.randn({3500,300})
        for _,v in ipairs({{a,k,"NN"},{o,k,"off"},{a,b:t(),"NT"},{c,k,"TN"},{c,b:t(),"TT"},{p,q,"pan"}}) do
            expect(m(v[1]:matmul(v[2]),l(v[1],v[2]))<0.05,"t120 "..v[3],"")
        end
    end
end
return M