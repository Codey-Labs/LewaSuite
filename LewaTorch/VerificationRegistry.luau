--!strict
--!optimize 2
--//////////////////////////////////////////////////////////////
-- VerificationRegistry  extracted from Verification (task 301).
--
-- The main Verification module sits against the 200,000-char
-- ModuleScript.Source cap, so pin groups live in modules like this one and
-- receive their helpers as a KIT table rather than requiring Verification
-- back (that would be a require cycle).
--
-- Called as: require(script.Parent.VerificationRegistry)(kit)
--//////////////////////////////////////////////////////////////
local LewaTorch = require(script.Parent)
local TypesMod = require(script.Parent.Types)
type TensorT = TypesMod.Tensor
type ShapeT = TypesMod.Shape
type DTypeT = TypesMod.DType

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
    local mk = kit.mk :: (ShapeT, { number }, DTypeT?) -> TensorT
    local mkDtype = kit.mkDtype :: (ShapeT, { number }, DTypeT) -> TensorT
    local Enums = kit.Enums :: typeof(TypesMod.Enums)
    local Functional = kit.Functional :: { [string]: (...TypesMod.RuntimeValue) -> TensorT }
    local Tensor = kit.Tensor
    local Types = kit.Types
        -- Task 222: whole-registry differentiability coverage. Task 217 curated 16 ops;
        -- this walks EVERY `differentiable = true` claim in Execution.Operation and gives
        -- each one a tiny grad-tracking input. Ops with no builder are REPORTED as
        -- uncovered (counted and listed, never silently skipped) so the gap is visible.
        for _, m in ipairs(script.Parent.Ops:GetChildren()) do
            if m:IsA("ModuleScript") then
                pcall(function() require(m) end)
            end
        end
        local Operation = require(script.Parent.Execution.Operation)
        -- Task 235: a sweep pointed at the wrong (or not-yet-loaded) Operation module used to report 0 claims and prove nothing.
        local okSweep, sweepInfo = Operation.SweepGuard(Operation.All(), 50)
        expect(okSweep, "registry sweep: Operation.All() has at least 50 entries before sweeping (task 235)", sweepInfo)
        local okEmptySweep, emptySweepInfo = Operation.SweepGuard({}, 50)
        expect(not okEmptySweep and string.find(emptySweepInfo, "at least 50", 1, true) ~= nil,
            "registry: sweep guard rejects an empty Operation module with the entry-count message (task 235)", emptySweepInfo)
        if not okSweep then return end
        -- Task 226: no op name may be registered twice; conv2d / conv_transpose2d / conv_transpose3d
        -- have one owner (Ops/Convolution). Duplicate registration itself must raise.
        local regCounts: { [string]: number } = {}
        for _, nm in ipairs(Operation.RegisteredNames()) do regCounts[nm] = (regCounts[nm] or 0) + 1 end
        local dupNames = {}
        for nm, c in pairs(regCounts) do if c > 1 then table.insert(dupNames, nm) end end
        print(string.format("duplicate registrations: %d", #dupNames))
        expect(#dupNames == 0, "registry: no duplicate operation registrations (task 226)", table.concat(dupNames, ","))
        expect(not pcall(function() Operation.Register({ name = "conv2d" } :: TypesMod.RuntimeValue) end), "registry: duplicate registration asserts (task 226)")
        local I64R = Enums.DType.Int64
        local BoolR = Enums.DType.Bool
        local function g(shape: { number }, vals: { number }): TensorT
            local t = mk(shape, vals)
            t.requires_grad = true
            return t
        end
        type GraphTensor = TensorT & { _op: string? }
        local B: { [string]: () -> TensorT } = {}
        local function e1(name: string, fn: (TensorT) -> TensorT)
            B[name] = function() return fn(g({ 2, 2 }, { 1, 2, 3, 4 })) end
        end
        local other = mk({ 2, 2 }, { 2, 1, 1, 2 })
        e1("abs", function(x) return x:abs() end)
        e1("add", function(x) return x:add(other) end)
        e1("clamp", function(x) return x:clamp(0, 3) end)
        e1("cos", function(x) return x:cos() end)
        e1("div", function(x) return x:div(other) end)
        e1("exp", function(x) return x:exp() end)
        e1("log", function(x) return x:log() end)
        e1("log10", function(x) return x:log10() end)
        e1("log1p", function(x) return x:log1p() end)
        e1("log2", function(x) return x:log2() end)
        e1("mul", function(x) return x:mul(other) end)
        e1("neg", function(x) return x:neg() end)
        e1("pow", function(x) return x:pow(2) end)
        e1("reciprocal", function(x) return x:reciprocal() end)
        e1("sin", function(x) return x:sin() end)
        e1("sqrt", function(x) return x:sqrt() end)
        e1("square", function(x) return x:square() end)
        e1("sub", function(x) return x:sub(other) end)
        e1("tan", function(x) return x:tan() end)
        e1("tril", function(x) return x:tril() end)
        e1("triu", function(x) return x:triu() end)
        e1("sum", function(x) return x:sum() end)
        e1("mean", function(x) return x:mean() end)
        e1("prod", function(x) return x:prod() end)
        e1("max", function(x) return x:max(2, true) end)
        e1("min", function(x) return x:min(2, true) end)
        e1("matmul", function(x) return x:matmul(other) end)
        e1("mv", function(x) return x:mv(mk({ 2 }, { 1, 1 })) end)
        B["outer"] = function() return g({ 2 }, { 1, 2 }):outer(mk({ 2 }, { 3, 4 })) end
        e1("index_select", function(x) return x:index_select(2, mk({ 2 }, { 1, 2 }, I64R)) end)
        e1("gather", function(x) return x:gather(2, mk({ 2, 2 }, { 1, 2, 1, 2 }, I64R)) end)
        e1("masked_fill", function(x) return x:masked_fill(mk({ 2, 2 }, { 1, 0, 0, 1 }, BoolR), 0) end)
        e1("kron", function(x) return x:kron(other) end)
        B["cross"] = function() return g({ 3 }, { 1, 2, 3 }):cross(mk({ 3 }, { 3, 2, 1 })) end
        B["dot"] = function() return g({ 3 }, { 1, 2, 3 }):dot(mk({ 3 }, { 1, 1, 1 })) end
        B["diag"] = function() return g({ 3 }, { 1, 2, 3 }):diag() end
        B["cumsum"] = function() return g({ 4 }, { 1, 2, 3, 4 }):cumsum(1) end
        B["cumprod"] = function() return g({ 4 }, { 1, 2, 3, 4 }):cumprod(1) end
        B["bmm"] = function() return g({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }):bmm(mk({ 2, 2, 2 }, { 1, 0, 0, 1, 1, 0, 0, 1 })) end
        B["var"] = function() return g({ 2, 2 }, { 1, 2, 3, 4 }):var() end
        B["std"] = function() return g({ 2, 2 }, { 1, 2, 3, 4 }):std() end
        B["norm"] = function() return g({ 2, 2 }, { 1, 2, 3, 4 }):norm() end
        B["conv2d"] = function()
            return Functional.conv2d(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), mk({ 1, 1, 2, 2 }, { 1, 1, 1, 1 }))
        end
        B["conv3d"] = function()
            return Functional.conv3d(g({ 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), mk({ 1, 1, 2, 2, 2 }, { 1, 1, 1, 1, 1, 1, 1, 1 }))
        end
        B["conv_transpose2d"] = function()
            return Functional.conv_transpose2d(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), mk({ 1, 1, 2, 2 }, { 1, 1, 1, 1 }))
        end
        B["pad"] = function()
            return Functional.pad(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), { 1, 1, 1, 1 }, "constant", 0)
        end
        B["conv_transpose3d"] = function()
            return Functional.conv_transpose3d(g({ 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), mk({ 1, 1, 2, 2, 2 }, { 1, 1, 1, 1, 1, 1, 1, 1 }))
        end
        B["max_pool2d"] = function()
            return Functional.max_pool2d(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), 2, 2, 0)
        end
        B["avg_pool2d"] = function()
            return Functional.avg_pool2d(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), 2, 2, 0)
        end
        B["max_pool3d"] = function()
            return Functional.max_pool3d(g({ 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), 2, 2, 0)
        end
        B["avg_pool3d"] = function()
            return Functional.avg_pool3d(g({ 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), 2, 2, 0)
        end
        -- Task 230: the six claims that had no builder.
        B["addmm"] = function()
            return g({ 2, 2 }, { 0, 0, 0, 0 }):addmm(mk({ 2, 2 }, { 1, 2, 3, 4 }), mk({ 2, 2 }, { 1, 0, 0, 1 }))
        end
        B["bilinear"] = function()
            return Functional.bilinear(g({ 2, 2 }, { 1, 2, 3, 4 }), mk({ 2, 2 }, { 1, 1, 1, 1 }), mk({ 3, 2, 2 }, { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }))
        end
        B["cdist"] = function()
            return g({ 2, 2 }, { 0, 1, 0, 1 }):cdist(mk({ 2, 2 }, { 1, 1, 0, 0 }))
        end
        B["ctc"] = function()
            local ctcLosses = require(script.Parent.NN.Losses)
            return ctcLosses.ctc_loss(g({ 3, 1, 2 }, { -0.1, -2.4, -2.4, -0.1, -0.1, -2.4 }), mk({ 1, 2 }, { 2, 2 }), mk({ 1 }, { 3 }), mk({ 1 }, { 2 }))
        end
        B["pdist"] = function()
            return g({ 2, 2 }, { 0, 1, 0, 1 }):pdist()
        end
        B["where"] = function()
            return g({ 2, 2 }, { 1, 2, 3, 4 }):where(mk({ 2, 2 }, { 1, 0, 0, 1 }, BoolR), mk({ 2, 2 }, { 10, 10, 10, 10 }))
        end
        local names: {string} = {}
        -- Task 331a: user/test custom kernels are not library claims; a second
        -- Verification.Run() in the same clone must still cover every built-in op.
        local CustomMod = require(script.Parent.Kernels.Custom)
        for name, def in pairs(Operation.All()) do
            if def.differentiable == true and not CustomMod.IsCustom(name) then names[#names + 1] = name end
        end
        table.sort(names)
        local covered, detached, backfail = 0, {}, {}
        local uncovered: {string} = {}
        for _, name in ipairs(names) do
            local build = B[name]
            if build == nil then
                uncovered[#uncovered + 1] = name
            else
                local okB, out = pcall(build)
                if not okB then
                    uncovered[#uncovered + 1] = name .. "(builder: " .. string.sub(tostring(out), 1, 60) .. ")"
                else
                    covered += 1
                    local ot = out :: GraphTensor?
                    if ot == nil or (ot.requires_grad ~= true and ot._op == nil) then
                        detached[#detached + 1] = name
                    elseif not pcall(function() ot:sum():backward() end) then
                        backfail[#backfail + 1] = name
                    end
                end
            end
        end
        print(string.format("registry sweep: %d claims, %d covered, %d uncovered, %d detached, %d backward-failed",
            #names, covered, #uncovered, #detached, #backfail))
        if #uncovered > 0 then print("  uncovered: " .. table.concat(uncovered, ",")) end
        expect(#detached == 0, "registry: no covered claim is detached", table.concat(detached, ","))
        expect(#backfail == 0, "registry: covered claims backpropagate", table.concat(backfail, ","))
        expect(covered >= 40, "registry: at least 40 claims covered", tostring(covered))
        expect(#uncovered == 0, "registry: every claim has a builder (task 230)", table.concat(uncovered, ","))
        expect(covered == #names, "registry: covered equals claims", tostring(covered) .. "/" .. tostring(#names))
        -- Task 221: the four adaptive pools are intentionally non-differentiable
        -- (`Ops/Pooling` registers them false, backward deferred). Pinning BOTH the
        -- registry flag and the detached-output consequence means enabling them later
        -- has to be a deliberate act that updates this test, not a silent flip.
        for _, nm in ipairs({ "adaptive_avg_pool2d", "adaptive_avg_pool3d", "adaptive_max_pool2d", "adaptive_max_pool3d" }) do
            local def = Operation.Get(nm)
            expect(def ~= nil and def.differentiable == false, "adaptive pool registered non-differentiable: " .. nm)
        end
        local apOut = Functional.adaptive_max_pool2d(g({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), { 1, 1 })
        expect(apOut.requires_grad ~= true, "adaptive max pool is detached by design (task 221)")
        rawset(_G, "__lewaTorchRegistrySweep", { claims = #names, covered = covered, uncovered = uncovered, detached = detached, backfail = backfail })
end
