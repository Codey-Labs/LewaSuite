--!optimize 2
-- VerificationAPIPart3  split from VerificationAPI (task 196a); pins and order unchanged.
local TypesMod = require(script.Parent.Types)
local M = {}
M.SOURCE_BUDGET = 190000

function M.Run(kit: { [string]: TypesMod.RuntimeValue }, ctx: { [string]: TypesMod.RuntimeValue }): number
    require(script.Parent.VerificationMeta).checkBudget("VerificationAPIPart3", #script.Source, M.SOURCE_BUDGET)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail or "")
    end
    local SC, Tensor, Types, C, flat, mk, allClose, approx = ctx.SC, ctx.Tensor, ctx.Types, ctx.C, ctx.flat, ctx.mk, ctx.allClose, ctx.approx
    -- Task 174gz audit: Transport public entry points and FusedKernel/Fusion wide-dtype guard.
    do
        local Tr = require(script.Parent.Parallel.Transport)
        local TMod = require(script.Parent.Core.Tensor.Tensor)
        local I64 = SC.Enums.DType.Int64
        local F32 = SC.Enums.DType.Float32
        local x = C.fromFlat({5}, {10, 20, 30, 40, 50}, F32)
        local raw = Tr.PackRange(x, 1, 3)
        local dst = C.fromFlat({5}, {0, 0, 0, 0, 0}, F32)
        Tr.WriteRange(dst, 2, raw)
        local dv = flat(dst)
        check(#raw == 8 and approx(dv[3], 20) and approx(dv[4], 30) and approx(dv[1], 0) and approx(dv[5], 0)
            and Tr.PackRange(x, 3, 3) == "",
            "174gz: Transport PackRange/WriteRange move an f32 element range", table.concat(dv, ","))
        Tr.WriteRange(dst, 0, "")
        check(approx(flat(dst)[1], 0), "174gz: Transport WriteRange empty bytes is a no-op", "")
        local isrc = C.fromFlat({4}, {-3, 7, -11, 4}, I64)
        local idst = C.fromFlat({4}, {0, 0, 0, 0}, I64)
        local iraw = Tr.PackRange(isrc, 1, 3)
        Tr.WriteRange(idst, 1, iraw)
        local iv = flat(idst)
        check(#iraw == 16 and iv[1] == 0 and iv[2] == 7 and iv[3] == -11 and iv[4] == 0 and tostring(idst.dtype) == tostring(I64),
            "174gz: Transport PackRange/WriteRange move Int64 values including a negative", table.concat(iv, ","))
        local payload = Tr.EncodeTensor(x)
        local badPayload = {shape = payload.shape, strides = payload.strides, dtypeName = payload.dtypeName,
            bytes = string.sub(payload.bytes, 1, #payload.bytes - 4)}
        local okLen, errLen = pcall(function() return Tr.DecodeTensor(badPayload) end)
        check(not okLen and string.find(tostring(errLen), "Transport: payload length mismatch", 1, true) ~= nil,
            "174gz: Transport DecodeTensor refuses a short payload", tostring(errLen):sub(1, 80))
        local m = C.fromFlat({2, 3}, {1, 2, 3, 4, 5, 6}, F32)
        local idA = Tr.CacheIdentity(m)
        local keyA = Tr.CacheKey(idA)
        local idB = Tr.CacheIdentity(m)
        local view = m:t()
        local idV = Tr.CacheIdentity(view)
        local wantKey = idA.uuid .. ":" .. idA.hver .. ":2x3:3,1:0:" .. tostring(F32)
        local viewKeyA = Tr.CacheKey(idV)
        check(idA.uuid == idB.uuid and idA.hver == idB.hver and keyA == Tr.CacheKey(idB) and keyA == wantKey
            and idA.dtypeName == tostring(F32)
            and idV.uuid == idA.uuid and idV.strides[1] == 1 and idV.strides[2] == 3 and viewKeyA ~= keyA,
            "174gz: Transport CacheIdentity is stable for one storage and CacheKey formats the identity",
            keyA .. " / " .. viewKeyA)
        m:set_({1, 1}, 99)
        local idM = Tr.CacheIdentity(m)
        local viewKeyM = Tr.CacheKey(Tr.CacheIdentity(view))
        check(idM.hver > idA.hver and Tr.CacheKey(idM) ~= keyA and viewKeyM ~= viewKeyA
            and Tr.CacheIdentity(view).hver == idM.hver,
            "174gz: Transport CacheIdentity bumps hver for aliases after a mutation", tostring(idA.hver) .. "->" .. tostring(idM.hver))
        Tr.SetTensorModule(nil)
        local okPre, errPre = pcall(function()
            return Tr.DecodeTensor({shape = {1}, strides = {1}, dtypeName = "Float32", bytes = "\0\0\0\0"})
        end)
        local pre = Tr.Preload()
        check(not okPre and string.find(tostring(errPre), "Transport: preload Tensor serially first", 1, true) ~= nil and pre == TMod,
            "174gz: Transport DecodeTensor before Preload refuses, and Preload returns the Tensor module", tostring(errPre):sub(1, 80))
        local Fused = require(script.Parent.Compiler.FusedKernel)
        local a = C.fromFlat({3}, {1, 2, 3}, F32)
        local b = C.fromFlat({3}, {4, 5, 6}, F32)
        local group = {
            inputIds = {1, 2},
            outShape = {3},
            writeDtype = F32,
            members = {{operation = {name = "mul"}}, {operation = {name = "add"}}},
            program = {
                {fn = function(args) return args[1] * args[2] end, slots = {1, 2}},
                {fn = function(args) return args[1] + args[2] end, slots = {-1, 1}},
            },
        }
        local fk = Fused.Build(group)
        local fctx = {inputs = {a, b}, outputs = {}}
        fk:execute(fctx)
        local fo = fctx.outputs[1]
        local fov = flat(fo)
        check(fk.name == "fused_mul_add" and fk.signature.inputCount == 2 and fk.signature.outputCount == 1
            and fo.shape[1] == 3 and approx(fov[1], 5) and approx(fov[2], 12) and approx(fov[3], 21),
            "174gz: FusedKernel.Build runs a two-op pointwise program in one kernel", table.concat(fov, ","))
        local bk = Fused.BuildMap({kind = "map", fn = function(v) return v * 3 end})
        local mx = C.fromFlat({3}, {1, 2, 3}, F32)
        local mctx = {inputs = {mx}, outputs = {}}
        bk:execute(mctx)
        local mo = mctx.outputs[1]
        local mv = flat(mo)
        check(bk.name == "replay_map" and bk.signature.inputCount == 1 and bk.signature.outputCount == 1
            and approx(mv[1], 3) and approx(mv[2], 6) and approx(mv[3], 9),
            "174gz: FusedKernel.BuildMap replays Tensor:map", table.concat(mv, ","))
        local Capture = require(script.Parent.Graph.Capture)
        local Comp = require(script.Parent.Compiler.Compiler)
        local intA = C.fromFlat({2, 2}, {1, 2, 3, 4}, I64)
        local intB = C.fromFlat({2, 2}, {5, 6, 7, 8}, I64)
        local irI = Capture.Capture(function(p, q) return ((p:mul(q)):add(p)):sum() end, {intA, intB})
        local ckI = Comp.Compile(irI)
        local fusedI = 0
        for _, st in ipairs(ckI:getPlan().steps) do if st.kernel ~= nil then fusedI += 1 end end
        local rI = ckI:execute(intA, intB)
        local eagerI = intA:mul(intB):add(intA):sum()
        check(fusedI == 0 and tostring(rI.dtype) == tostring(I64) and flat(rI)[1] == 80 and flat(eagerI)[1] == 80,
            "174gz: Int64 pointwise chain stays out of fusion and matches eager (80)",
            tostring(flat(rI)[1]) .. "/fused=" .. tostring(fusedI))
        local flA = C.fromFlat({2, 2}, {1, 2, 3, 4}, F32)
        local flB = C.fromFlat({2, 2}, {5, 6, 7, 8}, F32)
        local irF = Capture.Capture(function(p, q) return ((p:mul(q)):add(p)):sum() end, {flA, flB})
        local ckF = Comp.Compile(irF)
        local fusedF = 0
        for _, st in ipairs(ckF:getPlan().steps) do if st.kernel ~= nil then fusedF += 1 end end
        check(fusedF == 1 and approx(flat(ckF:execute(flA, flB))[1], 80, 1e-4),
            "174gz: Float32 pointwise chain fuses and matches eager control", "fused=" .. tostring(fusedF))
    end

    local function checkSoftmaxDims(): ()
        local Fn = require(script.Parent.NN.Functional)
        local function cnt(k: string): number return rawget(_G, k) or 0 end
        local function composed(x: TypesMod.RuntimeValue, d: number, asLog: boolean): TypesMod.RuntimeValue
            local s = x:sub(x:max(d, true):expand(x.shape))
            if asLog then return s:sub(s:exp():sum(d, true):log():expand(x.shape)) end
            local e = s:exp()
            return e:div(e:sum(d, true):expand(x.shape))
        end
        local function diff(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number return a:sub(b):abs():max():item() end
        local vals = table.create(32000)
        for i = 1, 32000 do vals[i] = ((i * 37) % 101 - 50) * 0.03 end
        local x = C.fromFlat({32, 1000}, vals, F32)
        local s0, l0 = cnt("__lewaTorchSoftmax"), cnt("__lewaTorchLogSoftmax")
        local s1, l1 = Fn.softmax(x, 1), Fn.log_softmax(x, 1)
        check(cnt("__lewaTorchSoftmax") == s0 + 1 and cnt("__lewaTorchLogSoftmax") == l0 + 1
            and diff(s1, composed(x, 1, false)) < 1e-5 and diff(l1, composed(x, 1, true)) < 1e-5,
            "162: 2-D {32,1000} dim=1 softmax/log_softmax fuse and match composed", "")
        local g = C.fromFlat({32, 1000}, table.create(32000, 0.5), F32)
        local function gradDiff(asLog: boolean): number
            local a = C.fromFlat({32, 1000}, vals, F32); a.requires_grad = true
            local b = C.fromFlat({32, 1000}, vals, F32); b.requires_grad = true
            local fn = if asLog then Fn.log_softmax else Fn.softmax
            local slow = if asLog then "__lewaTorchLogSoftmaxSlow" else "__lewaTorchSoftmaxSlow"
            fn(a, 1):mul(g):sum():backward()
            rawset(_G, slow, true)
            fn(b, 1):mul(g):sum():backward()
            rawset(_G, slow, nil)
            return diff(a.grad, b.grad)
        end
        check(gradDiff(false) < 1e-4 and gradDiff(true) < 1e-4,
            "162: 2-D dim=1 softmax and log_softmax gradients match composed", "")
        local v3 = table.create(4 * 8 * 64)
        for i = 1, #v3 do v3[i] = ((i * 13) % 89 - 44) * 0.04 end
        local x3 = C.fromFlat({4, 8, 64}, v3, F32)
        s0, l0 = cnt("__lewaTorchSoftmax"), cnt("__lewaTorchLogSoftmax")
        local s3, l3 = Fn.softmax(x3, 3), Fn.log_softmax(x3, 3)
        check(cnt("__lewaTorchSoftmax") == s0 + 1 and cnt("__lewaTorchLogSoftmax") == l0 + 1
            and diff(s3, composed(x3, 3, false)) < 1e-5 and diff(l3, composed(x3, 3, true)) < 1e-5,
            "162: 3-D {4,8,64} dim=3 softmax/log_softmax fuse and match composed", "")
        s0 = cnt("__lewaTorchSoftmax")
        local s2 = Fn.softmax(x3, 2)
        check(cnt("__lewaTorchSoftmax") == s0 + 1 and diff(s2, composed(x3, 2, false)) < 1e-5,
            "162: 3-D dim=2 mid-axis softmax fuses and matches composed", "")
        local capBeforeS, capBeforeL = cnt("__lewaTorchSoftmax"), cnt("__lewaTorchLogSoftmax")
        local okCS, capS = pcall(function()
            local g = SC.Graph(function(v: TypesMod.RuntimeValue) return Fn.softmax(v, 1) end)
            return g(x)
        end)
        local okCL, capL = pcall(function()
            local g = SC.Graph(function(v: TypesMod.RuntimeValue) return Fn.log_softmax(v, 1) end)
            return g(x)
        end)
        check(okCS and okCL and cnt("__lewaTorchSoftmax") == capBeforeS and cnt("__lewaTorchLogSoftmax") == capBeforeL
            and diff(capS, composed(x, 1, false)) < 1e-5 and diff(capL, composed(x, 1, true)) < 1e-5,
            "162: capture guard declines the dim=1 fused path", tostring(capS):sub(1, 80))
        local xt = x:t()
        local trBefore = cnt("__lewaTorchSoftmax")
        local trOut = Fn.softmax(xt, 1)
        check(cnt("__lewaTorchSoftmax") == trBefore and diff(trOut, composed(xt, 1, false)) < 1e-5,
            "162: non-contiguous transposed input declines the fused path", "")
        rawset(_G, "__lewaTorchLogSoftmaxSlow", true)
        local kBefore = cnt("__lewaTorchLogSoftmax")
        local slowOut = Fn.log_softmax(x, 1)
        rawset(_G, "__lewaTorchLogSoftmaxSlow", nil)
        check(cnt("__lewaTorchLogSoftmax") == kBefore and diff(slowOut, composed(x, 1, true)) < 1e-5,
            "162: dim=1 log_softmax kill switch uses the composed path", "")
    end
    checkSoftmaxDims()

    local function checkKernelScratchAudit(): ()
        local F32 = SC.Enums.DType.Float32
        local F64 = SC.Enums.DType.Float64
        local c0 = rawget(_G, "__lewaTorchBcastStats")
        local before = if type(c0) == "table" then (c0.rowFast or 0) else 0
        local big = SC.full({ 1025, 1024 }, 1, nil, F32)
        local row = SC.full({ 1025, 1 }, 2, nil, F32)
        local sumOut = big:add(row)
        local c1 = rawget(_G, "__lewaTorchBcastStats")
        local after = if type(c1) == "table" then (c1.rowFast or 0) else 0
        check(after == before + 1 and approx(sumOut:get({ 1, 1 }), 3, 1e-6) and approx(sumOut:get({ 1025, 1024 }), 3, 1e-6),
            "170: row-scalar fast path crosses 1048576 elements without truncation", tostring(before) .. "->" .. tostring(after))
        local s1 = SC.full({ 1048576 }, 1, nil, F32):sum():item()
        local s2 = SC.full({ 1048577 }, 1, nil, F32):sum():item()
        check(s1 == 1048576 and s2 == 1048577,
            "170: reduction sum on both sides of the 1048576 yield stride is exact", tostring(s1) .. "/" .. tostring(s2))
        local cond = SC.full({ 1048577 }, 1, nil, F32):gt(0)
        local wa = SC.full({ 1048577 }, 7, nil, F32)
        local wb = SC.full({ 1048577 }, 9, nil, F32)
        local wout = SC.where(cond, wa, wb)
        local wsum = wout:sum():item()
        check(wout:get({ 1 }) == 7 and wout:get({ 1048577 }) == 7 and wsum == 7 * 1048577,
            "170: Indexing where crosses 1048576 elements without truncation", tostring(wsum))
        local rx = C.fromFlat({ 4 }, { 1.2345, -2.3456, math.huge, 0 / 0 }, F64)
        local function vals(t: TypesMod.RuntimeValue): TypesMod.RuntimeValue return t:to_table() end
        local r308, r309 = vals(rx:round(308)), vals(rx:round(309))
        check(approx(r308[1], 1.2345, 1e-9) and approx(r308[2], -2.3456, 1e-9) and r308[3] == math.huge and r308[4] ~= r308[4]
            and approx(r309[1], 1.2345, 1e-12) and r309[2] == -2.3456 and r309[3] == math.huge and r309[4] ~= r309[4],
            "170: round nd 308/309 boundary passes values and keeps non-finite values", "")
        local r323, r324 = vals(rx:round(-323)), vals(rx:round(-324))
        check(r323[1] == 0 and r323[2] == 0 and r323[3] == math.huge and r323[4] ~= r323[4]
            and r324[1] == 0 and r324[2] == 0 and r324[3] == math.huge and r324[4] ~= r324[4],
            "170: round nd -323/-324 boundary returns 0 for finite values and keeps non-finite values", "")
    end
    checkKernelScratchAudit()

    local function checkDTypeEntryPoints(): ()
        local F64 = SC.Enums.DType.Float64
        local t = SC.tensor({ 1.25, 2.5 }, { 2 })
        t:set_config({ dtype = 'float64' })
        check(t.dtype == F64 and approx(t:get({ 1 }), 1.25, 1e-9) and approx(t:get({ 2 }), 2.5, 1e-9),
            "174ad: Tensor:set_config accepts a dtype name and keeps values", tostring(t.dtype))
        local t2 = SC.zeros({ 2 })
        t2:set_config({ dtype = 'f64' })
        check(t2.dtype == F64, "174ad: Tensor:set_config accepts a short dtype alias", tostring(t2.dtype))
        local okBad, errBad = pcall(function() return SC.zeros({ 2 }):set_config({ dtype = 'nope' }) end)
        check(not okBad and string.find(tostring(errBad), "unknown dtype 'nope'", 1, true) ~= nil,
            "174ad: Tensor:set_config refuses an unknown dtype name", tostring(errBad):sub(1, 80))
        local Builder = require(script.Parent.Graph.Builder)
        local b = Builder.new()
        local idName = b:AddInput('x', { 2 }, 'float64')
        local idEnum = b:AddInput('y', { 2 }, F64)
        check(b.ir.values[idName].dtype == F64 and b.ir.values[idEnum].dtype == F64,
            "174ad: Graph.Builder:AddInput resolves a dtype name to the enum", tostring(b.ir.values[idName].dtype))
        local okJunk, errJunk = pcall(function() return b:AddInput('z', { 2 }, 'nope') end)
        check(not okJunk and string.find(tostring(errJunk), "unknown dtype 'nope'", 1, true) ~= nil,
            "174ad: Graph.Builder:AddInput refuses an unknown dtype name", tostring(errJunk):sub(1, 80))
        local idNode = b:AddNode('add', { idName, idEnum }, { 2 }, 'f32')
        check(b.ir.values[idNode].dtype == SC.Enums.DType.Float32,
            "174ad: Graph.Builder:AddNode resolves a dtype name to the enum", tostring(b.ir.values[idNode].dtype))
        local okNodeJunk, errNodeJunk = pcall(function() return b:AddNode('add', { idName }, { 2 }, 'nope') end)
        check(not okNodeJunk and string.find(tostring(errNodeJunk), "unknown dtype 'nope'", 1, true) ~= nil,
            "174ad: Graph.Builder:AddNode refuses an unknown dtype name", tostring(errNodeJunk):sub(1, 80))
        check(SC.zeros({ 2 }, nil, 'float64').dtype == F64 and SC.ones({ 2 }, nil, 'int64').dtype == SC.Enums.DType.Int64,
            "174ad: root factories accept dtype names in the dtype slot", "")
        local okRg = pcall(function() return SC.zeros({ 2 }, 'float64') end)
        check(not okRg, "174ad: a dtype name in the requires_grad slot still raises", "")
        local Serializer = require(script.Parent.Serialization.Serializer)
        local ser = Serializer.Save(SC.tensor({ 3.5 }, { 1 }, nil, F64))
        check(Serializer.Load(ser).dtype == F64,
            "174ad: Serializer round-trips a Float64 tensor without a dtype argument", "")
        local GGUF = require(script.Parent.IO.GGUF)
        local blob = GGUF.Export({ { name = 'w', tensor = SC.zeros({ 2 }) } })
        check(GGUF.Import(blob).entries[1].tensor.dtype == SC.Enums.DType.Float32,
            "174ad: GGUF Export/Import round-trips dtype without a dtype argument", "")
    end
    checkDTypeEntryPoints()

    do
        -- Task 185: GPTBlock norm = "layer" | "rms"; both run, gradients reach the norm gain.
        local Blocks = require(script.Parent.Modules.GPTBlock)
        for _, kind in ipairs({ 'layer', 'rms' }) do
            local block = Blocks.new(16, 2, 32, 0, kind)
            local x = SC.randn({ 2, 8, 16 })
            x.requires_grad = true
            local out = block:forward(x)
            check(out.shape[1] == 2 and out.shape[2] == 8 and out.shape[3] == 16, '185: GPTBlock ' .. kind .. ' forward shape', '')
            local loss = out:sum()
            loss:backward()
            check(loss:item() == loss:item(), '185: GPTBlock ' .. kind .. ' loss is finite', tostring(loss:item()))
            local ok = true
            for _, nm in ipairs({ 'norm1', 'norm2' }) do
                local mod = block[nm]
                local g = mod._parameters['weight'].grad
                if g == nil or mod._parameters['weight'].requires_grad ~= true then ok = false else
                    local gf = g:reshape({ g.numel })
                    local foundBig = false
                    for i = 1, g.numel do if math.abs(gf:get({ i })) > 1e-8 then foundBig = true end end
                    if not foundBig then ok = false end
                end
            end
            check(ok, '185: GPTBlock ' .. kind .. ' gradients flow to both norm gains', '')
            check(block.norm1._name == (if kind == 'rms' then 'RMSNorm' else 'LayerNorm'), '185: GPTBlock ' .. kind .. ' installs the requested norm', tostring(block.norm1._name))
        end
        local okBad, eBad = pcall(function() return Blocks.new(16, 2, 32, 0, 'batch') end)
        check(not okBad and tostring(eBad):find('norm must be "layer" or "rms"', 1, true) ~= nil, '185: GPTBlock rejects unknown norm', tostring(eBad):sub(1, 80))
    end

    do
        -- Task 186: 150 deterministic RMSNorm forward + analytic gradient parity cases.
        local RMSNorm = require(script.Parent.Modules.RMSNorm)
        local function val(k, c, salt)
            return (((k * 37 + c * 17 + salt * 29) % 23) - 11) / 7
        end
        local failedCases = {}
        for c = 1, 150 do
            local n1 = (c % 7) + 1
            local outer = (c % 4) + 1
            local twoD = (c % 5 == 0)
            local normShape = if twoD then { n1, 2 } else { n1 }
            local shape = if twoD then { outer, n1, 2 } else { outer, n1 }
            local N = if twoD then n1 * 2 else n1
            local eps = ({ 1e-5, 1e-4, 1e-6, 1e-3, 1e-2 })[(c % 5) + 1]
            local mod = RMSNorm.new(normShape, eps)
            local xvals = table.create(outer * N)
            for i = 1, outer * N do xvals[i] = val(i, c, 1) end
            local wvals = table.create(N)
            for j = 1, N do wvals[j] = 1 + ((((j * 11 + c * 5) % 9) - 4) / 20) end
            local x = SC.tensor(xvals, shape)
            x.requires_grad = true
            local wT = SC.tensor(wvals, normShape)
            wT.requires_grad = true
            mod._parameters['weight'] = wT
            local out = mod:forward(x)
            local loss = out:sum()
            loss:backward()
            local refY, refGX, refGW = table.create(outer * N), table.create(outer * N), table.create(N, 0)
            for r = 0, outer - 1 do
                local base = r * N
                local sumSq = 0
                for j = 0, N - 1 do
                    local xv = xvals[base + j + 1]
                    sumSq += xv * xv
                end
                local s = 1 / math.sqrt(sumSq / N + eps)
                local dot = 0
                for j = 0, N - 1 do
                    local xv = xvals[base + j + 1]
                    refY[base + j + 1] = xv * s * wvals[j + 1]
                    dot += wvals[j + 1] * xv
                    refGW[j + 1] += xv * s
                end
                local c3 = s * s * s / N
                for j = 0, N - 1 do
                    local xv = xvals[base + j + 1]
                    refGX[base + j + 1] = s * wvals[j + 1] - c3 * xv * dot
                end
            end
            local gf, gx, gw = flat(out), flat(x.grad), flat(wT.grad)
            local dF, dX, dW, mF, mX, mW = 0, 0, 0, 0, 0, 0
            for i = 1, outer * N do
                dF = math.max(dF, math.abs(gf[i] - refY[i])); mF = math.max(mF, math.abs(refY[i]))
                dX = math.max(dX, math.abs(gx[i] - refGX[i])); mX = math.max(mX, math.abs(refGX[i]))
            end
            for j = 1, N do
                dW = math.max(dW, math.abs(gw[j] - refGW[j])); mW = math.max(mW, math.abs(refGW[j]))
            end
            local okCase = dF <= 5e-4 * (1 + mF) and dX <= 3e-3 * (1 + mX) and dW <= 3e-3 * (1 + mW)
            if not okCase then table.insert(failedCases, string.format('#%d dF=%.2e dX=%.2e dW=%.2e', c, dF, dX, dW)) end
            check(okCase, '186: RMSNorm parity/grad case ' .. c, string.format('dF=%.2e dX=%.2e dW=%.2e', dF, dX, dW))
        end
        check(#failedCases == 0, '186: all 150 RMSNorm parity/grad cases pass', table.concat(failedCases, ', '):sub(1, 160))

        -- Task 186: Modules aggregate test: every export constructs with sane defaults and missing exports fail loudly.
        local Modules = require(script.Parent.Modules.init)
        local defaults: { [string]: { TypesMod.RuntimeValue } } = {
            Module = {}, Linear = { 2, 2 }, Sequential = { {} }, Embedding = { 4, 2 },
            ReLU = {}, Gelu = {}, Sigmoid = {}, Tanh = {}, SiLU = {}, LeakyReLU = {}, ELU = {},
            Softplus = {}, Dropout = {}, LayerNorm = { 2 }, RMSNorm = { 2 }, Softmax = {},
            Linear3d = { 2, 2 }, MultiheadAttention = { 4, 2 }, TransformerEncoderLayer = { 4, 2 },
            GPTBlock = { 4, 2 }, Conv2d = { 1, 1, 1 }, LSTM = { 2, 2 },
            Parameter = { 1 }, Identity = {}, Flatten = {}, Unflatten = { 1, { 1 } },
            ModuleList = {}, ModuleDict = {}, ParameterList = {}, ParameterDict = {},
            Conv1d = { 1, 1, 1 }, Conv3d = { 1, 1, 1 }, ConvTranspose2d = { 1, 1, 1 },
            MaxPool2d = { 1 }, AvgPool2d = { 1 }, AdaptiveAvgPool2d = { 1 }, AdaptiveMaxPool2d = { 1 },
            BatchNorm1d = { 1 }, BatchNorm2d = { 1 }, GroupNorm = { 1, 1 }, InstanceNorm2d = { 1 },
            Dropout1d = {}, Dropout2d = {}, Dropout3d = {}, EmbeddingBag = { 4, 2 }, PReLU = {},
            RReLU = {}, CELU = {}, SELU = {}, Hardtanh = {}, Hardsigmoid = {}, Hardswish = {},
            Mish = {}, Softsign = {}, LogSigmoid = {}, GLU = {}, LogSoftmax = {}, Bilinear = { 1, 1, 1 },
            ZeroPad2d = { 1 }, ConstantPad1d = { 1, 0 }, ConstantPad2d = { 1, 0 }, ConstantPad3d = { 1, 0 },
            ReflectionPad1d = { 1 }, ReflectionPad2d = { 1 }, ReflectionPad3d = { 1 },
            ReplicationPad1d = { 1 }, ReplicationPad2d = { 1 }, ReplicationPad3d = { 1 },
            CircularPad1d = { 1 }, CircularPad2d = { 1 }, CircularPad3d = { 1 }, RNN = { 2, 2 }, GRU = { 2, 2 },
            Upsample = { { 2, 2 } },
            Softmin = {}, Threshold = { 0, 0 }, Hardshrink = {}, Softshrink = {}, Tanhshrink = {},
            ReLU6 = {}, Softmax2d = {},
            MSELoss = {}, L1Loss = {}, SmoothL1Loss = {}, HuberLoss = {}, CrossEntropyLoss = {},
            NLLLoss = {}, KLDivLoss = {}, PoissonNLLLoss = {}, GaussianNLLLoss = {}, CTCLoss = {},
            MarginRankingLoss = {}, HingeEmbeddingLoss = {}, TripletMarginLoss = {}, CosineEmbeddingLoss = {},
            MultiMarginLoss = {}, MultiLabelMarginLoss = {}, SoftMarginLoss = {}, BCEWithLogitsLoss = {},
            BCELoss = {}, MultiLabelSoftMarginLoss = {},
            BatchNorm3d = { 1 }, SyncBatchNorm = { 1 }, InstanceNorm1d = { 1 }, InstanceNorm3d = { 1 },
            LocalResponseNorm = { 2 }, MaxPool1d = { 1 }, MaxPool3d = { 1 }, AvgPool1d = { 1 }, AvgPool3d = { 1 },
            AdaptiveAvgPool1d = { 1 }, AdaptiveAvgPool3d = { 1 }, MaxUnpool1d = { 1 }, MaxUnpool2d = { 1 },
            MaxUnpool3d = { 1 }, LPPool1d = { 2, 1 }, LPPool2d = { 2, 1 }, LPPool3d = { 2, 1 },
            FractionalMaxPool2d = { 1 }, FractionalMaxPool3d = { 1 }, ZeroPad1d = { 1 }, ZeroPad3d = { 1 },
            PixelShuffle = { 1 }, PixelUnshuffle = { 1 }, Unfold = { 1 }, Fold = { { 1, 1 }, 1 },
            UpsamplingNearest2d = {}, UpsamplingBilinear2d = {},
            TransformerEncoder = { Modules.TransformerEncoderLayer.new(4, 2), 1 },
            TransformerDecoderLayer = { 4, 2 },
            TransformerDecoder = { Modules.TransformerDecoderLayer.new(4, 2), 1 },
            RNNCell = { 3, 4 }, LSTMCell = { 3, 4 }, GRUCell = { 3, 4 },
            LazyLinear = { 3 }, LazyConv1d = { 4, 3 }, LazyConv2d = { 4, 3 }, LazyConv3d = { 4, 3 },
        }
        local exportCount = 0
        local uncovered, badCtor = {}, {}
        -- Linear3d is a documented static helper (Apply), not a constructible Module class.
        local staticHelpers = { Linear3d = 'Apply' }
        for name, cls in pairs(Modules) do
            exportCount += 1
            local args = defaults[name]
            local helperFn = staticHelpers[name]
            if helperFn ~= nil then
                if type(cls) ~= 'table' or type(cls[helperFn]) ~= 'function' then
                    table.insert(badCtor, name .. ':no-' .. helperFn)
                end
            elseif args == nil then
                table.insert(uncovered, name)
            elseif type(cls) ~= 'table' or type(cls.new) ~= 'function' then
                table.insert(badCtor, name .. ':no-new')
            else
                local okCtor, obj = pcall(function() return cls.new(table.unpack(args)) end)
                if not okCtor or type(obj) ~= 'table' then table.insert(badCtor, name .. ':' .. tostring(obj):sub(1, 40)) end
            end
        end
        check(#uncovered == 0, '186: aggregate test has defaults for every export', table.concat(uncovered, ','))
        check(#badCtor == 0, '186: every Modules export constructs with sane defaults', table.concat(badCtor, ', '):sub(1, 160))
        local fileMissing = {}
        for _, child in ipairs(script.Parent.Modules:GetChildren()) do
            if child.Name ~= 'init' and child.Name ~= 'Extra' and string.sub(child.Name, 1, 6) ~= 'Extra2' and Modules[child.Name] == nil then
                table.insert(fileMissing, child.Name)
            end
        end
        check(#fileMissing == 0, '186: Modules aggregate exports every Modules file', table.concat(fileMissing, ','))
        local function requireExports(agg: { [string]: TypesMod.RuntimeValue }, names: { string })
            for _, name in ipairs(names) do
                if agg[name] == nil then error('Modules aggregate missing export: ' .. name) end
            end
        end
        local copy = table.clone(Modules)
        copy.RMSNorm = nil
        local okMiss, errMiss = pcall(function() requireExports(copy, { 'RMSNorm' }) end)
        check(not okMiss and tostring(errMiss):find('Modules aggregate missing export: RMSNorm', 1, true) ~= nil,
            '186: a missing Modules export fails loudly', tostring(errMiss):sub(1, 80))
        check(Modules.RMSNorm ~= nil and Modules.RMSNorm.new ~= nil, '186: Modules exports RMSNorm and it constructs', '')
        check(exportCount >= 65, '186: Modules aggregate export count', tostring(exportCount))
    end

    do
        -- Task 187: NanoGPT/Bert eval paths report accuracy and perplexity = exp(loss).
        local NanoGPT = require(script.Parent.Models.Language.NanoGPT)
        local Bert = require(script.Parent.Models.Language.Bert)
        local function capture(fn)
            local old = print
            local lines = {}
            print = function(...)
                local parts = {}
                for i = 1, select('#', ...) do parts[i] = tostring(select(i, ...)) end
                table.insert(lines, table.concat(parts, ' '))
            end
            local ok, res = pcall(fn)
            print = old
            if not ok then error(res) end
            return res, table.concat(lines, '\n')
        end
        local function idTensor(shape: { number }, seed: number)
            local t = Tensor.new(shape, { dtype = Types.Enums.DType.Int64 })
            local n = 1
            for d = 1, #shape do n *= shape[d] end
            local f = t:reshape({ n })
            for i = 1, n do f:set_({ i }, ((i * 7 + seed) % 16) + 1) end
            return t
        end
        local function near(a: number, b: number, tol: number): boolean
            return math.abs(a - b) <= tol * math.max(1, math.abs(b))
        end
        local idx1, tgt1 = idTensor({ 2, 6 }, 1), idTensor({ 2, 6 }, 4)
        local idx2, tgt2 = idTensor({ 2, 6 }, 9), idTensor({ 2, 6 }, 13)
        local function batchIter()
            local n = 0
            local list = { { inputs = idx1, targets = tgt1 }, { inputs = idx2, targets = tgt2 } }
            return function()
                n += 1
                return list[n]
            end
        end
        local ng = NanoGPT.new(16, 8, 1, 2, 8, 0)
        local r1, txt1 = capture(function() return ng:evaluate(idx1, tgt1) end)
        check(near(r1.perplexity, math.exp(r1.loss), 1e-6), '187: NanoGPT evaluate perplexity equals exp(loss)',
            string.format('loss=%.8f ppl=%.8f exp=%.8f', r1.loss, r1.perplexity, math.exp(r1.loss)))
        check(r1.accuracy >= 0 and r1.accuracy <= 1 and r1.accuracy == r1.accuracy, '187: NanoGPT evaluate accuracy is a fraction', tostring(r1.accuracy))
        check(r1.report:find('accuracy=', 1, true) ~= nil and r1.report:find('perplexity=', 1, true) ~= nil,
            '187: NanoGPT eval run prints accuracy and perplexity', txt1:sub(1, 100))
        check(ng:is_training() == true, '187: NanoGPT evaluate restores training mode', '')
        local ra, ta = capture(function() return ng:eval_epoch(batchIter()) end)
        check(ra.batches == 2, '187: NanoGPT eval_epoch walks both batches', tostring(ra.batches))
        local e1 = ng:evaluate(idx1, tgt1)
        local e2 = ng:evaluate(idx2, tgt2)
        check(near(ra.loss, (e1.loss + e2.loss) / 2, 1e-6), '187: NanoGPT eval_epoch loss is the token-weighted mean',
            string.format('epoch=%.8f mean=%.8f', ra.loss, (e1.loss + e2.loss) / 2))
        check(near(ra.accuracy, (e1.accuracy + e2.accuracy) / 2, 1e-6), '187: NanoGPT eval_epoch accuracy aggregates', tostring(ra.accuracy))
        check(near(ra.perplexity, math.exp(ra.loss), 1e-6), '187: NanoGPT eval_epoch perplexity equals exp(loss)', tostring(ra.perplexity))
        check(ra.report:find('accuracy=', 1, true) ~= nil and ra.report:find('perplexity=', 1, true) ~= nil,
            '187: NanoGPT eval_epoch prints accuracy and perplexity', ta:sub(1, 100))
        ng.ignore_index = 99
        local padded = idTensor({ 2, 6 }, 5)
        padded:reshape({ 12 }):set_({ 2 }, 99)
        padded:reshape({ 12 }):set_({ 7 }, 99)
        local rp = ng:evaluate(idx1, padded)
        check(near(rp.perplexity, math.exp(rp.loss), 1e-6) and rp.accuracy >= 0 and rp.accuracy <= 1,
            '187: NanoGPT eval masks ignore_index rows for accuracy and perplexity', tostring(rp.accuracy))
        ng.ignore_index = nil

        local bt = Bert.new(16, 8, 1, 2, 8, 0)
        local br, btxt = capture(function() return bt:evaluate(idx1, tgt1) end)
        check(near(br.perplexity, math.exp(br.loss), 1e-6), '187: Bert evaluate perplexity equals exp(loss)',
            string.format('loss=%.8f ppl=%.8f', br.loss, br.perplexity))
        check(br.accuracy >= 0 and br.accuracy <= 1 and br.accuracy == br.accuracy, '187: Bert evaluate accuracy is a fraction', tostring(br.accuracy))
        check(br.report:find('accuracy=', 1, true) ~= nil and br.report:find('perplexity=', 1, true) ~= nil,
            '187: Bert eval run prints accuracy and perplexity', btxt:sub(1, 100))
        local be = capture(function() return bt:eval_epoch(batchIter()) end)
        check(be.batches == 2 and near(be.perplexity, math.exp(be.loss), 1e-6) and be.report:find('accuracy=', 1, true) ~= nil, '187: Bert eval_epoch returns both batches, accuracy and perplexity',
            string.format('batches=%d ppl=%.8f', be.batches, be.perplexity))
        local be1 = bt:evaluate(idx1, tgt1)
        local be2 = bt:evaluate(idx2, tgt2)
        check(near(be.loss, (be1.loss + be2.loss) / 2, 1e-6) and near(be.accuracy, (be1.accuracy + be2.accuracy) / 2, 1e-6),
            '187: Bert eval_epoch aggregates loss and accuracy', string.format('loss=%.8f acc=%.6f', be.loss, be.accuracy))
        bt:eval()
        bt:evaluate(idx1, tgt1)
        check(bt:is_training() == false, '187: Bert evaluate restores eval mode when it started in eval', '')
        local okNoT, errNoT = pcall(function() return ng:eval_epoch(function() return { inputs = idx1 } end) end)
        check(not okNoT and tostring(errNoT):find('needs inputs and targets', 1, true) ~= nil,
            '187: eval_epoch refuses a batch without targets', tostring(errNoT):sub(1, 80))
        local okNoT2, errNoT2 = pcall(function() return ng:evaluate(idx1, nil :: TypesMod.RuntimeValue) end)
        check(not okNoT2 and tostring(errNoT2):find('needs targets', 1, true) ~= nil,
            '187: evaluate refuses missing targets', tostring(errNoT2):sub(1, 80))
    end

    do
        -- Task 194: MHA's einsum attention logits/context are bit-identical to the
        -- pre-194 reshape/transpose/bmm chain on fixed deterministic weights.
        local MHA = require(script.Parent.Modules.MultiheadAttention)
        local Linear3d = require(script.Parent.Modules.Linear3d)
        local Act = require(script.Parent.NN.Activations)
        local function fillDet(mod: TypesMod.RuntimeValue, seed: number)
            local names = {}
            for name in pairs(mod._parameters) do table.insert(names, name) end
            table.sort(names)
            for ni, name in ipairs(names) do
                local p = mod._parameters[name]
                local f = p:reshape({ p.numel })
                for i = 1, p.numel do f:set_({ i }, (((i * 37 + ni * 17 + seed * 11) % 29) - 14) / 14) end
            end
            local mnames = {}
            for name in pairs(mod._modules) do table.insert(mnames, name) end
            table.sort(mnames)
            for mi, name in ipairs(mnames) do fillDet(mod._modules[name], seed * 7 + mi * 3) end
        end
        local x = Tensor.new({ 2, 8, 16 })
        local xf = x:reshape({ 256 })
        for i = 1, 256 do xf:set_({ i }, (((i * 13 + 5) % 23) - 11) / 9) end
        for _, causal in ipairs({ false, true }) do
            local mha = MHA.new(16, 4, causal, true)
            fillDet(mha, if causal then 7 else 3)
            local out = mha:forward(x)
            local B, T, E, H, D = 2, 8, 16, 4, 4
            local q32 = Linear3d.Apply(mha.q_proj, x):reshape({ B, T, H, D }):transpose(2, 3):reshape({ B * H, T, D })
            local k32 = Linear3d.Apply(mha.k_proj, x):reshape({ B, T, H, D }):transpose(2, 3):reshape({ B * H, T, D })
            local v32 = Linear3d.Apply(mha.v_proj, x):reshape({ B, T, H, D }):transpose(2, 3):reshape({ B * H, T, D })
            local scores = q32:bmm(k32:transpose(2, 3)):mul(1 / math.sqrt(D))
            if causal then
                local mask = Tensor.new({ B * H, T, T }, { dtype = Types.Enums.DType.Bool })
                mask:zero_()
                for bh = 1, B * H do for i = 1, T do for j = i + 1, T do mask:set_({ bh, i, j }, 1) end end end
                scores = scores:masked_fill(mask, -1e30)
            end
            local ctx = Act.softmax(scores, 3):bmm(v32)
            local merged = ctx:reshape({ B, H, T, D }):transpose(2, 3):reshape({ B, T, E })
            local ref = Linear3d.Apply(mha.out_proj, merged)
            local of, rf = out:reshape({ out.numel }), ref:reshape({ ref.numel })
            local maxDiff = 0
            for i = 1, out.numel do maxDiff = math.max(maxDiff, math.abs(of:get({ i }) - rf:get({ i }))) end
            check(maxDiff == 0, '194: MHA einsum output is bit-identical to the manual chain (causal=' .. tostring(causal) .. ')', tostring(maxDiff))
            check(out.shape[1] == 2 and out.shape[2] == 8 and out.shape[3] == 16, '194: MHA einsum output shape', '')
        end
    end

    do
        -- Task 195: pin einsum's 154 cases (fast path bit-identity, fallback, errors) in VerificationAPI.
        local E = require(script.Parent.NN.Einsum)
        local function mkT(shape: { number }, seed: number, rg: boolean?): TypesMod.RuntimeValue
            local n = 1
            for d = 1, #shape do n *= shape[d] end
            local vals = table.create(n)
            for i = 1, n do vals[i] = (((i * 37 + seed * 17) % 23) - 11) / 7 end
            local t = SC.tensor(vals, shape)
            if rg then t.requires_grad = true end
            return t
        end
        local function maxDiff(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            local af, bf = flat(a), flat(b)
            assert(#af == #bf, 'shape mismatch in maxDiff')
            local m = 0
            for i = 1, #af do m = math.max(m, math.abs(af[i] - bf[i])) end
            return m
        end
        local a = mkT({ 5, 7 }, 1)
        local b = mkT({ 7, 4 }, 2)
        local em = E.einsum('ij,jk->ik', a, b)
        local mm = a:matmul(b)
        check(maxDiff(em, mm) == 0, '195: einsum ij,jk->ik is bit-identical to matmul', tostring(maxDiff(em, mm)))
        check(maxDiff(SC.einsum('ij,jk->ik', a, b), mm) == 0, '195: root LewaTorch.einsum delegates bit-identically', '')
        local ai, bi = mkT({ 5, 7 }, 4, true), mkT({ 7, 4 }, 5, true)
        local am, bm = mkT({ 5, 7 }, 4, true), mkT({ 7, 4 }, 5, true)
        E.einsum('ij,jk->ik', ai, bi):sum():backward()
        am:matmul(bm):sum():backward()
        check(maxDiff(ai.grad, am.grad) == 0 and maxDiff(bi.grad, bm.grad) == 0, '195: einsum matmul gradients are bit-identical', '')
        local sq = mkT({ 5, 5 }, 6)
        check(maxDiff(E.einsum('ii->i', sq), sq:diag()) == 0, '195: einsum ii->i is bit-identical to diag', '')
        local m2 = mkT({ 4, 6 }, 7)
        check(maxDiff(E.einsum('ij->ji', m2), m2:t()) == 0, '195: einsum ij->ji is bit-identical to t()', '')
        check(maxDiff(E.einsum('ij->j', m2), m2:sum(1)) == 0, '195: einsum ij->j is bit-identical to sum(1)', '')
        check(maxDiff(E.einsum('ij->i', m2), m2:sum(2)) == 0, '195: einsum ij->i is bit-identical to sum(2)', '')
        check(maxDiff(E.einsum('ij,jk', a, b), mm) == 0, '195: implicit ij,jk matches explicit output order', '')
        local mv = mkT({ 2, 5, 6 }, 8)
        local vec = mkT({ 2, 6 }, 9)
        local ebi = E.einsum('bij,bj->bi', mv, vec)
        local refBi = mv:bmm(vec:unsqueeze(3)):reshape({ 2, 5 })
        check(maxDiff(ebi, refBi) == 0, '195: einsum bij,bj->bi is bit-identical to bmm chain', tostring(maxDiff(ebi, refBi)))
        local q = mkT({ 2, 3, 4, 5 }, 10)
        local k = mkT({ 2, 3, 6, 5 }, 11)
        local eatt = E.einsum('bhid,bhjd->bhij', q, k)
        local refAtt = q:reshape({ 6, 4, 5 }):bmm(k:reshape({ 6, 6, 5 }):transpose(2, 3)):reshape({ 2, 3, 4, 6 })
        check(maxDiff(eatt, refAtt) == 0, '195: einsum bhid,bhjd->bhij is bit-identical to attention chain', tostring(maxDiff(eatt, refAtt)))
        -- Fallback/broadcast form agrees with the fast path (independent of dispatch).
        local bcast = a:reshape({ 5, 7, 1 }):expand({ 5, 7, 4 }):mul(b:reshape({ 1, 7, 4 }):expand({ 5, 7, 4 })):sum(2)
        check(maxDiff(bcast, mm) <= 1e-4 * (1 + math.max(1, math.abs(mm:get({ 1, 1 })))), '195: fallback broadcast matmul matches fast path within tolerance', tostring(maxDiff(bcast, mm)))
        local c3 = mkT({ 6, 3 }, 12)
        local p54 = mkT({ 5, 4 }, 16)
        local p46 = mkT({ 4, 6 }, 13)
        local e3 = E.einsum('ij,jk,kl->il', p54, p46, c3)
        local r3 = p54:matmul(p46):matmul(c3)
        check(maxDiff(e3, r3) <= 1e-4 * (1 + maxDiff(r3, r3) + 1), '195: 3-operand broadcast chain matches naive matmul chain', tostring(maxDiff(e3, r3)))
        local gi = mkT({ 2, 5, 6 }, 14, true)
        local gv = mkT({ 2, 6 }, 15, true)
        E.einsum('bij,bj->bi', gi, gv):sum():backward()
        local gi2 = mkT({ 2, 5, 6 }, 14, true)
        local gv2 = mkT({ 2, 6 }, 15, true)
        gi2:bmm(gv2:unsqueeze(3)):reshape({ 2, 5 }):sum():backward()
        check(maxDiff(gi.grad, gi2.grad) == 0 and maxDiff(gv.grad, gv2.grad) == 0, '195: einsum bij,bj->bi gradients are bit-identical', '')
        local function errOf(fn: () -> TypesMod.RuntimeValue): string
            local okE, errE = pcall(fn)
            if okE then return '<no error>' end
            return tostring(errE)
        end
        check(errOf(function() return E.einsum('ij,jk->ik', mkT({ 2, 3 }, 1), mkT({ 4, 5 }, 2)) end):find("label 'j'", 1, true) ~= nil, '195: mismatched label size names the label', '')
        check(errOf(function() return E.einsum('ij->ii', m2) end):find('repeated', 1, true) ~= nil, '195: repeated output label raises', '')
        check(errOf(function() return E.einsum('ij->ik', m2) end):find('does not appear', 1, true) ~= nil, '195: output label absent raises', '')
        check(errOf(function() return E.einsum('..ij,...jk->..ik', a, b) end):find('bad subscript', 1, true) ~= nil, '195: malformed ellipsis raises bad subscript', '')
        check(errOf(function() return E.einsum('ij->', m2) end):find('scalar output', 1, true) ~= nil, '195: scalar output raises', '')
        check(errOf(function() return E.einsum('i1->i', mkT({ 2 }, 1)) end):find('bad subscript', 1, true) ~= nil, '195: bad subscript names the term', '')
        check(errOf(function() return E.einsum('ij,jk->ik', a) end):find('operand', 1, true) ~= nil, '195: operand count mismatch raises', '')
        check(errOf(function() return E.einsum('ij,->ij', m2, a) end):find('empty term', 1, true) ~= nil, '195: empty term raises', '')
        check(errOf(function() return E.einsum('ijk->i', m2) end):find('dim', 1, true) ~= nil, '195: rank mismatch raises', '')
        check(errOf(function() return E.einsum('ii->i', mkT({ 2, 3 }, 1)) end):find('mismatched sizes', 1, true) ~= nil, '195: diagonal mismatched sizes raise', '')
        check(errOf(function() return E.einsum('ij,jk->ik', a, mkT({ 3, 2 }, 1)) end):find('size', 1, true) ~= nil, '195: inner size mismatch raises', '')
        -- Task 358: batched path goes through bmm, and a label only in one operand is kept.
        local xb = mkT({ 2, 16, 32 }, 21)
        local yb = mkT({ 2, 16, 48 }, 22)
        local bmmBefore = rawget(_G, "__lewaTorchEinsumBmm") or 0
        local eb = E.einsum('bhi,bhj->bij', xb, yb)
        local bmmAfter = rawget(_G, "__lewaTorchEinsumBmm") or 0
        local refBmm = xb:transpose(2, 3):bmm(yb)
        check(maxDiff(eb, refBmm) == 0, '358: einsum bhi,bhj->bij is bit-identical to transpose+bmm', tostring(maxDiff(eb, refBmm)))
        check(bmmAfter == bmmBefore + 1, '358: einsum bhi,bhj->bij takes the batched bmm path', tostring(bmmBefore) .. '->' .. tostring(bmmAfter))
        local eOne = E.einsum('ij,jk->ikj', a, b)
        local badOne = 0
        if #eOne.shape == 3 and eOne.shape[1] == 5 and eOne.shape[2] == 4 and eOne.shape[3] == 7 then
            for i = 1, 5 do for k = 1, 4 do for j = 1, 7 do
                local wantOne = a:get({ i, j }) * b:get({ j, k })
                badOne = math.max(badOne, math.abs(eOne:get({ i, k, j }) - wantOne) / (1 + math.abs(wantOne)))
            end end end
        else
            badOne = -1
        end
        check(badOne >= 0 and badOne < 1e-5, '358: einsum ij,jk->ikj matches the elementwise product in label order', tostring(badOne))
    end

    do
        -- Task 211: pin NN.Checkpoint grad parity, refusal on no-grad input, and negative control.
        local C = require(script.Parent.NN.Checkpoint)
        local Linear = require(script.Parent.Modules.Linear)
        local function mkT(shape: { number }, seed: number, rg: boolean?): TypesMod.RuntimeValue
            local n = 1
            for d = 1, #shape do n *= shape[d] end
            local vals = table.create(n)
            for i = 1, n do vals[i] = (((i * 37 + seed * 17) % 23) - 11) / 7 end
            local t = SC.tensor(vals, shape)
            if rg then t.requires_grad = true end
            return t
        end
        local function md(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
            local af, bf = flat(a), flat(b)
            assert(#af == #bf, '211 shape mismatch')
            local m = 0
            for i = 1, #af do m = math.max(m, math.abs(af[i] - bf[i])) end
            return m
        end
        local function mkLinear(fi: number, fo: number, seed: number): TypesMod.RuntimeValue
            local l = Linear.new(fi, fo, true)
            local w = mkT({ fo, fi }, seed, true)
            local b = mkT({ fo }, seed + 100, true)
            l._parameters['weight'] = w
            l._parameters['bias'] = b
            rawset(l, 'weight', w)
            rawset(l, 'bias', b)
            return l
        end
        local function seg(x: TypesMod.RuntimeValue): TypesMod.RuntimeValue
            return x:mul(x):mul(2):add(x)
        end
        -- Single-input parity and analytic gradient (d/dx of 2x^2+x = 4x+1).
        local xa, xb = mkT({ 2, 3 }, 21, true), mkT({ 2, 3 }, 21, true)
        local ya = C.checkpoint(seg, xa)
        local yb = seg(xb)
        local nodeOk = ya.requires_grad == true and ya._op == 'checkpoint' and ya._children ~= nil and rawequal(ya._children[1], xa)
        ya:sum():backward()
        yb:sum():backward()
        check(md(ya, yb) == 0, '211: checkpoint single-input output matches non-checkpointed', tostring(md(ya, yb)))
        check(md(xa.grad, xb.grad) <= 1e-6, '211: checkpoint single-input grad matches non-checkpointed', tostring(md(xa.grad, xb.grad)))
        check(nodeOk, '211: checkpoint output carries one recompute node wired to the input', tostring(ya._op))
        local xf = flat(xa)
        local maxAnalytic = 0
        for i = 1, #xf do
            local want = 4 * xf[i] + 1
            maxAnalytic = math.max(maxAnalytic, math.abs(flat(xa.grad)[i] - want))
        end
        check(maxAnalytic <= 1e-5, '211: checkpoint single-input grad matches the analytic 4x+1', tostring(maxAnalytic))
        -- Negative control: a wrong-input recompute (x + 0.5) would give 4x+3, which the pin rejects.
        local wrong = {}
        for i = 1, #xf do wrong[i] = 4 * (xf[i] + 0.5) + 1 end
        local wrongDiff = 0
        local gf = flat(xa.grad)
        for i = 1, #xf do wrongDiff = math.max(wrongDiff, math.abs(gf[i] - wrong[i])) end
        check(wrongDiff > 1, '211: wrong-input recompute is distinguishable from the pinned gradient', tostring(wrongDiff))
        -- Mid-network: Linear -> checkpoint(Linear) -> Linear, same weights on both paths.
        local a1, a2, a3 = mkLinear(3, 4, 31), mkLinear(4, 4, 32), mkLinear(4, 2, 33)
        local b1, b2, b3 = mkLinear(3, 4, 31), mkLinear(4, 4, 32), mkLinear(4, 2, 33)
        local m1, m2 = mkT({ 2, 3 }, 41, true), mkT({ 2, 3 }, 41, true)
        local function net(l1: TypesMod.RuntimeValue, l2: TypesMod.RuntimeValue, l3: TypesMod.RuntimeValue, inp: TypesMod.RuntimeValue, cp: boolean)
            local h = l1:forward(inp)
            h = if cp then C.checkpoint(l2, h) else l2:forward(h)
            return l3:forward(h)
        end
        local o1, o2 = net(a1, a2, a3, m1, true), net(b1, b2, b3, m2, false)
        o1:sum():backward()
        o2:sum():backward()
        check(md(o1, o2) == 0, '211: mid-network checkpoint output matches non-checkpointed', tostring(md(o1, o2)))
        check(md(m1.grad, m2.grad) <= 1e-6, '211: mid-network input grad matches non-checkpointed', tostring(md(m1.grad, m2.grad)))
        local layerDiff = 0
        for _, pair in ipairs({ { a1, b1 }, { a2, b2 }, { a3, b3 } }) do
            for _, pname in ipairs({ 'weight', 'bias' }) do
                local ga, gb = pair[1]._parameters[pname].grad, pair[2]._parameters[pname].grad
                if ga == nil or gb == nil then layerDiff = math.huge else layerDiff = math.max(layerDiff, md(ga, gb)) end
            end
        end
        check(layerDiff <= 1e-6, '211: mid-network parameter grads (including the checkpointed layer) match', tostring(layerDiff))
        -- Documented refusal: a no-grad input returns a plain detached value with no node.
        local plain = mkT({ 2, 3 }, 51, false)
        local pout = C.checkpoint(seg, plain)
        check(pout.requires_grad == false and pout._op == nil and pout._backward == nil and pout._children == nil,
            '211: checkpoint with a no-grad input returns a plain tensor with no node', tostring(pout._op))
        check(md(pout, seg(plain)) == 0, '211: checkpoint no-grad output still equals the segment output', tostring(md(pout, seg(plain))))
        local okBad, errBad = pcall(function() return C.checkpoint({}, xa) end)
        check(not okBad and tostring(errBad):find('expected a function or an object with forward', 1, true) ~= nil,
            '211: checkpoint rejects an invalid segment', tostring(errBad):sub(1, 80))
    end


do
    local E = require(script.Parent.NN.Einsum)
    local function m(sh: {number}, sd: number, rg: boolean?): TypesMod.RuntimeValue
        local n = 1
        for d = 1, #sh do n *= sh[d] end
        local v = table.create(n)
        for i = 1, n do v[i] = (((i * 37 + sd * 17) % 23) - 11) / 7 end
        local t = SC.tensor(v, sh)
        if rg then t.requires_grad = true end
        return t
    end
    local function md(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue): number
        local x, y = flat(a), flat(b)
        local r = 0
        for i = 1, #x do r = math.max(r, math.abs(x[i] - y[i])) end
        return r
    end
    local function er(f: () -> TypesMod.RuntimeValue): string
        local ok, e = pcall(f)
        return if ok then '<none>' else tostring(e)
    end
    local a, b = m({2,3,4}, 1), m({2,4,5}, 2)
    local e = E.einsum('...ij,...jk->...ik', a, b)
    local x = E.einsum('bij,bjk->bik', a, b)
    check(md(e, x) <= 1e-6 and e.shape[1] == 2 and e.shape[2] == 3 and e.shape[3] == 5, '196: ellipsis 3-D explicit', tostring(md(e, x)))
    local ba = m({1,3,4}, 5)
    check(md(E.einsum('...ij,...jk->...ik', ba, b), ba:expand({2,3,4}):bmm(b)) <= 1e-6, '196: ellipsis broadcast', '')
    local ga, gb = m({2,3,4}, 9, true), m({2,4,5}, 10, true)
    E.einsum('...ij,...jk->...ik', ga, gb):sum():backward()
    local gx, gy = m({2,3,4}, 9, true), m({2,4,5}, 10, true)
    E.einsum('bij,bjk->bik', gx, gy):sum():backward()
    check(md(ga.grad, gx.grad) <= 1e-6 and md(gb.grad, gy.grad) <= 1e-6, '196: ellipsis grads', '')
    local ma, mb, mc = m({32,24}, 11), m({24,20}, 12), m({20,28}, 13)
    check(er(function() return E.einsum('ij,jk->...ik', ma, mb) end):find('no input ellipsis', 1, true) ~= nil, '196: output ellipsis no input', '')
    local naive = E.einsum('ij,jk,kl->il', ma, mb, mc)
    local opt = E.einsum('ij,jk,kl->il', ma, mb, mc, { optimize = true })
    local man = ma:matmul(mb:matmul(mc))
    check(opt.shape[1] == 32 and opt.shape[2] == 28 and md(opt, naive) <= 1e-4 and md(opt, man) <= 1e-4, '196: optimize matches naive/manual', tostring(md(opt, naive)))
    local oa, ob, oc = m({8,6}, 17, true), m({6,5}, 18, true), m({5,4}, 19, true)
    local pa, pb, pc = m({8,6}, 17, true), m({6,5}, 18, true), m({5,4}, 19, true)
    E.einsum('ij,jk,kl->il', oa, ob, oc, { optimize = true }):sum():backward()
    E.einsum('ij,jk,kl->il', pa, pb, pc):sum():backward()
    check(md(oa.grad, pa.grad) <= 1e-4 and md(ob.grad, pb.grad) <= 1e-4 and md(oc.grad, pc.grad) <= 1e-4, '196: optimize grads', '')
    check(er(function() return E.einsum('ij,jk->ik', ma, mb, { foo = true }) end):find('unknown option', 1, true) ~= nil and er(function() return E.einsum('ij,jk->ik', ma, mb, { optimize = 1 }) end):find('boolean', 1, true) ~= nil, '196: options', '')
end

    do
        -- 174fg: binary_cross_entropy backward must match the analytic gradient.
        local Losses = require(script.Parent.NN.Losses)
        local pred = SC.tensor({ 0.2, 0.7, 0.4 }, nil, true, TypesMod.Enums.DType.Float64)
        local target = SC.tensor({ 0, 1, 0 }, nil, false, TypesMod.Enums.DType.Float64)
        local loss = Losses.binary_cross_entropy(pred, target)
        loss:backward()
        local g = pred.grad:to_table()
        local wantLoss = (-math.log(0.8) - math.log(0.7) - math.log(0.6)) / 3
        local want = { 1 / (0.8 * 3), -1 / (0.7 * 3), 1 / (0.6 * 3) }
        local bad = 0
        for i = 1, 3 do
            if math.abs(g[i] - want[i]) > 1e-9 then bad += 1 end
        end
        check(math.abs(loss:item() - wantLoss) < 1e-9, '174fg: binary_cross_entropy loss value', tostring(loss:item()))
        check(bad == 0, '174fg: binary_cross_entropy gradient matches analytic value', table.concat(g, ','))
    end

    do
        -- 174ar: float64 addmm with an expanded bias view takes the f64 flat path,
        -- matches the generic loop bit-for-bit (including alpha/beta), and is used
        -- by a biased float64 MultiheadAttention forward.
        local f64 = TypesMod.Enums.DType.Float64
        SC.manual_seed(174)
        local M, K, N = 16, 128, 128
        local a = SC.randn({ M, K }, 0, 1, false, f64)
        local w = SC.randn({ K, N }, 0, 1, false, f64)
        local b = SC.randn({ N }, 0, 1, false, f64)
        local bExp = b:unsqueeze(1):expand({ M, N })
        local function md64(x: TypesMod.RuntimeValue, y: TypesMod.RuntimeValue): number
            local fx, fy = flat(x), flat(y)
            local worst = 0
            for i = 1, #fx do
                local d = math.abs(fx[i] - fy[i])
                if d > worst then worst = d end
            end
            return worst
        end
        local st = rawget(_G, "__lewaTorchGemmStats")
        local beforeF = if type(st) == "table" then (st.f64Rows or 0) else 0
        local beforeG = if type(st) == "table" then (st.genericRows or 0) else 0
        local fast = bExp:addmm(a, w)
        local fastAB = bExp:addmm(a, w, 0.5, 0.25)
        st = rawget(_G, "__lewaTorchGemmStats")
        local afterF = if type(st) == "table" then (st.f64Rows or 0) else 0
        local afterG = if type(st) == "table" then (st.genericRows or 0) else 0
        local oldForce = rawget(_G, "__lewaTorchForcePath")
        rawset(_G, "__lewaTorchForcePath", "loop")
        local ref = bExp:addmm(a, w)
        local refAB = bExp:addmm(a, w, 0.5, 0.25)
        rawset(_G, "__lewaTorchForcePath", oldForce)
        local diff = math.max(md64(fast, ref), md64(fastAB, refAB))
        check(diff <= 1e-12 and fast.shape[1] == M and fast.shape[2] == N
            and afterF - beforeF == 2 and afterG == beforeG,
            "174ar: float64 addmm expanded bias takes the f64 path and matches generic",
            string.format("diff=%.3g f64=%d generic=%d", diff, afterF - beforeF, afterG - beforeG))
        local st2 = rawget(_G, "__lewaTorchGemmStats")
        local mBefore = if type(st2) == "table" then (st2.f64Rows or 0) else 0
        local mha = require(script.Parent.Modules.MultiheadAttention).new(128, 8, false, true)
        mha:double()
        local x = SC.randn({ 1, 16, 128 }, 0, 1, false, f64)
        local y = mha:forward(x)
        local mAfter = if type(st2) == "table" then (st2.f64Rows or 0) else 0
        local finite = true
        for _, v in ipairs(flat(y)) do
            if v ~= v or v == math.huge or v == -math.huge then finite = false; break end
        end
        check(finite and y.shape[1] == 1 and y.shape[2] == 16 and y.shape[3] == 128 and mAfter - mBefore >= 4,
            "174ar: biased float64 MultiheadAttention forward uses the f64 addmm path",
            string.format("mhaF64=%d shape=%s finite=%s", mAfter - mBefore, table.concat(y.shape, "x"), tostring(finite)))
    end

    do
        -- 174fm: one 0D rule for every reduction, plus a view-loop release check.
        local f64 = TypesMod.Enums.DType.Float64
        local t = SC.tensor({ 1, 2, 3 }, { 3 }, nil, f64)
        local t2 = SC.tensor({ 1, 2, 3, 4 }, { 2, 2 }, nil, f64)
        local z = t[1]
        local chain = z:sum()
        local chainM = chain:mean()
        local sx = t:sum_expr(nil, function(c: TypesMod.RuntimeValue) return c.value end)
        local sx2 = t2:sum_expr({ 1, 2 }, function(c: TypesMod.RuntimeValue) return c.value end)
        local shapes = {
            #z.shape, #chain.shape, #chainM.shape, #z:mean().shape,
            #t:sum().shape, #t:mean().shape, #t:sum(1).shape, #t:max().shape, #t:min().shape,
            #t:prod().shape, #t:var().shape, #t:std().shape, #t:norm().shape,
            #t:all().shape, #t:any().shape, #t:argmax().shape, #t:argmax(1).shape, #t:argmin().shape,
            #t2:sum().shape, #t2:argmax().shape,
            #sx.shape, #sx2.shape,
        }
        local allZero = true
        for i = 1, #shapes do if shapes[i] ~= 0 then allZero = false end end
        local keptSum = t2:sum(2)
        local keptArgmax = t2:argmax(1)
        local keptShape = keptSum.shape
        local keptArg = keptArgmax.shape
        local keptOk = #keptShape == 1 and keptShape[1] == 2 and #keptArg == 1 and keptArg[1] == 2
        check(allZero and keptOk and z:item() == 1 and chain:item() == 1 and chainM:item() == 1
            and sx:item() == 6 and sx2:item() == 10 and t:sum():item() == 6
            and t:argmax():item() == 3 and t2:argmax(1):get({ 1 }) == 2 and t2:argmax(1):get({ 2 }) == 2
            and t:argmax(1):item() == 3,
            "174fm: full reductions and sum_expr return 0D scalars", table.concat(shapes, ","))
        local okSel, sel0 = pcall(function() return t2:select(1, 1) end)
        check(okSel and sel0 ~= nil and #sel0.shape == 1 and sel0.shape[1] == 2,
            "174fm: select keeps the remaining axis",
            tostring(okSel) .. "/" .. tostring(if sel0 ~= nil then #sel0.shape else -1))
        if okSel and sel0 ~= nil then sel0:destroy() end
        local okSelZ, selZ = pcall(function() return t:select(1, 2) end)
        check(okSelZ and selZ ~= nil and #selZ.shape == 0 and selZ:item() == 2,
            "174fm: select on a 1D tensor gives a 0D scalar view",
            tostring(okSelZ) .. "/" .. tostring(if selZ ~= nil then #selZ.shape else -1))
        if okSelZ and selZ ~= nil then selZ:destroy() end
        local base = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 3, 3 }, nil, f64)
        local h = base._storageHandle:GetRefCount()
        local loopOk = true
        for _ = 1, 64 do
            local a = base[1]
            local b = base:select(2, 2)
            local c = base[{ 1, 2 }]
            if a._storageHandle:GetRefCount() ~= h + 3 then loopOk = false end
            a:destroy(); b:destroy(); c:destroy()
            if base._storageHandle:GetRefCount() ~= h then loopOk = false end
        end
        check(loopOk and base._storageHandle:GetRefCount() == h,
            "174fm: 64 view-loop iterations with destroy return to baseline refcount",
            tostring(base._storageHandle:GetRefCount()) .. " baseline=" .. tostring(h))
    end

    return count
end

return M
