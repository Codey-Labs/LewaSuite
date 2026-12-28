--!optimize 2
-- VerificationAPIPart2  split from VerificationAPI (task 196a); pins and order unchanged.
local TypesMod = require(script.Parent.Types)
local M = {}
M.SOURCE_BUDGET = 190000

function M.Run(kit: { [string]: TypesMod.RuntimeValue }, ctx: { [string]: TypesMod.RuntimeValue }): number
    require(script.Parent.VerificationMeta).checkBudget("VerificationAPIPart2", #script.Source, M.SOURCE_BUDGET)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local sequenceRng = kit.sequenceRng :: (number, number?) -> (() -> number)
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail or "")
    end
    local SC, Tensor, Types, C, flat, mk, allClose, approx = ctx.SC, ctx.Tensor, ctx.Types, ctx.C, ctx.flat, ctx.mk, ctx.allClose, ctx.approx
    -- 12. Extra namespace autograd: FD checks and refusals ------------------
    do
        local F = SC.fft
        local S = SC.special
        local L = SC.linalg
        local f64 = Types.Enums.DType.Float64
        local h = 1e-6
        local function mkF(shape: {number}, vals: {number}): TypesMod.RuntimeValue
            return C.fromFlat(shape, vals, f64)
        end
        local function checkGradFD(label: string, shape: {number}, vals: {number}, loss: (TypesMod.RuntimeValue) -> TypesMod.RuntimeValue, tol: number?): ()
            local x = mkF(shape, vals); x.requires_grad = true
            local out = loss(x)
            out:backward()
            local g = x.grad
            local ok = g ~= nil and #flat(g) == #vals
            local maxErr = 0
            if ok then
                local gv = flat(g)
                local t = tol or 2e-4
                for i = 1, #vals do
                    local vp = table.clone(vals); vp[i] += h
                    local vm = table.clone(vals); vm[i] -= h
                    local lp = loss(mkF(shape, vp)):item()
                    local lm = loss(mkF(shape, vm)):item()
                    local fd = (lp - lm) / (2 * h)
                    local err = math.abs(gv[i] - fd) / (1 + math.abs(fd))
                    if err > maxErr then maxErr = err end
                    if err > t then ok = false end
                end
            end
            check(ok, label, "maxErr=" .. tostring(maxErr))
        end
        -- Symmetric-direction FD: perturbs (i,j) and (j,i) together so the input stays symmetric.
        local function checkSymGradFD(label: string, n: number, vals: {number}, loss: (TypesMod.RuntimeValue) -> TypesMod.RuntimeValue, tol: number?): ()
            local x = mkF({ n, n }, vals); x.requires_grad = true
            loss(x):backward()
            local g = x.grad
            local ok = g ~= nil and #flat(g) == n * n
            local maxErr = 0
            if ok then
                local gv = flat(g)
                local t = tol or 2e-5
                for i = 1, n do
                    for j = i, n do
                        local vp, vm = table.clone(vals), table.clone(vals)
                        local k1 = (i - 1) * n + j
                        if i == j then
                            vp[k1] += h; vm[k1] -= h
                        else
                            local k2 = (j - 1) * n + i
                            vp[k1] += h; vp[k2] += h; vm[k1] -= h; vm[k2] -= h
                        end
                        local fd = (loss(mkF({ n, n }, vp)):item() - loss(mkF({ n, n }, vm)):item()) / (2 * h)
                        local an = gv[k1] + (if i ~= j then gv[(j - 1) * n + i] else 0)
                        local err = math.abs(an - fd) / (1 + math.abs(fd))
                        if err > maxErr then maxErr = err end
                        if err > t then ok = false end
                    end
                end
            end
            check(ok, label, "maxErr=" .. tostring(maxErr))
        end
        local function checkScalarFD(label: string, fn: (TypesMod.RuntimeValue) -> TypesMod.RuntimeValue, v: number): ()
            local x = mkF({ 1 }, { v }); x.requires_grad = true
            local y = fn(x)
            y:sum():backward()
            local gv = if x.grad ~= nil then flat(x.grad)[1] else 0 / 0
            local hp = 1e-5
            local yp = fn(mkF({ 1 }, { v + hp })):item()
            local ym = fn(mkF({ 1 }, { v - hp })):item()
            local fd = (yp - ym) / (2 * hp)
            check(math.abs(gv - fd) <= 2e-3 * (1 + math.abs(fd)), label,
                "analytic=" .. tostring(gv) .. " fd=" .. tostring(fd))
        end

        local wr4 = mkF({ 3 }, { 0.4, -1.2, 0.7 })
        local wi4 = mkF({ 3 }, { 0.9, 0.3, -0.5 })
        checkGradFD("autograd fft.rfft finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft(x)
            return y.real:mul(wr4):add(y.imag:mul(wi4)):sum()
        end, 2e-5)
        local wrO = mkF({ 3 }, { 0.2, 0.6, -0.8 })
        local wiO = mkF({ 3 }, { -0.4, 0.5, 0.9 })
        checkGradFD("autograd fft.rfft ortho finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft(x, nil, 1, "ortho")
            return y.real:mul(wrO):add(y.imag:mul(wiO)):sum()
        end, 2e-5)

        local wy4 = mkF({ 4 }, { 0.6, -0.9, 1.1, 0.3 })
        local constI = mkF({ 3 }, { 0.4, 0.1, -0.3 })
        local constR = mkF({ 3 }, { 0.2, -0.5, 0.8 })
        checkGradFD("autograd fft.irfft real finite difference", { 3 }, { 0.2, -0.5, 0.8 }, function(x)
            local y = F.irfft({ real = x, imag = constI }, 4)
            return y:mul(wy4):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfft imag finite difference", { 3 }, { 0.4, 0.1, -0.3 }, function(x)
            local y = F.irfft({ real = constR, imag = x }, 4)
            return y:mul(wy4):sum()
        end, 2e-5)
        checkGradFD("autograd fft.rfft/irfft chain ortho finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.irfft(F.rfft(x, nil, 1, "ortho"), 4, 1, "ortho")
            return y:mul(wy4):sum()
        end, 5e-5)
        local wrCrop = mkF({ 2 }, { 0.3, -0.8 })
        local wiCrop = mkF({ 2 }, { 0.5, 0.2 })
        checkGradFD("autograd fft.rfft crop finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft(x, 3)
            return y.real:mul(wrCrop):add(y.imag:mul(wiCrop)):sum()
        end, 2e-5)
        local wrPad = mkF({ 4 }, { 0.4, -0.7, 1.1, 0.2 })
        local wiPad = mkF({ 4 }, { -0.3, 0.6, 0.1, 0.8 })
        checkGradFD("autograd fft.rfft pad finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft(x, 6)
            return y.real:mul(wrPad):add(y.imag:mul(wiPad)):sum()
        end, 2e-5)
        local wrFull = mkF({ 4 }, { 0.2, -0.5, 0.7, 0.1 })
        local wiFull = mkF({ 4 }, { 0.3, 0.8, -0.2, 0.4 })
        checkGradFD("autograd fft.rfft onesided false forward norm finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft(x, nil, 1, "forward", false)
            return y.real:mul(wrFull):add(y.imag:mul(wiFull)):sum()
        end, 2e-5)
        local wrDim = mkF({ 2, 4 }, { 0.2, -0.3, 0.6, 0.1, 0.7, -0.4, 0.5, 0.8 })
        local wiDim = mkF({ 2, 4 }, { 0.1, 0.4, -0.2, 0.5, -0.6, 0.3, 0.7, -0.1 })
        checkGradFD("autograd fft.rfft non-last dim finite difference", { 2, 4 }, { 0.2, -0.4, 0.6, 0.9, -0.3, 0.5, -0.7, 0.1 }, function(x)
            local y = F.rfft(x, nil, 1)
            return y.real:mul(wrDim):add(y.imag:mul(wiDim)):sum()
        end, 2e-5)
        local wy5 = mkF({ 5 }, { 0.6, -0.9, 1.1, 0.3, 0.5 })
        local wy6 = mkF({ 6 }, { 0.6, -0.9, 1.1, 0.3, 0.5, -0.4 })
        checkGradFD("autograd fft.irfft odd n real finite difference", { 3 }, { 0.2, -0.5, 0.8 }, function(x)
            local y = F.irfft({ real = x, imag = constI }, 5)
            return y:mul(wy5):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfft odd n imag finite difference", { 3 }, { 0.4, 0.1, -0.3 }, function(x)
            local y = F.irfft({ real = constR, imag = x }, 5)
            return y:mul(wy5):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfft larger n real finite difference", { 3 }, { 0.2, -0.5, 0.8 }, function(x)
            local y = F.irfft({ real = x, imag = constI }, 6)
            return y:mul(wy6):sum()
        end, 2e-5)
        local wrForward = mkF({ 4 }, { 0.6, -0.9, 1.1, 0.3 })
        checkGradFD("autograd fft.irfft forward norm finite difference", { 3 }, { 0.2, -0.5, 0.8 }, function(x)
            local y = F.irfft({ real = x, imag = constI }, 4, 1, "forward")
            return y:mul(wrForward):sum()
        end, 2e-5)
        local constI24 = mkF({ 3, 4 }, { 0.4, 0.1, -0.3, 0.2, -0.1, 0.5, 0.3, -0.2, 0.1, 0.4, 0.2, -0.3 })
        local wy24 = mkF({ 4, 4 }, { 0.6, -0.9, 1.1, 0.3, 0.2, 0.5, -0.4, 0.7, -0.8, 0.1, 0.9, -0.2, 0.3, -0.6, 0.4, 0.8 })
        checkGradFD("autograd fft.irfft non-last dim finite difference", { 3, 4 }, { 0.2, 0.4, -0.3, 0.1, -0.5, 0.2, 0.8, -0.1, 0.3, -0.2, 0.6, 0.4 }, function(x)
            local y = F.irfft({ real = x, imag = constI24 }, nil, 1)
            return y:mul(wy24):sum()
        end, 2e-5)

        local wrCrop3 = mkF({ 3 }, { 0.3, -0.8, 0.6 })
        local wiCrop3 = mkF({ 3 }, { 0.5, 0.2, -0.4 })
        local fwr4 = mkF({ 4 }, { 0.4, -1.2, 0.7, 0.2 })
        local fwi4 = mkF({ 4 }, { 0.9, 0.3, -0.5, 0.1 })
        checkGradFD("autograd fft.fft real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.fft(x)
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fft crop finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.fft(x, 3)
            return y.real:mul(wrCrop3):add(y.imag:mul(wiCrop3)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fft non-last dim finite difference", { 2, 4 }, { 0.2, -0.4, 0.6, 0.9, -0.3, 0.5, -0.7, 0.1 }, function(x)
            local y = F.fft(x, nil, 1)
            return y.real:mul(wrDim):add(y.imag:mul(wiDim)):sum()
        end, 2e-5)
        local constImag4 = mkF({ 4 }, { 0.4, 0.1, -0.3, 0.7 })
        local constReal4 = mkF({ 4 }, { 0.2, -0.5, 0.8, -0.1 })
        checkGradFD("autograd fft.fft complex real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.fft({ real = x, imag = constImag4 })
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fft complex imag forward norm finite difference", { 4 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            local y = F.fft({ real = constReal4, imag = x }, nil, 1, "forward")
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifft real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.ifft(x)
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifft complex real ortho finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.ifft({ real = x, imag = constImag4 }, nil, 1, "ortho")
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifft complex imag finite difference", { 4 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            local y = F.ifft({ real = constReal4, imag = x })
            return y.real:mul(fwr4):add(y.imag:mul(fwi4)):sum()
        end, 2e-5)
        local wrSh = mkF({ 4 }, { 0.7, -0.4, 1.1, 0.2 })
        local wiSh = mkF({ 4 }, { -0.3, 0.8, 0.5, -0.6 })
        local wSh23 = mkF({ 2, 3 }, { 0.7, -0.4, 1.1, 0.2, -0.3, 0.8 })
        local constShImag = mkF({ 4 }, { 0.4, 0.1, -0.3, 0.7 })
        checkGradFD("autograd fft.fftshift real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.fftshift(x):mul(wrSh):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fftshift real dim finite difference", { 2, 3 }, { 0.3, -1.1, 0.7, 0.2, 0.5, -0.4 }, function(x)
            return F.fftshift(x, 1):mul(wSh23):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fftshift complex real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.fftshift({ real = x, imag = constShImag })
            return y.real:mul(wrSh):add(y.imag:mul(wiSh)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fftshift complex imag finite difference", { 4 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            local y = F.fftshift({ real = wrSh, imag = x })
            return y.real:mul(wrSh):add(y.imag:mul(wiSh)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifftshift real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.ifftshift(x):mul(wrSh):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifftshift complex real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.ifftshift({ real = x, imag = constShImag })
            return y.real:mul(wrSh):add(y.imag:mul(wiSh)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifftshift complex imag finite difference", { 4 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            local y = F.ifftshift({ real = wrSh, imag = x })
            return y.real:mul(wrSh):add(y.imag:mul(wiSh)):sum()
        end, 2e-5)

        local solveA = mkF({ 2, 2 }, { 2.0, 0.5, -0.3, 1.5 })
        local solveB = mkF({ 2, 2 }, { 1.0, -0.5, 0.3, 2.0 })
        local wS2 = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.9 })
        local wS1 = mkF({ 2 }, { 0.7, -1.1 })
        checkGradFD("autograd linalg.solve A matrix finite difference", { 2, 2 }, { 2.0, 0.5, -0.3, 1.5 }, function(x)
            return L.solve(x, solveB):mul(wS2):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.solve B matrix finite difference", { 2, 2 }, { 1.0, -0.5, 0.3, 2.0 }, function(x)
            return L.solve(solveA, x):mul(wS2):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.solve B vector finite difference", { 2 }, { 2.0, -1.0 }, function(x)
            return L.solve(solveA, x):mul(wS1):sum()
        end, 2e-5)

        local gerA = mkF({ 3 }, { 1.2, -0.7, 0.4 })
        local gerB = mkF({ 2 }, { -0.5, 0.9 })
        local gerW = mkF({ 3, 2 }, { 0.7, -1.1, 0.4, 0.9, -0.3, 0.6 })
        checkGradFD("autograd linalg.ger a finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.ger(x, gerB):mul(gerW):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.ger b finite difference", { 2 }, { -0.5, 0.9 }, function(x)
            return L.ger(gerA, x):mul(gerW):sum()
        end, 2e-5)
        local addrBase = mkF({ 3, 2 }, { 0.2, 0.6, -0.4, 0.8, 0.1, -0.7 })
        checkGradFD("autograd linalg.addr input finite difference", { 3, 2 }, { 0.2, 0.6, -0.4, 0.8, 0.1, -0.7 }, function(x)
            return L.addr(x, gerA, gerB):mul(gerW):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.addr vec1 finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.addr(addrBase, x, gerB):mul(gerW):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.addr vec2 finite difference", { 2 }, { -0.5, 0.9 }, function(x)
            return L.addr(addrBase, gerA, x):mul(gerW):sum()
        end, 2e-5)
        local vanderW = mkF({ 3, 4 }, { 0.5, -0.8, 0.3, 0.9, -0.2, 0.6, 0.1, -0.4, 0.7, 0.2, -0.9, 0.5 })
        checkGradFD("autograd linalg.vander finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.vander(x, 4):mul(vanderW):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.vander increasing finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.vander(x, 4, true):mul(vanderW):sum()
        end, 2e-5)

        local cholW = mkF({ 2, 2 }, { 0.5, -0.7, 0.2, 1.1 })
        checkGradFD("autograd linalg.cholesky finite difference", { 2, 2 }, { 3.0, 0.4, 0.7, 2.0 }, function(x)
            return L.cholesky(x):mul(cholW):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky upper finite difference", { 2, 2 }, { 3.0, 0.4, 0.7, 2.0 }, function(x)
            return L.cholesky(x, true):mul(cholW):sum()
        end, 2e-5)

        local wInv = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.9 })
        checkGradFD("autograd linalg.inv finite difference", { 2, 2 }, { 2.0, 0.5, -0.3, 1.5 }, function(x)
            return L.inv(x):mul(wInv):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.det finite difference", { 2, 2 }, { 2.0, 0.5, -0.3, 1.5 }, function(x)
            return L.det(x):mul(1.7)
        end, 2e-5)
        checkGradFD("autograd linalg.det singular finite difference", { 2, 2 }, { 1.0, 2.0, 2.0, 4.0 }, function(x)
            return L.det(x):mul(0.8)
        end, 2e-5)
        local spd = { 2.0, 0.3, 0.3, 1.5 }
        checkGradFD("autograd linalg.logdet finite difference", { 2, 2 }, spd, function(x)
            return L.logdet(x):mul(0.8)
        end, 2e-5)
        checkGradFD("autograd linalg.slogdet finite difference", { 2, 2 }, spd, function(x)
            local _, ld = L.slogdet(x)
            return ld:mul(0.6)
        end, 2e-5)

        checkScalarFD("autograd special.erf finite difference", S.erf, 0.3)
        checkScalarFD("autograd special.erfc finite difference", S.erfc, 0.3)
        checkScalarFD("autograd special.erfc negative finite difference", S.erfc, -0.3)
        checkScalarFD("autograd special.log1p finite difference", S.log1p, 0.3)
        checkScalarFD("autograd special.erfinv finite difference", S.erfinv, 0.4)
        checkScalarFD("autograd special.lgamma finite difference", S.lgamma, 1.7)
        checkScalarFD("autograd special.digamma finite difference", S.digamma, 1.7)
        checkScalarFD("autograd special.i0 finite difference", S.i0, 0.8)
        checkScalarFD("autograd special.i1 finite difference", S.i1, 0.8)
        checkScalarFD("autograd special.sinc finite difference", S.sinc, 0.6)
        checkScalarFD("autograd special.logit finite difference", S.logit, 0.3)
        checkScalarFD("autograd special.expit finite difference", S.expit, -0.4)
        checkScalarFD("autograd special.entr finite difference", S.entr, 0.4)
        checkScalarFD("autograd special.ndtr finite difference", S.ndtr, 0.2)
        checkScalarFD("autograd special.ndtr negative finite difference", S.ndtr, -0.2)
        checkScalarFD("autograd special.ndtri finite difference", S.ndtri, 0.7)
        checkScalarFD("autograd special.softplus finite difference", S.softplus, 0.5)
        checkScalarFD("autograd special.erfcx finite difference", S.erfcx, 0.4)
        checkScalarFD("autograd special.erfcx negative finite difference", S.erfcx, -0.4)
        checkScalarFD("autograd special.log_ndtr finite difference", S.log_ndtr, 0.4)
        checkScalarFD("autograd special.log_ndtr negative finite difference", S.log_ndtr, -0.4)
        checkScalarFD("autograd special.expm1 finite difference", S.expm1, 0.3)
        checkScalarFD("autograd special.polygamma finite difference", function(t) return S.polygamma(1, t) end, 1.7)
        local y2 = mkF({ 1 }, { 2.0 })
        checkScalarFD("autograd special.xlogy x finite difference", function(t) return S.xlogy(t, y2) end, 1.3)
        local x13 = mkF({ 1 }, { 1.3 })
        checkScalarFD("autograd special.xlogy y finite difference", function(t) return S.xlogy(x13, t) end, 2.0)
        checkScalarFD("autograd special.xlog1py x finite difference", function(t) return S.xlog1py(t, y2) end, 1.3)
        checkScalarFD("autograd special.xlog1py y finite difference", function(t) return S.xlog1py(x13, t) end, 0.7)
        checkScalarFD("autograd special.zeta finite difference", S.zeta, 2.0)
        checkScalarFD("autograd special.zeta 1.5 finite difference", S.zeta, 1.5)

        local wFv2 = mkF({ 2, 2 }, { 0.7, -0.4, 1.1, 0.2 })
        local iFv2 = mkF({ 2, 2 }, { 0.4, 0.1, -0.3, 0.7 })
        local vFv2 = { 0.3, -1.1, 0.7, 0.2 }
        checkGradFD("autograd fft.fftn real finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.fftn(x)
            return y.real:mul(wFv2):add(y.imag:mul(wFv2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fftn complex real finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.fftn({ real = x, imag = iFv2 })
            return y.real:mul(wFv2):add(y.imag:mul(wFv2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifftn real finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.ifftn(x)
            return y.real:mul(wFv2):add(y.imag:mul(wFv2)):sum()
        end, 2e-5)
        local wFv23 = mkF({ 2, 3 }, { 0.7, -0.4, 1.1, 0.2, 0.3, -0.6 })
        checkGradFD("autograd fft.fft2 pad finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.fft2(x, { 2, 3 })
            return y.real:mul(wFv23):add(y.imag:mul(wFv23)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.fft2 real finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.fft2(x)
            return y.real:mul(wFv2):add(y.imag:mul(wFv2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.ifft2 real finite difference", { 2, 2 }, vFv2, function(x)
            local y = F.ifft2(x)
            return y.real:mul(wFv2):add(y.imag:mul(wFv2)):sum()
        end, 2e-5)
        local wFv6 = mkF({ 6 }, { 0.6, -0.9, 1.1, 0.3, 0.2, -0.5 })
        local iFv4 = mkF({ 4 }, { 0.4, 0.1, -0.3, 0.7 })
        checkGradFD("autograd fft.hfft complex real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.hfft({ real = x, imag = iFv4 })
            return y:mul(wFv6):sum()
        end, 2e-5)
        checkGradFD("autograd fft.hfft complex imag finite difference", { 4 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            local y = F.hfft({ real = iFv4, imag = x })
            return y:mul(wFv6):sum()
        end, 2e-5)
        checkGradFD("autograd fft.hfft real input finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.hfft(x):mul(wFv6):sum()
        end, 2e-5)
        local wFv3 = mkF({ 3 }, { 0.5, -0.8, 0.6 })
        checkGradFD("autograd fft.ihfft real finite difference", { 4 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.ihfft(x)
            return y.real:mul(wFv3):add(y.imag:mul(wFv3)):sum()
        end, 2e-5)

        local wR2 = mkF({ 2, 2 }, { 0.7, -0.4, 1.1, 0.2 })
        checkGradFD("autograd fft.rfftn real finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfftn(x)
            return y.real:mul(wR2):add(y.imag:mul(wR2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.rfftn pad finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfftn(x, { 2, 3 })
            return y.real:mul(wR2):add(y.imag:mul(wR2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.rfft2 real finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            local y = F.rfft2(x)
            return y.real:mul(wR2):add(y.imag:mul(wR2)):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfftn real input finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.irfftn(x):mul(wR2):sum()
        end, 2e-5)
        local iR2 = mkF({ 2, 2 }, { 0.4, 0.1, -0.3, 0.7 })
        checkGradFD("autograd fft.irfftn complex real finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.irfftn({ real = x, imag = iR2 }):mul(wR2):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfftn complex imag finite difference", { 2, 2 }, { 0.4, 0.1, -0.3, 0.7 }, function(x)
            return F.irfftn({ real = iR2, imag = x }):mul(wR2):sum()
        end, 2e-5)
        checkGradFD("autograd fft.irfft2 complex finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.irfft2({ real = x, imag = iR2 }, { 2, 4 }):mul(mkF({ 2, 4 }, { 0.2, -0.5, 0.8, 0.1, -0.3, 0.6, -0.4, 0.9 })):sum()
        end, 2e-5)
        local wR34 = mkF({ 3, 4 }, { 0.2, -0.5, 0.8, 0.1, -0.3, 0.6, -0.4, 0.9, 0.4, -0.7, 0.3, 0.5 })
        checkGradFD("autograd fft.irfftn multi-axis pad ortho finite difference", { 2, 2 }, { 0.3, -1.1, 0.7, 0.2 }, function(x)
            return F.irfftn(x, { 3, 4 }, nil, "ortho"):mul(wR34):sum()
        end, 2e-5)

        local wLv33 = mkF({ 3, 3 }, { 0.7, -1.1, 0.4, 0.9, -0.3, 0.6, 0.2, -0.8, 0.5 })
        local wLv3 = mkF({ 3 }, { 0.7, -1.1, 0.4 })
        local wLv2 = mkF({ 2 }, { 0.5, -0.9 })
        local mFv33 = { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2, 0.3, -0.6, 1.1 }
        checkGradFD("autograd linalg.diag 2D finite difference", { 3, 3 }, mFv33, function(x)
            return L.diag(x):mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.diag 2D offset finite difference", { 3, 3 }, mFv33, function(x)
            return L.diag(x, 1):mul(wLv2):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.diag 1D finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.diag(x):mul(wLv33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.diag_embed 1D finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.diag_embed(x):mul(wLv33):sum()
        end, 2e-5)
        local wLv44 = mkF({ 4, 4 }, { 0.7, -1.1, 0.4, 0.9, -0.3, 0.6, 0.2, -0.8, 0.5, 0.1, -0.4, 0.8, 0.6, -0.2, 0.3, -0.7 })
        checkGradFD("autograd linalg.diag_embed 1D offset finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.diag_embed(x, 1):mul(wLv44):sum()
        end, 2e-5)
        local wLv233 = mkF({ 2, 3, 3 }, { 0.7, -1.1, 0.4, 0.9, -0.3, 0.6, 0.2, -0.8, 0.5, 0.1, -0.4, 0.8, 0.6, -0.2, 0.3, -0.7, 0.4, -0.9 })
        checkGradFD("autograd linalg.diag_embed 2D finite difference", { 2, 3 }, { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2 }, function(x)
            return L.diag_embed(x):mul(wLv233):sum()
        end, 2e-5)
        local wLv244 = mkF({ 2, 4, 4 }, { 0.7, -1.1, 0.4, 0.9, -0.3, 0.6, 0.2, -0.8, 0.5, 0.1, -0.4, 0.8, 0.6, -0.2, 0.3, -0.7, 0.2, 0.5, -0.6, 0.9, 0.1, -0.3, 0.7, 0.4, -0.5, 0.8, 0.2, -0.9, 0.6, -0.1, 0.3, -0.4 })
        checkGradFD("autograd linalg.diag_embed 2D offset finite difference", { 2, 3 }, { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2 }, function(x)
            return L.diag_embed(x, 1):mul(wLv244):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.diagonal finite difference", { 3, 3 }, mFv33, function(x)
            return L.diagonal(x):mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.trace finite difference", { 3, 3 }, mFv33, function(x)
            return L.trace(x):mul(0.8)
        end, 2e-5)
        checkGradFD("autograd linalg.vector_norm ord 0 finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            return L.vector_norm(x, 0):mul(1.3)
        end, 2e-5)
        local triU = mkF({ 3, 3 }, { 2, 1, 0.5, 0, 3, -1, 0, 0, 4 })
        checkGradFD("autograd linalg.triangular_solve upper B finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            local X, _ = L.triangular_solve(x, triU)
            return X:mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.triangular_solve upper A finite difference", { 3, 3 },
            { 2, 1, 0.5, 0, 3, -1, 0, 0, 4 }, function(x)
                local X, _ = L.triangular_solve(mkF({ 3 }, { 1.2, -0.7, 0.4 }), x)
                return X:mul(wLv3):sum()
            end, 2e-5)
        local triL = mkF({ 3, 3 }, { 2, 0, 0, 1, 3, 0, 0.5, -1, 4 })
        checkGradFD("autograd linalg.triangular_solve lower transpose B finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            local X, _ = L.triangular_solve(x, triL, false, true)
            return X:mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.triangular_solve unit lower A finite difference", { 3, 3 },
            { 9, 0, 0, 1, 8, 0, 0.5, -1, 7 }, function(x)
                local X, _ = L.triangular_solve(mkF({ 3 }, { 1.2, -0.7, 0.4 }), x, false, false, true)
                return X:mul(wLv3):sum()
            end, 2e-5)
        local triB32 = mkF({ 3, 2 }, { 0.4, -0.8, 1.1, 0.2, -0.5, 0.7 })
        local wTri32 = mkF({ 3, 2 }, { 0.6, -0.3, 0.9, 0.1, -0.7, 0.4 })
        checkGradFD("autograd linalg.triangular_solve transpose A matrix RHS finite difference", { 3, 3 },
            { 2, 0, 0, 1, 3, 0, 0.5, -1, 4 }, function(x)
                local X, _ = L.triangular_solve(triB32, x, false, true)
                return X:mul(wTri32):sum()
            end, 2e-5)
        local triL3 = { 2, 0, 0, 1, 3, 0, 0.5, -1, 4 }
        local triU3 = { 2, 1, 0.5, 0, 3, -1, 0, 0, 4 }
        local bVec3 = { 1.2, -0.7, 0.4 }
        local bMat32 = { 0.4, -0.8, 1.1, 0.2, -0.5, 0.7 }
        checkGradFD("autograd linalg.cholesky_inverse lower finite difference", { 3, 3 }, triL3, function(x)
            return L.cholesky_inverse(x):mul(wLv33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky_inverse upper finite difference", { 3, 3 }, triU3, function(x)
            return L.cholesky_inverse(x, true):mul(wLv33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky_solve lower B vector finite difference", { 3 }, bVec3, function(x)
            return L.cholesky_solve(x, mkF({ 3, 3 }, triL3)):mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky_solve lower L finite difference", { 3, 3 }, triL3, function(x)
            return L.cholesky_solve(mkF({ 3 }, bVec3), x):mul(wLv3):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky_solve lower B matrix finite difference", { 3, 2 }, bMat32, function(x)
            return L.cholesky_solve(x, mkF({ 3, 3 }, triL3)):mul(wTri32):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cholesky_solve upper L matrix finite difference", { 3, 3 }, triU3, function(x)
            return L.cholesky_solve(mkF({ 3, 2 }, bMat32), x, true):mul(wTri32):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cross 1D finite difference", { 3 }, { 1.2, -0.7, 0.4 }, function(x)
            local b = mkF({ 3 }, { 0.3, 1.1, -0.5 })
            local w = mkF({ 3 }, { 0.7, -1.1, 0.4 })
            return L.cross(x, b):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cross 2D dim1 finite difference", { 3, 2 }, { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2 }, function(x)
            local b = mkF({ 3, 2 }, { 0.3, 1.1, -0.5, 0.9, -0.4, 0.6 })
            local w = mkF({ 3, 2 }, { 0.7, -1.1, 0.4, 0.2, 0.8, -0.3 })
            return L.cross(x, b, 1):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cross broadcast finite difference", { 1, 3 }, { 1.2, -0.7, 0.4 }, function(x)
            local b = mkF({ 2, 3 }, { 0.3, 1.1, -0.5, 0.9, -0.4, 0.6 })
            local w = mkF({ 2, 3 }, { 0.7, -1.1, 0.4, 0.2, 0.8, -0.3 })
            return L.cross(x, b, 2):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.tensordot default finite difference", { 2, 3 }, { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2 }, function(x)
            local b = mkF({ 3, 2 }, { 0.3, 1.1, -0.5, 0.9, -0.4, 0.6 })
            local w = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.2 })
            return L.tensordot(x, b):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.tensordot multi-axis finite difference", { 2, 2, 3 }, { 0.4, -1.2, 0.7, 0.2, 0.9, -0.3, 0.5, 1.1, -0.6, -0.8, 0.3, 0.2 }, function(x)
            local b = mkF({ 2, 3, 2 }, { 0.3, 1.1, -0.5, 0.9, -0.4, 0.6, 0.2, -0.8, 0.7, 0.5, -0.1, 0.4 })
            local w = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.2 })
            return L.tensordot(x, b, { { 2, 3 }, { 1, 2 } }):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.inner finite difference", { 2, 3 }, { 1.2, -0.7, 0.4, 0.5, 0.8, -0.2 }, function(x)
            local b = mkF({ 4, 3 }, { 0.3, 1.1, -0.5, 0.9, -0.4, 0.6, 0.2, 0.8, -0.7, 0.5, -0.1, 0.4 })
            local w = mkF({ 2, 4 }, { 0.7, -1.1, 0.4, 0.2, 0.8, -0.3, 0.5, 0.1 })
            return L.inner(x, b):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_power n=0 finite difference", { 2, 2 }, { 2.0, 0.3, 0.4, 1.5 }, function(x)
            local w = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.2 })
            return L.matrix_power(x, 0):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_power n=2 finite difference", { 2, 2 }, { 2.0, 0.3, 0.4, 1.5 }, function(x)
            local w = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.2 })
            return L.matrix_power(x, 2):mul(w):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_power n=-1 finite difference", { 2, 2 }, { 2.0, 0.3, 0.4, 1.5 }, function(x)
            local w = mkF({ 2, 2 }, { 0.7, -1.1, 0.4, 0.2 })
            return L.matrix_power(x, -1):mul(w):sum()
        end, 2e-5)
        local a32 = { 2.1, 0.3, 0.4, 1.7, 0.2, 0.8 }
        local w33 = mkF({ 3, 3 }, { 0.7, -0.4, 0.2, 0.9, -0.3, 0.6, 0.1, -0.8, 0.5 })
        checkGradFD("autograd linalg.matrix_norm fro finite difference", { 3, 2 }, a32, function(x)
            return L.matrix_norm(x, "fro")
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_norm nuc finite difference", { 3, 2 }, a32, function(x)
            return L.matrix_norm(x, "nuc")
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_norm 1 finite difference", { 3, 2 }, a32, function(x)
            return L.matrix_norm(x, 1)
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_norm inf finite difference", { 3, 2 }, a32, function(x)
            return L.matrix_norm(x, math.huge)
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_norm 2 finite difference", { 3, 2 }, a32, function(x)
            return L.matrix_norm(x, 2)
        end, 2e-5)
        checkGradFD("autograd linalg.nuclear_norm finite difference", { 3, 2 }, a32, function(x)
            return L.nuclear_norm(x)
        end, 2e-5)
        checkGradFD("autograd linalg.norm vec2 finite difference", { 4 }, { 0.9, -1.3, 0.4, 1.1 }, function(x)
            return L.norm(x, 2)
        end, 2e-5)
        local xc = { 1.2, 0.4, -0.3, 2.1, -0.2, 0.8, -0.5, 1.4, 0.2 }
        checkGradFD("autograd linalg.cov rowvar finite difference", { 3, 3 }, xc, function(x)
            return L.cov(x):mul(w33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cov colvar finite difference", { 3, 3 }, xc, function(x)
            return L.cov(x, false):mul(w33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.cov 1d finite difference", { 4 }, { 0.9, -1.3, 0.4, 1.1 }, function(x)
            return L.cov(x):mul(mkF({ 1, 1 }, { 2.0 })):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.corrcoef rowvar finite difference", { 3, 3 }, xc, function(x)
            return L.corrcoef(x):mul(w33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.corrcoef colvar finite difference", { 3, 3 }, xc, function(x)
            return L.corrcoef(x, false):mul(w33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.svdvals finite difference", { 3, 2 }, a32, function(x)
            return L.svdvals(x):mul(mkF({ 2 }, { 0.7, -1.1 })):sum()
        end, 2e-5)
        local sym3 = { 2.0, 0.5, -0.3, 0.5, 1.5, 0.4, -0.3, 0.4, 0.8 }
        checkGradFD("autograd linalg.eigvalsh finite difference", { 3, 3 }, sym3, function(x)
            return L.eigvalsh(x):mul(mkF({ 3 }, { 0.3, -0.7, 1.1 })):sum()
        end, 2e-5)
        local c33 = mkF({ 3, 3 }, { 0.4, 1.3, 0.2, 1.1, 0.7, 0.9, 0.5, 0.3, 1.6 })
        checkGradFD("autograd linalg.eigh finite difference", { 3, 3 }, sym3, function(x)
            local w, V = L.eigh(x)
            return w:mul(mkF({ 3 }, { 0.3, -0.7, 1.1 })):sum():add(V:mul(V):mul(c33):sum())
        end, 2e-5)
        checkSymGradFD("autograd linalg.eig symmetric values finite difference", 3, sym3, function(x)
            local w = L.eig(x)
            return w:mul(mkF({ 3 }, { 0.3, -0.7, 1.1 })):sum()
        end, 2e-5)
        checkSymGradFD("autograd linalg.eig symmetric values+vectors finite difference", 3, sym3, function(x)
            local w, V = L.eig(x)
            return w:mul(mkF({ 3 }, { 0.3, -0.7, 1.1 })):sum():add(V:mul(V):mul(c33):sum())
        end, 2e-5)
        checkSymGradFD("autograd linalg.eigvals symmetric values finite difference", 3, sym3, function(x)
            return L.eigvals(x):mul(mkF({ 3 }, { 0.3, -0.7, 1.1 })):sum()
        end, 2e-5)
        local eigRot = mkF({ 2, 2 }, { 0, -1, 1, 0 }); eigRot.requires_grad = true
        local okEigRot, errEigRot = pcall(function() return L.eig(eigRot) end)
        check(not okEigRot and type(errEigRot) == "string" and string.find(errEigRot, "no complex dtype", 1, true) ~= nil,
            "linalg.eig non-symmetric refuses backward (no complex dtype)", tostring(errEigRot))
        local eigRotV = mkF({ 2, 2 }, { 0, -1, 1, 0 }); eigRotV.requires_grad = true
        local okEigRotV, errEigRotV = pcall(function() return L.eigvals(eigRotV) end)
        check(not okEigRotV and type(errEigRotV) == "string" and string.find(errEigRotV, "no complex dtype", 1, true) ~= nil,
            "linalg.eigvals non-symmetric refuses backward (no complex dtype)", tostring(errEigRotV))
        local lu3 = { 0.1, 2, 1, 1, 0.2, 3, 2, 1, 4 }
        local luB3 = { 1, 2, 3 }
        local luW3 = { 0.4, -0.9, 1.3 }
        local luD33 = { 0.8, 0.2, 1.1, 0.6, 0.3, 1.4, 0.9, 0.5, 0.7 }
        checkGradFD("autograd linalg.lu finite difference", { 3, 3 }, lu3, function(x)
            local _, Lx, Ux = L.lu(x)
            return Lx:mul(c33):sum():add(Ux:mul(mkF({ 3, 3 }, luD33)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.lu_factor finite difference", { 3, 3 }, lu3, function(x)
            local fancy = L.lu_factor(x)
            return fancy:mul(c33):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.lu_solve A chain finite difference", { 3, 3 }, lu3, function(x)
            local f, p = L.lu_factor(x)
            return L.lu_solve(mkF({ 3 }, luB3), f, p):mul(mkF({ 3 }, luW3)):sum()
        end, 2e-5)
        local luF0, luP0 = L.lu_factor(mkF({ 3, 3 }, lu3))
        checkGradFD("autograd linalg.lu_solve B vector finite difference", { 3 }, luB3, function(x)
            return L.lu_solve(x, luF0, luP0):mul(mkF({ 3 }, luW3)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.lu_solve B matrix finite difference", { 3, 2 }, { 1, 0, 0, 1, 2, -1 }, function(x)
            return L.lu_solve(x, luF0, luP0):mul(mkF({ 3, 2 }, { 0.4, -0.9, 1.3, 0.2, -0.6, 0.8 })):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.lu_unpack chain finite difference", { 3, 3 }, lu3, function(x)
            local f, p = L.lu_factor(x)
            local _, Lx, Ux = L.lu_unpack(f, p)
            return Lx:mul(c33):sum():add(Ux:mul(mkF({ 3, 3 }, luD33)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.lu_solve matrix A chain finite difference", { 3, 3 }, lu3, function(x)
            local f, p = L.lu_factor(x)
            return L.lu_solve(mkF({ 3, 2 }, { 1, 0, 0, 1, 2, -1 }), f, p)
                :mul(mkF({ 3, 2 }, { 0.4, -0.9, 1.3, 0.2, -0.6, 0.8 })):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.lu_unpack no-pivots chain finite difference", { 3, 3 }, lu3, function(x)
            local f, p = L.lu_factor(x)
            local _, Lx, Ux = L.lu_unpack(f, p, true, false)
            return Lx:mul(c33):sum():add(Ux:mul(mkF({ 3, 3 }, luD33)):sum())
        end, 2e-5)
        local _, luLno, luUno = L.lu_unpack(luF0, luP0, false)
        check(luLno.requires_grad == false and luUno.requires_grad == false,
            "linalg.lu_unpack unpack_data=false returns non-grad L and U", "")
        local singLuIn = mkF({ 2, 2 }, { 1, 2, 2, 4 }); singLuIn.requires_grad = true
        local singLuF = L.lu_factor(singLuIn)
        local okSingLu, errSingLu = pcall(function()
            return singLuF:mul(mkF({ 2, 2 }, { 0.3, -0.4, 0.5, 0.6 })):sum():backward()
        end)
        check(not okSingLu and type(errSingLu) == "string" and string.find(errSingLu, "singular", 1, true) ~= nil,
            "linalg.lu_factor singular refuses backward", tostring(errSingLu))
        local qrSq3 = { 0.4, 1.3, 0.2, 1.1, 0.7, 0.9, 0.5, 0.3, 1.6 }
        local qrTall32 = { 0.1, 2, 1, 0.2, 2, 1 }
        local qrWide23 = { 0.1, 2, 1, 1, 0.2, 3 }
        local qrQ32 = { 0.5, -0.7, 1.2, 0.3, -0.4, 0.9 }
        local qrR22 = { 0.8, 0.2, 0.6, 0.3 }
        local qrQ22 = { 0.5, -0.7, 1.2, 0.3 }
        local qrR23 = { 0.8, 0.2, 1.1, 0.6, 0.3, 1.4 }
        checkGradFD("autograd linalg.qr square Q+R finite difference", { 3, 3 }, qrSq3, function(x)
            local Qx, Rx = L.qr(x)
            return Qx:mul(c33):sum():add(Rx:mul(mkF({ 3, 3 }, luD33)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.qr tall Q only finite difference", { 3, 2 }, qrTall32, function(x)
            local Qx = L.qr(x)
            return Qx:mul(mkF({ 3, 2 }, qrQ32)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.qr tall R only finite difference", { 3, 2 }, qrTall32, function(x)
            local _, Rx = L.qr(x)
            return Rx:mul(mkF({ 2, 2 }, qrR22)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.qr wide Q+R finite difference", { 2, 3 }, qrWide23, function(x)
            local Qx, Rx = L.qr(x)
            return Qx:mul(mkF({ 2, 2 }, qrQ22)):sum():add(Rx:mul(mkF({ 2, 3 }, qrR23)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.qr mode r tall finite difference", { 3, 2 }, qrTall32, function(x)
            local Rx = L.qr(x, "r")
            return Rx:mul(mkF({ 2, 2 }, qrR22)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.qr complete wide finite difference", { 2, 3 }, qrWide23, function(x)
            local Qx, Rx = L.qr(x, "complete")
            return Qx:mul(mkF({ 2, 2 }, qrQ22)):sum():add(Rx:mul(mkF({ 2, 3 }, qrR23)):sum())
        end, 2e-5)
        local qrTallM = mkF({ 3, 2 }, qrTall32); qrTallM.requires_grad = true
        local qrRd3 = mkF({ 3, 3 }, { 1, 2, 3, 1, 2, 3, 4, 5, 6 }); qrRd3.requires_grad = true
        local okQrRd, errQrRd = pcall(function()
            local _, Rx = L.qr(qrRd3)
            return Rx:mul(mkF({ 3, 3 }, luD33)):sum():backward()
        end)
        check(not okQrRd and type(errQrRd) == "string" and string.find(errQrRd, "rank-deficient", 1, true) ~= nil,
            "linalg.qr rank-deficient refuses backward", tostring(errQrRd))
        local svdTall32 = { 0.1, 2, 1, 0.2, 2, 1 }
        local svdWide23 = { 0.1, 2, 1, 1, 0.2, 3 }
        local svdSq3 = { 0.4, 1.3, 0.2, 1.1, 0.7, 0.9, 0.5, 0.3, 1.6 }
        local svdGU32 = { 0.3, -0.4, 0.7, 0.2, 1.1, -0.6 }
        local svdGU22 = { 0.3, -0.4, 0.7, 0.2 }
        local svdGS2 = { 0.7, -0.2 }
        local svdGS3 = { 0.7, -0.2, 0.4 }
        local svdGVh22 = { 0.2, 0.9, -0.5, 0.6 }
        local svdGVh23 = { 0.2, 0.9, -0.5, 0.6, -0.3, 0.8 }
        local svdGVh33 = { 0.2, 0.9, -0.5, 0.6, -0.3, 0.8, 0.4, 0.1, -0.7 }
        checkGradFD("autograd linalg.svd tall U+S+Vh finite difference", { 3, 2 }, svdTall32, function(x)
            local Ux, Sx, Vhx = L.svd(x)
            return Ux:mul(mkF({ 3, 2 }, svdGU32)):sum():add(Sx:mul(mkF({ 2 }, svdGS2)):sum()):add(Vhx:mul(mkF({ 2, 2 }, svdGVh22)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.svd tall S only finite difference", { 3, 2 }, svdTall32, function(x)
            local _, Sx = L.svd(x)
            return Sx:mul(mkF({ 2 }, svdGS2)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.svd wide U+S+Vh finite difference", { 2, 3 }, svdWide23, function(x)
            local Ux, Sx, Vhx = L.svd(x)
            return Ux:mul(mkF({ 2, 2 }, svdGU22)):sum():add(Sx:mul(mkF({ 2 }, svdGS2)):sum()):add(Vhx:mul(mkF({ 2, 3 }, svdGVh23)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.svd square U+S+Vh finite difference", { 3, 3 }, svdSq3, function(x)
            local Ux, Sx, Vhx = L.svd(x)
            return Ux:mul(mkF({ 3, 3 }, svdGU22)):sum():add(Sx:mul(mkF({ 3 }, svdGS3)):sum()):add(Vhx:mul(mkF({ 3, 3 }, svdGVh33)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.svd tall full_matrices true finite difference", { 3, 2 }, svdTall32, function(x)
            local Ux, Sx, Vhx = L.svd(x, true)
            return Ux:mul(mkF({ 3, 2 }, svdGU32)):sum():add(Sx:mul(mkF({ 2 }, svdGS2)):sum()):add(Vhx:mul(mkF({ 2, 2 }, svdGVh22)):sum())
        end, 2e-5)
        checkGradFD("autograd linalg.svd wide full_matrices false finite difference", { 2, 3 }, svdWide23, function(x)
            local Ux, Sx, Vhx = L.svd(x, false)
            return Ux:mul(mkF({ 2, 2 }, svdGU22)):sum():add(Sx:mul(mkF({ 2 }, svdGS2)):sum()):add(Vhx:mul(mkF({ 2, 3 }, svdGVh23)):sum())
        end, 2e-5)
        local svdRep = mkF({ 2, 3 }, { 1, 0, 0, 0, 1, 0 }); svdRep.requires_grad = true
        local okSvdRep, errSvdRep = pcall(function()
            local Ux = L.svd(svdRep)
            return Ux:mul(mkF({ 2, 2 }, svdGU22)):sum():backward()
        end)
        check(not okSvdRep and type(errSvdRep) == "string" and string.find(errSvdRep, "repeated singular values", 1, true) ~= nil,
            "linalg.svd repeated singular values refuses backward", tostring(errSvdRep))
        local svdUft, _, svdVhft = L.svd(mkF({ 3, 2 }, svdTall32), true)
        check(svdUft.shape[1] == 3 and svdUft.shape[2] == 2 and svdVhft.shape[1] == 2 and svdVhft.shape[2] == 2,
            "linalg.svd full_matrices=true returns thin factors (documented limitation)", "")
        local svdRepS = mkF({ 2, 3 }, { 1, 0, 0, 0, 1, 0 }); svdRepS.requires_grad = true
        local _, svdSrep = L.svd(svdRepS)
        local okSvdS = pcall(function() return svdSrep:mul(mkF({ 2 }, svdGS2)):sum():backward() end)
        local svdRepV = mkF({ 2, 3 }, { 1, 0, 0, 0, 1, 0 }); svdRepV.requires_grad = true
        L.svdvals(svdRepV):mul(mkF({ 2 }, svdGS2)):sum():backward()
        local gS1, gS2 = flat(svdRepS.grad), flat(svdRepV.grad)
        local sameS = #gS1 == #gS2
        if sameS then
            for i = 1, #gS1 do if math.abs(gS1[i] - gS2[i]) > 1e-9 then sameS = false end end
        end
        check(okSvdS and sameS, "linalg.svd S only allows repeated singular values and matches svdvals", "")
        local pinvW = { 0.3, -0.4, 0.7, 0.2, 1.1, -0.6 }
        checkGradFD("autograd linalg.pinverse tall finite difference", { 3, 2 }, svdTall32, function(x)
            return L.pinverse(x):mul(mkF({ 2, 3 }, pinvW)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.pinverse wide finite difference", { 2, 3 }, svdWide23, function(x)
            return L.pinverse(x):mul(mkF({ 3, 2 }, pinvW)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.pinverse square finite difference", { 3, 3 }, svdSq3, function(x)
            return L.pinverse(x):mul(mkF({ 3, 3 }, svdGVh33)):sum()
        end, 2e-5)
        local pinvRd = mkF({ 2, 2 }, { 1, 2, 2, 4 }); pinvRd.requires_grad = true
        local okPinvRd, errPinvRd = pcall(function()
            local Px = L.pinverse(pinvRd)
            return Px:mul(mkF({ 2, 2 }, svdGU22)):sum():backward()
        end)
        check(not okPinvRd and type(errPinvRd) == "string" and string.find(errPinvRd, "rank-deficient", 1, true) ~= nil,
            "linalg.pinverse rank-deficient refuses backward", tostring(errPinvRd))
        checkGradFD("autograd linalg.pinverse tall explicit rcond finite difference", { 3, 2 }, svdTall32, function(x)
            return L.pinverse(x, 1e-6):mul(mkF({ 2, 3 }, pinvW)):sum()
        end, 2e-5)
        local pinvRcond = mkF({ 2, 2 }, { 1, 0, 0, 1e-4 }); pinvRcond.requires_grad = true
        local okPinvRc, errPinvRc = pcall(function()
            local Px = L.pinverse(pinvRcond, 1e-2)
            return Px:mul(mkF({ 2, 2 }, svdGU22)):sum():backward()
        end)
        check(not okPinvRc and type(errPinvRc) == "string" and string.find(errPinvRc, "rank-deficient", 1, true) ~= nil,
            "linalg.pinverse rcond-truncated refuses backward", tostring(errPinvRc))
        checkGradFD("autograd linalg.matrix_exp norm-7 2x2 finite difference", { 2, 2 }, { 3.0, 4.0, -2.0, 1.0 }, function(x)
            return L.matrix_exp(x):mul(mkF({ 2, 2 }, svdGU22)):sum()
        end, 5e-5)
        checkGradFD("autograd linalg.matrix_exp 2x2 finite difference", { 2, 2 }, { 0.3, 0.7, -0.4, 0.2 }, function(x)
            return L.matrix_exp(x):mul(mkF({ 2, 2 }, svdGU22)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_exp scaled 2x2 finite difference", { 2, 2 }, { 0.5, 2.0, -1.5, 0.2 }, function(x)
            return L.matrix_exp(x):mul(mkF({ 2, 2 }, svdGU22)):sum()
        end, 2e-5)
        checkGradFD("autograd linalg.matrix_exp 3x3 finite difference", { 3, 3 }, svdSq3, function(x)
            return L.matrix_exp(x):mul(mkF({ 3, 3 }, svdGVh33)):sum()
        end, 2e-5)

        local xr = mkF({ 4 }, { 0.3, -1.1, 0.7, 0.2 }); xr.requires_grad = true
        local rp = F.rfft(xr)
        check(rp.real.requires_grad and rp.imag.requires_grad, "fft.rfft marks both outputs for grad", "")
        local function refuses(label: string, fn: () -> TypesMod.RuntimeValue): ()
            local ok, msg = pcall(fn)
            check(not ok and type(msg) == "string"
                and string.find(msg, "backward is not implemented for requires_grad inputs", 1, true) ~= nil,
                label, tostring(msg))
        end
        local mGrad = mkF({ 2, 2 }, { 2, 0, 0, 2 }); mGrad.requires_grad = true
        local r22 = mkF({ 2, 2 }, { 1, 2, 3, 4 }); r22.requires_grad = true
        local xvec = mkF({ 3 }, { 1, 2, 3 }); xvec.requires_grad = true
        local z22 = mkF({ 2, 2 }, { 0, 0, 0, 0 })
        local pairM = { real = r22, imag = z22 }
        local piv = C.fromFlat({ 2 }, { 1, 2 }, Types.Enums.DType.Int64)
        refuses("linalg.qr complete tall refuses autograd", function() return L.qr(qrTallM, "complete") end)
        local reasonCases = {
            { "linalg.lstsq refuses autograd (rank and singular values have no gradient)",
                function() return L.lstsq(mGrad, xvec) end, "rank and singular values have no gradient" },
            { "linalg.matrix_rank refuses autograd (rank integer, locally constant)",
                function() return L.matrix_rank(mGrad) end, "locally constant almost everywhere" },
            { "linalg.cond refuses autograd (not smooth at repeated singular values)",
                function() return L.cond(mGrad) end, "not smooth at repeated singular values" },
        }
        for _, case in ipairs(reasonCases) do
            local okR, msgR = pcall(case[2])
            check(not okR and type(msgR) == "string" and string.find(msgR, case[3], 1, true) ~= nil, case[1], tostring(msgR))
        end
        local function accPair()
            local p1 = SC.Modules.Linear.new(4, 3)
            local p2 = SC.Modules.Linear.new(3, 2)
            p1.weight:fill_(0.1); p1.bias:fill_(0.05)
            p2.weight:fill_(-0.05); p2.bias:fill_(0.02)
            return p1, p2
        end
        local accSingle
        do
            local q1, q2 = accPair()
            q2:forward(q1:forward(SC.full({ 2, 4 }, 0.1))):sum():backward()
            local g1 = flat(q1.weight.grad)
            accSingle = 0
            for i = 1, #g1 do accSingle += g1[i] end
        end
        local accL1, accL2 = accPair()
        rawset(_G, "__lewaTorchAccumStats", nil)
        for step = 1, 3 do
            local ay = accL2:forward(accL1:forward(SC.full({ 2, 4 }, 0.1 * step)))
            ay:sum():backward()
        end
        local accSt = rawget(_G, "__lewaTorchAccumStats")
        rawset(_G, "__lewaTorchAccumStats", nil)
        local accGw = flat(accL1.weight.grad)
        local accSum = 0
        for i = 1, #accGw do accSum += accGw[i] end
        check(accSt ~= nil and accSt.outOfPlace == 0 and accSt.inPlace == 8
            and accL1.weight.grad:is_contiguous() and math.abs(accSum - 6 * accSingle) < 1e-4,
            "autograd accumGrad stays in place for transposed weight grads",
            if accSt ~= nil then string.format("in=%d out=%d sum=%.6f single6=%.6f", accSt.inPlace, accSt.outOfPlace, accSum, 6 * accSingle) else "no stats")
        local accX = mkF({ 2 }, { 1, 2 }); accX.requires_grad = true
        local accY = mkF({ 2 }, { 3, 4 }); accY.requires_grad = true
        for _ = 1, 2 do accX:add(accY):sum():backward() end
        local accGx, accGy = flat(accX.grad), flat(accY.grad)
        check(accGx[1] == 2 and accGx[2] == 2 and accGy[1] == 2 and accGy[2] == 2,
            "autograd shared contiguous grad does not alias across leaves",
            string.format("x=%.1f,%.1f y=%.1f,%.1f", accGx[1], accGx[2], accGy[1], accGy[2]))
        local function checkAutogradExtras(): ()
        local function allNear(got, want, tol)
            if #got ~= #want then return false end
            for i = 1, #want do if math.abs(got[i] - want[i]) > tol then return false end end
            return true
        end
        local acX = mkF({ 2 }, { 1, 2 }); acX.requires_grad = true
        local acY = acX:mul(acX):sum(); acY:backward()
        local acG1 = flat(acX.grad)
        local acOk2, acErr2 = pcall(function() acY:backward() end)
        check(acG1[1] == 2 and acG1[2] == 4 and not acOk2 and type(acErr2) == "string"
            and string.find(acErr2, "graph has been freed", 1, true) ~= nil,
            "autograd reuse of a freed graph refuses; first grad is exact", tostring(acErr2))
        local acXr = mkF({ 2 }, { 1, 2 }); acXr.requires_grad = true
        local acYr = acXr:mul(acXr):sum()
        acYr:backward({ retain_graph = true })
        acYr:backward({ retain_graph = true })
        local acGr = flat(acXr.grad)
        check(acGr[1] == 4 and acGr[2] == 8, "autograd retain_graph second backward doubles grads",
            string.format("grad=%.1f,%.1f", acGr[1], acGr[2]))
        local acBase = mkF({ 2, 3 }, { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }); acBase.requires_grad = true
        acBase:t():mul(mkF({ 3, 2 }, { 1, 2, 3, 4, 5, 6 })):sum():add(
            acBase:mul(mkF({ 2, 3 }, { 0.5, -0.5, 2, 1, 0, -1 })):sum()):backward()
        local acBg = flat(acBase.grad)
        local acWant = { 1.5, 2.5, 7, 3, 4, 5 }
        local acBok = #acBg == 6
        if acBok then for i = 1, 6 do if math.abs(acBg[i] - acWant[i]) > 1e-6 then acBok = false end end end
        check(acBok, "autograd view and base accumulate twice into the base grad", "")
        local acCb = mkF({ 2, 3 }, { 0.2, -0.3, 0.5, 0.1, 0.7, 0.9 }); acCb.requires_grad = true
        local acCv = acCb:t():select(1, 1)
        local acCnoncontig = not acCv:is_contiguous()
        acCv:mul(mkF({ 2 }, { 1, 2 })):sum():backward()
        local acCg = flat(acCb.grad)
        check(acCnoncontig and allNear(acCg, { 1, 0, 0, 2, 0, 0 }, 1e-9),
            "autograd non-contiguous transpose+select view chain routes grad to the base", "")
        local acB = mkF({ 2 }, { 1, 2 }); acB.requires_grad = true
        acB:mul(2):add(acB:mul(3)):sum():backward()
        local acB1 = flat(acB.grad)
        acB:mul(2):add(acB:mul(3)):sum():backward()
        local acB2 = flat(acB.grad)
        check(acB1[1] == 5 and acB1[2] == 5 and acB2[1] == 10 and acB2[2] == 10,
            "autograd leaf used by two branches accumulates 5,5 then 10,10", "")
        local acO = mkF({ 2 }, { 1, 2 }); acO.requires_grad = true
        local acO1 = acO:mul(acO):sum(); local acO2 = acO:mul(3):sum()
        acO1:backward({ retain_graph = true }); acO2:backward()
        local acOg = flat(acO.grad)
        check(acOg[1] == 5 and acOg[2] == 7, "autograd two outputs from one retained graph add grads", "")
        local acZ = mkF({ 2 }, { 1, 2 }); acZ.requires_grad = true
        local acZok, acZerr = pcall(function() acZ:add_(1) end)
        check(not acZok and type(acZerr) == "string" and string.find(acZerr, "inplace not allowed on requires_grad tensor", 1, true) ~= nil,
            "autograd in-place add_ on a requires_grad leaf is refused", tostring(acZerr))
        local acW = mkF({ 2 }, { 1, 2 }); acW.requires_grad = true
        local acSgd = SC.NN.Optimizers.SGD({ acW }, { lr = 0.1 })
        acW:mul(acW):sum():backward()
        local acWg0 = flat(acW.grad)
        acSgd:step()
        local acWv = flat(acW)
        acW:mul(acW):sum():backward()
        local acWg2 = flat(acW.grad)
        check(acWg0[1] == 2 and acWg0[2] == 4
            and math.abs(acWv[1] - 0.8) < 1e-6 and math.abs(acWv[2] - 1.6) < 1e-6
            and math.abs(acWg2[1] - 3.6) < 1e-5 and math.abs(acWg2[2] - 7.2) < 1e-5,
            "autograd SGD copy_ step after stored grad keeps grad and next backward accumulates",
            string.format("w=%.3f,%.3f g2=%.3f,%.3f", acWv[1], acWv[2], acWg2[1], acWg2[2]))
        local acD = mkF({ 2 }, { 1, 2 }); acD.requires_grad = true
        local acOptD = SC.NN.Optimizers.SGD({ acD }, { lr = 0.1 })
        acD:mul(acD):sum():backward()
        local acKeep = acD.grad
        acOptD:zero_grad(false)
        local acKeepVals = flat(acD.grad)
        check(rawequal(acKeep, acD.grad) and acKeepVals[1] == 0 and acKeepVals[2] == 0,
            "autograd zero_grad(false) zeroes the stored grad buffer in place", "")
        local acF = mkF({ 2, 2 }, { 1, 2, 3, 4 }); acF.requires_grad = true
        acF:mul(1):sum():backward()
        SC.with_no_grad(function() acF:fill_(0) end)
        local acFg = flat(acF.grad)
        local acFv = flat(acF)
        check(allNear(acFg, { 1, 1, 1, 1 }, 1e-9) and allNear(acFv, { 0, 0, 0, 0 }, 1e-9),
            "autograd fill_ under no_grad after grad stored zeroes data and keeps the stored grad", "")
        local mxF32 = SC.Enums.DType.Float32
        local mxA = C.fromFlat({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }, mxF32)
        local mxB = mkF({ 3, 2 }, { 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 })
        local mxC = mxA:t():add(mxB)
        local mxCv = flat(mxC)
        check(mxC.dtype == SC.Enums.DType.Float64 and allNear(mxCv, { 1.5, 4.5, 2.5, 5.5, 3.5, 6.5 }, 1e-6),
            "mixed-dtype non-contiguous f32+f64 add promotes to f64", "")
        local mxP = C.fromFlat({ 2, 1 }, { 1.5, 2.5 }, mxF32)
        local mxQ = mkF({ 2, 3 }, { 0.25, 0.5, 0.75, 1, 1.5, 2 })
        local mxR = mxP:add(mxQ)
        local mxRv = flat(mxR)
        check(mxR.dtype == SC.Enums.DType.Float64 and mxR.shape[1] == 2 and mxR.shape[2] == 3
            and allNear(mxRv, { 1.75, 2, 2.25, 3.5, 4, 4.5 }, 1e-6),
            "mixed-dtype broadcast f32+f64 add promotes to f64", "")
        local mxV = C.fromFlat({ 3, 1 }, { 10, 20, 30 }, mxF32):t()
        local mxS = mkF({ 2, 3 }, { 1, 1, 1, 2, 2, 2 })
        local mxW = mxV:add(mxS)
        local mxWv = flat(mxW)
        check(mxW.dtype == SC.Enums.DType.Float64 and allNear(mxWv, { 11, 21, 31, 12, 22, 32 }, 1e-6),
            "mixed-dtype non-contiguous broadcast f32+f64 add promotes to f64", "")
        local mxG = C.fromFlat({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }, mxF32); mxG.requires_grad = true
        mxG:t():add(mxB):sum():backward()
        local mxGv = flat(mxG.grad)
        check(mxG.grad ~= nil and mxG.grad.dtype == SC.Enums.DType.Float32 and mxG.grad:is_contiguous()
            and allNear(mxGv, { 1, 1, 1, 1, 1, 1 }, 1e-9),
            "mixed-dtype promoted add gives the f32 leaf an f32 grad", "")
        end
        checkAutogradExtras()
        local function checkStridedFastPath(): ()
            local f64dt = SC.Enums.DType.Float64
            local f32dt = SC.Enums.DType.Float32
            local bytesOf = { [f32dt] = 4, [f64dt] = 8, [SC.Enums.DType.Bool] = 1 }
            local function raw(t)
                local n = t.numel * bytesOf[t.dtype]
                if n == 0 then return "" end
                local sp = t._storageHandle.storage:GetSpans(0, n)
                local parts = {}
                for i = 1, #sp do parts[i] = buffer.tostring(sp[i].buffer, sp[i].offset, sp[i].length) end
                return table.concat(parts)
            end
            local function stat()
                local st = rawget(_G, "__lewaTorchStridedStats")
                if type(st) == "table" then return st.fast end
                return 0
            end
            local function pair(build, op, wantFast)
                local a, b = build()
                local before = stat()
                local okF, fast = pcall(function() return a[op](a, b) end)
                if not okF then return "fast error: " .. tostring(fast), false, 0 end
                local used = stat() - before
                rawset(_G, "__lewaTorchStridedDisable", true)
                local okS, slow = pcall(function() return a[op](a, b) end)
                rawset(_G, "__lewaTorchStridedDisable", nil)
                if not okS then return "slow error: " .. tostring(slow), false, used end
                local same = raw(fast) == raw(slow) and fast.dtype == slow.dtype and #fast.shape == #slow.shape
                for d = 1, #fast.shape do if fast.shape[d] ~= slow.shape[d] then same = false end end
                local statOk = wantFast == nil or ((used > 0) == wantFast)
                return "", same and statOk, used
            end
            local msg, ok, used
            msg, ok, used = pair(function()
                return C.fromFlat({ 40, 50 }, table.create(2000, 1.5), f32dt):t(), C.fromFlat({ 50, 40 }, table.create(2000, 0.5), f64dt)
            end, "add", true)
            check(ok, "174gk: transposed f32+f64 add is byte-identical to the generic path and takes the strided fast path", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                return C.fromFlat({ 40, 50 }, table.create(2000, 1.5), f32dt):t(), C.fromFlat({ 50, 40 }, table.create(2000, 0.5), f32dt)
            end, "mul", true)
            check(ok, "174gk: transposed same-dtype f32 mul is byte-identical and takes the strided fast path", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                return C.fromFlat({ 2, 1 }, { 1.5, 2.5 }, f32dt), C.fromFlat({ 2, 3 }, { 0.25, 0.5, 0.75, 1, 1.5, 2 }, f64dt)
            end, "add", true)
            check(ok, "174gk: broadcast mix f32+f64 add matches the generic path", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                return C.fromFlat({ 3, 1 }, { 10, 20, 30 }, f32dt):t(), C.fromFlat({ 2, 3 }, { 1, 1, 1, 2, 2, 2 }, f64dt)
            end, "add", true)
            check(ok, "174gk: combined transposed+broadcast f32+f64 add matches the generic path", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                local base = C.fromFlat({ 2, 3 }, { 0.2, -0.3, 0.5, 0.1, 0.7, 0.9 }, f64dt)
                return base:t():select(1, 1), C.fromFlat({ 2 }, { 1, 2 }, f64dt)
            end, "add", true)
            check(ok, "174gk: select-chain add matches the generic path", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                local base = C.fromFlat({ 2, 4 }, { -0.0, math.huge, -math.huge, 0 / 0, 1e-40, -1e-40, 3.4e38, 1 }, f32dt):t()
                return base, C.fromFlat({ 4, 2 }, { 0.0, -0.0, 1, -1, math.huge, 0 / 0, -math.huge, 1e-300 }, f64dt)
            end, "add", true)
            check(ok, "174gk: special values (nan, inf, -0.0) on a transposed add are byte-identical", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                local base = C.fromFlat({ 4, 5, 6 }, table.create(120, 1.25), f32dt)
                return base:permute({ 2, 3, 1 }), C.fromFlat({ 5, 6, 4 }, table.create(120, 0.5), f64dt)
            end, "add", true)
            check(ok, "174gn: rank-3 views take the strided fast path and match", msg .. " used=" .. tostring(used))
            msg, ok, used = pair(function()
                return C.fromFlat({ 2, 1, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8 }, f32dt),
                    C.fromFlat({ 1, 3, 4 }, { 0.5, -0.5, 0.25, -0.25, 1, 2, 3, 4, 5, 6, 7, 8 }, f64dt)
            end, "add", true)
            check(ok, "174gn: rank-3 broadcast add takes the strided fast path and matches", msg .. " used=" .. tostring(used))
            local uBase = C.fromFlat({ 2, 3, 4 }, table.create(24, 1.25), f32dt):permute({ 3, 1, 2 })
            local uBefore = stat()
            local uFast = uBase:neg()
            local uUsed = stat() - uBefore
            rawset(_G, "__lewaTorchStridedDisable", true)
            local uSlow = uBase:neg()
            rawset(_G, "__lewaTorchStridedDisable", nil)
            local uSame = raw(uFast) == raw(uSlow) and uFast.dtype == uSlow.dtype and #uFast.shape == #uSlow.shape
            for d = 1, #uFast.shape do if uFast.shape[d] ~= uSlow.shape[d] then uSame = false end end
            check(uUsed > 0 and uSame, "174gn: rank-3 unary neg takes the strided fast path and matches", "used=" .. tostring(uUsed))
            -- Partial workRange on the strided path: a mid-row slice must write only its own indices
            -- and leave the rest of a pre-filled output untouched.
            local E = SC.Enums
            local Registry = require(script.Parent.Kernels.Registry)
            require(script.Parent.Kernels.Elementwise)
            local addK = Registry.Get("add")
            local base32 = C.fromFlat({ 8, 10 }, (function()
                local t = table.create(80)
                for i = 1, 80 do t[i] = i * 0.25 end
                return t
            end)(), f32dt)
            local wA = base32:t()
            local wB = C.fromFlat({ 10, 8 }, (function()
                local t = table.create(80)
                for i = 1, 80 do t[i] = i * 0.5 end
                return t
            end)(), f64dt)
            local wOut = SC.full({ 10, 8 }, 99, nil, f64dt)
            local wExpected = wA:add(wB)
            local ex = {
                mode = E.ExecutionMode.Eager, training = E.TrainingMode.Train, autograd = E.AutogradMode.Disabled,
                device = E.Device.CPU, dtype = wOut.dtype, Parallel = { Workers = 0 },
                cacheMode = E.CacheMode.None, cachePath = false,
            }
            local wBefore = stat()
            addK:execute({ execution = ex, inputs = { wA, wB }, outputs = { wOut }, workRange = { 17, 45 } })
            local wUsed = stat() - wBefore
            local wGo, wEo = flat(wOut), flat(wExpected)
            local wOk = wUsed > 0 and #wGo == 80
            if wOk then
                for li = 0, 79 do
                    local want = if li >= 17 and li < 45 then wEo[li + 1] else 99
                    if wGo[li + 1] ~= want then wOk = false break end
                end
            end
            check(wOk, "174gk: strided workRange writes only its mid-row slice", "used=" .. tostring(wUsed))
        end
        checkStridedFastPath()
        local function checkRootWrappers(): ()
            local rootNames = {
                "adaptive_avg_pool1d", "adaptive_max_pool1d", "addmm", "alpha_dropout", "avg_pool1d",
                "bilinear", "binary_cross_entropy_with_logits", "bincount", "bmm", "cdist", "celu",
                "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
                "cosine_embedding_loss", "cosine_similarity", "ctc_loss", "dot", "dropout", "embedding",
                "feature_alpha_dropout", "gather", "group_norm", "hinge_embedding_loss", "histogram",
                "index_add", "index_select", "kl_div", "kron", "layer_norm", "margin_ranking_loss",
                "masked_fill", "masked_select", "matmul", "max_pool1d", "max_pool2d", "max_pool3d", "mm",
                "mv", "outer", "pairwise_distance", "pdist", "poisson_nll_loss", "prelu",
                "repeat_interleave", "rms_norm", "rrelu", "scatter_add", "selu", "triplet_margin_loss",
                "vdot", "rfft2", "irfft2", "zeta", "erfcx", "log_ndtr", "xlog1py", "psi",
                "get_rng_state", "set_rng_state",
            }
            local ExtraMod = require(script.Parent.Extra)
            local missing = {}
            for i = 1, #rootNames do
                local n = rootNames[i]
                if type(SC[n]) ~= "function" or SC[n] ~= ExtraMod.static[n] then missing[#missing + 1] = n end
            end
            check(#missing == 0, "174gp: all 63 PyTorch root wrappers are attached and owned by Extra",
                if #missing > 0 then "missing " .. table.concat(missing, ",") else tostring(#rootNames) .. " present")
            local aliasPairs = {
                { "rfft2", SC.fft.rfft2 }, { "irfft2", SC.fft.irfft2 },
                { "zeta", SC.special.zeta }, { "erfcx", SC.special.erfcx },
                { "log_ndtr", SC.special.log_ndtr }, { "xlog1py", SC.special.xlog1py },
                { "psi", SC.special.psi }, { "get_rng_state", SC.random.get_rng_state },
                { "set_rng_state", SC.random.set_rng_state },
            }
            local badAlias = {}
            for i = 1, #aliasPairs do
                if SC[aliasPairs[i][1]] ~= aliasPairs[i][2] then badAlias[#badAlias + 1] = aliasPairs[i][1] end
            end
            check(#badAlias == 0, "174gp: 9 namespace root aliases point at their namespace function",
                table.concat(badAlias, ","))
            local f32 = SC.Enums.DType.Float32
            local i64 = SC.Enums.DType.Int64
            local function flatOf(t)
                local c = if t:is_contiguous() then t else t:contiguous()
                local raw = c:to_table()
                local out = table.create(#raw)
                for i = 1, #raw do out[i] = C.num(raw[i]) end
                return out
            end
            local function eqList(got, want, tol)
                if #got ~= #want then return false end
                local tt = tol or 1e-4
                for i = 1, #want do
                    if math.abs(got[i] - want[i]) > tt * (1 + math.max(math.abs(got[i]), math.abs(want[i]))) then return false end
                end
                return true
            end
            local function T(shape, vals, dt) return C.fromFlat(shape, vals, dt or f32) end
            local function B(shape, vals) return C.fromFlat(shape, vals, SC.Enums.DType.Bool) end
            local x23 = T({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
            local sel = SC.index_select(x23, 2, T({ 3 }, { 1, 3, 2 }, i64))
            check(eqList(flatOf(sel), { 1, 3, 2, 4, 6, 5 }, 0), "174gp: root index_select", "")
            local gth = SC.gather(x23, 2, T({ 2, 2 }, { 1, 1, 3, 2 }, i64))
            check(eqList(flatOf(gth), { 1, 1, 6, 5 }, 0), "174gp: root gather", "")
            local mask = B({ 2, 3 }, { 1, 0, 1, 0, 1, 0 })
            check(eqList(flatOf(SC.masked_fill(x23, mask, 9)), { 9, 2, 9, 4, 9, 6 }, 0), "174gp: root masked_fill", "")
            local ms = SC.masked_select(x23, mask)
            check(ms.numel == 3 and eqList(flatOf(ms), { 1, 3, 5 }, 0), "174gp: root masked_select", "")
            check(eqList(flatOf(SC.bincount(T({ 4 }, { 0, 1, 1, 3 }), 5)), { 1, 2, 0, 1, 0 }, 0), "174gp: root bincount", "")
            check(eqList(flatOf(SC.repeat_interleave(T({ 3 }, { 1, 2, 3 }), 2)), { 1, 1, 2, 2, 3, 3 }, 0), "174gp: root repeat_interleave", "")
            check(eqList(flatOf(SC.scatter_add(T({ 2, 3 }, { 0, 0, 0, 0, 0, 0 }), 2, T({ 2, 3 }, { 1, 1, 2, 2, 3, 3 }, i64), T({ 2, 3 }, { 10, 20, 30, 40, 50, 60 }))), { 30, 30, 0, 0, 40, 110 }, 0), "174gp: root scatter_add", "")
            check(eqList(flatOf(SC.index_add(T({ 3, 2 }, { 0, 0, 0, 0, 0, 0 }), 1, T({ 2 }, { 1, 3 }, i64), T({ 2, 2 }, { 10, 20, 30, 40 }))), { 10, 20, 0, 0, 30, 40 }, 0), "174gp: root index_add", "")
            local cdx = T({ 2, 2 }, { 0, 0, 3, 4 })
            check(eqList(flatOf(SC.cdist(cdx, T({ 2, 2 }, { 0, 0, 0, 0 }))), { 0, 0, 5, 5 }, 1e-4)
                and eqList(flatOf(SC.pdist(cdx)), { 5 }, 1e-4), "174gp: root cdist and pdist", "")
            local wbc = SC.bincount(T({ 3 }, { 0, 1, 1 }), T({ 3 }, { 1, 1, 1 }))
            check(eqList(flatOf(wbc), { 1, 2 }, 0), "174gp/229: root bincount accepts PyTorch weights argument", "")
            local wbc2 = SC.bincount(T({ 3 }, { 0, 1, 1 }), T({ 3 }, { 2, 3, 4 }), 4)
            check(eqList(flatOf(wbc2), { 2, 7, 0, 0 }, 0), "174gp/229: root bincount weights + minlength", "")
            local function checkRootFunctional(): ()
                local Fn = SC.NN.Functional
                local bad = {}
                local function same(name, ...)
                    local args = table.pack(...)
                    local okW, w = pcall(function() return SC[name](table.unpack(args, 1, args.n)) end)
                    local okD, d = pcall(function() return Fn[name](table.unpack(args, 1, args.n)) end)
                    if not okW or not okD then bad[#bad + 1] = name .. "(call)" return end
                    local wv, dv = flatOf(w), flatOf(d)
                    if #wv ~= #dv then bad[#bad + 1] = name .. "(numel)" return end
                    if #w.shape ~= #d.shape then bad[#bad + 1] = name .. "(shape)" return end
                    for i = 1, #w.shape do if w.shape[i] ~= d.shape[i] then bad[#bad + 1] = name .. "(shape)" return end end
                    for i = 1, #wv do if wv[i] ~= dv[i] then bad[#bad + 1] = name .. "(value)" return end end
                end
                do
                    local x114 = T({ 1, 1, 4 }, { 1, 2, 3, 4 })
                    local c2 = T({ 1, 1, 3, 3 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9 })
                    local c3 = T({ 1, 1, 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
                    local x22 = T({ 2, 2 }, { 1, 2, 3, 4 })
                    local x32 = T({ 3, 2 }, { 1, 2, 3, 4, 5, 6 })
                    local x2 = T({ 2 }, { 1, 2 })
                    local x3 = T({ 3 }, { 1, 2, 3 })
                    local x3b = T({ 3 }, { 4, 5, 6 })
                    local k2 = T({ 1, 1, 2, 2 }, { 1, 1, 1, 1 })
                    local k3 = T({ 1, 1, 1, 1, 1 }, { 1 })
                    local k1 = T({ 1, 1, 2 }, { 1, 1 })
                    local t222 = T({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
                    local bw = T({ 4, 2, 3 }, table.create(24, 0.1))
                    local nw3 = T({ 3 }, { 1, 1, 1 }); local nb3 = T({ 3 }, { 0, 0, 0 })
                    local nw2 = T({ 2 }, { 1, 1 }); local nb2 = T({ 2 }, { 0, 0 })
                    same("adaptive_avg_pool1d", x114, 2)
                    same("adaptive_max_pool1d", x114, 2)
                    same("addmm", x22, x23, x32)
                    same("alpha_dropout", x2, 0.5, false)
                    same("avg_pool1d", x114, 2)
                    same("bilinear", x22, x23, bw, nil)
                    same("bmm", t222, t222)
                    same("celu", x3, 1)
                    same("conv1d", x114, k1)
                    same("conv2d", c2, k2)
                    same("conv3d", c3, k3)
                    same("conv_transpose1d", x114, k1)
                    same("conv_transpose2d", c2, k2)
                    same("conv_transpose3d", c3, k3)
                    same("dot", x3, x3b)
                    same("dropout", x2, 0.5, false)
                    same("embedding", T({ 3, 2 }, { 1, 2, 3, 4, 5, 6 }), T({ 3 }, { 1, 2, 3 }, i64))
                    same("feature_alpha_dropout", T({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), 0.5, false)
                    same("group_norm", T({ 1, 4, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), 2, nw2, nb2)
                    same("kron", x22, x22)
                    same("layer_norm", x23, { 3 }, nw3, nb3)
                    same("matmul", x23, x32)
                    same("max_pool1d", x114, 2)
                    same("max_pool2d", c2, 2)
                    same("max_pool3d", c3, 2)
                    same("mm", x23, x32)
                    same("mv", x23, x3)
                    same("outer", x2, x3)
                    same("prelu", x3, T({ 1 }, { 0.25 }))
                    same("rms_norm", x23, { 3 }, nw3)
                    same("rrelu", x3, 0.125, 1 / 3, false)
                    same("selu", x3)
                    same("vdot", x3, x3b)
                end
                do
                    local x2 = T({ 2 }, { 1, 2 }); local x2b = T({ 2 }, { 3, 4 })
                    local x3 = T({ 3 }, { 1, 2, 3 }); local x3h = T({ 3 }, { 0.5, 0.2, 0.1 })
                    local lp = T({ 2, 1, 3 }, { -0.5, -1.0, -0.7, -0.9, -0.2, -1.5 })
                    same("binary_cross_entropy_with_logits", x3, x3h)
                    same("cosine_embedding_loss", x2, x2b, T({ 1 }, { 1 }))
                    same("cosine_similarity", x23, x23, 2, 1e-8)
                    same("ctc_loss", lp, T({ 1, 1 }, { 2 }, i64), T({ 1 }, { 2 }, i64), T({ 1 }, { 1 }, i64))
                    same("hinge_embedding_loss", x3, T({ 3 }, { 1, -1, 1 }), 1)
                    same("kl_div", x3, x3h)
                    same("margin_ranking_loss", x2, x2b, T({ 2 }, { 1, 1 }))
                    same("pairwise_distance", x23, x23)
                    same("poisson_nll_loss", x2, x2)
                    same("triplet_margin_loss", x23, x23, x23)
                end
                check(#bad == 0, "174gp: 41 root functional wrappers match NN.Functional", table.concat(bad, ","))
                check(eqList(flatOf(SC.mm(x23, T({ 3, 2 }, { 1, 2, 3, 4, 5, 6 }))), { 22, 28, 49, 64 }, 1e-4), "174gp: root mm computes the matrix product", "")
                local bv = flatOf(SC.bmm(T({ 2, 2, 2 }, { 2, 0, 0, 3, 1, 1, 1, 1 }), T({ 2, 2, 2 }, { 1, 0, 0, 1, 1, 0, 0, 1 })))
                check(eqList(bv, { 2, 0, 0, 3, 1, 1, 1, 1 }, 1e-4), "174gp: root bmm uses the batched kernel", "")
                local h1 = flatOf(SC.histogram(T({ 4 }, { 1, 2, 3, 4 }), 2))
                local h2 = flatOf(SC.NN.Metrics.histogram(T({ 4 }, { 1, 2, 3, 4 }), 2))
                check(#h1 == 2 and h1[1] == h2[1] and h1[2] == h2[2], "174gp: root histogram forwards to Metrics.histogram", "")
                local okBmm, errBmm = pcall(function() return Fn.bmm(T({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), T({ 2, 2, 2 }, { 1, 0, 0, 1, 1, 0, 0, 1 })) end)
                local mvVal = Fn.mv(T({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }), T({ 3 }, { 1, 1, 1 }))
                check(okBmm and eqList(flatOf(mvVal), { 6, 15 }, 1e-4), "174gp: Functional.bmm and mv use their own-rank kernels", tostring(errBmm))
                local okE, errE = pcall(function() return SC.matmul(5, 5) end)
                check(not okE and type(errE) == "string" and string.find(errE, "matmul: expected a Tensor", 1, true) ~= nil,
                    "174gp: root wrapper refuses a non-tensor input with a named error", tostring(errE))
            end
            checkRootFunctional()
        end
        checkRootWrappers()
        local function checkNLLReduction(): ()
            local Lz = SC.NN.Losses
            local f32 = SC.Enums.DType.Float32
            local i64 = SC.Enums.DType.Int64
            local function val(t)
                local raw = t:to_table()
                return C.num(raw[1])
            end
            local logits = C.fromFlat({ 4, 3 }, { 0.1, 0.2, 0.3, 1.0, -0.5, 0.25, -1.25, 0.75, 2.0, 0.4, -0.2, 0.9 }, f32)
            local tgt = C.fromFlat({ 4 }, { 1, 3, 2, 1 }, i64)
            local meanDefault = Lz.nll_loss(logits, tgt)
            local meanOpt = Lz.nll_loss(logits, tgt, { reduction = "mean" })
            local sum = Lz.nll_loss(logits, tgt, { reduction = "sum" })
            local none = Lz.nll_loss(logits, tgt, { reduction = "none" })
            check(val(meanDefault) == val(meanOpt), "267: nll_loss default equals reduction=mean exactly",
                tostring(val(meanDefault)) .. " vs " .. tostring(val(meanOpt)))
            local composed = logits:gather(2, tgt:unsqueeze(2)):neg():mean()
            check(math.abs(val(meanDefault) - val(composed)) <= 1e-6, "267: nll_loss default mean matches composed gather-neg-mean",
                tostring(val(meanDefault) - val(composed)))
            check(math.abs(val(sum) - (-1.5)) <= 1e-5, "267: nll_loss sum reduces all rows", tostring(val(sum)))
            check(math.abs(val(meanDefault) - (-0.375)) <= 1e-5, "267: nll_loss mean is the row average", tostring(val(meanDefault)))
            local sel = { -0.1, -0.25, -0.75, -0.4 }
            local noneVals = none:to_table()
            local noneOk = #none.shape == 1 and none.shape[1] == 4 and #noneVals == 4
            for i = 1, 4 do
                if noneOk then noneOk = math.abs(C.num(noneVals[i]) - sel[i]) <= 1e-5 end
            end
            check(noneOk, "267: nll_loss none returns per-row losses", tostring(#none.shape))
            local okBad, errBad = pcall(function() return Lz.nll_loss(logits, tgt, { reduction = "bogus" }) end)
            check(not okBad and type(errBad) == "string"
                and string.find(errBad, 'nll_loss: reduction must be "mean", "sum" or "none"', 1, true) ~= nil,
                "267: nll_loss refuses an unknown reduction", tostring(errBad))
            local okOpts, errOpts = pcall(function() return Lz.nll_loss(logits, tgt, ("sum" :: TypesMod.RuntimeValue)) end)
            check(not okOpts and type(errOpts) == "string"
                and string.find(errOpts, "nll_loss: opts must be a table", 1, true) ~= nil,
                "267: nll_loss refuses a non-table opts with a named error", tostring(errOpts))
            local lm = logits:clone(); lm.requires_grad = true
            Lz.nll_loss(lm, tgt):backward()
            local ls = logits:clone(); ls.requires_grad = true
            Lz.nll_loss(ls, tgt, { reduction = "sum" }):backward()
            local ln = logits:clone(); ln.requires_grad = true
            local lnone = Lz.nll_loss(ln, tgt, { reduction = "none" })
            lnone:backward(C.fromFlat({ 4 }, { 1, 1, 1, 1 }, f32))
            local gmT, gsT, gnT = lm.grad:to_table(), ls.grad:to_table(), ln.grad:to_table()
            local gOk = #gmT == 12 and #gsT == 12 and #gnT == 12
            if gOk then
                local nGrad = 0
                for i = 1, 12 do
                    local a, b, c = C.num(gmT[i]), C.num(gsT[i]), C.num(gnT[i])
                    if b ~= 0 or c ~= 0 then nGrad += 1 end
                    if math.abs(b - 4 * a) > 1e-5 then gOk = false end
                    if math.abs(c - b) > 1e-6 then gOk = false end
                end
                if nGrad ~= 4 then gOk = false end
            end
            check(gOk, "267: nll_loss grad scales with reduction (mean = sum/rows = none with ones)", "")
            local logits3 = C.fromFlat({ 2, 2, 3 }, { 0.5, 0.1, 0.2, 0.3, 0.4, 0.6, -0.2, 0.7, 0.1, 0.8, 0.2, 0.5 }, f32)
            local tgt3 = C.fromFlat({ 2, 2 }, { 1, 3, 2, 1 }, i64)
            local m3 = Lz.nll_loss(logits3, tgt3)
            local s3 = Lz.nll_loss(logits3, tgt3, { reduction = "sum" })
            local n3 = Lz.nll_loss(logits3, tgt3, { reduction = "none" })
            local n3v = n3:to_table()
            check(#n3.shape == 2 and n3.shape[1] == 2 and n3.shape[2] == 2
                and math.abs(val(s3) - 4 * val(m3)) <= 1e-5
                and math.abs(C.num(n3v[1]) - (-0.5)) <= 1e-5 and math.abs(C.num(n3v[2]) - (-0.6)) <= 1e-5
                and math.abs(C.num(n3v[3]) - (-0.7)) <= 1e-5 and math.abs(C.num(n3v[4]) - (-0.8)) <= 1e-5,
                "267: nll_loss none/sum on a 3-D input keep the leading [2,2] shape", tostring(#n3.shape))
        end
        checkNLLReduction()
        local function checkMetricsNoGrad(): ()
            local Mz = SC.NN.Metrics
            local f32 = SC.Enums.DType.Float32
            local i64 = SC.Enums.DType.Int64
            local lg = C.fromFlat({ 3, 3 }, { 2, 0, 1, 0, 3, 1, 1, 2, 2 }, f32)
            local tgt = C.fromFlat({ 3 }, { 3, 2, 2 }, i64)
            local zeros = C.fromFlat({ 3, 3 }, { 0, 0, 0, 0, 0, 0, 0, 0, 0 }, f32)
            local bTgt = C.fromFlat({ 3, 3 }, { 1, 0, 1, 0, 1, 1, 1, 1, 1 }, f32)
            lg.requires_grad = true
            local acc = Mz.accuracy(lg, tgt)
            local top2 = Mz.topk_accuracy(lg, tgt, 2)
            local bacc = Mz.binary_accuracy(lg, bTgt)
            local cm = Mz.confusion_matrix(lg, tgt, 3)
            local prf = Mz.precision_recall_f1(lg, tgt, 3)
            local mse = Mz.mean_squared_error(lg, zeros)
            local mae = Mz.mean_absolute_error(lg, zeros)
            local hist = Mz.histogram(lg, 2)
            check(acc == 2 / 3 and top2 == 1 and bacc == 1, "188: accuracy, top-k and binary accuracy values unchanged",
                tostring(acc) .. "," .. tostring(top2) .. "," .. tostring(bacc))
            local cmOK = cm.shape[1] == 3 and cm.shape[2] == 3 and cm:get({ 3, 1 }) == 1 and cm:get({ 2, 2 }) == 2
            check(cmOK and prf.precision[2] == 1 and prf.recall[2] == 1 and prf.f1[2] == 1,
                "188: confusion matrix and precision/recall/f1 values unchanged", "")
            local mseV, maeV = C.num(mse:to_table()[1]), C.num(mae:to_table()[1])
            check(math.abs(mseV - 24 / 9) <= 1e-5 and math.abs(maeV - 12 / 9) <= 1e-5,
                "188: mean squared/absolute error values unchanged", tostring(mseV) .. "," .. tostring(maeV))
            check(hist.shape[1] == 2 and hist:get({ 1 }) == 5 and hist:get({ 2 }) == 4,
                "188: histogram values unchanged", tostring(hist:get({ 1 })) .. "," .. tostring(hist:get({ 2 })))
            local mseA, maeA, cmA, histA = mse :: TypesMod.RuntimeValue, mae :: TypesMod.RuntimeValue, cm :: TypesMod.RuntimeValue, hist :: TypesMod.RuntimeValue
            local noGraph = mse.requires_grad == false and mseA._backward == nil and mseA._op == nil
                and mae.requires_grad == false and maeA._backward == nil and maeA._op == nil
                and cm.requires_grad == false and cmA._backward == nil
                and hist.requires_grad == false and histA._backward == nil
            check(noGraph, "188: metrics build no autograd graph from a grad-tracking input", "")
            local loss = lg:sum()
            loss:backward()
            local g = lg.grad
            local gOK = g ~= nil and g.numel == 9
            if gOK then
                local gv = g:to_table()
                for i = 1, 9 do
                    if C.num(gv[i]) ~= 1 then gOK = false end
                end
            end
            check(gOK, "188: metrics leave the input a usable leaf (grad flows afterwards)", "")
        end
        checkMetricsNoGrad()
        local function checkMatmulRanks(): ()
            local f32 = SC.Enums.DType.Float32
            local function flatOf(t)
                local c = if t:is_contiguous() then t else t:contiguous()
                local raw = c:to_table()
                local out = table.create(#raw)
                for i = 1, #raw do out[i] = C.num(raw[i]) end
                return out
            end
            local function eq(got, want, tol)
                if #got ~= #want then return false end
                local tt = tol or 1e-4
                for i = 1, #want do
                    if math.abs(got[i] - want[i]) > tt * (1 + math.max(math.abs(got[i]), math.abs(want[i]))) then return false end
                end
                return true
            end
            local function shapeIs(t, want)
                if #t.shape ~= #want then return false end
                for i = 1, #want do if t.shape[i] ~= want[i] then return false end end
                return true
            end
            local function T(shape, vals) return C.fromFlat(shape, vals, f32) end
            local x = T({ 3 }, { 1, 2, 3 })
            local y = T({ 3 }, { 4, 5, 6 })
            local A = T({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
            local B = T({ 3, 2 }, { 1, 2, 3, 4, 5, 6 })
            local d = SC.matmul(x, y)
            check(shapeIs(d, { 1 }) and eq(flatOf(d), { 32 }), "174gq: matmul(1-D, 1-D) equals dot ({1}, 32)",
                table.concat(flatOf(d), ","))
            local vRow = SC.matmul(x, B)
            check(shapeIs(vRow, { 2 }) and eq(flatOf(vRow), { 22, 28 }), "174gq: matmul(1-D, 2-D) is a row vector ({22,28})",
                table.concat(flatOf(vRow), ","))
            local vCol = SC.matmul(A, x)
            check(shapeIs(vCol, { 2 }) and eq(flatOf(vCol), { 14, 32 }), "174gq: matmul(2-D, 1-D) is a column vector ({14,32})",
                table.concat(flatOf(vCol), ","))
            local t1 = T({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
            local t2 = T({ 2, 2, 2 }, { 1, 0, 0, 1, 1, 1, 0, 1 })
            local bm = SC.matmul(t1, t2)
            local bRef = t1:bmm(t2)
            check(shapeIs(bm, { 2, 2, 2 }) and eq(flatOf(bm), flatOf(bRef)), "174gq: matmul(3-D, 3-D) matches bmm",
                table.concat(flatOf(bm), ","))
            local tb = T({ 2, 3, 2 }, { 1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 0 })
            local m2b = SC.matmul(A, tb)
            check(shapeIs(m2b, { 2, 2, 2 }) and eq(flatOf(m2b), { 4, 5, 10, 11, 5, 4, 14, 10 }),
                "174gq: matmul(2-D, 3-D) broadcasts the batch dim", table.concat(flatOf(m2b), ","))
            local b3 = T({ 3, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 1, 0 })
            local a4 = T({ 2, 1, 2, 2 }, { 1, 0, 0, 1, 2, 0, 0, 2 })
            local m4 = SC.matmul(a4, b3)
            check(shapeIs(m4, { 2, 3, 2, 2 })
                and eq(flatOf(m4), { 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 0, 2, 2, 0 }),
                "174gq: matmul(4-D, 3-D) broadcasts {2,1} against {3}", table.concat(flatOf(m4), ","))
            local v3 = SC.matmul(x, tb)
            check(shapeIs(v3, { 2, 2 }) and eq(flatOf(v3), { 4, 5, 5, 4 }), "174gq: matmul(1-D, 3-D) removes only the row axis",
                table.concat(flatOf(v3), ","))
            local vc3 = SC.matmul(tb, T({ 2 }, { 1, 1 }))
            check(shapeIs(vc3, { 2, 3 }) and eq(flatOf(vc3), { 1, 1, 2, 2, 2, 1 }), "174gq: matmul(3-D, 1-D) removes only the col axis",
                table.concat(flatOf(vc3), ","))
            -- gradients through the general ranks
            local gx = x:clone(); gx.requires_grad = true
            local gB = B:clone(); gB.requires_grad = true
            SC.matmul(gx, gB):sum():backward()
            local gxRef = x:clone(); gxRef.requires_grad = true
            local gBRef = B:clone(); gBRef.requires_grad = true
            gBRef:t():mv(gxRef):sum():backward()
            check(gx.grad ~= nil and gB.grad ~= nil and eq(flatOf(gx.grad), flatOf(gxRef.grad))
                and eq(flatOf(gB.grad), flatOf(gBRef.grad)), "174gq: matmul(1-D, 2-D) grads match transpose+mv",
                tostring(gx.grad) .. "/" .. tostring(gB.grad))
            local gA = A:clone(); gA.requires_grad = true
            local gx2 = x:clone(); gx2.requires_grad = true
            SC.matmul(gA, gx2):sum():backward()
            check(eq(flatOf(gA.grad), { 1, 2, 3, 1, 2, 3 }) and eq(flatOf(gx2.grad), { 5, 7, 9 }),
                "174gq: matmul(2-D, 1-D) grads match mv", tostring(gA.grad) .. "/" .. tostring(gx2.grad))
            local gA4 = a4:clone(); gA4.requires_grad = true
            local gB3 = b3:clone(); gB3.requires_grad = true
            SC.matmul(gA4, gB3):sum():backward()
            local rA4 = a4:clone(); rA4.requires_grad = true
            local rB3 = b3:clone(); rB3.requires_grad = true
            rA4:expand({ 2, 3, 2, 2 }):reshape({ 6, 2, 2 }):bmm(rB3:expand({ 2, 3, 2, 2 }):reshape({ 6, 2, 2 })):sum():backward()
            check(gA4.grad ~= nil and gB3.grad ~= nil and shapeIs(gA4.grad, { 2, 1, 2, 2 })
                and shapeIs(gB3.grad, { 3, 2, 2 }) and eq(flatOf(gA4.grad), flatOf(rA4.grad))
                and eq(flatOf(gB3.grad), flatOf(rB3.grad)), "174gq: batched matmul grads reduce to the broadcast shapes",
                tostring(gA4.grad) .. "/" .. tostring(gB3.grad))
            local okInner, errInner = pcall(function() return SC.matmul(x, A) end)
            local okInner2, errInner2 = pcall(function() return SC.matmul(A, A) end)
            local okZero, errZero = pcall(function() return SC.matmul(T({}, { 1 }), x) end)
            local okBatch, errBatch = pcall(function() return SC.matmul(T({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }), T({ 3, 2, 2 }, table.create(12, 1))) end)
            local okOther, errOther = pcall(function() return SC.matmul(A, 5) end)
            -- 174gt: the 2-D kernel route and the general-rank route share one wording.
            check(not okInner and string.find(tostring(errInner), "matmul: inner mismatch [3] @ [2x3]", 1, true) ~= nil
                and not okInner2 and string.find(tostring(errInner2), "matmul: inner mismatch [2x3] @ [2x3]", 1, true) ~= nil
                and not okZero and string.find(tostring(errZero), "matmul: both arguments must be at least 1-D", 1, true) ~= nil
                and not okBatch and string.find(tostring(errBatch), "matmul: batch dimensions cannot be broadcast", 1, true) ~= nil
                and not okOther and string.find(tostring(errOther), "matmul: expected a Tensor as the second argument", 1, true) ~= nil,
                "174gq: bad ranks and shapes raise named matmul errors",
                tostring(errInner):sub(1, 60) .. " | " .. tostring(errZero):sub(1, 60) .. " | " .. tostring(errBatch):sub(1, 50))
            local g2bA = A:clone(); g2bA.requires_grad = true
            local g2bT = tb:clone(); g2bT.requires_grad = true
            SC.matmul(g2bA, g2bT):sum():backward()
            check(g2bA.grad ~= nil and g2bT.grad ~= nil and shapeIs(g2bA.grad, { 2, 3 }) and shapeIs(g2bT.grad, { 2, 3, 2 })
                and eq(flatOf(g2bA.grad), { 3, 3, 3, 3, 3, 3 })
                and eq(flatOf(g2bT.grad), { 5, 5, 7, 7, 9, 9, 5, 5, 7, 7, 9, 9 }),
                "174gq: matmul(2-D, 3-D) grads reduce the rank-added expand", tostring(g2bA.grad) .. "/" .. tostring(g2bT.grad))
            local vN1 = SC.matmul(T({ 2 }, { 2, 3 }), T({ 2, 1 }, { 4, 5 }))
            check(shapeIs(vN1, { 1 }) and eq(flatOf(vN1), { 23 }), "174gq: matmul(1-D, 2-D) with N=1 squeezes to {1}",
                table.concat(flatOf(vN1), ","))
            -- Task 579: as_strided negative-stride views; the negative dim-2 stride from task 134 is now reachable.
            local A2 = T({ 2, 2 }, { 1, 2, 3, 4 })
            local negB = T({ 6 }, { 1, 2, 3, 4, 5, 6 }):as_strided({ 2, 3 }, { 1, -2 }, 4)
            local negB2 = T({ 6 }, { 1, 2, 3, 4, 5, 6 }):as_strided({ 2, 3 }, { 3, -1 }, 2)
            local negA = T({ 4 }, { 1, 2, 3, 4 }):as_strided({ 2, 2 }, { -2, 1 }, 2)
            local rn1 = SC.matmul(A2, negB)
            local rn2 = SC.matmul(A2, negB2)
            local rn3 = SC.matmul(negA, A2)
            check(negB.strides[1] == 1 and negB.strides[2] == -2
                and shapeIs(rn1, { 2, 3 }) and eq(flatOf(rn1), { 17, 11, 5, 39, 25, 11 })
                and shapeIs(rn2, { 2, 3 }) and eq(flatOf(rn2), { 15, 12, 9, 33, 26, 19 }),
                "579: negative dim-2 stride B matmul matches reference",
                table.concat(flatOf(rn1), ",") .. " | " .. table.concat(flatOf(rn2), ","))
            check(negA.strides[1] == -2 and shapeIs(rn3, { 2, 2 }) and eq(flatOf(rn3), { 15, 22, 7, 10 }),
                "579: negative row-stride A matmul matches reference", table.concat(flatOf(rn3), ","))
            -- Cross the 256 KB storage chunk boundary with a negative-stride A view.
            local big = SC.zeros({ 65540 })
            big:set_({ 65537 }, 10); big:set_({ 65538 }, 20)
            big:set_({ 65539 }, 30); big:set_({ 65540 }, 40)
            local chunkA = big:as_strided({ 2, 2 }, { -2, 1 }, 65538)
            local rnChunk = SC.matmul(chunkA, A2)
            check(chunkA.strides[1] == -2 and shapeIs(rnChunk, { 2, 2 })
                and eq(flatOf(rnChunk), { 150, 220, 70, 100 }),
                "579: negative row-stride A crossing a chunk boundary matches reference",
                table.concat(flatOf(rnChunk), ","))
            local negB64 = C.fromFlat({ 6 }, { 1, 2, 3, 4, 5, 6 }, SC.Enums.DType.Float64):as_strided({ 2, 3 }, { 1, -2 }, 4)
            local A64 = C.fromFlat({ 2, 2 }, { 1, 2, 3, 4 }, SC.Enums.DType.Float64)
            local rn64 = SC.matmul(A64, negB64)
            local rnMm = SC.mm(A2, negB)
            check(shapeIs(rn64, { 2, 3 }) and eq(flatOf(rn64), { 17, 11, 5, 39, 25, 11 }, 1e-5)
                and shapeIs(rnMm, { 2, 3 }) and eq(flatOf(rnMm), { 17, 11, 5, 39, 25, 11 }),
                "579: negative dim-2 stride works for Float64 matmul and root mm",
                table.concat(flatOf(rn64), ","))
            local y64 = C.fromFlat({ 3 }, { 4, 5, 6 }, SC.Enums.DType.Float64)
            local B64 = C.fromFlat({ 3, 2 }, { 1, 2, 3, 4, 5, 6 }, SC.Enums.DType.Float64)
            local okMix1, errMix1 = pcall(function() return SC.matmul(x, y64) end)
            local okMix2, errMix2 = pcall(function() return SC.matmul(A, y64) end)
            local okMix3, errMix3 = pcall(function() return SC.matmul(x, B64) end)
            local mixWord = "matmul: mixed dtypes"
            local mixTail = "are not supported; cast one tensor first"
            check(not okMix1 and not okMix2 and not okMix3
                and string.find(tostring(errMix1), mixWord, 1, true) ~= nil and string.find(tostring(errMix1), mixTail, 1, true) ~= nil
                and string.find(tostring(errMix2), mixWord, 1, true) ~= nil
                and string.find(tostring(errMix3), mixWord, 1, true) ~= nil,
                "174gq: general-rank matmul refuses mixed dtypes by name", tostring(errMix1):sub(1, 90))
            local m2 = SC.matmul(A, B)
            check(shapeIs(m2, { 2, 2 }) and eq(flatOf(m2), { 22, 28, 49, 64 }), "174gq: matmul(2-D, 2-D) still uses the kernel path",
                table.concat(flatOf(m2), ","))
            -- 174gv: int64 matmul across every rank returns exact integer values.
            local I64 = SC.Enums.DType.Int64
            local function I(shape, vals) return C.fromFlat(shape, vals, I64) end
            local ix, iy = I({ 3 }, { 1, 2, 3 }), I({ 3 }, { 4, 5, 6 })
            local iA = I({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
            local iB = I({ 3, 2 }, { 1, 2, 3, 4, 5, 6 })
            local id = SC.matmul(ix, iy)
            local ivr = SC.matmul(ix, iB)
            local ivc = SC.matmul(iA, ix)
            local iim = SC.matmul(iA, iB)
            check(shapeIs(id, { 1 }) and eq(flatOf(id), { 32 })
                and shapeIs(ivr, { 2 }) and eq(flatOf(ivr), { 22, 28 })
                and shapeIs(ivc, { 2 }) and eq(flatOf(ivc), { 14, 32 })
                and shapeIs(iim, { 2, 2 }) and eq(flatOf(iim), { 22, 28, 49, 64 })
                and tostring(iim.dtype) == tostring(I64),
                "174gv: int64 matmul 1-D/2-D ranks give exact integer values",
                table.concat(flatOf(iim), ","))
            local it1 = I({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })
            local it2 = I({ 2, 2, 2 }, { 1, 0, 0, 1, 1, 1, 0, 1 })
            local ibm = SC.matmul(it1, it2)
            local itb = I({ 2, 3, 2 }, { 1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 0 })
            local ibc = SC.matmul(iA, itb)
            check(shapeIs(ibm, { 2, 2, 2 }) and eq(flatOf(ibm), { 1, 2, 3, 4, 5, 11, 7, 15 })
                and shapeIs(ibc, { 2, 2, 2 }) and eq(flatOf(ibc), { 4, 5, 10, 11, 5, 4, 14, 10 }),
                "174gv: int64 batched and broadcast matmul give exact integer values",
                table.concat(flatOf(ibm), ",") .. "/" .. table.concat(flatOf(ibc), ","))
            -- 174gv audit: the wide-int kernel branch honours a partial workRange.
            local Registry = require(script.Parent.Kernels.Registry)
            require(script.Parent.Kernels.LinearAlgebra)
            local mmK = Registry.Get("matmul")
            local im1 = I({ 3, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 })
            local im2 = I({ 4, 2 }, { 1, 0, 0, 1, 1, 1, 0, 1 })
            local io = I({ 3, 2 }, { 7, 7, 7, 7, 7, 7 })
            mmK:execute({
                execution = {
                    mode = SC.Enums.ExecutionMode.Eager, training = SC.Enums.TrainingMode.Train,
                    autograd = SC.Enums.AutogradMode.Disabled, device = SC.Enums.Device.CPU, dtype = I64,
                    Parallel = { Workers = 0 }, cacheMode = SC.Enums.CacheMode.None, cachePath = false,
                },
                inputs = { im1, im2 }, outputs = { io }, workRange = { 2, 5 },
            })
            check(eq(flatOf(io), { 7, 7, 12, 21, 20, 7 }),
                "174gv: int64 matmul workRange writes only its slice", table.concat(flatOf(io), ","))
            im1:destroy(); im2:destroy(); io:destroy()
        end
        checkMatmulRanks()
        local function checkInt64Ops(): ()
            local I64 = SC.Enums.DType.Int64
            local function I(shape, vals) return C.fromFlat(shape, vals, I64) end
            local function flatOf(t)
                local c = if t:is_contiguous() then t else t:contiguous()
                local raw = c:to_table()
                local out = table.create(#raw)
                for i = 1, #raw do out[i] = C.num(raw[i]) end
                return out
            end
            local function eq(got, want)
                if #got ~= #want then return false end
                for i = 1, #want do if got[i] ~= want[i] then return false end end
                return true
            end
            local a = I({ 2, 2 }, { 1, 2, 3, 4 })
            local b = I({ 2, 2 }, { 10, 20, 30, 40 })
            local add, sub, mul = a:add(b), a:sub(b), a:mul(b)
            check(tostring(add.dtype) == tostring(I64)
                and eq(flatOf(add), { 11, 22, 33, 44 })
                and eq(flatOf(sub), { -9, -18, -27, -36 })
                and eq(flatOf(mul), { 10, 40, 90, 160 }),
                "174gw: int64 add/sub/mul give exact integer values",
                table.concat(flatOf(add), ",") .. "/" .. table.concat(flatOf(sub), ",") .. "/" .. table.concat(flatOf(mul), ","))
            local neg = a:neg()
            local abs = neg:abs()
            local sadd = a:add(5)
            check(eq(flatOf(neg), { -1, -2, -3, -4 }) and eq(flatOf(abs), { 1, 2, 3, 4 })
                and eq(flatOf(sadd), { 6, 7, 8, 9 }),
                "174gw: int64 neg/abs/scalar-add give exact integer values",
                table.concat(flatOf(neg), ",") .. "/" .. table.concat(flatOf(abs), ",") .. "/" .. table.concat(flatOf(sadd), ","))
            local sum, mx, mn, pr = a:sum(), a:max(), a:min(), a:prod()
            check(eq(flatOf(sum), { 10 }) and eq(flatOf(mx), { 4 }) and eq(flatOf(mn), { 1 }) and eq(flatOf(pr), { 24 })
                and tostring(sum.dtype) == tostring(I64),
                "174gw: int64 sum/max/min/prod give exact integer values",
                table.concat(flatOf(sum), ",") .. "/" .. table.concat(flatOf(mx), ",") .. "/" .. table.concat(flatOf(mn), ",") .. "/" .. table.concat(flatOf(pr), ","))
            local at, bt = a:t(), b:t()
            local tadd = at:add(bt)
            local bc = I({ 2, 1 }, { 1, 2 }):add(I({ 1, 3 }, { 10, 20, 30 }))
            local gt = a:gt(I({ 2, 2 }, { 2, 1, 4, 3 }))
            check(eq(flatOf(tadd), { 11, 33, 22, 44 })
                and eq(flatOf(bc), { 11, 21, 31, 12, 22, 32 })
                and eq(flatOf(gt), { 0, 1, 0, 1 }),
                "174gw: int64 strided/broadcast add and comparison work",
                table.concat(flatOf(tadd), ",") .. "/" .. table.concat(flatOf(bc), ",") .. "/" .. table.concat(flatOf(gt), ","))
            local big = I({ 1 }, { 9007199254740994 })
            local okR, errR = pcall(function() return big:get({ 1 }) end)
            check(not okR and string.find(tostring(errR), "Int64 scalar read exceeds", 1, true) ~= nil,
                "174gw: int64 scalar read beyond 2^53 raises the range error", tostring(errR):sub(1, 80))
            local mb = a:clone()
            mb:map_(function(v) return v * 2 end)
            check(eq(flatOf(mb), { 2, 4, 6, 8 }) and tostring(mb.dtype) == tostring(I64),
                "174gw: int64 map_ gives exact integer values", table.concat(flatOf(mb), ","))
            local okMean, errMean = pcall(function() return a:mean() end)
            local i32 = C.fromFlat({ 2 }, { 1, 2 }, SC.Enums.DType.Int32)
            local okMean32, errMean32 = pcall(function() return i32:mean() end)
            local okDiv, errDiv = pcall(function() return a:div(b) end)
            check(not okMean and not okMean32 and not okDiv
                and string.find(tostring(errMean), "mean: dtype", 1, true) ~= nil
                and string.find(tostring(errMean), "not floating point", 1, true) ~= nil
                and string.find(tostring(errMean32), "mean: dtype", 1, true) ~= nil
                and string.find(tostring(errDiv), "div: dtype", 1, true) ~= nil
                and string.find(tostring(errDiv), "not floating point", 1, true) ~= nil,
                "174gw: integer mean and div refuse with a named floating-point error",
                tostring(errMean):sub(1, 70) .. " | " .. tostring(errDiv):sub(1, 70))
            local okExp, errExp = pcall(function() return a:exp() end)
            local okSqrt, errSqrt = pcall(function() return a:sqrt() end)
            check(not okExp and not okSqrt
                and string.find(tostring(errExp), "exp: dtype", 1, true) ~= nil
                and string.find(tostring(errSqrt), "sqrt: dtype", 1, true) ~= nil,
                "174gw: integer exp and sqrt refuse with a named floating-point error",
                tostring(errExp):sub(1, 70) .. " | " .. tostring(errSqrt):sub(1, 70))
            local f64a = C.fromFlat({ 2 }, { 1.5, 2.5 }, SC.Enums.DType.Float64)
            local f64div = f64a:div(f64a)
            local f64exp = C.fromFlat({ 1 }, { 0 }, SC.Enums.DType.Float64):exp()
            check(eq(flatOf(f64a:add(f64a)), { 3, 5 }) and eq(flatOf(f64div), { 1, 1 }) and eq(flatOf(f64exp), { 1 }),
                "174gw: f64 add/div/exp controls unchanged",
                table.concat(flatOf(f64a:add(f64a)), ",") .. "/" .. table.concat(flatOf(f64div), ","))
        end
        checkInt64Ops()
        local singM = mkF({ 2, 2 }, { 1, 2, 2, 4 }); singM.requires_grad = true
        local okSing, errSing = pcall(function() return L.slogdet(singM) end)
        check(not okSing and type(errSing) == "string" and string.find(errSing, "singular matrix", 1, true) ~= nil,
            "linalg.slogdet singular refuses autograd", tostring(errSing))
        local signM = mkF({ 2, 2 }, { 2, 0, 0, 3 }); signM.requires_grad = true
        local signT, logT = L.slogdet(signM)
        check(signT.requires_grad == false and logT.requires_grad == true,
            "linalg.slogdet sign is constant and logabsdet carries grad", "")
        local okNoGrad = pcall(function()
            return SC.with_no_grad(function() return F.fft(xr) end)
        end)
        check(okNoGrad, "with_no_grad allows fft.fft", "")
    end

    -- Task 174ek: LstmLm:generate carries hidden/cell state token by token.
    do
        local Lstm = require(script.Parent.Models.Language.LstmLm)
        local TMod = require(script.Parent.Core.Tensor.Tensor)
        local Linear3d = require(script.Parent.Modules.Linear3d)
        local I64 = SC.Enums.DType.Int64
        math.randomseed(7071)
        local model = Lstm.new(11, 8, 6, 2, 0)
        model:eval()
        local prompt = C.fromFlat({2, 3}, {2, 5, 1, 7, 1, 3}, I64)
        local B, T, V = 2, 3, 11
        local function manual(maxNew)
            local states = {}
            for i, layer in ipairs(model._lstms) do
                states[i] = {h = TMod.new({B, layer.hidden_size}), c = TMod.new({B, layer.hidden_size})}
            end
            local rows: {{number}} = {}
            for b = 1, B do rows[b] = {}; for t = 1, T do rows[b][t] = prompt:get({b, t}) end end
            local function step(tok)
                local x = model.drop:forward(model.wte:forward(tok))
                for i, layer in ipairs(model._lstms) do
                    local o = layer:forward(x, states[i])
                    states[i] = {h = o.h, c = o.c}
                    x = model.drop:forward(o.output)
                end
                return Linear3d.Apply(model.lm_head, x)
            end
            local last
            for t = 1, T do last = step(prompt:narrow(2, t, 1)) end
            local logits: {{number}} = {}
            for b = 1, B do logits[b] = {}; for v = 1, V do logits[b][v] = last:get({b, 1, v}) end end
            for n = 1, maxNew do
                local tok = TMod.new({B, 1}, {dtype = prompt.dtype})
                for b = 1, B do
                    local best, bi = -math.huge, 1
                    for v = 1, V do local z = last:get({b, 1, v}); if z > best then best = z; bi = v end end
                    tok:set_({b, 1}, bi)
                    rows[b][T + n] = bi
                end
                if n < maxNew then last = step(tok) end
            end
            return rows, logits
        end
        local ref, refLogits = manual(5)
        local gen = model:generate(prompt, 5, {topK = 1})
        local sameShape = gen.shape[1] == B and gen.shape[2] == T + 5
        local diffs = 0
        for b = 1, B do for t = 1, T + 5 do if gen:get({b, t}) ~= ref[b][t] then diffs += 1 end end end
        check(sameShape and diffs == 0, "174ek: LstmLm greedy generate matches manual carried-state step loop", tostring(diffs))
        local fwd = model:forward(prompt).logits
        local maxd = 0
        for b = 1, B do for v = 1, V do
            local d = math.abs(fwd:get({b, T, v}) - refLogits[b][v])
            if d > maxd then maxd = d end
        end end
        check(maxd < 1e-6, "174ek: token-by-token prompt logits match forward logits", string.format("%.3e", maxd))
        local a = model:generate(prompt, 4, {topK = 3, temperature = 0.8, rng = sequenceRng(0.42, 0.37)})
        local b2 = model:generate(prompt, 4, {topK = 3, temperature = 0.8, rng = sequenceRng(0.42, 0.37)})
        local eq = true
        for row = 1, B do for t = 1, T + 4 do if a:get({row, t}) ~= b2:get({row, t}) then eq = false end end end
        check(eq, "174ek: LstmLm generate is deterministic for an injected rng", "")
        local g = model:greedyTokens(prompt, 3)
        local gok = true
        for row = 1, B do for t = 1, T + 3 do if g:get({row, t}) ~= gen:get({row, t}) then gok = false end end end
        check(gok, "174ek: LstmLm greedyTokens equals generate(topK=1)", "")
        local okU, errU = pcall(function() return model:generate(prompt, 1, {topk = 2}) end)
        check(not okU and string.find(tostring(errU), "unknown option 'topk'", 1, true) ~= nil,
            "174ek: LstmLm generate rejects unknown option", tostring(errU):sub(1, 80))
        local okK = pcall(function() return model:generate(prompt, 1, {topK = 0}) end)
        local okT = pcall(function() return model:generate(prompt, 1, {temperature = 0}) end)
        local okD = pcall(function() return model:generate(C.fromFlat({2}, {1, 2}, I64), 1, {topK = 2}) end)
        local okN = pcall(function() return model:generate(prompt, 1.5) end)
        local okS = pcall(function() return model:generate(prompt, 1, {stopId = 0}) end)
        check(not okK and not okT and not okD and not okN and not okS,
            "174ek: LstmLm generate rejects bad topK/temperature/prompt/maxNew/stopId", "")
        local okP0 = pcall(function() return model:generate(prompt, 1, {topK = 2, topP = 0}) end)
        local okP1 = pcall(function() return model:generate(prompt, 1, {topK = 2, topP = 1.5}) end)
        check(not okP0 and not okP1, "174ek: LstmLm generate rejects topP outside (0, 1]", "")
        local gtp = model:generate(prompt, 5, {topK = 5, topP = 1e-12})
        local tpEq = true
        for row = 1, B do for t = 1, T + 5 do if gtp:get({row, t}) ~= gen:get({row, t}) then tpEq = false end end end
        check(tpEq, "174ek: LstmLm topP near zero keeps the single top token (greedy match)", "")
        local onePrompt = prompt:narrow(1, 1, 1)
        local oneGen = model:generate(onePrompt, 5, {topK = 1})
        local stopTok = oneGen:get({1, T + 1})
        local stopped, lens = model:generate(onePrompt, 5, {topK = 1, stopId = stopTok})
        check(stopped.shape[2] == T + 1 and lens[1] == T + 1 and stopped:get({1, T + 1}) == stopTok
            and stopped:get({1, T}) == onePrompt:get({1, T}),
            "174ek: LstmLm stopId stops on the first stop token and returns its length", tostring(lens[1]))
        local stop = model:generate(prompt, 0, {stopId = 1})
        check(stop.shape[1] == B and stop.shape[2] == T and stop:get({1, 1}) == 2,
            "174ek: maxNew=0 with stopId returns the prompt", "")
        local gen0 = model:generate(prompt, 0)
        local eq0 = true
        for row = 1, B do for t = 1, T do if gen0:get({row, t}) ~= prompt:get({row, t}) then eq0 = false end end end
        check(gen0.shape[2] == T and eq0, "174ek: maxNew=0 output copies prompt tokens", "")
    end

    -- Task 686: 1-D and numel-1 tensors share a frozen unit-stride table; other shapes and views do not.
    do
        local a1 = SC.zeros({ 32 })
        local b1 = SC.zeros({ 32 })
        a1:set_({ 7 }, 3.5)
        local okMut = pcall(function() a1.strides[1] = 9 end)
        check(#a1.strides == 1 and a1.strides[1] == 1 and a1.shape[1] == 32
            and a1:get({ 7 }) == 3.5 and b1:get({ 7 }) == 0
            and not okMut and a1.strides[1] == 1 and b1.strides[1] == 1,
            "686: 1-D strides are the shared frozen {1} and tensors stay independent",
            tostring(okMut) .. " | " .. table.concat(a1.strides, ","))
        local m1 = SC.zeros({ 1, 1 })
        local okTr = pcall(function() m1:transpose_(1, 2) end)
        m1:set_({ 1, 1 }, 2.25)
        check(okTr and #m1.strides == 2 and m1.strides[1] == 1 and m1.strides[2] == 1
            and m1.shape[1] == 1 and m1.shape[2] == 1 and m1:get({ 1, 1 }) == 2.25,
            "686: numel-1 {1,1} shares unit strides and transpose_ succeeds",
            tostring(okTr) .. " | " .. table.concat(m1.strides, ","))
        local base = C.fromFlat({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }, SC.Enums.DType.Float32)
        local vt = base:transpose(1, 2)
        local sv = base:as_strided({ 2, 2 }, { 3, 1 }, 0)
        vt:set_({ 1, 2 }, 4.5)
        check(base.strides[1] == 3 and base.strides[2] == 1
            and vt.strides[1] == 1 and vt.strides[2] == 3 and vt.shape[1] == 3
            and sv.strides[1] == 3 and sv.strides[2] == 1 and base:get({ 2, 1 }) == 4.5,
            "686: transpose and as_strided views keep their own strides and write through",
            table.concat(vt.strides, ",") .. " | " .. table.concat(sv.strides, ","))
        local d1 = SC.zeros({ 4 })
        local sharedBefore = d1.strides[1]
        d1:destroy()
        local d2 = SC.zeros({ 4 })
        check(sharedBefore == 1 and #d1.strides == 0 and d1.ndim == 0
            and #d2.strides == 1 and d2.strides[1] == 1 and d2:get({ 1 }) == 0,
            "686: destroying a shared-unit-stride tensor does not clear the shared table",
            tostring(#d1.strides) .. " | " .. tostring(#d2.strides))
        local e1 = SC.zeros({ 2, 2 })
        check(e1.strides[1] == 2 and e1.strides[2] == 1,
            "686: 2-D contiguous strides stay derived", table.concat(e1.strides, ","))
    end

    return count
end

return M
