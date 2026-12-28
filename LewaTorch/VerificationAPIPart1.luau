--!optimize 2
-- VerificationAPIPart1  split from VerificationAPI (task 196a); pins and order unchanged.
local TypesMod = require(script.Parent.Types)
local M = {}
M.SOURCE_BUDGET = 190000

function M.Run(kit: { [string]: TypesMod.RuntimeValue }, ctx: { [string]: TypesMod.RuntimeValue }): number
    require(script.Parent.VerificationMeta).checkBudget("VerificationAPIPart1", #script.Source, M.SOURCE_BUDGET)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function check(cond: boolean, label: string, detail: string?): ()
        count += 1
        expect(cond, label, detail or "")
    end
    local SC, Tensor, Types, C, flat, mk, allClose, approx = ctx.SC, ctx.Tensor, ctx.Types, ctx.C, ctx.flat, ctx.mk, ctx.allClose, ctx.approx
    -- 1. Namespace and root wiring ---------------------------------------
    check(type(SC.special) == "table" and type(SC.fft) == "table" and type(SC.linalg) == "table"
        and type(SC.signal) == "table" and type(SC.random) == "table",
        "PyTorch namespaces are attached to LewaTorch", "")
    check(type(SC.save) == "function" and type(SC.load) == "function", "save/load are attached at root", "")
    check(type(SC.linalg.inverse) == "function" and type(SC.special.erf) == "function"
        and type(SC.fft.fft) == "function" and type(SC.signal.hann_window) == "function"
        and type(SC.random.randperm) == "function", "namespace members exist", "")
    check(type(SC.zeros_like) == "function" and type(SC.ones_like) == "function"
        and type(SC.full_like) == "function" and type(SC.as_tensor) == "function"
        and type(SC.logspace) == "function" and type(SC.range) == "function",
        "root creation helpers exist", "")
    check(type(SC.acos) == "function" and type(SC.maximum) == "function"
        and type(SC.bitwise_and) == "function" and type(SC.where) == "function"
        and type(SC.amax) == "function" and type(SC.count_nonzero) == "function"
        and type(SC.roll) == "function" and type(SC.movedim) == "function",
        "root math/reduction/shape helpers exist", "")
    check(type(SC.NN.init) == "table" and type(SC.NN.init.xavier_uniform_) == "function",
        "NN.init namespace exists", "")
    check(type(SC.NN.Optimizers.RMSprop) == "function" and type(SC.NN.Optimizers.LBFGS) == "function"
        and type(SC.NN.Optimizers.MultiStepLR) == "function"
        and type(SC.NN.Optimizers.lr_scheduler) == "table",
        "extra optimizers and schedulers are merged into NN.Optimizers", "")
    check(type(SC.Modules.Conv1d) == "table" and type(SC.Modules.BatchNorm2d) == "table"
        and type(SC.Modules.RNN) == "table" and type(SC.Modules.ModuleList) == "table",
        "extra modules are merged into LewaTorch.Modules", "")
    check(type(SC.Data.random_split) == "function" and type(SC.Data.ConcatDataset) == "table"
        and type(SC.Data.RandomSampler) == "table" and type(SC.Data.default_collate) == "function",
        "extra data helpers are merged into LewaTorch.Data", "")

    -- 2. Creation, math, reductions, shape --------------------------------
    do
        local a = mk({ 2, 2 }, { 1, 2, 3, 4 })
        check(allClose(SC.zeros_like(a), { 0, 0, 0, 0 }), "zeros_like", "")
        check(allClose(SC.ones_like(a), { 1, 1, 1, 1 }), "ones_like", "")
        check(allClose(SC.full_like(a, 7), { 7, 7, 7, 7 }), "full_like", "")
        check(allClose(SC.logspace(1, 2, 3), { 10, 31.6227766, 100 }, 1e-4), "logspace", "")
        check(allClose(SC.range(0, 1, 0.5), { 0, 0.5 }), "range", "")
        local asc = SC.as_tensor({ 1, 2, 3 })
        check(asc.numel == 3 and asc.ndim == 1, "as_tensor table", "")
        check(SC.scalar_tensor(5):item() == 5, "scalar_tensor", "")
        check(approx(SC.acos(SC.tensor(0)):item(), math.pi / 2), "root acos", "")
        check(approx(SC.atan2(SC.tensor(1), SC.tensor(1)):item(), math.pi / 4), "root atan2", "")
        check(allClose(SC.clamp(SC.tensor({ -2, 0.5, 5 }), -1, 2), { -1, 0.5, 2 }), "root clamp", "")
        check(allClose(SC.maximum(SC.tensor({ 1, 5 }), SC.tensor({ 3, 2 })), { 3, 5 }), "maximum", "")
        check(allClose(SC.minimum(SC.tensor({ 1, 5 }), SC.tensor({ 3, 2 })), { 1, 2 }), "minimum", "")
        check(allClose(SC.logaddexp(SC.tensor({ 0 }), SC.tensor({ 0 })), { math.log(2) }), "logaddexp", "")
        check(allClose(SC.bitwise_and(SC.tensor({ 6 }), SC.tensor({ 3 })), { 2 }), "bitwise_and", "")
        check(allClose(SC.bitwise_or(SC.tensor({ 4 }), SC.tensor({ 1 })), { 5 }), "bitwise_or", "")
        check(allClose(SC.bitwise_xor(SC.tensor({ 6 }), SC.tensor({ 3 })), { 5 }), "bitwise_xor", "")
        check(SC.equal(SC.tensor({ 1, 2 }), SC.tensor({ 1, 2 })) == true, "equal true", "")
        check(SC.equal(SC.tensor({ 1, 2 }), SC.tensor({ 1, 3 })) == false, "equal false", "")
        check(SC.allclose(SC.tensor({ 1, 2 }), SC.tensor({ 1.0000001, 1.9999999 })) == true, "allclose true", "")
        local w = SC.where(SC.tensor({ 1, 0, 1 }), SC.tensor({ 10, 20, 30 }), SC.tensor({ -1, -2, -3 }))
        check(allClose(w, { 10, -2, 30 }), "where(cond, input, other)", "")
        local n2 = SC.nan_to_num(SC.tensor({ 0 / 0, math.huge, -math.huge }))
        check(allClose(n2, { 0, 3.4028234663852886e38, -3.4028234663852886e38 }, 1e-6), "nan_to_num", "")

        local r = mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
        check(approx(SC.sum(r):item(), 21), "sum", "")
        check(approx(SC.mean(r):item(), 3.5), "mean", "")
        check(approx(SC.prod(mk({ 2 }, { 2, 5 })):item(), 10), "prod", "")
        check(SC.argmax(r, 1, false):get({ 2 }) ~= nil, "argmax shape", "")
        check(SC.count_nonzero(SC.tensor({ 0, 1, 0, 2 })):item() == 2, "count_nonzero", "")
        local q = SC.quantile(SC.tensor({ 1, 2, 3, 4 }), 0.5)
        check(approx(q:item(), 2.5), "quantile median", "")
        local rr = mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 })
        check(SC.roll(rr, 1, 2):get({ 1, 1 }) == 3 and SC.roll(rr, 1, 2):get({ 1, 2 }) == 1, "roll", "")
        check(allClose(SC.rot90(mk({ 2, 2 }, { 1, 2, 3, 4 })), { 2, 4, 1, 3 }), "rot90", "")
        check(allClose(SC.diag(SC.tensor({ 1, 2 })), { 1, 0, 0, 2 }), "diag 1D", "")
        check(allClose(SC.diag_embed(SC.tensor({ 1, 2 })), { 1, 0, 0, 2 }), "diag_embed", "")
        local tile = SC.tile(mk({ 1, 2 }, { 1, 2 }), { 2, 1 })
        check(tile.shape[1] == 2 and tile.shape[2] == 2 and allClose(tile, { 1, 2, 1, 2 }), "tile", "")
        local vv = SC.vstack({SC.tensor({ 1, 2 }), SC.tensor({ 3, 4 })})
        check(vv.shape[1] == 2 and vv.shape[2] == 2, "vstack", "")
        local hh = SC.hstack({SC.tensor({ 1, 2 }), SC.tensor({ 3 })})
        check(allClose(hh, { 1, 2, 3 }), "hstack 1D", "")
        local mv = SC.movedim(mk({ 2, 3, 4 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }), 3, 1)
        check(mv.shape[1] == 4 and mv.shape[2] == 2 and mv.shape[3] == 3, "movedim shape", "")
        local bt = SC.broadcast_to(SC.tensor({ 1, 2 }), { 2, 2 })
        check(bt.shape[1] == 2 and allClose(bt, { 1, 2, 1, 2 }), "broadcast_to", "")
        local parts = SC.tensor_split(SC.tensor({ 1, 2, 3, 4, 5 }), 2)
        check(#parts == 2 and parts[1].numel == 2 and parts[2].numel == 3, "tensor_split", "")
        local ub = SC.unbind(mk({ 2, 2 }, { 1, 2, 3, 4 }), 1)
        check(#ub == 2 and allClose(ub[2], { 3, 4 }), "unbind", "")
        check(SC.numel(r) == 6 and SC.is_floating_point(r) == true and SC.is_signed(r) == true, "tensor property helpers", "")
        local dt = SC.result_type(r, SC.as_tensor({ 1 }, "float64"))
        check(dt == Types.Enums.DType.Float64, "result_type promotes to Float64", "")
        check(SC.can_cast("int32", "float32") == true and SC.can_cast("float32", "int32") == false, "can_cast", "")
        check(SC.promote_types("int32", "float64") == Types.Enums.DType.Float64, "promote_types", "")
        check(SC.finfo("float32").bits == 32 and SC.finfo("float32").max > 1e38, "finfo", "")
        check(SC.iinfo("int8").min == -128 and SC.iinfo("int8").max == 127, "iinfo", "")
        SC.manual_seed(123); local s1 = SC.initial_seed(); SC.manual_seed(456)
        check(s1 == 123 and SC.initial_seed() == 456, "manual_seed / initial_seed", "")
    end

    -- 3. save / load --------------------------------------------------------
    do
        local t = mk({ 2, 2 }, { 1.5, -2, 3, 4 })
        local obj = { name = "x", count = 3, flag = true, tensor = t, list = { 1, 2, 3 } }
        local buf = SC.save(obj)
        local got = SC.load(buf)
        check(got.name == "x" and got.count == 3 and got.flag == true and #got.list == 3, "save/load table metadata", "")
        check(SC.equal(got.tensor, t) == true, "save/load tensor roundtrip", "")
        SC.save(obj, "unit_test_path")
        local got2 = SC.load("unit_test_path")
        check(got2.name == "x" and SC.equal(got2.tensor, t) == true, "save/load by path", "")
    end

    -- 4. special ------------------------------------------------------------
    do
        local S = SC.special
        check(approx(S.erf(SC.tensor(0)):item(), 0), "special.erf(0)", "")
        check(approx(S.erfc(SC.tensor(0)):item(), 1), "special.erfc(0)", "")
        check(approx(S.lgamma(SC.tensor(5)):item(), math.log(24), 1e-4), "special.lgamma(5)", "")
        local gamma = 0.5772156649015329
        check(approx(S.digamma(SC.tensor(1)):item(), -gamma, 1e-3), "special.digamma(1)", "")
        check(approx(S.polygamma(1, SC.tensor(1)):item(), math.pi * math.pi / 6, 1e-2), "special.polygamma(1,1)", "")
        check(approx(S.i0(SC.tensor(0)):item(), 1), "special.i0(0)", "")
        check(approx(S.sinc(SC.tensor(0)):item(), 1), "special.sinc(0)", "")
        check(approx(S.logit(SC.tensor(0.5)):item(), 0), "special.logit(0.5)", "")
        check(approx(S.expit(SC.tensor(0)):item(), 0.5), "special.expit(0)", "")
        check(approx(S.xlogy(SC.tensor(0), SC.tensor(0)):item(), 0), "special.xlogy(0,0)", "")
        check(approx(S.entr(SC.tensor(0)):item(), 0), "special.entr(0)", "")
        check(approx(S.ndtr(SC.tensor(0)):item(), 0.5, 1e-5), "special.ndtr(0)", "")
        check(approx(S.ndtri(SC.tensor(0.5)):item(), 0, 1e-3), "special.ndtri(0.5)", "")
        check(approx(SC.erf(SC.tensor(1)):item(), S.erf(SC.tensor(1)):item()), "root erf alias", "")
    end

    -- 5. fft and signal -----------------------------------------------------
    do
        local F = SC.fft
        local sp = F.fft(SC.tensor({ 1, 0, 0, 0 }))
        check(allClose(sp.real, { 1, 1, 1, 1 }) and allClose(sp.imag, { 0, 0, 0, 0 }), "fft impulse", "")
        local back = F.ifft(sp)
        check(allClose(back.real, { 1, 0, 0, 0 }, 1e-4) and allClose(back.imag, { 0, 0, 0, 0 }, 1e-4), "ifft roundtrip", "")
        local rf = F.rfft(SC.tensor({ 1, 2, 3, 4 }))
        check(rf.real.numel == 3 and rf.imag.numel == 3, "rfft half spectrum", "")
        check(F.fft2(SC.randn({ 4, 4 })).real.shape[1] == 4, "fft2 shape", "")
        local fshift = F.fftshift(SC.tensor({ 1, 2, 3, 4 }))
        check(allClose(fshift, { 3, 4, 1, 2 }), "fftshift", "")
        check(F.fftfreq(4).numel == 4 and F.rfftfreq(4).numel == 3, "fftfreq lengths", "")

        local win = SC.signal.hann_window(5, false)
        check(win.numel == 5 and approx(win:get({ 1 }), 0) and approx(win:get({ 3 }), 1, 1e-4), "hann_window", "")
        local hamming = SC.signal.hamming_window(5)
        check(approx(hamming:get({ 1 }), 0.08, 1e-4), "hamming_window", "")
        local sig = SC.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 })
        local spec = SC.signal.stft(sig, 4, 2, 4, nil, false)
        check(spec.real.shape[1] == 3 and spec.real.shape[2] == 3, "stft shape", "")
        local rec = SC.signal.istft(spec, 4, 2, 4, nil, false, 8)
        check(allClose(rec, { 1, 2, 3, 4, 5, 6, 7, 8 }, 2e-3), "stft/istft roundtrip", "")
    end

    -- 6. linalg -------------------------------------------------------------
    do
        local L = SC.linalg
        local A = mk({ 2, 2 }, { 4, 7, 2, 6 })
        check(approx(L.det(A):item(), 10, 1e-4), "linalg.det", "")
        local sign, logabs = L.slogdet(A)
        check(approx(sign:item(), 1) and approx(logabs:item(), math.log(10), 1e-4), "linalg.slogdet", "")
        local inv = L.inverse(A)
        check(allClose(A:matmul(inv), { 1, 0, 0, 1 }, 1e-4), "linalg.inverse", "")
        local Bv = mk({ 2 }, { 1, 2 })
        local x = L.solve(A, Bv)
        check(allClose(x, { -0.8, 0.6 }, 1e-4), "linalg.solve vector", "")
        local Bm = mk({ 2, 2 }, { 1, 0, 0, 1 })
        local Xm = L.solve(A, Bm)
        check(allClose(Xm, flat(inv), 1e-4), "linalg.solve matrix", "")

        local SPD = mk({ 2, 2 }, { 4, 1, 1, 3 })
        local Lc = L.cholesky(SPD)
        check(allClose(Lc:matmul(Lc:t()), flat(SPD), 1e-4), "linalg.cholesky", "")
        check(allClose(L.cholesky_inverse(Lc), flat(L.inverse(SPD)), 1e-4), "linalg.cholesky_inverse", "")
        check(allClose(L.cholesky_solve(Bv, Lc), flat(L.solve(SPD, Bv)), 1e-4), "linalg.cholesky_solve", "")

        local P, Lm, U = L.lu(A)
        check(allClose(P:matmul(Lm):matmul(U), flat(A), 1e-4), "linalg.lu P@L@U == A", "")
        local luF, piv = L.lu_factor(A)
        check(allClose(L.lu_solve(Bv, luF, piv), flat(L.solve(A, Bv)), 1e-4), "linalg.lu_factor/lu_solve", "")
        local Pu, Lu, Uu = L.lu_unpack(luF, piv)
        check(allClose(Pu:matmul(Lu):matmul(Uu), flat(A), 1e-4), "linalg.lu_unpack", "")

        local Q, R = L.qr(A)
        check(allClose(Q:matmul(R), flat(A), 1e-4), "linalg.qr reconstruction", "")
        check(allClose(Q:t():matmul(Q), { 1, 0, 0, 1 }, 1e-4), "linalg.qr orthonormal", "")

        local S = mk({ 2, 2 }, { 3, 0, 0, 2 })
        local Uq, Sq, Vh = L.svd(S)
        check(allClose(Uq:matmul(L.diag(Sq)):matmul(Vh), flat(S), 1e-4), "linalg.svd reconstruction", "")
        check(allClose(Sq, { 3, 2 }), "linalg.svd values sorted", "")
        check(allClose(L.svdvals(S), { 3, 2 }), "linalg.svdvals", "")
        local Pinv = L.pinverse(A)
        check(allClose(A:matmul(Pinv):matmul(A), flat(A), 1e-3), "linalg.pinverse A pinv A == A", "")
        local Xls, res, rank, sv = L.lstsq(mk({ 2, 2 }, { 2, 0, 0, 2 }), mk({ 2 }, { 2, 4 }))
        check(allClose(Xls, { 1, 2 }, 1e-3) and rank == 2 and res:item() < 1e-4 and sv.numel == 2, "linalg.lstsq", "")
        check(L.matrix_rank(mk({ 2, 2 }, { 1, 2, 2, 4 })) == 1 and L.matrix_rank(A) == 2, "linalg.matrix_rank", "")

        check(allClose(L.matrix_power(A, 2), flat(A:matmul(A)), 1e-4), "linalg.matrix_power", "")
        local P0 = mk({ 2, 2 }, { 0, -1, 1, 0 })
        local E = L.matrix_exp(P0)
        local c, s = math.cos(1), math.sin(1)
        check(allClose(E, { c, -s, s, c }, 1e-3), "linalg.matrix_exp rotation", "")
        check(approx(L.cond(S):item(), 1.5, 1e-3), "linalg.cond 2-norm", "")

        local Eg = mk({ 2, 2 }, { 2, 1, 1, 2 })
        local ev, V = L.eigh(Eg)
        check(allClose(ev, { 1, 3 }, 1e-4), "linalg.eigh values", "")
        check(allClose(Eg:matmul(V), flat(V:matmul(L.diag(ev))), 1e-4), "linalg.eigh vectors", "")
        check(allClose(L.eigvalsh(Eg), { 1, 3 }, 1e-4), "linalg.eigvalsh", "")
        local ge, gv = L.eig(Eg)
        check(allClose(ge, { 1, 3 }, 1e-3), "linalg.eig values", "")
        local ge2 = L.eig(mk({ 2, 2 }, { 2, 1, 0, 3 }))
        check(allClose(ge2, { 2, 3 }, 1e-2), "linalg.eig triangular", "")
        local ts, tb = L.triangular_solve(mk({ 2 }, { 3, 5 }), mk({ 2, 2 }, { 2, 1, 0, 2 }), true, false, false)
        check(allClose(ts, { 0.25, 2.5 }, 1e-4) and tb.shape[1] == 2, "linalg.triangular_solve", "")
        local td = L.tensordot(mk({ 2, 2 }, { 1, 2, 3, 4 }), mk({ 2, 2 }, { 1, 0, 0, 1 }), 2)
        check(allClose(td, { 1, 2, 3, 4 }), "linalg.tensordot", "")
        check(approx(L.inner(SC.tensor({ 1, 2, 3 }), SC.tensor({ 4, 5, 6 })):item(), 32), "linalg.inner", "")
        local G = L.ger(SC.tensor({ 1, 2 }), SC.tensor({ 3, 4 }))
        check(allClose(G, { 3, 4, 6, 8 }), "linalg.ger", "")
        check(allClose(L.addr(mk({ 2, 2 }, { 1, 1, 1, 1 }), SC.tensor({ 1, 2 }), SC.tensor({ 1, 1 })), { 2, 2, 3, 3 }), "linalg.addr", "")
        check(allClose(L.vander(SC.tensor({ 2, 3 }), 3), { 4, 2, 1, 9, 3, 1 }), "linalg.vander", "")
        check(approx(L.vector_norm(SC.tensor({ 3, 4 }), 2):item(), 5), "linalg.vector_norm", "")
        check(approx(L.matrix_norm(mk({ 2, 2 }, { 1, 0, 0, 2 }), "fro"):item(), math.sqrt(5), 1e-4), "linalg.matrix_norm fro", "")
        local cov = L.cov(mk({ 2, 3 }, { 1, 2, 3, 2, 4, 6 }))
        check(cov.shape[1] == 2 and approx(cov:get({ 1, 1 }), 1, 1e-4) and approx(cov:get({ 1, 2 }), 2, 1e-4), "linalg.cov", "")
        local corr = L.corrcoef(mk({ 2, 3 }, { 1, 2, 3, 2, 4, 6 }))
        check(approx(corr:get({ 1, 2 }), 1, 1e-4), "linalg.corrcoef", "")
    end

    -- 7. random --------------------------------------------------------------
    do
        local R = SC.random
        R.manual_seed(7)
        local perm = R.randperm(6)
        local sv = flat(perm); table.sort(sv)
        local okPerm = #sv == 6
        for i = 1, 6 do if sv[i] ~= i then okPerm = false end end
        check(okPerm, "random.randperm is a permutation", "")
        local b = R.bernoulli(SC.tensor({ 0.5, 0.5, 0.5, 0.5, 0.5 }))
        local bv = flat(b)
        local okB = true
        for i = 1, #bv do if bv[i] ~= 0 and bv[i] ~= 1 then okB = false end end
        check(okB and #bv == 5, "random.bernoulli values are 0/1", "")
        local b2 = R.bernoulli(1.0, { 4 })
        check(allClose(b2, { 1, 1, 1, 1 }), "random.bernoulli p=1", "")
        local mn = R.multinomial(SC.tensor({ 1, 1, 1 }), 5, true)
        check(mn.numel == 5 and mn.dtype == Types.Enums.DType.Int64, "random.multinomial", "")
        local rp = R.randint(0, 10, { 20 })
        local rv = flat(rp)
        local okInt = true
        for i = 1, #rv do if rv[i] < 0 or rv[i] >= 10 or rv[i] ~= math.floor(rv[i]) then okInt = false end end
        check(okInt, "random.randint range", "")
        check(rp.dtype == Types.Enums.DType.Int64 and rp.numel == 20,
            "random.randint default dtype is Int64", tostring(rp.dtype))
        R.manual_seed(565)
        local r565a = R.randint(-3, 7, { 512 })
        R.manual_seed(565)
        local r565b = R.randint(-3, 7, { 512 })
        local ok565 = r565a.numel == 512 and r565a.dtype == Types.Enums.DType.Int64 and r565b.numel == 512
        if ok565 then
            for i = 1, 512 do
                local v = r565a:get({ i })
                if v ~= math.floor(v) or v < -3 or v >= 7 or v ~= r565b:get({ i }) then ok565 = false end
            end
        end
        check(ok565, "random.randint block writer range and manual_seed reproducibility", "")
        local f565 = R.randint(-3, 4, { 256 }, { dtype = Types.Enums.DType.Float32 })
        local f565t = flat(f565)
        local okF565 = f565.dtype == Types.Enums.DType.Float32 and f565.numel == 256
        if okF565 then
            for i = 1, 256 do
                local v = f565t[i]
                if v ~= math.floor(v) or v < -3 or v >= 4 then okF565 = false end
            end
        end
        check(okF565, "random.randint Float32 option", "")
        local likeIn565 = Tensor.new({ 64 }, { dtype = Types.Enums.DType.Int64 })
        local rl565 = R.randint_like(likeIn565, 5, 12)
        local rl565t = flat(rl565)
        local okL565 = rl565.dtype == Types.Enums.DType.Int64 and rl565.numel == 64
        if okL565 then
            for i = 1, 64 do
                local v = rl565t[i]
                if v ~= math.floor(v) or v < 5 or v >= 12 then okL565 = false end
            end
        end
        check(okL565, "random.randint_like preserves Int64 dtype and range", "")
        local big565 = R.randint(0, 10, { 20000 })
        local big565t = flat(big565)
        local okBig565 = big565.numel == 20000 and big565.dtype == Types.Enums.DType.Int64
        if okBig565 then
            for i = 1, 20000 do
                local v = big565t[i]
                if v ~= math.floor(v) or v < 0 or v >= 10 then okBig565 = false; break end
            end
        end
        check(okBig565, "random.randint 20000-element multi-block Int64 range", "")
        local d64 = R.randint(-3, 4, { 2048 }, { dtype = Types.Enums.DType.Float64 })
        local d32 = R.randint(0, 5, { 2048 }, { dtype = Types.Enums.DType.Int32 })
        local d64t, d32t = flat(d64), flat(d32)
        local okFallback = d64.numel == 2048 and d64.dtype == Types.Enums.DType.Float64
            and d32.numel == 2048 and d32.dtype == Types.Enums.DType.Int32
        if okFallback then
            for i = 1, 2048 do
                local v64, v32 = d64t[i], d32t[i]
                if v64 ~= math.floor(v64) or v64 < -3 or v64 >= 4
                    or v32 ~= math.floor(v32) or v32 < 0 or v32 >= 5 then okFallback = false; break end
            end
        end
        check(okFallback, "random.randint Float64 direct and Int32 Codec fallback", "")
        local likeDef565 = R.randint_like(likeIn565)
        local likeDefT = flat(likeDef565)
        local okDef565 = likeDef565.numel == 64 and likeDef565.dtype == Types.Enums.DType.Int64
        if okDef565 then
            for i = 1, 64 do
                local v = likeDefT[i]
                if v ~= 0 and v ~= 1 then okDef565 = false; break end
            end
        end
        check(okDef565, "random.randint_like default [0,1) Int64", "")
        local okFracR, errFracR = pcall(function() R.randint(0.5, 2.5, { 4 }) end)
        local okFracRoot, errFracRoot = pcall(function() SC.randint(0.5, 2.5, { 4 }) end)
        local okEmptyR, errEmptyR = pcall(function() R.randint(3, 3, { 4 }) end)
        check(not okFracR and string.find(tostring(errFracR), "integer bounds", 1, true) ~= nil
            and not okFracRoot and string.find(tostring(errFracRoot), "integer bounds", 1, true) ~= nil
            and not okEmptyR and string.find(tostring(errEmptyR), "numeric bounds", 1, true) ~= nil,
            "randint refuses non-integer bounds and empty ranges by name", "")
        local un = R.uniform(2, 3, { 10 })
        local uv = flat(un)
        local okU = true
        for i = 1, #uv do if uv[i] < 2 or uv[i] >= 3 then okU = false end end
        check(okU, "random.uniform range", "")
        local nm = R.normal(0, 1, { 6 })
        check(nm.numel == 6, "random.normal shape", "")
        local ex = R.exponential(2, { 5 })
        local ev = flat(ex)
        local okE = true
        for i = 1, #ev do if ev[i] < 0 then okE = false end end
        check(okE, "random.exponential non-negative", "")
        local rnd = R.random_(SC.tensor({ 1, 2, 3 }), 0, 5)
        check(rnd.numel == 3, "random.random_", "")
    end

    -- 8. nn.init ------------------------------------------------------------
    do
        local I = SC.NN.init
        check(approx(I.calculate_gain("relu"), math.sqrt(2), 1e-6)
            and approx(I.calculate_gain("tanh"), 5 / 3, 1e-6), "init.calculate_gain", "")
        local t = SC.zeros({ 3, 4 })
        local ret = I.uniform_(t, -2, 2)
        check(ret == t and t.shape[1] == 3, "init.uniform_ returns same tensor", "")
        local tv = flat(t); local okRange = true
        for i = 1, #tv do if tv[i] < -2 or tv[i] > 2 then okRange = false end end
        check(okRange, "init.uniform_ bounds", "")
        local onesVals = flat(I.ones_(SC.zeros({ 4 })))
        check(onesVals[1] == 1, "init.ones_", "")
        local zerosVals = flat(I.zeros_(SC.ones({ 4 })))
        check(zerosVals[1] == 0, "init.zeros_", "")
        local constVals = flat(I.constant_(SC.zeros({ 3 }), 7))
        check(constVals[2] == 7, "init.constant_", "")
        check(allClose(I.eye_(SC.zeros({ 3, 3 })), { 1, 0, 0, 0, 1, 0, 0, 0, 1 }), "init.eye_", "")
        local normalVals = flat(I.normal_(SC.zeros({ 5 }), 0, 1))
        check(normalVals[1] ~= nil, "init.normal_", "")
        local orth = SC.zeros({ 4, 3 })
        I.orthogonal_(orth)
        check(allClose(orth:t():matmul(orth), { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, 1e-3), "init.orthogonal_ columns", "")
        local sp = SC.ones({ 10, 10 })
        I.sparse_(sp, 0.5, 0.01, 0)
        local zeros = 0
        for _, v in ipairs(flat(sp)) do if v == 0 then zeros += 1 end end
        check(zeros == 50, "init.sparse_ zero fraction", tostring(zeros))
        local tn = SC.zeros({ 20 })
        I.trunc_normal_(tn, 0, 1, -0.5, 0.5)
        local tnv = flat(tn); local okT = true
        for i = 1, #tnv do if tnv[i] < -0.5 - 1e-5 or tnv[i] > 0.5 + 1e-5 then okT = false end end
        check(okT, "init.trunc_normal_ bounds", "")
        local xw = SC.zeros({ 5, 5 })
        I.xavier_uniform_(xw)
        I.xavier_normal_(xw)
        I.kaiming_uniform_(xw, 0.1, "fan_in", "leaky_relu")
        I.kaiming_normal_(xw, 0.1, "fan_out", "relu")
        local d = SC.zeros({ 2, 2, 3, 3 })
        I.dirac_(d)
        check(d:get({ 2, 2, 2, 2 }) == 1 and d:get({ 1, 1, 1, 1 }) == 0, "init.dirac_ centres", "")
    end

    -- 9. optimizers and schedulers -----------------------------------------
    do
        local Opt = SC.NN.Optimizers
        local function trainWith(factory: (TypesMod.RuntimeValue, TypesMod.RuntimeValue) -> TypesMod.RuntimeValue, opts: TypesMod.RuntimeValue?): number
            SC.seed(11)
            local p = mk({ 2 }, { 1, -2 }); p.requires_grad = true
            local opt = factory({ p }, opts)
            for _ = 1, 5 do
                opt:zero_grad(true)
                local loss = p:pow(2):sum()
                loss:backward()
                opt:step()
            end
            return p:pow(2):sum():item()
        end
        for _, name in ipairs({ "RMSprop", "Adagrad", "Adadelta", "Adamax", "ASGD", "NAdam", "RAdam", "SparseAdam" }) do
            local ok, val = pcall(function() return trainWith(Opt[name], { lr = 0.05 }) end)
            check(ok and val < 8, "optimizer " .. name .. " reduces quadratic loss", tostring(val))
        end
        local okL, lval = pcall(function()
            local p = mk({ 2 }, { 1, -2 }); p.requires_grad = true
            local opt = Opt.LBFGS({ p }, { lr = 0.5, max_iter = 5 })
            local function closure()
                p:zero_grad()
                local loss = p:pow(2):sum()
                loss:backward()
                return loss
            end
            local out = opt:step(closure)
            return p:pow(2):sum():item(), out
        end)
        check(okL and lval < 8, "optimizer LBFGS reduces quadratic loss", tostring(lval))

        local function optWithLr(lr: number): TypesMod.RuntimeValue
            local p = mk({ 1 }, { 1 }); p.requires_grad = true
            return Opt.SGD({ p }, { lr = lr })
        end
        local o1 = optWithLr(1.0)
        local s1 = Opt.MultiStepLR(o1, { milestones = { 2 }, gamma = 0.5 })
        s1:step(); check(approx(o1:get_lr(), 1.0), "MultiStepLR before milestone", tostring(o1:get_lr()))
        s1:step(); check(approx(o1:get_lr(), 0.5), "MultiStepLR at milestone", tostring(o1:get_lr()))
        local st1 = s1:state_dict(); s1:step(); check(approx(o1:get_lr(), 0.5), "MultiStepLR after milestone", "")
        s1:load_state_dict(st1); check(approx(s1:state_dict().last, 2), "MultiStepLR state roundtrip", "")

        local o2 = optWithLr(0.1)
        local s2 = Opt.OneCycleLR(o2, { max_lr = 1, total_steps = 10, pct_start = 0.5, div_factor = 10, final_div_factor = 100 })
        s2:step(); local lrMid = o2:get_lr()
        check(lrMid > 0.1 and lrMid < 1, "OneCycleLR warms up", tostring(lrMid))
        s2:step(10); check(o2:get_lr() <= 0.02 + 1e-9, "OneCycleLR reaches min lr", tostring(o2:get_lr()))

        local o3 = optWithLr(1.0)
        local s3 = Opt.CosineAnnealingWarmRestarts(o3, { T_0 = 2, eta_min = 0 })
        s3:step(); check(approx(o3:get_lr(), 0.5, 1e-4), "CosineAnnealingWarmRestarts step 1", tostring(o3:get_lr()))
        s3:step(); check(approx(o3:get_lr(), 1, 1e-5), "CosineAnnealingWarmRestarts step 2", tostring(o3:get_lr()))

        local o4 = optWithLr(1.0)
        local s4 = Opt.LambdaLR(o4, function(t) return 0.5 ^ t end)
        s4:step(); s4:step(); check(approx(o4:get_lr(), 0.25), "LambdaLR", tostring(o4:get_lr()))
        local o5 = optWithLr(1.0)
        local s5 = Opt.MultiplicativeLR(o5, function(t) return 2 end)
        s5:step(); check(approx(o5:get_lr(), 2), "MultiplicativeLR", tostring(o5:get_lr()))

        local o6 = optWithLr(1.0)
        local s6 = Opt.ConstantLR(o6, { factor = 0.1, total_iters = 2 })
        s6:step(); check(approx(o6:get_lr(), 0.1), "ConstantLR phase 1", "")
        s6:step(); s6:step(); check(approx(o6:get_lr(), 1.0), "ConstantLR restores base", "")
        local o7 = optWithLr(1.0)
        local s7 = Opt.LinearLR(o7, { start_factor = 0.5, end_factor = 1.0, total_iters = 2 })
        s7:step(); check(approx(o7:get_lr(), 0.75), "LinearLR step 1", "")
        s7:step(); check(approx(o7:get_lr(), 1.0), "LinearLR step 2", "")

        local o8 = optWithLr(1.0)
        local cs = Opt.ConstantLR(o8, { factor = 0.5, total_iters = 1 })
        local es = Opt.ExponentialLR(o8, { gamma = 0.5 })
        local s8 = Opt.SequentialLR(o8, { cs, es }, { 1 })
        s8:step(); check(approx(o8:get_lr(), 0.5), "SequentialLR first scheduler", tostring(o8:get_lr()))
        s8:step(); check(approx(o8:get_lr(), 0.25, 1e-4), "SequentialLR second scheduler", tostring(o8:get_lr()))
        local chained = Opt.ChainedScheduler({ Opt.ConstantLR(optWithLr(1.0), {}), Opt.ConstantLR(optWithLr(1.0), {}) })
        local okCh = pcall(function() chained:step() end)
        check(okCh and type(chained:get_lr()) == "number", "ChainedScheduler steps", "")
        local o9 = optWithLr(0.1)
        local s9 = Opt.CyclicLR(o9, { base_lr = 0.1, max_lr = 1, step_size_up = 2, step_size_down = 2, mode = "triangular" })
        s9:step(); check(approx(o9:get_lr(), 0.55, 1e-4), "CyclicLR mid up", tostring(o9:get_lr()))
        s9:step(); check(approx(o9:get_lr(), 1.0, 1e-4), "CyclicLR peak", tostring(o9:get_lr()))
        s9:step(); check(approx(o9:get_lr(), 0.55, 1e-4), "CyclicLR mid down", tostring(o9:get_lr()))
    end

    -- 10. extra modules -----------------------------------------------------
    do
        local Mods = SC.Modules
        local c1 = Mods.Conv1d.new(1, 2, 3)
        local o1 = c1:forward(SC.randn({ 1, 1, 6 }))
        check(o1.shape[1] == 1 and o1.shape[2] == 2 and o1.shape[3] == 4, "Conv1d output shape", "")
        local c3 = Mods.Conv3d.new(1, 1, 2)
        local o3 = c3:forward(SC.randn({ 1, 1, 3, 3, 3 }))
        check(o3.shape[1] == 1 and o3.shape[3] == 2 and o3.shape[5] == 2, "Conv3d output shape", "")
        local ct = Mods.ConvTranspose2d.new(1, 1, 2)
        local oct = ct:forward(SC.randn({ 1, 1, 2, 2 }))
        check(oct.shape[3] == 3 and oct.shape[4] == 3, "ConvTranspose2d output shape", "")

        local x4 = SC.randn({ 1, 1, 4, 4 })
        check(Mods.MaxPool2d.new(2):forward(x4).shape[3] == 2, "MaxPool2d shape", "")
        check(Mods.AvgPool2d.new(2):forward(x4).shape[3] == 2, "AvgPool2d shape", "")
        check(Mods.AdaptiveAvgPool2d.new(2):forward(x4).shape[3] == 2, "AdaptiveAvgPool2d shape", "")
        check(Mods.AdaptiveMaxPool2d.new(1):forward(x4).shape[3] == 1, "AdaptiveMaxPool2d shape", "")

        local bn1 = Mods.BatchNorm1d.new(3)
        check(bn1:forward(SC.randn({ 4, 3 })).shape[2] == 3, "BatchNorm1d shape", "")
        check(bn1:eval():forward(SC.randn({ 4, 3 })).shape[2] == 3, "BatchNorm1d eval shape", "")
        local bn2 = Mods.BatchNorm2d.new(3)
        local bo = bn2:forward(SC.randn({ 2, 3, 2, 2 }))
        check(bo.shape[2] == 3 and bn2._buffers["running_mean"].numel == 3, "BatchNorm2d shape + running stats", "")
        local gn = Mods.GroupNorm.new(2, 4)
        check(gn:forward(SC.randn({ 2, 4, 2, 2 })).shape[2] == 4, "GroupNorm shape", "")
        local in2 = Mods.InstanceNorm2d.new(3, 1e-5, 0.1, true, false)
        check(in2:forward(SC.randn({ 2, 3, 2, 2 })).shape[2] == 3, "InstanceNorm2d shape", "")
        local gp = gn:forward(SC.tensor({ 1, 2, 3, 4 }):reshape({ 1, 4, 1, 1 }))
        check(gp.shape[2] == 4, "GroupNorm small spatial", "")

        local d2 = Mods.Dropout2d.new(1.0)
        local dout = d2:forward(SC.ones({ 2, 3, 2, 2 }))
        check((flat(dout))[1] == 0 and dout.shape[2] == 3, "Dropout2d p=1 zeroes training", "")
        check(allClose(d2:eval():forward(SC.ones({ 2, 3, 2, 2 })), table.create(24, 1)), "Dropout2d eval identity", "")

        local eb = Mods.EmbeddingBag.new(5, 3, "mean")
        local ebo = eb:forward(SC.tensor({ 1, 2, 3 }), SC.as_tensor({ 0, 2 }, "int64"))
        check(ebo.shape[1] == 2 and ebo.shape[2] == 3, "EmbeddingBag offsets shape", "")
        local w = eb._parameters["weight"]
        local want = w:select(1, 1):add(w:select(1, 2)):div(2)
        check(allClose(ebo:select(1, 1), flat(want), 1e-4), "EmbeddingBag mean values", "")
        local ebo2 = Mods.EmbeddingBag.new(5, 3, "sum"):forward(SC.tensor({ { 1, 2 }, { 3, 4 } }))
        check(ebo2.shape[1] == 2 and ebo2.shape[2] == 3, "EmbeddingBag 2-D input shape", "")

        check(allClose(Mods.Flatten.new(1):forward(mk({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 })), { 1, 2, 3, 4, 5, 6, 7, 8 }), "Flatten", "")
        local ident = Mods.Identity.new()
        local it = SC.tensor({ 1, 2 })
        check(ident:forward(it) == it, "Identity returns input", "")

        local ml = Mods.ModuleList.new({ Mods.Identity.new() })
        ml:append(Mods.Flatten.new(1))
        check(#ml == 2 and ml:get(1) ~= nil, "ModuleList", "")
        local md = Mods.ModuleDict.new({ a = Mods.Identity.new() })
        md:set("b", Mods.Identity.new())
        check(#md == 2 and md:get("a") ~= nil, "ModuleDict", "")
        local pl = Mods.ParameterList.new({ SC.tensor({ 1, 2 }) })
        local pm = Mods.ParameterDict.new({ w = SC.tensor({ 3 }) })
        pl:append(SC.tensor({ 3 }))
        check(#pl == 2 and #pm == 1 and pl:get(2) ~= nil, "ParameterList/ParameterDict", "")

        local prelu = Mods.PReLU.new(1, 0.25)
        check(allClose(prelu:forward(SC.tensor({ -1, 2 })), { -0.25, 2 }), "PReLU forward", "")
        check(allClose(Mods.CELU.new(1):forward(SC.tensor({ -1, 2 })), { math.exp(-1) - 1, 2 }, 1e-4), "CELU forward", "")
        check(approx(Mods.SELU.new():forward(SC.tensor({ 0 })):item(), 0), "SELU forward", "")
        check(allClose(Mods.Hardtanh.new(-1, 1):forward(SC.tensor({ -2, 0.5, 2 })), { -1, 0.5, 1 }), "Hardtanh forward", "")
        check(approx(Mods.Hardsigmoid.new():forward(SC.tensor({ 0 })):item(), 0.5), "Hardsigmoid forward", "")
        check(allClose(Mods.Mish.new():forward(SC.tensor({ 0 })), { 0 }), "Mish forward", "")
        check(allClose(Mods.Softsign.new():forward(SC.tensor({ -1, 1 })), { -0.5, 0.5 }), "Softsign forward", "")
        check(approx(Mods.LogSigmoid.new():forward(SC.tensor({ 0 })):item(), -math.log(2)), "LogSigmoid forward", "")
        local glu = Mods.GLU.new(-1):forward(mk({ 2, 4 }, { 1, 2, 0, 0, 3, 4, 0, 0 }))
        check(glu.shape[1] == 2 and glu.shape[2] == 2, "GLU shape", "")
        local lsm = Mods.LogSoftmax.new(-1):forward(SC.tensor({ { 1, 2 }, { 3, 4 } }))
        local lrow = lsm:select(1, 1)
        check(approx(math.exp(lrow:get({ 1 })) + math.exp(lrow:get({ 2 })), 1, 1e-4), "LogSoftmax normalises", "")
        local bil = Mods.Bilinear.new(3, 4, 5)
        check(bil:forward(SC.randn({ 2, 3 }), SC.randn({ 2, 4 })).shape[2] == 5, "Bilinear shape", "")
        check(Mods.RReLU.new():forward(SC.tensor({ 1, -1 })).shape[1] == 2, "RReLU forward", "")
        check(Mods.Hardswish.new():forward(SC.tensor({ 0 })):item() == 0, "Hardswish forward", "")

        local pad2 = Mods.ConstantPad2d.new(1, 5)
        local padded = pad2:forward(mk({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }))
        check(padded.shape[3] == 4 and padded.shape[4] == 4 and padded:get({ 1, 1, 1, 1 }) == 5 and padded:get({ 1, 1, 2, 2 }) == 1, "ConstantPad2d", "")
        check(Mods.ZeroPad2d.new(1):forward(x4).shape[3] == 6, "ZeroPad2d shape", "")
        check(Mods.ReflectionPad2d.new(1):forward(mk({ 1, 1, 2, 2 }, { 1, 2, 3, 4 })).shape[3] == 4, "ReflectionPad2d shape", "")
        check(Mods.ReplicationPad1d.new(1):forward(SC.randn({ 1, 1, 3 })).shape[3] == 5, "ReplicationPad1d shape", "")

        local rnn = Mods.RNN.new(3, 4)
        local rout, rh = rnn:forward(SC.randn({ 1, 2, 3 }))
        check(rout.shape[1] == 1 and rout.shape[2] == 2 and rout.shape[3] == 4, "RNN output shape", "")
        check(rh.shape[1] == 1 and rh.shape[2] == 1 and rh.shape[3] == 4, "RNN hidden shape", "")
        local gru = Mods.GRU.new(3, 4)
        local gout, gh = gru:forward(SC.randn({ 1, 2, 3 }))
        check(gout.shape[1] == 1 and gout.shape[2] == 2 and gout.shape[3] == 4, "GRU output shape", "")
        check(gh.shape[1] == 1 and gh.shape[2] == 1 and gh.shape[3] == 4, "GRU hidden shape", "")
        local rnnbi = Mods.RNN.new(3, 4, 1, "tanh", true, nil, 0, true)
        local biout = rnnbi:forward(SC.randn({ 1, 2, 3 }))
        check(biout.shape[3] == 8, "bidirectional RNN output features", "")
    end

    -- 11. extra data --------------------------------------------------------
    do
        local D = SC.Data
        local ds = D.TensorDataset.new(mk({ 5, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }), SC.tensor({ 1, 2, 3, 4, 5 }))
        local sp = D.random_split(ds, { 3, 2 }, 7)
        check(#sp == 2 and sp[1]:len() == 3 and sp[2]:len() == 2, "random_split lengths", "")
        local sp2 = D.random_split(ds, { 0.6, 0.4 }, 9)
        check(sp2[1]:len() == 3 and sp2[2]:len() == 2, "random_split fractional lengths", "")
        local cd = D.ConcatDataset.new({ ds, ds })
        check(cd:len() == 10, "ConcatDataset length", "")
        local cb = cd:batchRows({ 1, 6 })
        check(cb.inputs.shape[1] == 2 and cb.inputs.shape[2] == 2 and cb.targets.shape[1] == 2, "ConcatDataset batchRows", "")
        local iter = D.IterableDataset.new(function()
            local i = 0
            return function()
                i += 1
                if i <= 3 then return i end
                return nil
            end
        end, 3)
        local rows = iter:rows()
        check(#rows == 3 and rows[3] == 3 and iter:len() == 3, "IterableDataset rows", "")

        local seq = D.SequentialSampler.new(ds)
        local seqIdx = seq:indices()
        check(seq:len() == 5 and seqIdx[1] == 1 and seqIdx[5] == 5, "SequentialSampler", "")
        local rs = D.RandomSampler.new(ds, false, 5, 42)
        local rIdx = rs:indices()
        local sorted = table.clone(rIdx); table.sort(sorted)
        local okR = #rIdx == 5
        for i = 1, 5 do if sorted[i] ~= i then okR = false end end
        check(okR, "RandomSampler without replacement permutation", "")
        local bs = D.BatchSampler.new(seq, 2, false)
        local batches = {}
        for b in bs:iter() do batches[#batches + 1] = b end
        check(bs:len() == 3 and #batches == 3 and #batches[1] == 2 and #batches[3] == 1, "BatchSampler batches", "")

        local colNum = D.default_collate({ 1, 2, 3 })
        check(colNum.shape[1] == 3 and allClose(colNum, { 1, 2, 3 }), "default_collate numbers", "")
        local colT = D.default_collate({ SC.tensor({ 1, 2 }), SC.tensor({ 3, 4 }) })
        check(colT.shape[1] == 2 and colT.shape[2] == 2 and allClose(colT, { 1, 2, 3, 4 }), "default_collate tensors", "")
        local colRec = D.default_collate({
            { x = SC.tensor({ 1 }), y = 2 },
            { x = SC.tensor({ 3 }), y = 4 },
        })
        check(colRec.x.shape[2] == 1 and colRec.x.shape[1] == 2 and allClose(colRec.y, { 2, 4 }), "default_collate records", "")
    end

    -- 12. audit hardening: value-level checks for the new surface -------------
    do
        local S = SC.special
        local L = SC.linalg
        local I = SC.NN.init
        -- GRU gate math with zero weights and bias_hh = [1, 1, 0], h0 = 1.
        local gru = SC.Modules.GRU.new(1, 1)
        gru._modules["weight_ih_l1"]._parameters["weight"]:zero_()
        gru._modules["weight_hh_l1"]._parameters["weight"]:zero_()
        gru._parameters["bias_ih_l1"]:zero_()
        gru._parameters["bias_hh_l1"]:zero_()
        gru._parameters["bias_hh_l1"]:set_({ 1 }, 1)
        gru._parameters["bias_hh_l1"]:set_({ 2 }, 1)
        local gx = SC.zeros({ 1, 1, 1 }); local gh0 = SC.ones({ 1, 1, 1 })
        local _, ghn = gru:forward(gx, gh0)
        check(approx(ghn:get({ 1, 1, 1 }), 0.7311, 1e-3), "GRU bias/gate formula", tostring(ghn:get({ 1, 1, 1 })))

        -- Signal: reflect padding on length 1 terminates; normalized ISTFT round-trips.
        local s1 = SC.signal.stft(SC.tensor({ 2 }), 4, 1, nil, nil, true, "reflect")
        check(s1.real.shape[1] == 3 and s1.real.shape[2] == 2, "stft length-1 reflect", "")
        local sx = SC.zeros({ 8 }); sx:set_({ 4 }, 1)
        local sw = SC.signal.hann_window(4, false)
        local sp0 = SC.signal.stft(sx, 4, 2, 4, sw, true, "reflect", false)
        local sy0 = SC.signal.istft(sp0, 4, 2, 4, sw, true, 8, false)
        local sp1 = SC.signal.stft(sx, 4, 2, 4, sw, true, "reflect", true)
        local sy1 = SC.signal.istft(sp1, 4, 2, 4, sw, true, 8, true)
        check(approx(sy0:get({ 4 }), 1, 1e-4) and allClose(sy1, flat(sy0), 1e-4), "normalized stft/istft roundtrip", "")
        check(type(SC.signal.windows.hann) == "function", "signal.windows table", "")

        -- Special: polygamma accuracy, invalid ndtri, new functions.
        check(approx(S.polygamma(1, SC.tensor(1)):item(), 1.644934, 1e-4) and approx(S.polygamma(1, SC.tensor(10)):item(), 0.105166, 1e-4), "polygamma accuracy", "")
        local badN = S.ndtri(SC.tensor(-0.5)):item()
        check(badN ~= badN, "ndtri out of range is NaN", tostring(badN))
        check(approx(S.zeta(SC.tensor(2)):item(), 1.644934, 1e-4) and approx(S.erfcx(SC.tensor(0)):item(), 1) and type(S.log_ndtr) == "function" and type(S.xlog1py) == "function" and S.psi == S.digamma, "special extras", "")
        check(approx(S.erfc(SC.tensor(-0.3)):item(), 1.3286267, 1e-4) and approx(S.ndtr(SC.tensor(-0.2)):item(), 0.4207403, 1e-4) and approx(S.erfcx(SC.tensor(-0.4)):item(), 1.6762, 1e-3), "special negative-argument values", "")

        -- Extra helpers: quantile dim, where(condition), 2-D multinomial, finfo, nan_to_num, kaiming.
        local qd = SC.quantile(mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }), 0.5, 2)
        check(qd.shape[1] == 2 and approx(qd:get({ 1 }), 2) and approx(qd:get({ 2 }), 5), "quantile dim", "")
        check(not pcall(function() SC.quantile(SC.tensor({ 1, 2 }), 1.5) end), "quantile rejects q > 1", "")
        local wc = SC.where(SC.tensor({ { { 0, 1 }, { 0, 0 } }, { { 0, 0 }, { 0, 2 } } }))
        check(wc.shape[1] == 2 and wc.shape[2] == 3 and wc:get({ 1, 1 }) == 1 and wc:get({ 1, 3 }) == 2 and wc:get({ 2, 1 }) == 2, "where(condition) coordinates", "")
        local mm = SC.random.multinomial(SC.tensor({ { 1, 0 }, { 0, 1 } }), 3, true)
        check(mm.shape[1] == 2 and mm.shape[2] == 3, "multinomial 2-D shape", "")
        check(SC.finfo("float64").tiny < 1e-300 and SC.finfo("float32").tiny > 1e-39, "finfo tiny values", "")
        local n64 = SC.nan_to_num(SC.as_tensor({ math.huge }, "float64"))
        check(n64:get({ 1 }) > 1e300, "nan_to_num float64 max", "")
        local kw = SC.zeros({ 25, 25 }); I.kaiming_uniform_(kw)
        local kmax = 0; local kval = flat(kw)
        for i = 1, #kval do kmax = math.max(kmax, math.abs(kval[i])) end
        check(kmax > 0.4 and kmax <= 0.5, "kaiming default bound", tostring(kmax))

        -- Linalg: matrix_exp scaling, vector_norm ord 0, inner last-dim, aliases, cross.
        local ex = L.matrix_exp(SC.as_tensor({ { 50, 0 }, { 0, 50 } }, "float64"))
        check(approx(ex:get({ 1, 1 }), math.exp(50), math.exp(50) * 1e-4), "matrix_exp large diagonal", tostring(ex:get({ 1, 1 })))
        local vn0 = L.vector_norm(SC.tensor({ { 1, 0, 2 }, { 0, 0, 3 } }), 0, 2)
        check(approx(vn0:get({ 1 }), 2) and approx(vn0:get({ 2 }), 1), "vector_norm ord 0 dim", "")
        local in2 = L.inner(SC.tensor({ { 1, 2 }, { 3, 4 } }), SC.tensor({ { 5, 6 }, { 7, 8 } }))
        check(in2.shape[1] == 2 and in2.shape[2] == 2 and approx(in2:get({ 1, 1 }), 17) and approx(in2:get({ 1, 2 }), 23), "inner last dimension", "")
        check(L.inv == L.inverse and type(L.cross) == "function" and type(L.multi_dot) == "function", "linalg inv/cross/multi_dot", "")
        local cr = L.cross(SC.tensor({ 1, 0, 0 }), SC.tensor({ 0, 1, 0 }))
        check(allClose(cr, { 0, 0, 1 }), "linalg.cross", "")
        check(allClose(L.cross(mk({ 3, 2 }, { 1, 2, 3, 4, 5, 6 }), mk({ 3, 2 }, { 0, 1, 0, 0, 1, 0 }), 1),
            { 3, 0, -1, 6, 0, -4 }), "linalg.cross dim=1", "")
        local md = L.multi_dot({ SC.tensor({ { 1, 0 }, { 0, 2 } }), SC.tensor({ { 2, 0 }, { 0, 3 } }) })
        check(allClose(md, { 2, 0, 0, 6 }), "linalg.multi_dot", "")

        -- FFT rfft2/irfft2 and random.seed reproducibility.
        local rf2 = SC.fft.rfft2(SC.randn({ 4, 4 }))
        local irf2 = SC.fft.irfft2(rf2, { 4, 4 })
        check(irf2.shape[1] == 4 and irf2.shape[2] == 4, "rfft2/irfft2 roundtrip shape", "")
        local sd = SC.random.seed()
        local ra = SC.random.rand({ 4 }):to_table()
        SC.random.manual_seed(sd)
        local rb = SC.random.rand({ 4 }):to_table()
        local okSeed = true
        for i = 1, 4 do if ra[i] ~= rb[i] then okSeed = false end end
        check(okSeed, "random.seed reseeds generator", "")
        local dsA = SC.Data.TensorDataset.new(SC.randn({ 8, 2 }))
        local spA = SC.Data.random_split(dsA, { 4, 4 })
        local spB = SC.Data.random_split(dsA, { 4, 4 })
        local idxA, idxB = spA[1]._indices, spB[1]._indices
        local sameSplit = true
        for i = 1, 4 do if idxA[i] ~= idxB[i] then sameSplit = false end end
        check(not sameSplit, "random_split without seed varies", "")
    end

    return count
end

return M
