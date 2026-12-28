--!strict
--!optimize 2
-- Task 800: PyTorch-vs-LewaTorch compatibility sweep verification.
-- Covers the root functions, tensor methods, Module API/hooks, Functional
-- extras, distributions/constraints/transforms, autograd/amp/func/testing,
-- nn.utils, swa_utils, data options, schedulers, special/linalg/fft/signal,
-- and the Extra2 module classes added by the sweep.
local TypesMod = require(script.Parent.Types)
local M = {}
M.SOURCE_BUDGET = 190000

function M.Run(kit: { [string]: TypesMod.RuntimeValue }): number
    require(script.Parent.VerificationMeta).checkBudget("VerificationCompat", #script.Source, M.SOURCE_BUDGET)
    local expect = kit.expect :: (boolean, string, string?) -> ()
    local count = 0
    local function chk(cond: TypesMod.RuntimeValue, label: string, detail: string?): boolean
        count += 1
        local ok = cond and true or false
        expect(ok, label, detail or "")
        return ok
    end
    local function approx(a: number, b: number, tol: number?): boolean
        return math.abs(a - b) <= (tol or 1e-4)
    end
    local function blk(label: string, fn: () -> ())
        local ok, e = pcall(fn)
        if not ok then chk(false, label, tostring(e)) end
    end
    local function v1(x: TypesMod.RuntimeValue): number
        if type(x) == "number" then return x end
        local t = x:to_table()
        return t[1]
    end
    local function finite(x: TypesMod.RuntimeValue): boolean
        if type(x) == "number" then
            return x == x and x ~= math.huge and x ~= -math.huge
        end
        local t = x:to_table()
        for i = 1, #t do
            local v = t[i]
            if v ~= v or v == math.huge or v == -math.huge then return false end
        end
        return true
    end

    local SC = require(script.Parent)
    local T = SC.tensor
    local MMod = SC.Modules
    local F = SC.NN.Functional
    local U = SC.NN.utils
    local SWA = SC.NN.swa_utils
    local D = SC.Data
    local OPT = SC.NN.Optimizers

    --////////////////////////////////////////////////////////////////////
    -- 1. Root functions
    --////////////////////////////////////////////////////////////////////
    local rootNames = {
        "unique", "unique_consecutive", "nonzero", "argwhere", "isin", "searchsorted", "bucketize",
        "lexsort", "mode", "diff", "gradient", "cummax", "cummin", "logcumsumexp", "histc",
        "nanargmax", "nanargmin", "nanvar", "nanstd", "nanmedian", "nanquantile", "quantile",
        "meshgrid", "cartesian_prod", "block_diag", "combinations", "broadcast_shapes", "broadcast_tensors",
        "diagflat", "trapezoid", "heaviside", "gcd", "lcm", "frexp", "ldexp", "deg2rad", "rad2deg",
        "isposinf", "isneginf", "isreal", "real", "imag", "conj", "polar", "angle",
        "view_as_complex", "view_as_real", "poisson", "scatter", "index_put", "index_copy", "index_fill",
        "masked_scatter", "take", "take_along_dim", "as_strided", "flip", "fliplr", "flipud", "unflatten",
    }
    for _, name in ipairs(rootNames) do
        chk(type(SC[name]) == "function", "root fn exists: " .. name)
    end

    blk("root unique/nonzero", function()
        local u = SC.unique(T({ 3, 1, 2, 3 }))
        chk(u.numel == 3, "root unique numel", tostring(u.numel))
        local uc = SC.unique_consecutive(T({ 1, 1, 2, 2, 1 }))
        chk(uc.numel == 3, "root unique_consecutive numel", tostring(uc.numel))
        chk(SC.nonzero(T({ 0, 2, 0, 3 })).shape[1] == 2, "root nonzero count")
        chk(SC.argwhere(T({ 0, 2, 0, 3 })).shape[1] == 2, "root argwhere count")
        chk(SC.isin(T({ 1, 2, 3 }), T({ 2, 4 })).numel == 3, "root isin numel")
    end)
    blk("root searchsorted/bucketize", function()
        local ss = SC.searchsorted(T({ 1, 3, 5 }), T({ 2, 4 }))
        chk(v1(ss) == 1, "root searchsorted first", tostring(v1(ss)))
        local st = ss:to_table()
        chk(st[2] == 2, "root searchsorted second", tostring(st[2]))
        local bz = SC.bucketize(T({ 2, 4 }), T({ 1, 3, 5 }))
        chk(v1(bz) == 1, "root bucketize first", tostring(v1(bz)))
        chk(bz:to_table()[2] == 2, "root bucketize second")
    end)
    blk("root lexsort/mode", function()
        local ls = SC.lexsort({ T({ 1, 2 }), T({ 2, 1 }) })
        chk(ls.numel == 2, "root lexsort numel")
        local pairs = table.pack(SC.mode(T({ 1, 3, 3, 2 })))
        local mv, mi = pairs[1], pairs[2]
        if type(mv) == "table" and mv.shape ~= nil then
            chk(mv.numel == 1, "root mode value numel")
            chk(mi ~= nil, "root mode index present")
        else
            chk(mv ~= nil, "root mode tuple", tostring(pairs.n))
            chk(#pairs >= 2 and pairs[#pairs] ~= nil, "root mode second return")
        end
    end)
    blk("root diff/cumulative", function()
        local d = SC.diff(T({ 1, 3, 6 }))
        chk(d.numel == 2 and d:to_table()[1] == 2 and d:to_table()[2] == 3, "root diff values")
        local g = SC.gradient(T({ 1, 2, 4 }))
        chk(g.numel == 3, "root gradient numel")
        local cm = table.pack(SC.cummax(T({ 1, 3, 2 })))
        local cv = cm[1]
        chk(cv:to_table()[2] == 3 and cv:to_table()[3] == 3, "root cummax values")
        local cn = table.pack(SC.cummin(T({ 3, 1, 2 })))
        chk(cn[1]:to_table()[2] == 1 and cn[1]:to_table()[3] == 1, "root cummin values")
        local lc = SC.logcumsumexp(T({ 0, 0, 0 }))
        chk(approx(v1(lc), math.log(1), 1e-4), "root logcumsumexp first", tostring(v1(lc)))
        chk(approx(lc:to_table()[3], math.log(3), 1e-4), "root logcumsumexp last")
    end)
    blk("root hist/quantile/nan", function()
        local h = SC.histc(T({ 0.1, 0.5, 1.5, 2.5 }), 2, 0, 3)
        chk(h.numel == 2, "root histc bins")
        chk(approx(h:sum():to_table()[1], 4, 1e-4), "root histc total")
        local q = SC.quantile(T({ 1, 2, 3, 4 }), 0.5)
        chk(q.numel == 1 and v1(q) >= 2 - 1e-5 and v1(q) <= 3 + 1e-5, "root quantile median", tostring(v1(q)))
        chk(SC.nanargmax(T({ 1, 5, 2 })).numel == 1, "root nanargmax numel")
        chk(SC.nanargmin(T({ 4, 5, 2 })).numel == 1, "root nanargmin numel")
        chk(finite(SC.nanstd(T({ 1, 2, 3 }))), "root nanstd finite")
        chk(finite(SC.nanvar(T({ 1, 2, 3 }))), "root nanvar finite")
        chk(finite(SC.nanmedian(T({ 1, 2, 3 }))), "root nanmedian finite")
        chk(finite(SC.nanquantile(T({ 1, 2, 3, 4 }), 0.5)), "root nanquantile finite")
    end)
    blk("root meshgrid/grid builders", function()
        local a, b = SC.meshgrid(T({ 1, 2 }), T({ 3, 4 }))
        chk(a.shape[1] == 2 and a.shape[2] == 2, "root meshgrid a shape")
        chk(b.shape[1] == 2 and b.shape[2] == 2, "root meshgrid b shape")
        chk(finite(SC.cartesian_prod(T({ 1, 2 }), T({ 3, 4 }))), "root cartesian_prod finite")
        local bd = SC.block_diag(T({ 1, 2 }), T({ 3 }))
        chk(bd.shape[1] == 2 and bd.shape[2] == 3, "root block_diag varargs")
        local bd2 = SC.block_diag({ T({ 1, 2 }), T({ 3 }) })
        chk(bd2.shape[1] == 2 and bd2.shape[2] == 3, "root block_diag table of tensors")
        chk(SC.combinations(T({ 1, 2, 3 }), 2).numel > 0, "root combinations numel")
        local shp = SC.broadcast_shapes({ 2, 1 }, { 3 })
        chk(shp[1] == 2 and shp[2] == 3, "root broadcast_shapes")
        local bt1, bt2 = SC.broadcast_tensors(T({ 1, 2 }), T({ 3, 4 }))
        chk(bt1.numel == 2 and bt2.numel == 2, "root broadcast_tensors returns both")
        local df = SC.diagflat(T({ 1, 2 }))
        chk(df.shape[1] == 2 and df.shape[2] == 2 and df.numel == 4, "root diagflat")
    end)
    blk("root trapezoid/heaviside", function()
        local tr = SC.trapezoid(T({ 1, 2, 3 }), T({ 0, 1, 2 }))
        chk(approx(v1(tr), 4, 1e-4), "root trapezoid value", tostring(v1(tr)))
        local hv = SC.heaviside(T({ -1, 0, 1 }), 0.5)
        chk(hv:to_table()[1] == 0 and approx(hv:to_table()[2], 0.5, 1e-5) and hv:to_table()[3] == 1,
            "root heaviside values")
    end)
    blk("root integer/float helpers", function()
        local I64 = SC.Types.Enums.DType.Int64
        chk(approx(v1(SC.gcd(T({ 12 }, nil, nil, I64), T({ 18 }, nil, nil, I64))), 6, 1e-5), "root gcd")
        chk(approx(v1(SC.lcm(T({ 4 }, nil, nil, I64), T({ 6 }, nil, nil, I64))), 12, 1e-5), "root lcm")
        local fr = table.pack(SC.frexp(T({ 8 })))
        chk(fr[1].numel == 1 and fr[2].numel == 1, "root frexp shapes")
        chk(approx(v1(SC.ldexp(T({ 0.5 }), T({ 2 }))), 2, 1e-5), "root ldexp value")
        chk(approx(v1(SC.ldexp(fr[1], fr[2])), 8, 1e-4), "root frexp/ldexp roundtrip")
        chk(approx(v1(SC.deg2rad(T({ 180 }))), math.pi, 1e-4), "root deg2rad")
        chk(approx(v1(SC.rad2deg(T({ math.pi }))), 180, 1e-3), "root rad2deg")
        chk(SC.isposinf(T({ 1, 2 })).numel == 2, "root isposinf numel")
        chk(SC.isneginf(T({ 1, 2 })).numel == 2, "root isneginf numel")
        chk(SC.isreal(T({ 1, 2 })).numel == 2, "root isreal numel")
        local po = SC.poisson(T({ 1, 2 }))
        chk(po.numel == 2 and finite(po), "root poisson finite")
    end)
    blk("root complex helpers", function()
        local c = SC.polar(T({ 2 }), T({ 0 }))
        chk(type(c) == "table" and c.real ~= nil and c.imag ~= nil, "root polar returns complex pair")
        chk(approx(v1(SC.real(c)), 2, 1e-4), "root real of polar")
        chk(approx(v1(SC.imag(c)), 0, 1e-4), "root imag of polar")
        chk(approx(v1(SC.angle(c)), 0, 1e-4), "root angle of polar")
        local cj = SC.conj(c)
        chk(finite(SC.imag(cj)), "root conj finite")
        local z = SC.view_as_complex(T({ { 1, 2 }, { 3, 4 } }))
        chk(z.real.numel == 2 and z.real.shape[1] == 2, "root view_as_complex shape")
        chk(approx(z.real:to_table()[1], 1, 1e-5) and approx(z.imag:to_table()[1], 2, 1e-5),
            "root view_as_complex pairs")
        local back = SC.view_as_real(z)
        chk(back.numel == 4 and approx(back:to_table()[1], 1, 1e-5) and approx(back:to_table()[4], 4, 1e-5),
            "root view_as_real roundtrip")
    end)
    blk("root indexing ops", function()
        local base = T({ 10, 20, 30 })
        local idxf = SC.index_fill(base, 1, T({ 2 }), 7)
        chk(idxf:to_table()[2] == 7, "root index_fill")
        local ic = SC.index_copy(base, 1, T({ 2 }), T({ 99 }))
        chk(ic:to_table()[2] == 99, "root index_copy")
        local tk = SC.take(base, T({ 1, 3 }))
        chk(tk:to_table()[1] == 10 and tk:to_table()[2] == 30, "root take")
        local ip = SC.index_put(base, { T({ 2 }) }, T({ 55 }))
        chk(ip:to_table()[2] == 55, "root index_put")
        local sc = SC.scatter(T({ { 0, 0 }, { 0, 0 } }), 2, T({ { 2 }, { 1 } }), T({ { 5 }, { 7 } }))
        chk(sc:to_table()[2] == 5 and sc:to_table()[3] == 7, "root scatter")
        local mask = T({ 1, 0, 1 }):eq(1)
        local ms = SC.masked_scatter(base, mask, T({ 7, 8 }))
        chk(ms:to_table()[1] == 7 and ms:to_table()[2] == 20 and ms:to_table()[3] == 8, "root masked_scatter")
        local tad = SC.take_along_dim(T({ { 10, 20 }, { 30, 40 } }), T({ { 2, 1 }, { 1, 2 } }), 2)
        chk(tad.numel == 4 and tad:to_table()[1] == 20 and tad:to_table()[4] == 40, "root take_along_dim")
        local as = SC.as_strided(T({ 1, 2, 3, 4 }), { 2 }, { 2 })
        chk(as.numel == 2 and as.shape[1] == 2, "root as_strided shape")
        local rf = SC.flip(T({ { 1, 2 }, { 3, 4 } }), { 2 })
        chk(rf:to_table()[1] == 2 and rf:to_table()[4] == 3, "root flip copy")
        local fl = SC.fliplr(T({ { 1, 2 }, { 3, 4 } }))
        chk(fl:to_table()[1] == 2 and fl:to_table()[2] == 1, "root fliplr")
        local fu = SC.flipud(T({ { 1, 2 }, { 3, 4 } }))
        chk(fu:to_table()[1] == 3 and fu:to_table()[2] == 4, "root flipud")
        local uf = SC.unflatten(T({ 1, 2, 3, 4, 5, 6 }), 1, { 2, 3 })
        chk(uf.shape[1] == 2 and uf.shape[2] == 3, "root unflatten shape")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 2. Tensor methods
    --////////////////////////////////////////////////////////////////////
    local methodNames = {
        "float", "double", "half", "bfloat16", "int", "long", "short", "char", "byte", "bool",
        "type_as", "tolist", "dim", "stride", "is_leaf", "real", "imag", "conj", "angle",
        "view_as_complex", "mm", "repeat", "as_strided", "flip", "fliplr", "flipud", "unflatten", "unique",
        "unique_consecutive", "nonzero", "searchsorted", "bucketize", "take", "take_along_dim", "scatter",
        "index_put", "index_copy", "index_fill", "masked_scatter", "diff", "cummax", "cummin",
        "logcumsumexp", "mode", "histc", "nanmedian", "nanquantile", "nanstd", "nanvar", "nanargmax",
        "nanargmin", "relu_", "sigmoid_", "tanh_", "exp_", "sqrt_", "neg_", "abs_", "clamp_", "pow_",
        "masked_fill_", "tril_", "triu_", "detach_", "transpose_", "unsqueeze_", "squeeze_", "normal_",
        "uniform_", "bernoulli_", "exponential_", "random_", "geometric_", "cauchy_", "log_normal_",
        "register_hook", "asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh", "atanh", "rsqrt",
        "trunc", "exp2", "deg2rad", "rad2deg", "sinc", "atan2", "logaddexp", "hypot", "fmod", "remainder",
        "copysign", "heaviside", "ldexp",
    }
    local probe = T({ 1, 2 })
    for _, name in ipairs(methodNames) do
        chk(probe[name] ~= nil, "tensor method exists: " .. name)
    end

    blk("tensor dtype casts", function()
        local x = T({ 1.7, -2.3 })
        local casts = { "float", "double", "half", "bfloat16", "int", "long", "short", "char", "byte", "bool" }
        for _, name in ipairs(casts) do
            local r = x[name](x)
            chk(r ~= nil and r.numel == 2, "tensor cast numel: " .. name)
        end
        chk(x:int():to_table()[1] == 1, "tensor int truncation")
        chk(x:type_as(x:double()).dtype == x:double().dtype, "tensor type_as dtype")
        local nested = T({ { 1, 2 }, { 3, 4 } }):tolist()
        chk(type(nested) == "table" and #nested == 2 and #nested[1] == 2, "tensor tolist nested")
    end)
    blk("tensor metadata", function()
        local x = T({ { 1, 2 }, { 3, 4 } })
        chk(x:dim() == 2, "tensor dim")
        local s = x:stride()
        chk(type(s) == "table" and #s == 2 and x:stride(1) == 2, "tensor stride")
        chk(x:is_leaf() == true, "tensor is_leaf")
        chk(x:real().numel == 4, "tensor real numel")
        chk(x:imag().numel == 4, "tensor imag numel")
        chk(x:conj().numel == 4, "tensor conj numel")
        local ax = x:angle()
        chk(ax.numel == 4, "tensor angle numel")
        local z = T({ { 1, 2 }, { 3, 4 } }):view_as_complex()
        chk(z.real.numel == 2, "tensor view_as_complex shape")
    end)
    blk("tensor mm/repeat/strides/flip/unflatten", function()
        local a = T({ { 1, 2 }, { 3, 4 } })
        local ident = T({ { 1, 0 }, { 0, 1 } })
        local c = a:mm(ident)
        chk(c:to_table()[1] == 1 and c:to_table()[4] == 4, "tensor mm identity")
        local r = T({ 1, 2 })
        local rep = r["repeat"](r, 2)
        chk(rep.numel == 4 and rep:to_table()[3] == 1, "tensor repeat")
        local rep2 = r["repeat"](r, { 2 })
        chk(rep2.numel == 4, "tensor repeat table dims")
        local str = T({ 1, 2, 3, 4 }):as_strided({ 2 }, { 2 })
        chk(str.numel == 2, "tensor as_strided")
        local negStr = T({ 1, 2, 3, 4 }):as_strided({ 2, 2 }, { -2, 1 }, 2)
        chk(negStr.strides[1] == -2 and negStr:to_table()[1] == 3, "tensor as_strided negative stride")
        chk(T({ { 1, 2 }, { 3, 4 } }):flip({ 2 }):to_table()[1] == 2, "tensor flip copy")
        chk(T({ { 1, 2 }, { 3, 4 } }):fliplr():to_table()[1] == 2, "tensor fliplr")
        chk(T({ { 1, 2 }, { 3, 4 } }):flipud():to_table()[1] == 3, "tensor flipud")
        local uf = T({ 1, 2, 3, 4, 5, 6 }):unflatten(1, { 2, 3 })
        chk(uf.shape[1] == 2 and uf.shape[2] == 3, "tensor unflatten")
    end)
    blk("tensor set ops", function()
        chk(T({ 3, 1, 2, 3 }):unique().numel == 3, "tensor unique")
        chk(T({ 1, 1, 2, 2, 1 }):unique_consecutive().numel == 3, "tensor unique_consecutive")
        chk(T({ 0, 2, 0, 3 }):nonzero().shape[1] == 2, "tensor nonzero")
        local ss = T({ 1, 3, 5 }):searchsorted(T({ 2, 4 }))
        chk(v1(ss) == 1 and ss:to_table()[2] == 2, "tensor searchsorted")
        local bz = T({ 2, 4 }):bucketize(T({ 1, 3, 5 }))
        chk(v1(bz) == 1 and bz:to_table()[2] == 2, "tensor bucketize")
    end)
    blk("tensor selection ops", function()
        local base = T({ 10, 20, 30 })
        chk(base:take(T({ 1, 3 })):to_table()[2] == 30, "tensor take")
        chk(base:index_fill(1, T({ 2 }), 7):to_table()[2] == 7, "tensor index_fill")
        chk(base:index_copy(1, T({ 2 }), T({ 99 })):to_table()[2] == 99, "tensor index_copy")
        chk(base:index_put({ T({ 2 }) }, T({ 55 })):to_table()[2] == 55, "tensor index_put")
        local sc = T({ { 0, 0 }, { 0, 0 } }):scatter(2, T({ { 2 }, { 1 } }), T({ { 5 }, { 7 } }))
        chk(sc:to_table()[2] == 5 and sc:to_table()[3] == 7, "tensor scatter")
        local mask = T({ 1, 0, 1 }):eq(1)
        local ms = base:masked_scatter(mask, T({ 7, 8 }))
        chk(ms:to_table()[1] == 7 and ms:to_table()[3] == 8, "tensor masked_scatter")
        local tad = T({ { 10, 20 }, { 30, 40 } }):take_along_dim(T({ { 2, 1 }, { 1, 2 } }), 2)
        chk(tad.numel == 4 and tad:to_table()[1] == 20 and tad:to_table()[4] == 40, "tensor take_along_dim")
    end)
    blk("tensor reductions/stat", function()
        local d = T({ 1, 3, 6 }):diff()
        chk(d.numel == 2 and d:to_table()[1] == 2, "tensor diff")
        local cm = table.pack(T({ 1, 3, 2 }):cummax())
        chk(cm[1]:to_table()[2] == 3 and cm[1]:to_table()[3] == 3, "tensor cummax")
        local cn = table.pack(T({ 3, 1, 2 }):cummin())
        chk(cn[1]:to_table()[2] == 1 and cn[1]:to_table()[3] == 1, "tensor cummin")
        chk(approx(v1(T({ 0, 0 }):logcumsumexp()), math.log(1)), "tensor logcumsumexp")
        chk(T({ 0.1, 0.5, 1.5 }):histc(2, 0, 2).numel == 2, "tensor histc")
        local md = table.pack(T({ 1, 3, 3, 2 }):mode())
        chk(md[1] ~= nil and md[2] ~= nil, "tensor mode returns pair")
        chk(finite(T({ 1, 2, 3 }):nanmedian()), "tensor nanmedian finite")
        chk(finite(T({ 1, 2, 3 }):nanstd()), "tensor nanstd finite")
        chk(finite(T({ 1, 2, 3 }):nanvar()), "tensor nanvar finite")
        chk(T({ 1, 2, 3 }):nanargmax().numel == 1, "tensor nanargmax")
        chk(T({ 1, 2, 3 }):nanargmin().numel == 1, "tensor nanargmin")
        chk(finite(T({ 1, 2, 3, 4 }):nanquantile(0.5)), "tensor nanquantile finite")
    end)
    blk("tensor inplace activations", function()
        local function fresh()
            return T({ -1, 2 })
        end
        local a = fresh(); a:relu_()
        chk(a:to_table()[1] == 0 and a:to_table()[2] == 2, "tensor relu_")
        local b = T({ 0, 0 }); b:sigmoid_()
        chk(approx(v1(b), 0.5, 1e-4), "tensor sigmoid_")
        local c = T({ 0, 0 }); c:tanh_()
        chk(approx(v1(c), 0, 1e-5), "tensor tanh_")
        local d = T({ 0, 0 }); d:exp_()
        chk(approx(v1(d), 1, 1e-4), "tensor exp_")
        local e = T({ 4, 9 }); e:sqrt_()
        chk(approx(v1(e), 2, 1e-4), "tensor sqrt_")
        local f = T({ 2, -3 }); f:neg_()
        chk(approx(v1(f), -2, 1e-5), "tensor neg_")
        f:abs_()
        chk(approx(f:to_table()[2], 3, 1e-5), "tensor abs_")
        local g = T({ -1, 5 }); g:clamp_(0, 3)
        chk(g:to_table()[1] == 0 and g:to_table()[2] == 3, "tensor clamp_")
        local h = T({ 2, 3 }); h:pow_(2)
        chk(h:to_table()[1] == 4 and h:to_table()[2] == 9, "tensor pow_")
        local m = T({ 0, 1 }); m:masked_fill_(T({ 1, 0 }):eq(0), 9)
        chk(m:to_table()[2] == 9, "tensor masked_fill_")
        local tl = T({ { 1, 2 }, { 3, 4 } }); tl:tril_()
        chk(tl:to_table()[2] == 0 and tl:to_table()[3] == 3, "tensor tril_")
        local tu = T({ { 1, 2 }, { 3, 4 } }); tu:triu_()
        chk(tu:to_table()[2] == 2 and tu:to_table()[3] == 0, "tensor triu_")
    end)
    blk("tensor inplace layout/detach", function()
        local d = T({ 1, 2 }); d:requires_grad_(true); d:detach_()
        chk(d.requires_grad == false, "tensor detach_ clears requires_grad")
        local tr = T({ { 1, 2 }, { 3, 4 } }):transpose_(1, 2)
        chk(tr:to_table()[2] == 3, "tensor transpose_")
        local u = T({ 1, 2, 3 }):unsqueeze_(1)
        chk(u.ndim == 2 and u.shape[1] == 1, "tensor unsqueeze_")
        u:squeeze_(1)
        chk(u.ndim == 1, "tensor squeeze_")
        local s2 = T({ 1 }):unsqueeze_(1):unsqueeze_(1)
        s2:squeeze_()
        chk(s2.ndim == 0, "tensor squeeze_ all ones")
    end)
    blk("tensor random inplace", function()
        local names = { "normal_", "uniform_", "bernoulli_", "exponential_", "random_", "geometric_", "cauchy_", "log_normal_" }
        for _, name in ipairs(names) do
            local x = SC.zeros({ 8 })
            local ok, e = pcall(function() x[name](x) end)
            chk(ok and x.numel == 8 and finite(x), "tensor random inplace: " .. name, tostring(e))
        end
        local u = SC.zeros({ 16 }); u:uniform_(0, 1)
        local lo, hi = 1, 0
        for _, v in ipairs(u:to_table()) do
            if v < lo then lo = v end
            if v > hi then hi = v end
        end
        chk(lo >= 0 and hi <= 1, "tensor uniform_ range")
    end)
    blk("tensor register_hook", function()
        local x = T({ 2.0 }); x:requires_grad_(true)
        local seen = 0
        local h = x:register_hook(function(g: TypesMod.RuntimeValue) seen += 1; return g end)
        local y = x:mul(x)
        y:backward()
        chk(seen == 1, "tensor register_hook called", tostring(seen))
        chk(x.grad ~= nil and approx(v1(x.grad), 4, 1e-4), "tensor register_hook grad value")
        h.remove()
        local x2 = T({ 3.0 }); x2:requires_grad_(true)
        local seen2 = 0
        local h2 = x2:register_hook(function(g: TypesMod.RuntimeValue) seen2 += 1; return g end)
        h2.remove()
        x2:mul(x2):backward()
        chk(seen2 == 0, "tensor register_hook remove stops calls")
    end)

    -- Unary/binary root math methods
    blk("tensor unary math", function()
        local cases = {
            { "asin", 0.5, math.asin(0.5) },
            { "acos", 0.5, math.acos(0.5) },
            { "atan", 0.5, math.atan(0.5) },
            { "sinh", 0.5, math.sinh(0.5) },
            { "cosh", 0.0, 1.0 },
            { "asinh", 0.5, math.log(0.5 + math.sqrt(1.25)) },
            { "acosh", 2.0, math.log(2.0 + math.sqrt(3.0)) },
            { "atanh", 0.5, 0.5 * math.log(3.0) },
            { "rsqrt", 4.0, 0.5 },
            { "trunc", 2.7, 2.0 },
            { "exp2", 3.0, 8.0 },
            { "deg2rad", 180.0, math.pi },
            { "rad2deg", math.pi, 180.0 },
            { "sinc", 0.0, 1.0 },
        }
        for _, c in ipairs(cases) do
            local x = T({ c[2] })
            local r = x[c[1]](x)
            chk(approx(v1(r), c[3], 1e-3), "tensor math " .. c[1], tostring(v1(r)))
        end
    end)
    blk("tensor binary math", function()
        local function b(name: string, a: number, bValue: number, expected: number)
            local x = T({ a })
            local y = T({ bValue })
            local r = x[name](x, y)
            chk(approx(v1(r), expected, 1e-3), "tensor math " .. name, tostring(v1(r)))
        end
        b("atan2", 1, 1, math.pi / 4)
        b("logaddexp", 0, 0, math.log(2))
        b("hypot", 3, 4, 5)
        b("fmod", 5, 2, 1)
        b("remainder", 5, 2, 1)
        b("copysign", 3, -1, -3)
        b("heaviside", 0, 0.5, 0.5)
        b("ldexp", 0.5, 2, 2)
    end)

    --////////////////////////////////////////////////////////////////////
    -- 3. Model API and hooks
    --////////////////////////////////////////////////////////////////////
    blk("module API surface", function()
        local lin = MMod.Linear.new(2, 2)
        local names = { "to", "float", "double", "half", "bfloat16", "int", "long", "bool", "apply", "modules",
            "named_modules", "named_children", "named_buffers", "get_submodule", "get_parameter", "get_buffer",
            "requires_grad_", "share_memory", "register_forward_pre_hook", "register_forward_hook",
            "register_full_backward_hook", "register_state_dict_hook" }
        for _, n in ipairs(names) do
            chk(type(lin[n]) == "function", "module API exists: " .. n)
        end
    end)
    blk("module dtype conversions", function()
        local lin = MMod.Linear.new(2, 2)
        lin:double()
        local w = lin:get_parameter("weight")
        chk(tostring(w.dtype):find("Float64", 1, true) ~= nil, "module double dtype")
        lin:float()
        chk(tostring(lin:get_parameter("weight").dtype):find("Float32", 1, true) ~= nil, "module float dtype")
        lin:half()
        chk(tostring(lin:get_parameter("weight").dtype):find("Float16", 1, true) ~= nil, "module half dtype")
        lin:bfloat16()
        chk(tostring(lin:get_parameter("weight").dtype):find("BFloat16", 1, true) ~= nil, "module bfloat16 dtype")
        lin:requires_grad_(false)
        lin:double()
        lin:int()
        chk(tostring(lin:get_parameter("weight").dtype):find("Int32", 1, true) ~= nil, "module int dtype")
        lin:long()
        chk(tostring(lin:get_parameter("weight").dtype):find("Int64", 1, true) ~= nil, "module long dtype")
        lin:bool()
        chk(tostring(lin:get_parameter("weight").dtype):find("Bool", 1, true) ~= nil, "module bool dtype")
        lin:float()
        chk(lin:to("float64") == lin, "module to name returns self")
        chk(tostring(lin:get_parameter("weight").dtype):find("Float64", 1, true) ~= nil, "module to float64 dtype")
        chk(lin:to("cpu") == lin, "module to cpu no-op")
        local bad = pcall(function() lin:to("cuda") end)
        chk(not bad, "module to cuda errors")
    end)
    blk("module traversal helpers", function()
        local seq = MMod.Sequential.new({ MMod.Linear.new(2, 3), MMod.Linear.new(3, 1) })
        local mods = seq:modules()
        chk(type(mods) == "table" and #mods >= 3, "module modules count", tostring(#mods))
        local named = seq:named_modules()
        chk(named[""] == seq and named["1"] ~= nil and named["2"] ~= nil, "module named_modules keys")
        local children = seq:named_children()
        local nchild = 0
        for _ in pairs(children) do nchild += 1 end
        chk(nchild == 2, "module named_children count", tostring(nchild))
        chk(seq:get_submodule("1") ~= nil, "module get_submodule child")
        chk(seq:get_parameter("1.weight") ~= nil, "module get_parameter dotted")
        local bn = MMod.BatchNorm2d.new(1)
        local bufs = bn:named_buffers()
        chk(bufs["running_mean"] ~= nil, "module named_buffers lists running_mean")
        chk(bn:get_buffer("running_mean") ~= nil, "module get_buffer")
        chk(bn:share_memory() == bn, "module share_memory returns self")
    end)
    blk("module apply/requires_grad", function()
        local seq = MMod.Sequential.new({ MMod.Linear.new(2, 2), MMod.Linear.new(2, 2) })
        local visits = 0
        seq:apply(function(m: TypesMod.RuntimeValue) visits += 1 end)
        chk(visits >= 3, "module apply visits root and children", tostring(visits))
        seq:requires_grad_(false)
        chk(seq:get_parameter("1.weight").requires_grad == false, "module requires_grad_ false")
        seq:requires_grad_(true)
        chk(seq:get_parameter("1.weight").requires_grad == true, "module requires_grad_ true")
    end)
    blk("module forward pre/post hooks", function()
        local lin = MMod.Linear.new(2, 1)
        local x = T({ { 2, 3 } })
        local zero = T({ { 0, 0 } })
        local base = lin(x)
        local zeroOut = lin(zero)
        local pre, post = 0, 0
        local h1 = lin:register_forward_pre_hook(function(mod: TypesMod.RuntimeValue, args: TypesMod.RuntimeValue)
            pre += 1
        end)
        local h2 = lin:register_forward_hook(function(mod: TypesMod.RuntimeValue, args: TypesMod.RuntimeValue, out: TypesMod.RuntimeValue)
            post += 1
            return out
        end)
        local y = lin(x)
        chk(pre == 1 and post == 1, "module hooks fire once")
        chk(approx(v1(y), v1(base), 1e-4), "module forward output")
        local h3 = lin:register_forward_pre_hook(function(mod: TypesMod.RuntimeValue, args: TypesMod.RuntimeValue)
            return { zero }
        end)
        local y2 = lin(x)
        chk(approx(v1(y2), v1(zeroOut), 1e-4), "module pre hook replaces args", tostring(v1(y2)))
        h3.remove()
        local h4 = lin:register_forward_hook(function(mod: TypesMod.RuntimeValue, args: TypesMod.RuntimeValue, out: TypesMod.RuntimeValue)
            return T({ { 42 } })
        end)
        local y3 = lin(x)
        chk(approx(v1(y3), 42, 1e-4), "module hook replaces output", tostring(v1(y3)))
        h4.remove()
        h1.remove(); h2.remove()
        local preBefore, postBefore = pre, post
        lin(x)
        chk(pre == preBefore and post == postBefore, "module hook remove stops firing")
    end)
    blk("module full backward hook", function()
        local lin = MMod.Linear.new(2, 1)
        local calls = 0
        local seen = false
        local h = lin:register_full_backward_hook(function(mod: TypesMod.RuntimeValue, gin: TypesMod.RuntimeValue, gout: TypesMod.RuntimeValue)
            calls += 1
            if gout ~= nil then seen = true end
        end)
        local x = T({ { 1, 2 } }); x:requires_grad_(true)
        local y = lin(x)
        y:sum():backward()
        chk(calls == 1, "module full backward hook called", tostring(calls))
        chk(seen, "module full backward hook got grad")
        h.remove()
    end)
    blk("module state_dict hook", function()
        local lin = MMod.Linear.new(2, 2)
        local calls = 0
        local h = lin:register_state_dict_hook(function(mod: TypesMod.RuntimeValue, sd: TypesMod.RuntimeValue, prefix: TypesMod.RuntimeValue, meta: TypesMod.RuntimeValue)
            calls += 1
            sd.injected = T({ 1 })
        end)
        local sd = lin:state_dict()
        chk(calls == 1, "module state_dict hook called", tostring(calls))
        chk(sd.injected ~= nil, "module state_dict hook mutation visible")
        h.remove()
        local sd2 = lin:state_dict()
        chk(sd2.injected == nil, "module state_dict hook remove restores")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 4. Functional extras
    --////////////////////////////////////////////////////////////////////
    local functionalNames = {
        "interpolate", "upsample_nearest1d", "upsample_nearest2d", "upsample_nearest3d", "upsample_linear1d",
        "upsample_bilinear2d", "upsample_trilinear3d", "grid_sample", "affine_grid", "pixel_shuffle",
        "pixel_unshuffle", "unfold", "fold", "softmin", "threshold", "hardshrink", "softshrink", "tanhshrink",
        "normalize", "gumbel_softmax", "batch_norm", "instance_norm", "local_response_norm", "dropout1d",
        "dropout2d", "dropout3d", "embedding_bag", "max_unpool1d", "max_unpool2d", "max_unpool3d", "lp_pool1d",
        "lp_pool2d", "lp_pool3d", "fractional_max_pool2d", "fractional_max_pool3d", "multi_margin_loss",
        "soft_margin_loss", "multi_label_margin_loss", "triplet_margin_with_distance_loss",
    }
    for _, name in ipairs(functionalNames) do
        chk(type(F[name]) == "function", "functional fn exists: " .. name)
    end
    blk("functional activation extras", function()
        local x = T({ { 1, 2 }, { 3, 4 } })
        local sm = F.softmin(x, 2)
        local smv = sm:to_table()
        chk(sm.numel == 4 and approx(smv[1] + smv[2], 1, 1e-3), "functional softmin row sums")
        local th = F.threshold(T({ -1, 1 }), 0, 0.5)
        chk(th:to_table()[1] == 0.5 and th:to_table()[2] == 1, "functional threshold")
        local hs = F.hardshrink(T({ -0.1, 1 }), 0.5)
        chk(approx(hs:to_table()[1], 0, 1e-5) and hs:to_table()[2] == 1, "functional hardshrink")
        local ss = F.softshrink(T({ -1, 0, 1 }), 0.5)
        chk(approx(ss:to_table()[1], -0.5, 1e-5) and approx(ss:to_table()[2], 0, 1e-5)
            and approx(ss:to_table()[3], 0.5, 1e-5), "functional softshrink")
        chk(approx(v1(F.tanhshrink(T({ 0 }))), 0, 1e-5), "functional tanhshrink")
        local n = F.normalize(T({ 3, 4 }), 2, 1)
        chk(approx(n:to_table()[1], 0.6, 1e-4) and approx(n:to_table()[2], 0.8, 1e-4), "functional normalize")
        local gs = F.gumbel_softmax(T({ { 1, 2 }, { 3, 4 } }), 1, false, 2)
        chk(gs.numel == 4 and finite(gs), "functional gumbel_softmax")
    end)
    blk("functional norm/dropout extras", function()
        local x = T({ { 1.0, 2.0 }, { 3.0, 4.0 } })
        local bn = F.batch_norm(x, nil, nil, nil, nil, true)
        chk(bn.numel == 4 and approx(bn:mean():to_table()[1], 0, 1e-4), "functional batch_norm mean", tostring(bn:mean():to_table()[1]))
        local rm = T({ 0.0, 0.0 }); local rv = T({ 1.0, 1.0 })
        local bnE = F.batch_norm(x, rm, rv, nil, nil, false)
        chk(approx(bnE:to_table()[1], 1 / math.sqrt(1 + 1e-5), 1e-3), "functional batch_norm eval")
        local inp = T({ { { 1, 2 }, { 3, 4 } } }):reshape({ 1, 1, 2, 2 })
        chk(F.instance_norm(inp, nil, nil, nil, nil, true).numel == 4, "functional instance_norm")
        chk(F.local_response_norm(T({ { { { 1, 2 }, { 3, 4 } } } }):reshape({ 1, 1, 2, 2 }), 2).numel == 4,
            "functional local_response_norm")
        local one = T({ { 1, 2, 3, 4 } })
        chk(F.dropout1d(one, 0.5, false):to_table()[1] == 1, "functional dropout1d eval")
        local img = SC.ones({ 1, 2, 2, 2 })
        chk(F.dropout2d(img, 0.5, false):to_table()[1] == 1, "functional dropout2d eval")
        local vol = SC.ones({ 1, 2, 2, 2, 2 })
        chk(F.dropout3d(vol, 0.5, false):to_table()[1] == 1, "functional dropout3d eval")
    end)
    blk("functional embedding bag", function()
        local w = T({ { 1, 0 }, { 0, 1 }, { 2, 2 } })
        local out = F.embedding_bag(T({ 1, 3 }), w, T({ 0 }))
        chk(out ~= nil and out.numel == 2, "functional embedding_bag sum numel", tostring(out and out.numel))
        chk(approx(out:to_table()[1], 3, 1e-4) and approx(out:to_table()[2], 2, 1e-4), "functional embedding_bag sum values")
    end)
    blk("functional interpolation/vision", function()
        local x2 = T({ { 1.0, 2.0 }, { 3.0, 4.0 } })
        local n4 = x2:reshape({ 1, 1, 2, 2 })
        chk(F.interpolate(n4, { 4, 4 }, nil, "nearest").shape[3] == 4, "functional interpolate nearest")
        local bl = F.interpolate(n4, { 4, 4 }, nil, "bilinear")
        chk(bl.numel == 16 and finite(bl), "functional interpolate bilinear")
        local bic = F.interpolate(n4, { 4, 4 }, nil, "bicubic")
        chk(bic.numel == 16 and bic.shape[3] == 4, "functional interpolate bicubic")
        local x1 = T({ 1, 2, 3, 4 }):reshape({ 1, 1, 4 })
        chk(F.interpolate(x1, nil, 2, "linear").shape[3] == 8, "functional interpolate linear 1d")
        local x3 = SC.ones({ 1, 1, 2, 2, 2 })
        chk(F.interpolate(x3, { 2, 2, 2 }, nil, "trilinear").numel == 8, "functional interpolate trilinear")
        chk(F.upsample_nearest1d(x1, { 8 }).shape[3] == 8, "functional upsample_nearest1d")
        chk(F.upsample_nearest2d(n4, { 4, 4 }).shape[3] == 4, "functional upsample_nearest2d")
        chk(F.upsample_nearest3d(x3, { 3, 3, 3 }).numel == 27, "functional upsample_nearest3d")
        chk(F.upsample_linear1d(x1, { 8 }, false).shape[3] == 8, "functional upsample_linear1d")
        chk(F.upsample_bilinear2d(n4, { 4, 4 }, false).numel == 16, "functional upsample_bilinear2d")
        chk(F.upsample_trilinear3d(x3, { 2, 2, 2 }, false).numel == 8, "functional upsample_trilinear3d")
        local ps = F.pixel_shuffle(SC.ones({ 1, 4, 2, 2 }), 2)
        chk(ps.shape[2] == 1 and ps.shape[3] == 4 and ps.shape[4] == 4, "functional pixel_shuffle")
        local pu = F.pixel_unshuffle(ps, 2)
        chk(pu.shape[2] == 4 and pu.shape[3] == 2, "functional pixel_unshuffle")
        local unf = F.unfold(SC.ones({ 1, 1, 3, 3 }), 2)
        chk(unf.shape[2] == 4 and unf.shape[3] == 4, "functional unfold shape")
        local folded = F.fold(unf, { 3, 3 }, 2)
        chk(folded.shape[1] == 1 and folded.shape[2] == 1 and folded.shape[3] == 3, "functional fold shape")
        local grid = F.affine_grid(T({ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 } } }), { 1, 1, 2, 2 })
        chk(grid.numel == 8 and grid.shape[4] == 2, "functional affine_grid shape")
        local sampled = F.grid_sample(n4, grid, "bilinear", "zeros", false)
        chk(sampled.numel == 4 and finite(sampled), "functional grid_sample")
        chk(F.grid_sample(n4, grid, "nearest", "border", false).numel == 4, "functional grid_sample nearest border")
    end)
    blk("functional pooling extras", function()
        chk(F.lp_pool1d(SC.ones({ 1, 1, 4 }), 1, 2).numel == 2, "functional lp_pool1d")
        local p2 = F.lp_pool2d(SC.ones({ 1, 1, 2, 2 }), 2, 2)
        chk(p2.numel == 1 and approx(v1(p2), 2, 1e-3), "functional lp_pool2d", tostring(v1(p2)))
        local p3 = F.lp_pool3d(SC.ones({ 1, 1, 2, 2, 2 }), 2, 2)
        chk(p3.numel == 1 and approx(v1(p3), math.sqrt(8), 1e-3), "functional lp_pool3d", tostring(v1(p3)))
        local up = F.max_unpool1d(T({ 1, 2 }):reshape({ 1, 1, 2 }), T({ 1, 2 }):reshape({ 1, 1, 2 }), 2, 2, 0, { 4 })
        local upv = up:to_table()
        chk(up.numel == 4 and upv[1] == 1 and upv[2] == 2 and upv[3] == 0 and upv[4] == 0,
            "functional max_unpool1d values", table.concat(upv, ","))
        local fm = F.fractional_max_pool2d(SC.ones({ 1, 1, 2, 2 }), 2, { 1, 1 })
        chk(fm.shape[1] == 1 and fm.shape[2] == 1 and fm.shape[3] == 1 and fm.shape[4] == 1 and v1(fm) == 1,
            "functional fractional_max_pool2d shape", table.concat(fm.shape, "x"))
        local fm3 = F.fractional_max_pool3d(SC.ones({ 1, 1, 2, 2, 2 }), 2, { 1, 1, 1 })
        chk(fm3.shape[1] == 1 and fm3.shape[2] == 1 and fm3.shape[3] == 1 and fm3.shape[4] == 1
            and fm3.shape[5] == 1 and v1(fm3) == 1,
            "functional fractional_max_pool3d shape", table.concat(fm3.shape, "x"))
    end)
    blk("functional loss extras", function()
        local mm = F.multi_margin_loss(T({ { 1, 2, 3 } }), T({ 2 }))
        chk(approx(v1(mm), 2 / 3, 1e-3), "functional multi_margin_loss value", tostring(v1(mm)))
        local sm = F.soft_margin_loss(T({ 0.5 }), T({ 1 }))
        chk(approx(v1(sm), math.log(1 + math.exp(-0.5)), 1e-3), "functional soft_margin_loss value", tostring(v1(sm)))
        local ml = F.multi_label_margin_loss(T({ { 1, 0.5, -1 } }), T({ { 1, 3, 0 } }))
        chk(finite(ml) and ml.numel == 1, "functional multi_label_margin_loss finite")
        local tr = F.triplet_margin_with_distance_loss(
            T({ { 1, 0 } }), T({ { 2, 0 } }), T({ { 0, 1 } }))
        chk(approx(v1(tr), 1 + 1 - math.sqrt(2), 1e-3), "functional triplet_margin_with_distance_loss value", tostring(v1(tr)))
    end)

    --////////////////////////////////////////////////////////////////////
    -- 5. Distributions, constraints, transforms
    --////////////////////////////////////////////////////////////////////
    local Dist = SC.distributions
    local distNames = { "Distribution", "Normal", "Uniform", "Bernoulli", "Categorical", "Exponential", "Beta",
        "Gamma", "Laplace", "Cauchy", "Chi2", "StudentT", "Poisson", "Multinomial", "MultivariateNormal",
        "Dirichlet", "Independent" }
    for _, name in ipairs(distNames) do
        chk(type(Dist[name]) == "table", "distribution class exists: " .. name)
    end
    blk("normal distribution numerics", function()
        local d = Dist.Normal.new(T({ 0.0 }), T({ 1.0 }))
        chk(d:sample().numel == 1, "normal sample numel")
        chk(approx(v1(d:log_prob(T({ 0.0 }))), -0.5 * math.log(2 * math.pi), 1e-3), "normal log_prob 0")
        chk(approx(v1(d:entropy()), 0.5 * math.log(2 * math.pi * math.e), 1e-3), "normal entropy")
        chk(approx(v1(d:mean()), 0, 1e-5), "normal mean")
        chk(approx(v1(d:variance()), 1, 1e-5), "normal variance")
        chk(approx(v1(d:stddev()), 1, 1e-5), "normal stddev")
        chk(approx(v1(d:cdf(T({ 0.0 }))), 0.5, 1e-3), "normal cdf 0")
    end)
    blk("uniform distribution numerics", function()
        local d = Dist.Uniform.new(T({ 0.0 }), T({ 1.0 }))
        chk(d:sample().numel == 1, "uniform sample numel")
        chk(approx(v1(d:log_prob(T({ 0.5 }))), 0, 1e-4), "uniform log_prob")
        chk(approx(v1(d:entropy()), 0, 1e-4), "uniform entropy")
        chk(approx(v1(d:mean()), 0.5, 1e-4), "uniform mean")
        chk(approx(v1(d:variance()), 1 / 12, 1e-4), "uniform variance")
        chk(approx(v1(d:cdf(T({ 0.5 }))), 0.5, 1e-4), "uniform cdf")
    end)
    blk("bernoulli distribution numerics", function()
        local d = Dist.Bernoulli.new(T({ 0.5 }))
        chk(d:sample().numel == 1, "bernoulli sample numel")
        chk(approx(v1(d:log_prob(T({ 1.0 }))), math.log(0.5), 1e-3), "bernoulli log_prob")
        chk(approx(v1(d:entropy()), math.log(2), 1e-3), "bernoulli entropy")
        chk(approx(v1(d:mean()), 0.5, 1e-4), "bernoulli mean")
        chk(approx(v1(d:variance()), 0.25, 1e-4), "bernoulli variance")
    end)
    blk("categorical distribution", function()
        local d = Dist.Categorical.new(T({ { 0.25, 0.75 } }))
        chk(d:sample().numel == 1, "categorical sample numel")
        local clp = d:log_prob(T({ 1 }))
        chk(clp.numel == 1 and approx(v1(clp), math.log(0.75), 1e-3), "categorical log_prob value")
        chk(approx(v1(d:entropy()), -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)), 1e-3), "categorical entropy")
        local dp = Dist.Categorical.new(T({ { 0.25, 0.75 } }), true)
        chk(finite(dp:log_prob(T({ 1 }))), "categorical from logits")
    end)
    blk("exponential distribution numerics", function()
        local d = Dist.Exponential.new(T({ 1.0 }))
        chk(d:sample().numel == 1, "exponential sample")
        chk(approx(v1(d:log_prob(T({ 1.0 }))), -1, 1e-3), "exponential log_prob")
        chk(approx(v1(d:entropy()), 1, 1e-3), "exponential entropy")
        chk(approx(v1(d:mean()), 1, 1e-4), "exponential mean")
        chk(approx(v1(d:variance()), 1, 1e-4), "exponential variance")
        chk(approx(v1(d:cdf(T({ 1.0 }))), 1 - math.exp(-1), 1e-3), "exponential cdf")
    end)
    blk("beta/gamma distributions", function()
        local b = Dist.Beta.new(T({ 2.0 }), T({ 2.0 }))
        chk(b:sample().numel == 1, "beta sample")
        chk(approx(v1(b:mean()), 0.5, 1e-4), "beta mean")
        chk(finite(b:entropy()), "beta entropy finite")
        chk(finite(b:log_prob(T({ 0.5 }))), "beta log_prob finite")
        local g = Dist.Gamma.new(T({ 2.0 }), T({ 1.0 }))
        chk(g:sample().numel == 1, "gamma sample")
        chk(approx(v1(g:mean()), 2, 1e-4), "gamma mean")
        chk(approx(v1(g:variance()), 2, 1e-4), "gamma variance")
        chk(approx(v1(g:entropy()), 2 - 0.4227843351, 1e-3), "gamma entropy")
    end)
    blk("laplace/cauchy distributions", function()
        local l = Dist.Laplace.new(T({ 0.0 }), T({ 1.0 }))
        chk(l:sample().numel == 1, "laplace sample")
        chk(approx(v1(l:entropy()), math.log(2 * math.e), 1e-3), "laplace entropy")
        chk(approx(v1(l:variance()), 2, 1e-4), "laplace variance")
        chk(finite(l:log_prob(T({ 1.0 }))), "laplace log_prob finite")
        local c = Dist.Cauchy.new(T({ 0.0 }), T({ 1.0 }))
        chk(c:sample().numel == 1, "cauchy sample")
        chk(approx(v1(c:entropy()), math.log(4 * math.pi), 1e-3), "cauchy entropy")
        chk(finite(c:log_prob(T({ 1.0 }))), "cauchy log_prob finite")
    end)
    blk("chi2/student-t distributions", function()
        local c2 = Dist.Chi2.new(T({ 2.0 }))
        chk(c2:sample().numel == 1, "chi2 sample")
        chk(approx(v1(c2:mean()), 2, 1e-4), "chi2 mean")
        chk(approx(v1(c2:variance()), 4, 1e-4), "chi2 variance")
        chk(approx(v1(c2:entropy()), 1 + math.log(2), 1e-3), "chi2 entropy")
        local st = Dist.StudentT.new(T({ 5.0 }))
        chk(st:sample().numel == 1, "student_t sample")
        chk(finite(st:entropy()), "student_t entropy finite")
        chk(finite(st:log_prob(T({ 1.0 }))), "student_t log_prob finite")
    end)
    blk("poisson/multinomial", function()
        local p = Dist.Poisson.new(T({ 2.0 }))
        chk(p:sample().numel == 1, "poisson sample")
        chk(approx(v1(p:mean()), 2, 1e-4), "poisson mean")
        chk(approx(v1(p:variance()), 2, 1e-4), "poisson variance")
        chk(approx(v1(p:log_prob(T({ 0 }))), -2, 1e-3), "poisson log_prob 0")
        local m = Dist.Multinomial.new(2, T({ 0.5, 0.5 }))
        local s = m:sample()
        chk(s.numel == 2, "multinomial sample numel")
        chk(approx(s:sum():to_table()[1], 2, 1e-4), "multinomial sample total")
        chk(finite(m:log_prob(T({ 1, 1 }))), "multinomial log_prob finite")
    end)
    blk("multivariate normal", function()
        local d = Dist.MultivariateNormal.new(T({ 0.0, 0.0 }), T({ { 1.0, 0.0 }, { 0.0, 1.0 } }))
        chk(d:sample().numel == 2, "mvn sample numel")
        chk(approx(v1(d:log_prob(T({ 0.0, 0.0 }))), -math.log(2 * math.pi), 1e-3), "mvn log_prob 0")
        chk(approx(v1(d:entropy()), math.log(2 * math.pi * math.e), 1e-3), "mvn entropy")
        chk(approx(v1(d:mean():reshape({ 2 }):sum()), 0, 1e-4), "mvn mean sum")
        chk((d:mean()).numel == 2, "mvn mean numel")
    end)
    blk("dirichlet/independent", function()
        local d = Dist.Dirichlet.new(T({ 1.0, 1.0, 1.0 }))
        local s = d:sample()
        chk(s.numel == 3 and approx(s:sum():to_table()[1], 1, 1e-3), "dirichlet sample simplex")
        local mean = d:mean()
        chk(approx(mean:to_table()[1], 1 / 3, 1e-3), "dirichlet mean")
        chk(finite(d:entropy()), "dirichlet entropy finite")
        local ind = Dist.Independent.new(Dist.Normal.new(T({ 0.0, 0.0 }), T({ 1.0, 1.0 })), 1)
        chk(ind:sample().numel == 2, "independent sample numel")
        chk(approx(v1(ind:log_prob(T({ 0.0, 0.0 }))), -math.log(2 * math.pi), 1e-3), "independent log_prob")
        chk(approx(v1(ind:entropy()), math.log(2 * math.pi * math.e), 1e-3), "independent entropy")
    end)
    blk("constraints", function()
        local C = SC.constraints
        chk(C.boolean:check(T({ 0, 1 })) == true and C.boolean:check(T({ 2 })) == false, "constraint boolean")
        chk(C.real:check(T({ 1 })) == true, "constraint real")
        chk(C.real:check(T({ 0 })) == true, "constraint real zero")
        chk(C.positive:check(T({ 1 })) == true and C.positive:check(T({ 0 })) == false, "constraint positive")
        chk(C.nonnegative:check(T({ 0 })) == true and C.nonnegative:check(T({ -1 })) == false, "constraint nonnegative")
        chk(C.unit_interval:check(T({ 0.5 })) == true and C.unit_interval:check(T({ 2 })) == false, "constraint unit_interval")
        chk(C.simplex:check(T({ 0.2, 0.8 })) == true and C.simplex:check(T({ 0.5, 0.8 })) == false, "constraint simplex")
        chk(C.symmetric:check(T({ { 1, 2 }, { 2, 1 } })) == true
            and C.symmetric:check(T({ { 1, 2 }, { 3, 1 } })) == false, "constraint symmetric")
        chk(C.lower_cholesky:check(T({ { 2, 0 }, { 1, 1 } })) == true
            and C.lower_cholesky:check(T({ { 2, 1 }, { 0, 1 } })) == false, "constraint lower_cholesky")
        local gt = C.greater_than(0)
        chk(gt:check(T({ 1 })) == true and gt:check(T({ 0 })) == false, "constraint greater_than")
        local iv = C.interval(0, 1)
        chk(iv:check(T({ 0.5 })) == true and iv:check(T({ 2 })) == false, "constraint interval")
    end)
    blk("transforms", function()
        local Tr = SC.transforms
        local id = Tr.IdentityTransform.new()
        chk(id:forward(2) == 2 and id:inverse(2) == 2, "transform identity")
        chk(approx(id:log_abs_det_jacobian(1, 1), 0, 1e-6), "transform identity lad")
        local ex = Tr.ExpTransform.new()
        chk(approx(ex:forward(1), math.exp(1), 1e-4), "transform exp forward")
        chk(approx(ex:inverse(2), math.log(2), 1e-4), "transform exp inverse")
        chk(approx(ex:log_abs_det_jacobian(0, 2), math.log(2), 1e-4), "transform exp lad")
        local sg = Tr.SigmoidTransform.new()
        chk(approx(sg:forward(0), 0.5, 1e-4), "transform sigmoid forward")
        chk(approx(sg:inverse(0.5), 0, 1e-4), "transform sigmoid inverse")
        chk(approx(sg:log_abs_det_jacobian(-1, 0.5), math.log(0.25), 1e-4), "transform sigmoid lad")
        local th = Tr.TanhTransform.new()
        chk(approx(th:forward(0), 0, 1e-4), "transform tanh forward")
        chk(approx(th:inverse(0), 0, 1e-4), "transform tanh inverse")
        chk(approx(th:log_abs_det_jacobian(0, 0.5), math.log(0.75), 1e-4), "transform tanh lad")
        local sp = Tr.SoftplusTransform.new()
        chk(approx(sp:forward(0), math.log(2), 1e-4), "transform softplus forward")
        chk(approx(sp:inverse(math.log(2)), 0, 1e-4), "transform softplus inverse")
        chk(finite(sp:log_abs_det_jacobian(0, math.log(2))), "transform softplus lad finite")
        local af = Tr.AffineTransform.new(1, 2)
        chk(approx(af:forward(3), 7, 1e-4), "transform affine forward")
        chk(approx(af:inverse(7), 3, 1e-4), "transform affine inverse")
        chk(approx(af:log_abs_det_jacobian(0, 7), math.log(2), 1e-4), "transform affine lad")
        local cmp = Tr.ComposeTransform.new({ Tr.ExpTransform.new(), Tr.AffineTransform.new(0, 2) })
        chk(approx(cmp:forward(1), 2 * math.e, 1e-3), "transform compose forward")
        chk(approx(cmp:inverse(2 * math.e), 1, 1e-3), "transform compose inverse")
        chk(approx(cmp:log_abs_det_jacobian(1, 2 * math.e), 1 + math.log(2), 1e-3), "transform compose lad")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 6. Autograd / func / amp / testing
    --////////////////////////////////////////////////////////////////////
    blk("autograd grad API", function()
        local x = T({ 2.0 }); x:requires_grad_(true)
        local y = x:mul(x):mul(x)
        local g = SC.autograd.grad(y, x)
        chk(approx(v1(g), 12, 1e-4), "autograd grad single", tostring(v1(g)))
        local a = T({ 2.0 }); a:requires_grad_(true)
        local b = T({ 3.0 }); b:requires_grad_(true)
        local z = a:mul(b)
        local grads = SC.autograd.grad(z, { a, b })
        chk(#grads == 2 and approx(v1(grads[1]), 3, 1e-4) and approx(v1(grads[2]), 2, 1e-4),
            "autograd grad multiple inputs")
        local unused = T({ 1.0 }); unused:requires_grad_(true)
        local gu = SC.autograd.grad(z, unused, nil, { allow_unused = true })
        chk(gu == nil, "autograd grad allow_unused nil")
        local bad = pcall(function() SC.autograd.grad(z, unused) end)
        chk(not bad, "autograd grad unused errors by default")
        local x2 = T({ 3.0 }); x2:requires_grad_(true)
        SC.autograd.backward(x2:mul(x2):sum())
        chk(x2.grad ~= nil and approx(v1(x2.grad), 6, 1e-4), "autograd backward leaf grad")
    end)
    blk("autograd custom Function", function()
        local Fn = SC.autograd.Function.new(function(ctx: TypesMod.RuntimeValue, a: TypesMod.RuntimeValue)
            ctx.save_for_backward(a)
            return a:mul(a)
        end, function(ctx: TypesMod.RuntimeValue, grad: TypesMod.RuntimeValue)
            local a = ctx.saved_tensors[1]
            return a:mul(2):mul(grad)
        end)
        local z = T({ 3.0 }); z:requires_grad_(true)
        local out = Fn:apply(z)
        local gz = SC.autograd.grad(out, z)
        chk(approx(v1(gz), 6, 1e-4), "autograd Function apply grad", tostring(v1(gz)))
        local Fn2 = SC.autograd.Function.new(function(ctx: TypesMod.RuntimeValue, a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue)
            ctx.needsFirst = ctx.needs_input_grad[1]
            return a:mul(b)
        end, function(ctx: TypesMod.RuntimeValue, grad: TypesMod.RuntimeValue)
            return grad, grad
        end)
        local p = T({ 2.0 }); p:requires_grad_(true)
        local q = T({ 3.0 }); q:requires_grad_(true)
        local o2 = Fn2:apply(p, q)
        chk(o2.numel == 1 and approx(v1(o2), 6, 1e-4), "autograd Function two inputs forward")
        local g2 = SC.autograd.grad(o2, { p, q })
        chk(#g2 == 2 and approx(v1(g2[1]), 1, 1e-4), "autograd Function two inputs grad")
        local o3 = SC.autograd.Function.apply(function(ctx: TypesMod.RuntimeValue, a: TypesMod.RuntimeValue) return a:mul(3) end,
            function(ctx: TypesMod.RuntimeValue, grad: TypesMod.RuntimeValue) return grad:mul(3) end, z)
        local g3 = SC.autograd.grad(o3, z)
        chk(approx(v1(g3), 3, 1e-4), "autograd Function static apply grad")
    end)
    blk("autograd gradcheck/anomaly", function()
        chk(SC.autograd.gradcheck(function(x: TypesMod.RuntimeValue) return x:pow(3):sum() end, T({ 1.5, -0.5 })) == true,
            "gradcheck cubic passes")
        local x64 = SC.tensor({ 1.5, -0.5 }, nil, nil, SC.Types.Enums.DType.Float64)
        chk(SC.autograd.gradcheck(function(x: TypesMod.RuntimeValue) return x:pow(3):sum() end, x64) == true,
            "gradcheck cubic float64 passes")
        local badFn = SC.autograd.Function.new(function(ctx: TypesMod.RuntimeValue, x: TypesMod.RuntimeValue) return x:mul(x) end,
            function(ctx: TypesMod.RuntimeValue, grad: TypesMod.RuntimeValue) return grad:mul(3) end)
        local badOk = pcall(function()
            SC.autograd.gradcheck(function(x: TypesMod.RuntimeValue) return badFn:apply(x):sum() end, T({ 2.0 }))
        end)
        chk(not badOk, "gradcheck wrong backward fails")
        local ran = false
        local res = SC.autograd.detect_anomaly(function() ran = true; return 7 end)
        chk(ran and res == 7, "detect_anomaly runs function")
    end)
    blk("func transforms", function()
        local g = SC.func.grad(function(x: TypesMod.RuntimeValue) return x:pow(2):sum() end)
        chk(approx(v1(g(T({ 3.0 }))), 6, 1e-4), "func grad")
        local v, gg = SC.func.value_and_grad(function(x: TypesMod.RuntimeValue) return x:pow(2):sum() end)(T({ 3.0 }))
        chk(approx(v1(v), 9, 1e-4) and approx(v1(gg), 6, 1e-4), "func value_and_grad")
        local gv, vv = SC.func.grad_and_value(function(x: TypesMod.RuntimeValue) return x:pow(2):sum() end)(T({ 3.0 }))
        chk(approx(v1(gv), 6, 1e-4) and approx(v1(vv), 9, 1e-4), "func grad_and_value")
        local g2 = SC.func.grad(function(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue) return a:mul(b):sum() end, 2)
        chk(approx(v1(g2(T({ 2.0 }), T({ 5.0 }))), 2, 1e-4), "func grad argnums 2")
        local gpair = SC.func.grad(function(a: TypesMod.RuntimeValue, b: TypesMod.RuntimeValue) return a:mul(b):sum() end, { 1, 2 })
        local gs = gpair(T({ 2.0 }), T({ 5.0 }))
        chk(type(gs) == "table" and #gs == 2 and approx(v1(gs[1]), 5, 1e-3) and approx(v1(gs[2]), 2, 1e-3),
            "func grad argnums table")
    end)
    blk("func jacrev/hessian/vmap", function()
        local jr = SC.func.jacrev(function(x: TypesMod.RuntimeValue) return x:mul(2) end)(T({ 1, 2 }))
        chk(jr.numel == 4 and approx(jr:to_table()[1], 2, 1e-4) and approx(jr:to_table()[4], 2, 1e-4),
            "func jacrev linear")
        local H = SC.func.hessian(function(x: TypesMod.RuntimeValue) return x:pow(2):sum() end)(T({ 1.0, 2.0 }))
        chk(H.numel == 4 and H.shape[1] == 2 and H.shape[2] == 2, "func hessian shape")
        chk(H:to_table()[1] == 2 and H:to_table()[4] == 2 and H:to_table()[2] == 0, "func hessian values")
        local vm = SC.func.vmap(function(x: TypesMod.RuntimeValue) return x:mul(x) end, { in_dims = 1, out_dims = 1 })(T({ { 1, 2 }, { 3, 4 } }))
        chk(vm.shape[1] == 2 and vm.shape[2] == 2, "func vmap shape")
        chk(vm:to_table()[1] == 1 and vm:to_table()[4] == 16, "func vmap values")
    end)
    blk("func functional_call", function()
        local lin = MMod.Linear.new(2, 3)
        local x = T({ { 1, 2 } })
        local expected = lin(x)
        local out = SC.func.functional_call(lin, { weight = lin:get_parameter("weight"), bias = lin:get_parameter("bias") }, x)
        local e, o = expected:to_table(), out:to_table()
        chk(#e == 3 and #o == 3, "func functional_call numel")
        local close = true
        for i = 1, 3 do
            if not approx(e[i], o[i], 1e-4) then close = false end
        end
        chk(close, "func functional_call matches module")
    end)
    blk("amp autocast", function()
        local insideEnabled, insideFlag = false, false
        local r = SC.amp.autocast(function()
            insideEnabled = SC.amp.is_autocast_enabled()
            return 5
        end, { dtype = "float16" })
        chk(r == 5 and insideEnabled == true, "amp autocast enabled inside")
        chk(SC.amp.is_autocast_enabled() == false, "amp autocast restores disabled")
        local nested = SC.amp.autocast(function()
            SC.amp.autocast(function() insideFlag = SC.amp.is_autocast_enabled() end, { enabled = false })
            return SC.amp.is_autocast_enabled()
        end)
        chk(nested == true and insideFlag == false, "amp autocast nested disabled")
        local errOk = pcall(function()
            SC.amp.autocast(function() error("boom") end)
        end)
        chk(not errOk and SC.amp.is_autocast_enabled() == false, "amp autocast restores after error")
        SC.amp.set_autocast_dtype("bfloat16")
        chk(tostring(SC.amp.get_autocast_dtype()):find("BFloat16", 1, true) ~= nil, "amp get/set dtype")
        SC.amp.set_autocast_dtype("float16")
        chk(tostring(SC.amp.get_autocast_dtype()):find("Float16", 1, true) ~= nil, "amp set dtype float16")
        SC.amp.set_autocast_enabled(true)
        chk(SC.amp.is_autocast_enabled() == true, "amp set enabled true")
        SC.amp.set_autocast_enabled(false)
        chk(SC.amp.is_autocast_enabled() == false, "amp set enabled false")
    end)
    blk("grad scaler", function()
        local scaler = SC.amp.GradScaler.new({ init_scale = 8, growth_interval = 2 })
        chk(scaler:is_enabled() == true, "scaler enabled")
        chk(scaler:get_scale() == 8, "scaler init scale")
        scaler:set_scale(4)
        chk(scaler:get_scale() == 4, "scaler set_scale")
        local p = T({ 3.0 }); p:requires_grad_(true)
        local opt = OPT.SGD({ p }, { lr = 0.1 })
        local loss = scaler:scale(p:mul(p):sum())
        chk(approx(v1(loss), 36, 1e-3), "scaler scale multiplies loss", tostring(v1(loss)))
        loss:backward()
        scaler:step(opt)
        chk(p.grad ~= nil and approx(v1(p.grad), 6, 1e-3), "scaler step unscales grads", tostring(p.grad and v1(p.grad)))
        chk(approx(v1(p), 3 - 0.6, 1e-3), "scaler step applies optimizer", tostring(v1(p)))
        scaler:update()
        chk(scaler:get_scale() == 4, "scaler no growth before interval")
        p:zero_grad()
        local loss2 = scaler:scale(p:mul(p):sum())
        loss2:backward()
        scaler:step(opt)
        scaler:update()
        chk(scaler:get_scale() == 8, "scaler grows at interval", tostring(scaler:get_scale()))
        local state = scaler:state_dict()
        local s2 = SC.amp.GradScaler.new({ init_scale = 2 })
        s2:load_state_dict(state)
        chk(s2:get_scale() == 8, "scaler state_dict roundtrip")
        local p3 = T({ 2.0 }); p3:requires_grad_(true)
        rawset(p3, "grad", T({ math.huge }))
        local before = scaler:get_scale()
        local r = scaler:step({ _params = { p3 }, step = function() error("must not step") end })
        chk(r == nil, "scaler skips step on nonfinite grad")
        scaler:update()
        chk(approx(scaler:get_scale(), before * 0.5, 1e-5), "scaler backs off on nonfinite", tostring(scaler:get_scale()))
        local dis = SC.amp.GradScaler.new({ enabled = false, init_scale = 10 })
        chk(dis:is_enabled() == false, "scaler disabled flag")
        local q = T({ 2.0 })
        chk(dis:scale(q) == q, "scaler disabled scale no-op")
        local called = false
        local p4 = T({ 1.0 })
        local fakeOpt = { _params = { p4 }, step = function() called = true; return "stepped" end }
        chk(dis:step(fakeOpt) == "stepped" and called, "scaler disabled steps optimizer")
        local closureCalled = false
        local s3 = SC.amp.GradScaler.new({ init_scale = 2 })
        local stepOpt = { _params = { p4 }, step = function() return "closure-step" end }
        local res = s3:step(stepOpt, function() closureCalled = true end)
        chk(closureCalled and res == "closure-step", "scaler step runs closure")
    end)
    blk("testing assertions", function()
        local a = T({ 1.0, 2.0 })
        chk(SC.testing.assert_close(a, T({ 1.0, 2.0000001 })) == true, "testing assert_close near")
        chk(SC.testing.assert_close(1.0, 1.0000001) == true, "testing assert_close numbers")
        chk(not pcall(function() SC.testing.assert_close(a, T({ 1.0, 3.0 })) end), "testing assert_close far fails")
        chk(not pcall(function() SC.testing.assert_close(a, T({ 1.0, 2.0 }, nil, nil, SC.Types.Enums.DType.Float64)) end),
            "testing assert_close dtype mismatch fails")
        chk(SC.testing.assert_close(a, T({ 1.0, 2.0 }, nil, nil, SC.Types.Enums.DType.Float64), { check_dtype = false }) == true,
            "testing assert_close check_dtype false")
        chk(not pcall(function() SC.testing.assert_close(T({ 1, 2 }), T({ 1, 2, 3 })) end),
            "testing assert_close shape mismatch fails")
        chk(pcall(function() SC.testing.assert_close(a, T({ 1.0, 3.0 }), { atol = 5.0, rtol = 0 }) end) == true,
            "testing assert_close custom atol")
        chk(SC.testing.assert_equal(a, T({ 1.0, 2.0 })) == true, "testing assert_equal exact")
        chk(not pcall(function() SC.testing.assert_equal(a, T({ 1.0, 2.0001 })) end), "testing assert_equal difference fails")
        chk(not pcall(function() SC.testing.assert_equal(a, T({ 1.0, 2.0 }, nil, nil, SC.Types.Enums.DType.Float64)) end),
            "testing assert_equal dtype mismatch fails")
        chk(pcall(function() SC.testing.assert_equal(1, 1) end) == true, "testing assert_equal numbers")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 7. nn.utils, swa_utils, optimizers
    --////////////////////////////////////////////////////////////////////
    blk("nn.utils prune", function()
        local P = U.prune
        chk(type(P.random_unstructured) == "function" and type(P.l1_unstructured) == "function"
            and type(P.ln_structured) == "function" and type(P.custom_from_mask) == "function"
            and type(P.remove) == "function" and type(P.is_pruned) == "function", "prune API exists")
        local m1 = MMod.Linear.new(2, 4)
        P.random_unstructured(m1, "weight", 0.5)
        chk(P.is_pruned(m1) == true, "prune random_unstructured marks pruned")
        chk(m1:get_buffer("weight_mask") ~= nil, "prune stores weight_mask buffer")
        local zeros = 0
        for _, v in ipairs(m1:get_parameter("weight"):to_table()) do if v == 0 then zeros += 1 end end
        chk(zeros >= 4, "prune random_unstructured zeroes half", tostring(zeros))
        P.remove(m1, "weight")
        chk(P.is_pruned(m1) == false, "prune remove clears mask")
        local m2 = MMod.Linear.new(2, 4)
        P.l1_unstructured(m2, "weight", 0.25)
        chk(P.is_pruned(m2) == true, "prune l1_unstructured marks pruned")
        local zeros2 = 0
        for _, v in ipairs(m2:get_parameter("weight"):to_table()) do if v == 0 then zeros2 += 1 end end
        chk(zeros2 >= 2, "prune l1_unstructured zeroes quarter", tostring(zeros2))
        local m3 = MMod.Linear.new(2, 4)
        P.ln_structured(m3, "weight", 0.5, 2, 1)
        chk(P.is_pruned(m3) == true, "prune ln_structured marks pruned")
        local m4 = MMod.Linear.new(2, 2)
        P.custom_from_mask(m4, "weight", T({ { 1, 0 }, { 0, 1 } }))
        chk(P.is_pruned(m4) == true, "prune custom_from_mask marks pruned")
        local zeros4 = 0
        for _, v in ipairs(m4:get_parameter("weight"):to_table()) do if v == 0 then zeros4 += 1 end end
        chk(zeros4 == 2, "prune custom_from_mask zeroes masked entries", tostring(zeros4))
    end)
    blk("nn.utils parametrize", function()
        local par = U.parametrize
        chk(type(par.register_parametrization) == "function" and type(par.is_parametrized) == "function"
            and type(par.remove_parametrizations) == "function", "parametrize API exists")
        local lin = MMod.Linear.new(4, 2)
        local before = lin(T({ { 1, 2, 3, 4 } })):to_table()
        local h = par.register_parametrization(lin, "weight", function(w: TypesMod.RuntimeValue) return w end)
        chk(par.is_parametrized(lin) == true and par.is_parametrized(lin, "weight") == true,
            "parametrize marks module parameterized")
        local out = lin(T({ { 1, 2, 3, 4 } })):to_table()
        local same = true
        for i = 1, 2 do if not approx(before[i], out[i], 1e-4) then same = false end end
        chk(same, "parametrize identity keeps forward output")
        local doubled = par.register_parametrization and nil
        par.remove_parametrizations(lin, "weight")
        chk(par.is_parametrized(lin) == false, "parametrize remove clears flag")
        chk(h ~= nil, "parametrize register returns handle")
    end)
    blk("nn.utils weight_norm/spectral_norm", function()
        local lin = MMod.Linear.new(3, 2)
        local okW = pcall(function() U.weight_norm(lin, "weight") end)
        chk(okW, "weight_norm applies")
        chk(lin:get_parameter("weight_g") ~= nil and lin:get_parameter("weight_v") ~= nil,
            "weight_norm registers g and v parameters")
        local out = lin(T({ { 1, 2, 3 } }))
        chk(out.numel == 2, "weight_norm forward works")
        local okRemove = pcall(function() U.remove_weight_norm(lin, "weight") end)
        chk(okRemove and lin:get_parameter("weight") ~= nil, "remove_weight_norm restores weight")
        local lin2 = MMod.Linear.new(3, 2)
        local okS = pcall(function() U.spectral_norm(lin2, "weight") end)
        chk(okS, "spectral_norm applies")
        chk(type(lin2:get_buffer("weight_u")) == "table" or lin2:get_buffer("weight_u") ~= nil or
            lin2:get_parameter("weight") ~= nil, "spectral_norm keeps weight usable")
        local out2 = lin2(T({ { 1, 2, 3 } }))
        chk(out2.numel == 2, "spectral_norm forward works")
        local okSR = pcall(function() U.remove_spectral_norm(lin2, "weight") end)
        chk(okSR, "remove_spectral_norm runs")
    end)
    blk("nn.utils fuse", function()
        local seq = MMod.Sequential.new({ MMod.Linear.new(2, 2), MMod.Linear.new(2, 2) })
        local fused = U.fuse_modules(seq, { { "1", "2" } })
        chk(fused == seq, "fuse_modules validates and returns module")
        local bad = pcall(function() U.fuse_modules(seq, { { "nope" } }) end)
        chk(not bad, "fuse_modules unknown name errors")
        local conv = MMod.Conv2d.new(1, 1, 2)
        local bn = MMod.BatchNorm2d.new(1)
        local same = U.fuse_conv_bn_eval(conv, bn)
        chk(same == conv, "fuse_conv_bn_eval returns conv")
    end)
    blk("swa utils", function()
        local base = MMod.Linear.new(2, 2)
        local avg = SWA.AveragedModel.new(base)
        chk(avg ~= nil, "AveragedModel constructs")
        local m2 = MMod.Linear.new(2, 2)
        avg:update_parameters(m2)
        local xs = T({ { 1, 2 } })
        local out = avg:forward(xs)
        chk(out.numel == 2, "AveragedModel forward")
        local sd = avg:state_dict()
        chk(type(sd) == "table" and next(sd) ~= nil, "AveragedModel state_dict")
        local okLoad = pcall(function() avg:load_state_dict(sd) end)
        chk(okLoad, "AveragedModel load_state_dict")
        local p = T({ 1.0 }); p:requires_grad_(true)
        local opt = OPT.SGD({ p }, { lr = 0.1 })
        local sched
        local okSched = pcall(function() sched = SWA.SWALR(opt, 0.01, 2, "linear") end)
        chk(okSched and sched ~= nil, "SWALR constructs")
        if okSched then
            chk(approx(opt:get_lr(), 0.1, 1e-5), "SWALR starts at base lr", tostring(opt:get_lr()))
            sched:step()
            chk(approx(opt:get_lr(), 0.1, 1e-4), "SWALR epoch 0 keeps base lr", tostring(opt:get_lr()))
            sched:step()
            chk(approx(opt:get_lr(), 0.055, 1e-4), "SWALR linear midpoint lr", tostring(opt:get_lr()))
            sched:step()
            chk(approx(opt:get_lr(), 0.01, 1e-4), "SWALR linear target lr", tostring(opt:get_lr()))
            local st = sched:state_dict()
            chk(type(st) == "table" and st.swa_lr == 0.01, "SWALR state_dict")
        end
        local calls = 0
        local loader = {
            batches = function(_: TypesMod.RuntimeValue)
                local i = 0
                return function()
                    i += 1
                    if i > 1 then return nil end
                    return { inputs = T({ { 1, 2 } }) }
                end
            end,
        }
        local lin = MMod.Linear.new(2, 2)
        lin:train(false)
        local okBn = pcall(function() SWA.update_bn(loader, lin) end)
        chk(okBn, "update_bn runs loader")
        chk(lin:is_training() == false, "update_bn restores eval mode")
    end)
    blk("schedulers PolynomialLR/LRScheduler", function()
        local p = T({ 1.0 }); p:requires_grad_(true)
        local opt = OPT.SGD({ p }, { lr = 0.1 })
        local sched = OPT.PolynomialLR(opt, 4, 1)
        chk(sched ~= nil, "PolynomialLR constructs")
        sched:step()
        chk(approx(opt:get_lr(), 0.1, 1e-4), "PolynomialLR epoch 0 keeps base", tostring(opt:get_lr()))
        sched:step()
        chk(approx(opt:get_lr(), 0.075, 1e-4), "PolynomialLR second step", tostring(opt:get_lr()))
        sched:step()
        chk(approx(opt:get_lr(), 0.05, 1e-4), "PolynomialLR third step", tostring(opt:get_lr()))
        local st = sched:state_dict()
        chk(type(st) == "table", "PolynomialLR state_dict")
        local p2 = T({ 1.0 }); p2:requires_grad_(true)
        local opt2 = OPT.SGD({ p2 }, { lr = 0.1 })
        local sched2 = OPT.PolynomialLR(opt2, 4, 1)
        local okLoad = pcall(function() sched2:load_state_dict(st) end)
        chk(okLoad, "PolynomialLR load_state_dict")
        local p3 = T({ 1.0 }); p3:requires_grad_(true)
        local opt3 = OPT.SGD({ p3 }, { lr = 0.1 })
        local base = OPT.LRScheduler(opt3)
        chk(type(base.step) == "function" and type(base.get_lr) == "function", "LRScheduler API")
        local last = base:get_last_lr()
        chk(type(last) == "table" and #last >= 1, "LRScheduler get_last_lr table")
        base:step()
        chk(approx(opt3:get_lr(), 0.1, 1e-5), "LRScheduler keeps base lr")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 8. Data extras
    --////////////////////////////////////////////////////////////////////
    blk("data surface", function()
        for _, name in ipairs({ "DataLoader", "TensorDataset", "Subset", "Dataset", "ConcatDataset", "IterableDataset",
            "Sampler", "SequentialSampler", "RandomSampler", "BatchSampler", "SubsetRandomSampler",
            "WeightedRandomSampler", "random_split", "default_collate" }) do
            chk(D[name] ~= nil, "data symbol exists: " .. name)
        end
    end)
    blk("data dataset/samplers", function()
        local inputs = T({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
        local targets = T({ 1, 2, 3 })
        local td = D.TensorDataset.new(inputs, targets)
        chk(td:len() == 3, "TensorDataset len")
        local batch = td:batchRows({ 1, 3 })
        chk(batch.inputs.numel == 4 and batch.targets.numel == 2, "TensorDataset batchRows")
        local seq = D.SequentialSampler.new(td)
        local order = {}
        for v in seq:iter() do order[#order + 1] = v end
        chk(#order == 3 and order[1] == 1 and order[3] == 3, "SequentialSampler iter")
        local rs = D.RandomSampler.new(td, false, 3, 42)
        local countR = 0
        for _ in rs:iter() do countR += 1 end
        chk(countR == 3 and rs:len() == 3, "RandomSampler iter length")
        local bs = D.BatchSampler.new(seq, 2, false)
        local batches = {}
        for b in bs:iter() do batches[#batches + 1] = b end
        chk(#batches == 2 and #batches[1] == 2 and #batches[2] == 1, "BatchSampler batches")
        local sub = D.SubsetRandomSampler.new({ 1, 3 })
        local subIdx = {}
        for v in sub:iter() do subIdx[#subIdx + 1] = v end
        chk(#subIdx == 2, "SubsetRandomSampler count")
        local wrs = D.WeightedRandomSampler.new({ 1, 2, 3 }, 3, false, 7)
        local wIdx = {}
        for v in wrs:iter() do wIdx[#wIdx + 1] = v end
        chk(#wIdx == 3, "WeightedRandomSampler count")
        local valid = true
        for _, v in ipairs(wIdx) do if v < 1 or v > 3 then valid = false end end
        chk(valid, "WeightedRandomSampler indices in range")
    end)
    blk("data random_split/concat/iterable", function()
        local td = D.TensorDataset.new(T({ { 1, 2 }, { 3, 4 }, { 5, 6 } }))
        local parts = D.random_split(td, { 2, 1 }, 0)
        chk(#parts == 2 and parts[1]:len() == 2 and parts[2]:len() == 1, "random_split lengths")
        local cd = D.ConcatDataset.new({ td, td })
        chk(cd:len() == 6, "ConcatDataset len")
        local ds = D.Dataset.new()
        chk(type(ds) == "table", "Dataset base constructs")
        local it = D.IterableDataset.new(function()
            local i = 0
            return function() i += 1; if i <= 2 then return i end return nil end
        end)
        local n = 0
        for _ in it:iter() do n += 1 end
        chk(n == 2, "IterableDataset iter", tostring(n))
    end)
    blk("dataloader options", function()
        local td = D.TensorDataset.new(T({ { 1, 2 }, { 3, 4 }, { 5, 6 } }), T({ 1, 2, 3 }))
        local dl = D.DataLoader.new(td, 2, { shuffle = false, seed = 1 })
        local seen = 0
        local firstVals = nil
        for batch in dl:batches() do
            seen += 1
            if firstVals == nil then firstVals = batch.inputs:to_table() end
        end
        chk(seen == 2, "DataLoader batches count", tostring(seen))
        chk(firstVals ~= nil and firstVals[1] == 1 and firstVals[3] == 3, "DataLoader batch order")
        local tagged = D.DataLoader.new(td, 2, { shuffle = false, collate_fn = function(b: TypesMod.RuntimeValue)
            b.tagged = true
            return b
        end })
        local tagFound = false
        for batch in tagged:batches() do if batch.tagged then tagFound = true end end
        chk(tagFound, "DataLoader collate_fn called")
        local customSampler = {
            len = function() return 2 end,
            iter = function()
                local lists = { { 1, 3 }, { 2 } }
                local i = 0
                return function() i += 1; return lists[i] end
            end,
        }
        local dl2 = D.DataLoader.new(td, nil, { batch_sampler = customSampler })
        local n2 = 0
        for _ in dl2:batches() do n2 += 1 end
        chk(n2 == 2, "DataLoader batch_sampler used", tostring(n2))
        chk(pcall(function() D.DataLoader.new(td, 2, { num_workers = 0 }) end) == true, "DataLoader num_workers 0 ok")
        chk(not pcall(function() D.DataLoader.new(td, 2, { num_workers = 2 }) end), "DataLoader num_workers > 0 errors")
        chk(pcall(function() D.DataLoader.new(td, 2, { pin_memory = true }) end) == true, "DataLoader pin_memory accepted")
        chk(not pcall(function() D.DataLoader.new(td, 2, { pin_memory = "yes" }) end), "DataLoader pin_memory type checked")
        local c = D.default_collate({ T({ 1, 2 }), T({ 3, 4 }) })
        chk(type(c) == "table", "default_collate returns table")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 9. Special / Linalg / FFT / Signal
    --////////////////////////////////////////////////////////////////////
    blk("special extras", function()
        local S = SC.special
        chk(approx(v1(S.i0e(T({ 0 }))), 1, 1e-5), "special i0e 0")
        chk(approx(v1(S.i1e(T({ 0 }))), 0, 1e-5), "special i1e 0")
        chk(approx(v1(S.gammainc(T({ 1 }), T({ 1 }))), 1 - math.exp(-1), 1e-3), "special gammainc(1,1)")
        chk(approx(v1(S.gammaincc(T({ 1 }), T({ 1 }))), math.exp(-1), 1e-3), "special gammaincc(1,1)")
        chk(approx(v1(S.gammainc(T({ 2 }), T({ 1 }))), 1 - 2 * math.exp(-1), 1e-3), "special gammainc(2,1)")
        chk(approx(v1(S.gammaincinv(T({ 1 }), T({ 0.5 }))), -math.log(0.5), 1e-2), "special gammaincinv(1,0.5)")
        chk(approx(v1(S.gammainccinv(T({ 1 }), T({ 0.5 }))), -math.log(0.5), 1e-2), "special gammainccinv(1,0.5)")
        chk(approx(v1(S.betainc(T({ 1 }), T({ 1 }), T({ 0.3 }))), 0.3, 1e-3), "special betainc(1,1,0.3)")
        chk(approx(v1(S.betainc(T({ 2 }), T({ 2 }), T({ 0.5 }))), 0.5, 1e-3), "special betainc(2,2,0.5)")
        chk(approx(v1(S.multigammaln(T({ 2 }), 1)), 0, 1e-4), "special multigammaln(2,1)")
        chk(approx(v1(S.multigammaln(T({ 2 }), 2)), -0.1207822376, 1e-3), "special multigammaln(2,2)")
        chk(approx(v1(S.bessel_j0(T({ 0 }))), 1, 1e-5), "special bessel_j0 0")
        chk(approx(v1(S.bessel_j1(T({ 0 }))), 0, 1e-5), "special bessel_j1 0")
        chk(approx(v1(S.i0(T({ 0 }))), 1, 1e-5), "special i0 0")
        chk(approx(v1(S.modified_bessel_k0(T({ 1 }))), 0.4210244382, 1e-3), "special modified_bessel_k0 1")
        chk(approx(v1(S.spherical_bessel_j0(T({ 0 }))), 1, 1e-4), "special spherical_bessel_j0 0")
        chk(approx(v1(S.airy_ai(T({ 0 }))), 0.3550280539, 1e-3), "special airy_ai 0")
    end)
    blk("linalg extras", function()
        local L = SC.linalg
        local A = T({ { 4.0, 1.0 }, { 1.0, 3.0 } })
        local ld = table.pack(L.ldl_factor_ex(A))
        chk(ld.n >= 3 and v1(ld[3]) == 0, "linalg ldl_factor_ex info")
        local lu = table.pack(L.lu_factor_ex(A))
        chk(lu.n >= 3 and v1(lu[3]) == 0, "linalg lu_factor_ex info")
        local ch = table.pack(L.cholesky_ex(A))
        local chol, info = ch[1], ch[2]
        chk(ch.n >= 2 and v1(info) == 0, "linalg cholesky_ex info")
        chk(approx(chol:to_table()[1], 2, 1e-3), "linalg cholesky_ex L11")
        chk(approx(chol:to_table()[3], 0.5, 1e-3), "linalg cholesky_ex L21")
        local ie = table.pack(L.inv_ex(T({ { 2.0, 0.0 }, { 0.0, 4.0 } })))
        chk(ie.n >= 2 and v1(ie[2]) == 0, "linalg inv_ex info")
        chk(approx(ie[1]:to_table()[1], 0.5, 1e-4) and approx(ie[1]:to_table()[4], 0.25, 1e-4), "linalg inv_ex values")
        local se = table.pack(L.solve_ex(T({ { 2.0, 0.0 }, { 0.0, 4.0 } }), T({ { 2.0 }, { 4.0 } })))
        local sol, sinfo = se[1], se[2]
        chk(se.n >= 2 and v1(sinfo) == 0, "linalg solve_ex info")
        chk(approx(sol:to_table()[1], 1, 1e-4) and approx(sol:to_table()[2], 1, 1e-4), "linalg solve_ex values")
        local ti = L.tensorinv(T({ { 2.0, 0.0 }, { 0.0, 4.0 } }), 1)
        chk(ti.shape[1] == 2 and ti.shape[2] == 2, "linalg tensorinv shape")
        chk(approx(ti:to_table()[1], 0.5, 1e-4) and approx(ti:to_table()[4], 0.25, 1e-4), "linalg tensorinv values")
        local ts = L.tensorsolve(T({ { 2.0, 0.0 }, { 0.0, 4.0 } }), T({ 2.0, 4.0 }))
        chk(ts.numel == 2 and approx(ts:to_table()[1], 1, 1e-4) and approx(ts:to_table()[2], 1, 1e-4),
            "linalg tensorsolve values")
        local vd = L.vecdot(T({ 1.0, 2.0 }), T({ 3.0, 4.0 }), 1)
        chk(approx(v1(vd), 11, 1e-4), "linalg vecdot value", tostring(v1(vd)))
        local P = L.pinv(T({ { 1.0, 2.0 }, { 3.0, 4.0 } }))
        chk(P.shape[1] == 2 and P.shape[2] == 2, "linalg pinv shape")
        local APA = T({ { 1.0, 2.0 }, { 3.0, 4.0 } }):matmul(P):matmul(T({ { 1.0, 2.0 }, { 3.0, 4.0 } }))
        chk(approx(APA:to_table()[1], 1, 1e-3) and approx(APA:to_table()[4], 4, 1e-3), "linalg pinv refines A")
        local PR = L.pinv(T({ { 1.0, 2.0, 3.0 } }))
        chk(PR.shape[1] == 3 and PR.shape[2] == 1, "linalg pinv rectangular shape")
        chk(type(L.householder_product) == "function", "linalg householder_product exists")
        local lf = table.pack(L.ldl_factor(A))
        chk(lf.n >= 2 and lf[1] ~= nil and lf[2] ~= nil, "linalg ldl_factor returns pair")
    end)
    blk("fft extras", function()
        local FF = SC.fft
        local x = T({ { 1.0, 2.0 }, { 3.0, 4.0 } })
        local h2 = FF.hfft2(x)
        chk(h2.numel == 4 and finite(h2), "fft hfft2 real input")
        local ih2 = FF.ihfft2(x)
        chk(type(ih2) == "table" and ih2.real ~= nil and ih2.imag ~= nil, "fft ihfft2 complex pair")
        local hn = FF.hfftn(x, { 2, 2 }, { 1, 2 })
        chk(hn.numel == 4 and finite(hn), "fft hfftn real input")
        local ihn = FF.ihfftn(x, { 2, 2 }, { 1, 2 })
        chk(type(ihn) == "table" and ihn.real ~= nil and ihn.imag ~= nil, "fft ihfftn complex pair")
        local rt = FF.rfft2(x)
        local back = FF.hfft2(rt, { 2, 2 }, { 1, 2 })
        chk(back.numel == 4 and finite(back), "fft hfft2 of rfft2")
    end)
    blk("signal windows", function()
        local S = SC.signal
        local names = { "cosine_window", "exponential_window", "gaussian_window", "general_cosine_window",
            "general_hamming_window", "lanczos_window", "nuttall_window" }
        for _, name in ipairs(names) do
            chk(type(S[name]) == "function", "signal window fn exists: " .. name)
        end
        chk(S.windows ~= nil and type(S.windows) == "table", "signal windows namespace")
        for _, key in ipairs({ "hann", "hamming", "cosine", "exponential", "gaussian", "lanczos", "nuttall" }) do
            chk(type(S.windows[key]) == "function", "signal.windows entry: " .. key)
        end
        chk(SC.signal.cosine_window(4).numel == 4, "signal cosine_window numel")
        chk(finite(SC.signal.cosine_window(4)), "signal cosine_window finite")
        chk(SC.signal.exponential_window(4, nil, 1).numel == 4, "signal exponential_window numel")
        chk(finite(SC.signal.exponential_window(4, nil, 1)), "signal exponential_window finite")
        chk(SC.signal.gaussian_window(5, 1).numel == 5, "signal gaussian_window numel")
        chk(finite(SC.signal.gaussian_window(5, 1)), "signal gaussian_window finite")
        chk(SC.signal.general_cosine_window(5, { 0.5, 0.5 }).numel == 5, "signal general_cosine_window numel")
        chk(SC.signal.general_hamming_window(5, 0.54).numel == 5, "signal general_hamming_window numel")
        chk(SC.signal.lanczos_window(5).numel == 5, "signal lanczos_window numel")
        chk(SC.signal.nuttall_window(5).numel == 5, "signal nuttall_window numel")
        chk(approx(SC.signal.gaussian_window(1, 1):to_table()[1], 1, 1e-5), "signal gaussian_window len 1 center 1")
    end)

    --////////////////////////////////////////////////////////////////////
    -- 10. Extra2 modules (losses, norms, pools, cells, lazy, activations)
    --////////////////////////////////////////////////////////////////////
    local extraClasses = {
        "Softmin", "Threshold", "Hardshrink", "Softshrink", "Tanhshrink", "ReLU6", "Softmax2d",
        "MSELoss", "L1Loss", "SmoothL1Loss", "HuberLoss", "CrossEntropyLoss", "NLLLoss", "KLDivLoss",
        "PoissonNLLLoss", "GaussianNLLLoss", "CTCLoss", "MarginRankingLoss", "HingeEmbeddingLoss",
        "TripletMarginLoss", "CosineEmbeddingLoss", "MultiMarginLoss", "MultiLabelMarginLoss", "SoftMarginLoss",
        "BCEWithLogitsLoss", "BCELoss", "MultiLabelSoftMarginLoss", "BatchNorm3d", "SyncBatchNorm",
        "InstanceNorm1d", "InstanceNorm3d", "LocalResponseNorm", "MaxPool1d", "MaxPool3d", "AvgPool1d",
        "AvgPool3d", "AdaptiveAvgPool1d", "AdaptiveAvgPool3d", "MaxUnpool1d", "MaxUnpool2d", "MaxUnpool3d",
        "LPPool1d", "LPPool2d", "LPPool3d", "FractionalMaxPool2d", "FractionalMaxPool3d", "ZeroPad1d",
        "ZeroPad3d", "PixelShuffle", "PixelUnshuffle", "Unfold", "Fold", "UpsamplingNearest2d",
        "UpsamplingBilinear2d", "TransformerEncoderLayer", "TransformerEncoder", "TransformerDecoderLayer",
        "TransformerDecoder", "RNNCell", "LSTMCell", "GRUCell", "LazyLinear", "LazyConv1d", "LazyConv2d",
        "LazyConv3d",
    }
    for _, name in ipairs(extraClasses) do
        chk(MMod[name] ~= nil and type(MMod[name].new) == "function", "module class exists: " .. name)
    end
    blk("extra loss classes", function()
        local function loss(ctor: TypesMod.RuntimeValue, input: TypesMod.RuntimeValue, target: TypesMod.RuntimeValue): number
            local mod = ctor
            local out = mod(input, target)
            return v1(out)
        end
        chk(approx(loss(MMod.MSELoss.new(), T({ 1, 2 }), T({ 1, 1 })), 0.5, 1e-4), "MSELoss value")
        chk(approx(loss(MMod.L1Loss.new(), T({ 1, 2 }), T({ 1, 1 })), 0.5, 1e-4), "L1Loss value")
        chk(approx(loss(MMod.SmoothL1Loss.new(), T({ 1, 2 }), T({ 1, 1 })), 0.25, 1e-4), "SmoothL1Loss value")
        chk(approx(loss(MMod.HuberLoss.new(), T({ 1, 2 }), T({ 1, 1 })), 0.25, 1e-4), "HuberLoss value")
        local ce = MMod.CrossEntropyLoss.new()
        chk(approx(v1(ce(T({ { 0, 0, 0 } }), T({ 2 }))), math.log(3), 1e-3), "CrossEntropyLoss uniform")
        chk(approx(v1(MMod.NLLLoss.new()(T({ { -1, -2 } }), T({ 1 }))), 1, 1e-3), "NLLLoss value")
        chk(approx(v1(MMod.KLDivLoss.new()(T({ { -1 } }), T({ { 1 } }))), 1, 1e-3), "KLDivLoss value")
        chk(approx(v1(MMod.PoissonNLLLoss.new(true)(T({ { 0 } }), T({ { 1 } }))), 1, 1e-3), "PoissonNLLLoss value")
        chk(approx(v1(MMod.GaussianNLLLoss.new()(T({ { 0 } }), T({ { 0 } }), T({ { 1 } }))), 0, 1e-4),
            "GaussianNLLLoss default value")
        chk(approx(v1(MMod.GaussianNLLLoss.new({ full = true })(T({ { 0 } }), T({ { 0 } }), T({ { 1 } }))),
            0.5 * math.log(2 * math.pi), 1e-3), "GaussianNLLLoss full value")
        chk(approx(v1(MMod.MarginRankingLoss.new(0)(T({ { 0 } }), T({ { 1 } }), T({ { 1 } }))), 1, 1e-3),
            "MarginRankingLoss value")
        chk(approx(v1(MMod.HingeEmbeddingLoss.new()(T({ { 0.5 } }), T({ { 1 } }))), 0.5, 1e-3),
            "HingeEmbeddingLoss positive target")
        chk(approx(v1(MMod.HingeEmbeddingLoss.new()(T({ { 0.5 } }), T({ { -1 } }))), 0.5, 1e-3),
            "HingeEmbeddingLoss negative target")
        local tri = MMod.TripletMarginLoss.new()
        chk(approx(v1(tri(T({ { 1, 0 } }), T({ { 2, 0 } }), T({ { 0, 1 } }))), 1 + 1 - math.sqrt(2), 1e-3),
            "TripletMarginLoss value")
        chk(approx(v1(MMod.CosineEmbeddingLoss.new()(T({ { 1, 0 } }), T({ { 1, 0 } }), T({ { 1 } }))), 0, 1e-4),
            "CosineEmbeddingLoss same direction")
        chk(approx(v1(MMod.CosineEmbeddingLoss.new()(T({ { 1, 0 } }), T({ { 1, 0 } }), T({ { -1 } }))), 1, 1e-4),
            "CosineEmbeddingLoss opposite target")
        chk(finite(MMod.MultiMarginLoss.new()(T({ { 3, 1, 0 } }), T({ 2 }))), "MultiMarginLoss finite")
        chk(finite(MMod.MultiLabelMarginLoss.new()(T({ { 1, 0.5, -1 } }), T({ { 1, 3, 0 } }))),
            "MultiLabelMarginLoss finite")
        chk(approx(v1(MMod.SoftMarginLoss.new()(T({ { 0 } }), T({ { 1 } }))), math.log(2), 1e-3),
            "SoftMarginLoss value")
        chk(approx(v1(MMod.BCEWithLogitsLoss.new()(T({ { 0 } }), T({ { 1 } }))), math.log(2), 1e-3),
            "BCEWithLogitsLoss value")
        chk(approx(v1(MMod.BCELoss.new()(T({ { 0.5 } }), T({ { 1 } }))), math.log(2), 1e-3), "BCELoss value")
        chk(approx(v1(MMod.MultiLabelSoftMarginLoss.new()(T({ { 0 } }), T({ { 1 } }))), math.log(2), 1e-3),
            "MultiLabelSoftMarginLoss value")
        local ctcInp = SC.log_softmax(SC.zeros({ 2, 1, 3 }), 3)
        local ctcOk, ctcVal = pcall(function()
            local ctc = MMod.CTCLoss.new()
            return v1(ctc(ctcInp, T({ { 2 } }), T({ 2 }), T({ 1 })))
        end)
        chk(ctcOk and finite(ctcVal), "CTCLoss basic call", tostring(ctcVal))
        local ctcNone = MMod.CTCLoss.new({ reduction = "none" })
        local ctcVec = ctcNone(ctcInp, T({ { 2 } }), T({ 2 }), T({ 1 }))
        chk(ctcVec.shape[1] == 1 and approx(v1(ctcVec), ctcVal, 1e-4), "CTCLoss reduction none")
        local ctcSum = MMod.CTCLoss.new({ reduction = "sum" })
        chk(approx(v1(ctcSum(ctcInp, T({ { 2 } }), T({ 2 }), T({ 1 }))), ctcVal, 1e-4),
            "CTCLoss reduction sum")
        local ctcImpossible = T({ { 2, 2, 2 } })
        local ctcRawOk, ctcRaw = pcall(function()
            return v1(MMod.CTCLoss.new()(ctcInp, ctcImpossible, T({ 2 }), T({ 3 })))
        end)
        chk(ctcRawOk and not finite(ctcRaw), "CTCLoss impossible target is infinite", tostring(ctcRaw))
        chk(MMod.CTCLoss.new({ zero_infinity = true })(ctcInp, ctcImpossible, T({ 2 }), T({ 3 })):to_table()[1] == 0,
            "CTCLoss zero_infinity zeros impossible target")
        local triNone = MMod.TripletMarginLoss.new({ reduction = "none" })
        local triVec = triNone(T({ { 1, 0 } }), T({ { 2, 0 } }), T({ { 0, 1 } }))
        chk(triVec.numel == 1 and approx(v1(triVec), 1 + 1 - math.sqrt(2), 1e-3),
            "TripletMarginLoss reduction none", tostring(v1(triVec)))
        local triSwap = MMod.TripletMarginLoss.new({ swap = true, reduction = "none" })
        chk(approx(v1(triSwap(T({ { 0, 0 } }), T({ { 0, 1 } }), T({ { 0, 1 } }))), 2, 5e-3),
            "TripletMarginLoss swap")
        local cosNone = MMod.CosineEmbeddingLoss.new({ reduction = "none" })
        local cosVec = cosNone(T({ { 1, 0 } }), T({ { 1, 0 } }), T({ { 1 } }))
        chk(cosVec.numel == 1 and approx(v1(cosVec), 0, 1e-4), "CosineEmbeddingLoss reduction none")
        local mlsmW = MMod.MultiLabelSoftMarginLoss.new(T({ 1, 3 }))
        chk(approx(v1(mlsmW(T({ { 0, 0 } }), T({ { 1, 0 } }))), 2 * math.log(2), 1e-3),
            "MultiLabelSoftMarginLoss class weight")
    end)
    blk("extra activation classes", function()
        local x = T({ { 1, 2 }, { 3, 4 } })
        chk(MMod.Softmin.new(2)(x).numel == 4, "Softmin class forward")
        local th = MMod.Threshold.new(0, 0.5)(T({ -1, 1 }))
        chk(th:to_table()[1] == 0.5 and th:to_table()[2] == 1, "Threshold class forward")
        chk(approx(MMod.Hardshrink.new(0.5)(T({ -0.1 })):to_table()[1], 0, 1e-5), "Hardshrink class forward")
        chk(approx(MMod.Softshrink.new(0.5)(T({ 1 })):to_table()[1], 0.5, 1e-5), "Softshrink class forward")
        chk(approx(MMod.Tanhshrink.new()(T({ 0 })):to_table()[1], 0, 1e-5), "Tanhshrink class forward")
        local r6 = MMod.ReLU6.new()(T({ -1, 3, 9 }))
        chk(r6:to_table()[1] == 0 and r6:to_table()[2] == 3 and r6:to_table()[3] == 6, "ReLU6 class forward")
        chk(MMod.Softmax2d.new()(SC.ones({ 1, 2, 2, 2 })).numel == 8, "Softmax2d class forward")
    end)
    blk("extra norm classes", function()
        local bn3 = MMod.BatchNorm3d.new(2)
        chk(bn3(SC.ones({ 1, 2, 2, 2, 2 })).numel == 16, "BatchNorm3d forward")
        chk(bn3:get_buffer("running_mean") ~= nil, "BatchNorm3d buffers")
        chk(MMod.SyncBatchNorm.new(2)(SC.ones({ 1, 2, 2, 2 })).numel == 8, "SyncBatchNorm forward")
        chk(MMod.InstanceNorm1d.new(2)(SC.ones({ 2, 2, 4 })).numel == 16, "InstanceNorm1d forward")
        chk(MMod.InstanceNorm3d.new(2)(SC.ones({ 1, 2, 2, 2, 2 })).numel == 16, "InstanceNorm3d forward")
        chk(MMod.LocalResponseNorm.new(2)(SC.ones({ 1, 3, 2, 2 })).numel == 12, "LocalResponseNorm forward")
    end)
    blk("extra pool classes", function()
        chk(MMod.MaxPool1d.new(2)(SC.ones({ 1, 1, 4 })).shape[3] == 2, "MaxPool1d forward")
        chk(MMod.MaxPool3d.new(2)(SC.ones({ 1, 1, 2, 2, 2 })).numel == 1, "MaxPool3d forward")
        chk(MMod.AvgPool1d.new(2)(SC.ones({ 1, 1, 4 })).shape[3] == 2, "AvgPool1d forward")
        chk(MMod.AvgPool3d.new(2)(SC.ones({ 1, 1, 2, 2, 2 })).numel == 1, "AvgPool3d forward")
        chk(MMod.AdaptiveAvgPool1d.new(2)(SC.ones({ 1, 1, 4 })).shape[3] == 2, "AdaptiveAvgPool1d forward")
        chk(MMod.AdaptiveAvgPool3d.new(1)(SC.ones({ 1, 1, 2, 2, 2 })).numel == 1, "AdaptiveAvgPool3d forward")
        local lp1 = MMod.LPPool1d.new(2, 2)(SC.ones({ 1, 1, 2 }))
        chk(approx(v1(lp1), math.sqrt(2), 1e-3), "LPPool1d value")
        local lp2 = MMod.LPPool2d.new(2, 2)(SC.ones({ 1, 1, 2, 2 }))
        chk(approx(v1(lp2), 2, 1e-3), "LPPool2d value")
        local lp3 = MMod.LPPool3d.new(2, 2)(SC.ones({ 1, 1, 2, 2, 2 }))
        chk(approx(v1(lp3), math.sqrt(8), 1e-3), "LPPool3d value")
        local mp = MMod.MaxPool2d and nil
        local upOk = pcall(function()
            local um = MMod.MaxUnpool2d.new(2)
            um(T({ { { { 1, 2 }, { 3, 4 } } } }):reshape({ 1, 1, 2, 2 }), T({ 1, 2, 3, 4 }):reshape({ 1, 1, 2, 2 }))
        end)
        chk(upOk, "MaxUnpool2d basic forward")
        local up1Ok = pcall(function()
            local um1 = MMod.MaxUnpool1d.new(2)
            um1(T({ 1, 2 }):reshape({ 1, 1, 2 }), T({ 1, 2 }):reshape({ 1, 1, 2 }), { 4 })
        end)
        chk(up1Ok, "MaxUnpool1d basic forward")
        local fmOk = pcall(function()
            local fm = MMod.FractionalMaxPool2d.new(2, { 1, 1 })
            fm(SC.ones({ 1, 1, 2, 2 }))
        end)
        chk(fmOk, "FractionalMaxPool2d basic forward")
    end)
    blk("extra pad/vision classes", function()
        chk(MMod.ZeroPad1d.new({ 1, 1 })(SC.ones({ 1, 1, 2 })).numel == 4, "ZeroPad1d forward")
        chk(type(MMod.ZeroPad3d) == "table", "ZeroPad3d class present")
        local ps = MMod.PixelShuffle.new(2)(SC.ones({ 1, 4, 2, 2 }))
        chk(ps.shape[2] == 1 and ps.shape[3] == 4, "PixelShuffle forward")
        local pu = MMod.PixelUnshuffle.new(2)(ps)
        chk(pu.shape[2] == 4 and pu.shape[3] == 2, "PixelUnshuffle forward")
        local unf = MMod.Unfold.new(2)(SC.ones({ 1, 1, 3, 3 }))
        chk(unf.shape[2] == 4 and unf.shape[3] == 4, "Unfold module forward")
        local fold = MMod.Fold.new({ 3, 3 }, 2)(unf)
        chk(fold.shape[3] == 3, "Fold module forward")
        chk(MMod.UpsamplingNearest2d.new({ 4, 4 })(SC.ones({ 1, 1, 2, 2 })).shape[3] == 4, "UpsamplingNearest2d forward")
        chk(MMod.UpsamplingBilinear2d.new({ 4, 4 })(SC.ones({ 1, 1, 2, 2 })).numel == 16, "UpsamplingBilinear2d forward")
    end)
    blk("extra transformer/cell/lazy classes", function()
        local layer = MMod.TransformerEncoderLayer.new(8, 2)
        chk(layer ~= nil, "TransformerEncoderLayer constructed")
        local enc = MMod.TransformerEncoder.new(layer, 2)
        local x = SC.ones({ 2, 3, 8 })
        local encOut = enc(x)
        chk(encOut.numel == 48 and finite(encOut), "TransformerEncoder forward")
        local dl = MMod.TransformerDecoderLayer.new(8, 2)
        local dec = MMod.TransformerDecoder.new(dl, 1)
        local decOut = dec(x, x)
        chk(decOut.numel == 48 and finite(decOut), "TransformerDecoder forward")
        local list = MMod.ModuleList.new({ MMod.Linear.new(2, 2), MMod.Linear.new(2, 2) })
        chk(list ~= nil, "ModuleList constructs")
        local rnn = MMod.RNNCell.new(3, 4)
        local h = SC.zeros({ 1, 4 })
        local ro = rnn(T({ { 1, 2, 3 } }), h)
        chk(ro.numel == 4, "RNNCell forward")
        local lstm = MMod.LSTMCell.new(3, 4)
        local lres = table.pack(lstm(T({ { 1, 2, 3 } }), { h, h }))
        local first = lres[1]
        if type(first) == "table" and first.shape == nil then
            chk(first.h ~= nil and first.c ~= nil, "LSTMCell returns h,c table")
        else
            chk(lres.n >= 2 and lres[1].numel == 4 and lres[2].numel == 4, "LSTMCell returns two tensors")
        end
        local gru = MMod.GRUCell.new(3, 4)
        chk(gru(T({ { 1, 2, 3 } }), h).numel == 4, "GRUCell forward")
        local ll = MMod.LazyLinear.new(3)
        chk(ll(T({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } })).shape[2] == 3, "LazyLinear forward shape")
        chk(MMod.LazyConv1d.new(4, 3)(T({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }):reshape({ 1, 2, 5 })).shape[2] == 4,
            "LazyConv1d forward shape")
        chk(MMod.LazyConv2d.new(4, 3)(SC.ones({ 1, 2, 4, 4 })).shape[2] == 4, "LazyConv2d forward shape")
        chk(MMod.LazyConv3d.new(4, 3)(SC.ones({ 1, 2, 3, 3, 3 })).shape[2] == 4, "LazyConv3d forward shape")
    end)

    -- The public type surface must list every helper and method the runtime
    -- exposes, or Studio completion stops at the last hand-written entry.
    blk("Types root interface matches runtime helpers", function()
        local typesSource: string = (script.Parent.Types :: TypesMod.RuntimeValue).Source
        local startAt = string.find(typesSource, "export type RootExtraAPI = {", 1, true)
        local endAt = if startAt then string.find(typesSource, "\n}\n", startAt, true) else nil
        local rootBlock = if startAt and endAt then string.sub(typesSource, startAt, endAt + 1) else ""
        local extraStatic: { [string]: TypesMod.RuntimeValue } = (SC :: TypesMod.RuntimeValue).Extra.static
        local missing: { string } = {}
        local function declared(name: string): boolean
            return string.find(rootBlock, "\n\t" .. name .. ": ", 1, true) ~= nil
                or string.find(rootBlock, "\n\t[\"" .. name .. "\"]: ", 1, true) ~= nil
        end
        for name, fn in pairs(extraStatic) do
            if type(fn) == "function" and (SC :: TypesMod.RuntimeValue)[name] == fn and not declared(name) then
                missing[#missing + 1] = name
            end
        end
        table.sort(missing)
        chk(#missing == 0, "Types.RootExtraAPI declares every dynamic root helper", table.concat(missing, ","))
        local wrapperSource: string = (script.Parent :: TypesMod.RuntimeValue).Source
        local tables: { string } = {}
        for _, name in ipairs({ "NN", "Flow", "Modules", "Module", "Enums", "Utils", "IO", "Diagnostics", "debug" }) do
            if string.find(wrapperSource, "\n\t" .. name .. ": typeof(", 1, true) == nil then
                tables[#tables + 1] = name
            end
        end
        chk(#tables == 0, "Root wrapper declares every attached table", table.concat(tables, ","))
    end)
    blk("Types.Tensor declares every concrete method", function()
        local typesSource: string = (script.Parent.Types :: TypesMod.RuntimeValue).Source
        local tensorSource: string = (script.Parent.Core.Tensor.Tensor :: TypesMod.RuntimeValue).Source
        local startAt = string.find(typesSource, "export type Tensor = typeof(setmetatable(", 1, true)
        local endAt = if startAt then string.find(typesSource, "\n))\n", startAt, true) else nil
        local tensorBlock = if startAt and endAt then string.sub(typesSource, startAt, endAt + 1) else ""
        local missing: { string } = {}
        local seen: { [string]: boolean } = {}
        local function declared(name: string): boolean
            return string.find(tensorBlock, "\n\t\t" .. name .. ": ", 1, true) ~= nil
                or string.find(tensorBlock, "\n\t\t[\"" .. name .. "\"]: ", 1, true) ~= nil
        end
        local function check(name: string)
            if seen[name] == nil then
                seen[name] = true
                if not declared(name) then missing[#missing + 1] = name end
            end
        end
        for name in string.gmatch(tensorSource, "function TensorMethods[:%.]([%w_]+)") do check(name) end
        for name in string.gmatch(tensorSource, "TensorMethods%[%\"([%w_]+)%\"%]%s*=") do check(name) end
        for list in string.gmatch(tensorSource, "for _, name in ipairs%(%{([^}]+)%}%) do") do
            for name in string.gmatch(list, "\"([%w_]+)\"") do check(name) end
        end
        table.sort(missing)
        chk(#missing == 0, "Types.Tensor declares every Tensor method", table.concat(missing, ","))
    end)
    -- Permanent type-hygiene pin: user-facing API types must never contain any,
    -- unknown, or error-type. Scans every production module source (comments and
    -- string literals stripped; the legitimate tensor method named `any` is allowed).
    blk("public API types contain no any, unknown, or error-type", function()
        local function longOpen(src: string, at: number): number?
            if string.sub(src, at, at) ~= "[" then return nil end
            local j = at + 1
            while string.sub(src, j, j) == "=" do j += 1 end
            if string.sub(src, j, j) ~= "[" then return nil end
            return j - at - 1
        end
        local function codeOnly(src: string): string
            local out: {string} = {}
            local i, n = 1, #src
            while i <= n do
                local c = string.sub(src, i, i)
                if c == "-" and string.sub(src, i + 1, i + 1) == "-" then
                    local eq = longOpen(src, i + 2)
                    if eq ~= nil then
                        local close = "]" .. string.rep("=", eq) .. "]"
                        local e = string.find(src, close, i + 2, true)
                        i = if e then e + #close else n + 1
                    else
                        local e = string.find(src, "\n", i, true)
                        i = if e then e else n + 1
                    end
                    out[#out + 1] = " "
                elseif c == '"' or c == "'" then
                    local quote = c
                    i += 1
                    while i <= n do
                        local d = string.sub(src, i, i)
                        if d == "\\" then i += 2
                        elseif d == quote then i += 1; break
                        else i += 1 end
                    end
                    out[#out + 1] = " "
                elseif c == "[" and longOpen(src, i) ~= nil then
                    local eq = longOpen(src, i) :: number
                    local close = "]" .. string.rep("=", eq) .. "]"
                    local e = string.find(src, close, i + 1, true)
                    i = if e then e + #close else n + 1
                    out[#out + 1] = " "
                else
                    out[#out + 1] = c
                    i += 1
                end
            end
            return table.concat(out)
        end
        local function isWordChar(c: string): boolean
            return c ~= "" and string.match(c, "[%w_]") ~= nil
        end
        local function findWord(code: string, word: string): number?
            local pos = 1
            while true do
                local s, e = string.find(code, word, pos, true)
                if s == nil or e == nil then return nil end
                local before = if s > 1 then string.sub(code, s - 1, s - 1) else ""
                local after = string.sub(code, e + 1, e + 1)
                if not isWordChar(before) and not isWordChar(after) then
                    local methodName = (before == ":" or before == ".") and after == "("
                    local fieldName = after == ":"
                    if before == "." and not methodName then
                        local k = e + 1
                        while string.sub(code, k, k) == " " do k += 1 end
                        local nextChar = string.sub(code, k, k)
                        if nextChar == "=" or nextChar == "(" then methodName = true end
                    end
                    if not methodName and not fieldName then return s end
                end
                pos = e + 1
            end
        end
        local function violation(src: string): string?
            local code = codeOnly(src)
            local errAt = string.find(code, "error-type", 1, true)
            if errAt ~= nil then return "error-type at " .. tostring(errAt) end
            local anyAt = findWord(code, "any")
            if anyAt ~= nil then return "any at " .. tostring(anyAt) end
            local unknownAt = findWord(code, "unknown")
            if unknownAt ~= nil then return "unknown at " .. tostring(unknownAt) end
            return nil
        end
        local root = script.Parent
        local modules: {Instance} = { root }
        for _, d in ipairs(root:GetDescendants()) do
            if d:IsA("ModuleScript") and string.match(d.Name, "^Verification") == nil then
                modules[#modules + 1] = d
            end
        end
        local bad: {string} = {}
        for _, m in ipairs(modules) do
            local src = (m :: { Source: string }).Source
            local hit = violation(src)
            if hit ~= nil then bad[#bad + 1] = m.Name .. ": " .. hit end
        end
        table.sort(bad)
        local controls = violation("local x: any = 1") ~= nil
            and violation("local x: unknown") ~= nil
            and violation("local x: TypeA | error-type") ~= nil
            and violation("function t:any() end") == nil
        local detail = table.concat(bad, "; ")
        if not controls then detail = "scanner self-control failed; " .. detail end
        chk(#bad == 0 and controls, "public module types contain no any, unknown, or error-type", detail)
    end)

    return count
end

return M
