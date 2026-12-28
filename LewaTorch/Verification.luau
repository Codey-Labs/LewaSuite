--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Verification: differential + property pins (fresh require cache).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Types)
local LewaTorch = require(script.Parent)
local Tensor = require(script.Parent.Core.Tensor.Tensor)
local Enums = Types.Enums
local Functional = require(script.Parent.NN.Functional)
local Router = require(script.Parent.Execution.Router)
local Serializer = require(script.Parent.Serialization.Serializer)
local RNG = require(script.Parent.Random.RNG)
local DiagValidation = require(script.Parent.Diagnostics.Validation)
local Verification = {}
local failures: {string} = {}
local passed = 0
local runActive = false
type TensorT = Types.Tensor
type DTypeT = Types.DType
type ExecutionCtx = Types.ExecutionContext
type FlowNumber = Types.FlowTensor<number>
type FlowBox = Types.FlowTensor<{ v: number }>
type BoxElem = { v: number }
type Loose = { [string]: Types.RuntimeValue }
type GraphTensor = TensorT & { _op: string? }
type CompiledGraph = { _compiled: boolean?, cacheSize: (self: CompiledGraph) -> number }
type ParamOwner = { _parameters: { [string]: TensorT } }
type ModelParts = ParamOwner & {
	q_proj: ParamOwner, out_proj: ParamOwner, linear1: ParamOwner,
	wte: ParamOwner, lm_head: ParamOwner, head: ParamOwner, fc1: ParamOwner,
	w_ih: ParamOwner, w_hh: ParamOwner, mlm_head: ParamOwner,
	block1: ParamOwner & { forward: (self: ParamOwner, x: TensorT) -> TensorT },
	forward: (self: ModelParts, ...Types.RuntimeValue) -> Types.RuntimeValue,
}
type Synthetic = { _inputs: TensorT, _targets: TensorT }
type WordTable = { lo: number?, hi: number?, w0: number?, w1: number?, w2: number?, w3: number? }
local function num(v: Types.RuntimeValue): number
	if typeof(v) == "number" then return v end
	local t = v :: { lo: number? }
	if t.lo ~= nil then
		local lo = t.lo
		if lo >= 2147483648 then return lo - 4294967296 end
		return lo
	end
	error("Verification: non-numeric tensor element")
end
local function mk(shape: {number}, vals: {number}, dtype: DTypeT?): TensorT
	local t = if dtype ~= nil
		then Tensor.new(shape, {dtype = dtype})
		else Tensor.new(shape)
	local strides: {number} = {}
	local s = 1
	for d = #shape, 1, -1 do strides[d] = s; s *= shape[d] end
	for li = 0, #vals - 1 do
		local idx: {number} = {}
		local r = li
		for d = 1, #shape do
			local c = math.floor(r / strides[d])
			r -= c * strides[d]
			idx[d] = c + 1
		end
		t:set_(idx, vals[li + 1])
	end
	return t
end
local function expect(cond: boolean, name: string, extra: string?)
	if cond then
		passed += 1
	else
		table.insert(failures, name .. (if extra ~= nil then " | " .. extra else ""))
	end
end
local function expectVals(t: TensorT?, want: {number}, tol: number, name: string)
	if t == nil then
		expect(false, name, "returned nil")
		return
	end
	local ok, got = pcall(function() return t:to_table() end)
	if not ok then
		expect(false, name, "to_table failed: " .. tostring(got):sub(1, 120))
		return
	end
	if #got ~= #want then
		expect(false, name, string.format("len got=%d want=%d", #got, #want))
		return
	end
	for i = 1, #want do
		local g = num(got[i])
		if math.abs(g - want[i]) > tol then
			expect(false, name, string.format("i=%d got=%f want=%f", i, g, want[i]))
			return
		end
	end
	expect(true, name)
end
local function ectx(extra: { [string]: Types.RuntimeValue }?): ExecutionCtx
	local c: { [string]: Types.RuntimeValue } = {
		mode = Enums.ExecutionMode.Eager,
		training = Enums.TrainingMode.Train,
		autograd = Enums.AutogradMode.Enabled,
		cacheMode = Enums.CacheMode.None,
		cachePath = false,
	}
	if extra ~= nil then for k, v in pairs(extra) do c[k] = v end end
	return c :: ExecutionCtx
end
local function expectItem(fn: () -> Types.RuntimeValue, want: number, tol: number, name: string)
	local ok, v = pcall(fn)
	if not ok then
		expect(false, name, "failed: " .. tostring(v):sub(1, 120))
		return
	end
	if math.abs(num(v) - want) > tol then
		expect(false, name, string.format("got=%f want=%f", num(v), want))
		return
	end
	expect(true, name)
end
local function shapeStr(t: TensorT?): string
	if t == nil then return "nil" end
	local ok, s = pcall(function() return t.shape end)
	if not ok or s == nil then return "?" end
	return table.concat(s, "x")
end
-- pcall-wrapped forward for new dispatch paths: records failure, yields nil.
local function expectOk<T>(name: string, fn: () -> T): T?
	local ok, res = pcall(fn)
	if not ok then
		expect(false, name, tostring(res):sub(1, 120))
		return nil
	end
	return res :: T
end
-- Building test tensors (task 290): `mk(shape, values, dtype?)` is canonical; pass `Enums.DType.Int64`
-- for index/target tensors. `Verification.mkIndex(shape, values)` is exported shorthand. There is NO
-- `LewaTorch.Tensor` export (root has no Tensor field) and `Enums` lives on `Types`, not its own module;
-- `Core.Tensor` is a Folder, so require `Core.Tensor.Tensor` directly.
-- Do not hand-roll index tensors: four separate sessions lost probes rediscovering this.
-- Shared fast-path pin helper (task 280). `ab(label, slowFlag, fastName, wantFast, f)` runs `f` twice:
-- once with the kill switch set (the loop reference) and once without (the fast path), asserts results are
-- identical, that the loop never touches the fast counter, and that the counter moves (or does not) as
-- `wantFast` says. A pin that never enters the fast path proves nothing, which is why the counter is checked.
local function hits(name: string): number
	local v = rawget(_G, name)
	return if typeof(v) == "number" then v else 0
end
local function ab(label: string, slowFlag: string, fastName: string, wantFast: boolean, f: () -> TensorT): TensorT?
	local h0 = hits(fastName)
	rawset(_G, slowFlag, true)
	local okS, slowOut = pcall(f)
	rawset(_G, slowFlag, nil)
	local hMid = hits(fastName)
	local okF, fastOut = pcall(f)
	local h1 = hits(fastName)
	if not okS or not okF then
		expect(false, label, "slow=" .. tostring(slowOut) .. " fast=" .. tostring(fastOut))
		return nil
	end
	local slow = slowOut :: TensorT
	local fast = fastOut :: TensorT
	expect(fast:sub(slow):abs():max():item() == 0, label .. " fast==loop")
	expect(hMid == h0, label .. " loop path does not touch fast counter")
	if wantFast then
		expect(h1 > hMid, label .. " fast path taken", tostring(hMid) .. "->" .. tostring(h1))
	else
		expect(h1 == hMid, label .. " fast path NOT taken", tostring(hMid) .. "->" .. tostring(h1))
	end
	return fast
end
-- Task 292: one path for constructing non-f32 test tensors (Bool / Int32 / Int64 / ...).
-- `mkIndex` stays as the Int64 shorthand so existing call sites are unchanged.
local function mkDtype(shape: { number }, vals: { number }, dtype: DTypeT): TensorT
	return mk(shape, vals, dtype)
end
local function mkIndex(shape: { number }, vals: { number }): TensorT
	return mkDtype(shape, vals, Enums.DType.Int64)
end
-- Task 305: an under-filled kit must fail loudly, naming the field, instead of
-- failing at `nil` deep inside a pin. `needs` entries are either a name (must be
-- non-nil) or { name, expectedTypeof } when the type matters too.
local function checkKit(kit: { [string]: Types.RuntimeValue }, needs: { string | { string } })
	local missing = {}
	for _, need in ipairs(needs) do
		local name: string
		local want: string? = nil
		if type(need) == "table" then
			local arr = need :: { string }
			name = arr[1]
			want = arr[2]
		else
			name = need :: string
		end
		local v = kit[name]
		if v == nil then
			missing[#missing + 1] = name .. " (nil)"
		elseif want ~= nil and typeof(v) ~= want then
			missing[#missing + 1] = name .. " (expected " .. want .. ", got " .. typeof(v) .. ")"
		end
	end
	assert(#missing == 0, "VERIFY_KIT is missing helpers: " .. table.concat(missing, ", "))
end
-- Task 302: ONE kit table passed to every extra pin module. Adding a helper means
-- editing this table, not every `Run(...)` signature.
-- Task 319: kill-switch list as DATA.
local KILL_SWITCHES = { "__lewaTorchBincountSlow", "__lewaTorchCEFlatReadOff", "__lewaTorchCloneNoFast", "__lewaTorchConvTransposeBwdRef", "__lewaTorchCrossEntropySlow", "__lewaTorchIndexAddSlow", "__lewaTorchNLLLossMemset", "__lewaTorchNLLLossPerRow", "__lewaTorchNLLLossSlow", "__lewaTorchRepeatInterleaveSlow", "__lewaTorchScatterAddSlow" }
Verification.KILL_SWITCHES = KILL_SWITCHES
local VERIFY_KIT = {
	killSwitches = KILL_SWITCHES,    check = checkKit,
	sequenceRng = require(script.Parent.VerificationMeta).sequenceRng,
	expect = expect, expectVals = expectVals, expectItem = expectItem, expectOk = expectOk,
	ectx = ectx, shapeStr = shapeStr, num = num, hits = hits, ab = ab,
	mk = mk, mkDtype = mkDtype, Enums = Enums, Functional = Functional,
	Tensor = Tensor, Types = Types, LewaTorch = LewaTorch,
}
-- Task 173g: this took an `opts` argument that it never read. Nobody could pass an option and have it do
-- anything, so the parameter is gone rather than documented.
function Verification.ClearAccumulators(): number
	-- Task 174hf: trimMemory() calls this mid-run. Clearing failures here would erase a
	-- check that already failed while Run() keeps counting, so refuse to clear while active.
	if runActive then return 0 end
	local n = #failures
	failures = {}
	return n
end
local function runSuite(): {passed: number, failed: number, failures: {string}, modules: {[string]: number}, claims: number, covered: number, uncovered: {string}, detached: {string}, backfail: {string}}
passed = 0
	failures = {}
	-- Task 93: start from a cold compiled cache regardless of what ran in this clone before.
	Router.ResetCompiled()
	local groupCounts = {}
	-- Task 293: reset the CE span-read reason counters so a second Run() reports the same numbers as the first.
	rawset(_G, "__lewaTorchCEFlatReasons", nil)
	rawset(_G, "__lewaTorchCEFlatLast", nil)
	rawset(_G, "__lewaTorchCEFlatRead", 0)
	-- Task 313: same rule as 251/293 — a counter a pin reads must start at zero.
	rawset(_G, "__lewaTorchCloneFastHits", 0)
	-- Task 174u: the pin at the transposed-clone check used to assert an absolute count (`hits0 == 8`),
	-- which is a record of how many fast-path clones the checks above happen to make - it read 26 once
	-- the landed code changed and the pin failed for a reason that had nothing to do with carry-over.
	-- The property the pin wants is "this run started the counter at zero", so record that here.
	local cloneCounterBase = rawget(_G, "__lewaTorchCloneFastHits") or 0
	-- Task 317: clear kill switches a pin may have left set. A throw between set and
	-- clear would otherwise poison every later pin in this process, invisibly.
	for _, sw in ipairs(KILL_SWITCHES) do
		rawset(_G, sw, nil)
	end
	local TOL = 1e-5
	local I64 = Enums.DType.Int64
	local Bool = Enums.DType.Bool
	-- where / masked_fill / masked_select
	expectVals(mk({3}, {1, 2, 3}):where(mkDtype({3}, {1, 0, 1}, Bool), mk({3}, {10, 20, 30})), {1, 20, 3}, TOL, "where")
	expectVals(mk({3}, {1, 2, 3}):masked_fill(mkDtype({3}, {0, 1, 0}, Bool), 9), {1, 9, 3}, TOL, "masked_fill")
	local ms = mk({3}, {5, 6, 7}):masked_select(mkDtype({3}, {1, 0, 1}, Bool))
	expect(shapeStr(ms) == "2", "masked_select shape")
	expectVals(ms, {5, 7}, TOL, "masked_select")
	-- index_select / gather / scatter_
	expectVals(mk({2, 2}, {1, 2, 3, 4}):index_select(2, mk({2}, {2, 1}, I64)), {2, 1, 4, 3}, TOL, "index_select")
	expectVals(mk({2, 2}, {10, 20, 30, 40}):gather(2, mk({2, 2}, {2, 1, 1, 2}, I64)), {20, 10, 30, 40}, TOL, "gather")
	local sc0 = mk({2, 2}, {0, 0, 0, 0})
	sc0:scatter_(2, mk({2, 2}, {1, 2, 2, 1}, I64), mk({2, 2}, {5, 6, 7, 8}))
	expectVals(sc0, {5, 6, 8, 7}, TOL, "scatter_")
	-- comparisons / all / any / predicates
	local abc = mk({3}, {1, 2, 3})
	expectVals(abc:eq(2), {0, 1, 0}, TOL, "eq")
	expectVals(abc:ne(2), {1, 0, 1}, TOL, "ne")
	expectVals(abc:lt(2), {1, 0, 0}, TOL, "lt")
	expectVals(abc:gt(2), {0, 0, 1}, TOL, "gt")
	expectVals(abc:le(2), {1, 1, 0}, TOL, "le")
	expectVals(abc:ge(2), {0, 1, 1}, TOL, "ge")
	expectItem(function() return abc:ge(abc):all():item() end, 1, TOL, "all self")
	expectItem(function() return mk({2}, {1, 0}, Bool):all():item() end, 0, TOL, "all false")
	expectItem(function() return mk({2}, {0, 1}, Bool):any():item() end, 1, TOL, "any true")
	expectVals(mk({2, 2}, {1, 0, 1, 1}, Bool):all(1), {1, 0}, TOL, "all dim")
	local special = mk({4}, {0 / 0, math.huge, 1.5, -math.huge})
	expectVals(special:isnan(), {1, 0, 0, 0}, TOL, "isnan")
	expectVals(special:isinf(), {0, 1, 0, 1}, TOL, "isinf")
	expectVals(special:isfinite(), {0, 0, 1, 0}, TOL, "isfinite")
	expect(abc:isclose(mk({3}, {1, 2 + 1e-9, 3})):allclose(mk({3}, {0, 0, 0})) == false, "allclose false")
	expect(abc:allclose(mk({3}, {1, 2 + 1e-9, 3})) == true, "allclose true")
	-- argmax / argmin (Int64 positions)
	expectItem(function() return mk({3}, {3, 1, 2}):argmax():item() end, 1, TOL, "argmax flat")
	expectItem(function() return mk({3}, {3, 1, 2}):argmin():item() end, 2, TOL, "argmin flat")
	expectVals(mk({2, 2}, {1, 4, 3, 2}):argmax(2), {2, 1}, TOL, "argmax dim")
	expectVals(mk({2, 2}, {1, 4, 3, 2}):argmin(2), {1, 2}, TOL, "argmin dim")
	-- linalg: outer / mv / bmm / addmm / diag / triu / tril / trace / cross
	expectVals(mk({2}, {1, 2}):outer(mk({3}, {10, 20, 30})), {10, 20, 30, 20, 40, 60}, TOL, "outer")
	expectVals(mk({2, 2}, {1, 2, 3, 4}):mv(mk({2}, {10, 20})), {50, 110}, TOL, "mv")
	expectVals(mk({1, 2, 2}, {1, 0, 0, 1}):bmm(mk({1, 2, 1}, {5, 6})), {5, 6}, TOL, "bmm")
	expectVals(mk({1, 2}, {100, 100}):addmm(mk({1, 2}, {1, 2}), mk({2, 2}, {1, 0, 0, 1})), {101, 102}, TOL, "addmm")
	expectVals(mk({2, 2}, {1, 2, 3, 4}):diag(), {1, 4}, TOL, "diag")
	expectVals(mk({2, 2}, {1, 2, 3, 4}):triu(), {1, 2, 0, 4}, TOL, "triu")
	expectVals(mk({2, 2}, {1, 2, 3, 4}):tril(), {1, 0, 3, 4}, TOL, "tril")
	expectItem(function() return mk({2, 2}, {1, 2, 3, 4}):trace():item() end, 5, TOL, "trace")
	expectVals(mk({3}, {1, 0, 0}):cross(mk({3}, {0, 1, 0})), {0, 0, 1}, TOL, "cross")
	expectItem(function() return mk({2, 2}, {1, 2, 3, 4}):frobenius():item() end, math.sqrt(30), 1e-4, "frobenius")
	-- unary math
	expectVals(mk({3}, {1, 2, 4}):log2(), {0, 1, 2}, TOL, "log2")
	expectVals(mk({2}, {10, 100}):log10(), {1, 2}, TOL, "log10")
	expectVals(mk({2}, {0, 1}):log1p(), {0, math.log(2)}, TOL, "log1p")
	expectVals(mk({3}, {0.5, 1.5, 2.5}):round(), {0, 2, 2}, TOL, "round bankers")
	expectVals(mk({2}, {1.25, -1.25}):frac(), {0.25, -0.25}, TOL, "frac")
	expectVals(mk({2}, {2, 4}):reciprocal(), {0.5, 0.25}, TOL, "reciprocal")
	expectVals(mk({1}, {3}):square(), {9}, TOL, "square")
	expectVals(mk({2}, {1, 2}):map_(function(v) return v * 2 end), {2, 4}, TOL, "map_")
	expectVals(mk({2}, {1, math.exp(1)}):log_(), {0, 1}, TOL, "log_")
	-- conv / pool differential vs hand-computed
	local cin = mk({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})
	local cw = mk({1, 1, 2, 2}, {1, 1, 1, 1})
	expectVals(Functional.conv2d(cin, cw), {12, 16, 24, 28}, 1e-4, "conv2d")
	local pin = mk({1, 1, 2, 2}, {1, 3, 2, 4})
	expectVals(Functional.max_pool2d(pin, 2), {4}, TOL, "max_pool2d")
	expectVals(Functional.avg_pool2d(pin, 2), {2.5}, TOL, "avg_pool2d")
	expectVals(Functional.conv1d(mk({1, 1, 4}, {1, 2, 3, 4}), mk({1, 1, 2}, {1, 1})), {3, 5, 7}, 1e-4, "conv1d")
	expectVals(Functional.max_pool1d(mk({1, 1, 4}, {1, 3, 2, 4}), 2), {3, 4}, TOL, "max_pool1d")
	local c3in = mk({1, 1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})
	expectVals(Functional.conv3d(c3in, mk({1, 1, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 1})), {36}, 1e-4, "conv3d")
	expectVals(Functional.max_pool3d(c3in, 2), {8}, TOL, "max_pool3d")
	expectVals(Functional.avg_pool3d(c3in, 2), {4.5}, TOL, "avg_pool3d")
	-- backward rules: analytic hand-derived grads
	do
		local x = mk({2}, {1, 2}); x:requires_grad_(true)
		local y = mk({2}, {10, 20}); y:requires_grad_(true)
		local c = mk({2}, {1, 0}, Bool)
		local okBw, errBw = pcall(function() x:where(c, y):sum():backward() end)
		if not okBw then expect(false, "where backward", tostring(errBw):sub(1, 120)) end
		expectVals(x.grad, {1, 0}, TOL, "where backward x")
		expectVals(y.grad, {0, 1}, TOL, "where backward y")
	end
	do
		local s = mk({3}, {10, 20, 30}); s:requires_grad_(true)
		local okBw, errBw = pcall(function() s:gather(1, mk({2}, {2, 3}, I64)):sum():backward() end)
		if not okBw then expect(false, "gather backward", tostring(errBw):sub(1, 120)) end
		expectVals(s.grad, {0, 1, 1}, TOL, "gather backward")
	end
	do
		local p = mk({1, 1, 2, 2}, {1, 3, 2, 4}); p:requires_grad_(true)
		local okBw, errBw = pcall(function()
			Router.Execute("max_pool2d", {p}, ectx({kernel = {2, 2}, stride = {2, 2}, padding = {0, 0}})):sum():backward()
		end)
		if not okBw then expect(false, "max_pool2d backward", tostring(errBw):sub(1, 120)) end
		expectVals(p.grad, {0, 0, 0, 1}, TOL, "max_pool2d backward")
	end
	do
		local p = mk({1, 1, 2, 2}, {1, 3, 2, 4}); p:requires_grad_(true)
		local okBw, errBw = pcall(function()
			Router.Execute("avg_pool2d", {p}, ectx({kernel = {2, 2}, stride = {2, 2}, padding = {0, 0}})):sum():backward()
		end)
		if not okBw then expect(false, "avg_pool2d backward", tostring(errBw):sub(1, 120)) end
		expectVals(p.grad, {0.25, 0.25, 0.25, 0.25}, TOL, "avg_pool2d backward")
	end
	do
		local ci = mk({1, 1, 2, 2}, {1, 1, 1, 1}); ci:requires_grad_(true)
		local cw2 = mk({1, 1, 1, 1}, {2}); cw2:requires_grad_(true)
		local okBw, errBw = pcall(function()
			Router.Execute("conv2d", {ci, cw2}, ectx({stride = {1, 1}, padding = {0, 0}, dilation = {1, 1}})):sum():backward()
		end)
		if not okBw then expect(false, "conv2d backward", tostring(errBw):sub(1, 120)) end
		expectVals(cw2.grad, {4}, TOL, "conv2d backward weight")
		expectVals(ci.grad, {2, 2, 2, 2}, TOL, "conv2d backward input")
	end
	-- parallel equivalence: Workers 0 vs 2, same math
	do
		local a = mk({2, 2}, {1, 2, 3, 4})
		local b = mk({2, 2}, {5, 6, 7, 8})
		local r0 = a:where(mk({2, 2}, {1, 0, 1, 0}, Bool), b)
		a:set_config({Parallel = {Workers = 2}})
		local r1 = a:where(mk({2, 2}, {1, 0, 1, 0}, Bool), b)
		a:set_config({Parallel = {Workers = 0}})
		expectVals(r0, {1, 6, 3, 8}, TOL, "where workers=0")
		expectVals(r1, {1, 6, 3, 8}, TOL, "where workers=2")
		local q = mk({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})
		q:set_config({Parallel = {Workers = 2}})
		expectVals(Functional.conv2d(q, cw), {12, 16, 24, 28}, 1e-4, "conv2d workers=2")
		q:set_config({Parallel = {Workers = 0}})
	end
	-- inplace aliasing both directions
	do
		local a = mk({2}, {1, 2})
		local b = mk({2}, {10, 20})
		local v = a:reshape({2})
		a:add_(b)
		expectVals(a, {11, 22}, TOL, "add_ self")
		expectVals(v, {11, 22}, TOL, "add_ view sees")
		v:fill_(0)
		expectVals(a, {0, 0}, TOL, "view write original sees")
	end
	-- serialization round-trip (values, shape, dtype)
	do
		local t = mk({2, 2}, {1.5, 2.5, 3.5, 4.5})
		local okS, rt = pcall(function() return Serializer.Load(Serializer.Save(t)) end)
		if not okS then
			expect(false, "serializer", tostring(rt):sub(1, 120))
		else
			expect(shapeStr(rt) == "2x2", "serializer shape")
			expect(rt.dtype == t.dtype, "serializer dtype")
			expectVals(rt, {1.5, 2.5, 3.5, 4.5}, TOL, "serializer values")
		end
		local bt = mk({3}, {1, 0, 1}, Bool)
		local okB, rtb = pcall(function() return Serializer.Load(Serializer.Save(bt)) end)
		if not okB then
			expect(false, "serializer bool", tostring(rtb):sub(1, 120))
		else
			expectVals(rtb, {1, 0, 1}, TOL, "serializer bool")
		end
	end
	-- attention: rows sum to 1, causal runs
	do
		local q = mk({2, 2}, {1, 0, 0, 1})
		local okSdpa, outSdpa = pcall(function() return Functional.scaled_dot_product_attention(q, q, q) end)
		if not okSdpa then
			expect(false, "sdpa", tostring(outSdpa):sub(1, 120))
		else
			expectItem(function() return outSdpa:narrow(1, 1, 1):sum():item() end, 1, 1e-4, "sdpa row1")
			expectItem(function() return outSdpa:narrow(1, 2, 1):sum():item() end, 1, 1e-4, "sdpa row2")
		end
		local okC, outc = pcall(function() return Functional.scaled_dot_product_attention(q, q, q, nil, nil, true) end)
		if not okC then
			expect(false, "sdpa causal", tostring(outc):sub(1, 120))
		else
			expectItem(function() return outc:narrow(1, 1, 1):sum():item() end, 1, 1e-4, "sdpa causal row1")
		end
	end
	-- rng determinism + diagnostics validation
	do
		local r1, r2 = RNG.new(7), RNG.new(7)
		expect(r1:uniform() == r2:uniform(), "rng determinism")
		local ok = DiagValidation.Validate(mk({2}, {1, 2}))
		expect(ok == true, "diagnostics validate")
	end
	-- tensor tail
	do
		local h = expectOk("hadamard", function()
			return mk({2, 2}, {1, 2, 3, 4}):hadamard(mk({2, 2}, {5, 6, 7, 8}))
		end)
		if h ~= nil then expectVals(h, {5, 12, 21, 32}, TOL, "hadamard") end
		local k = expectOk("kron", function()
			return mk({2, 2}, {1, 2, 3, 4}):kron(mk({2, 2}, {0, 5, 6, 7}))
		end)
		if k ~= nil then expectVals(k, {0, 5, 0, 10, 6, 7, 12, 14, 0, 15, 0, 20, 18, 21, 24, 28}, TOL, "kron") end
		local se = expectOk("sum_expr", function()
			return mk({3}, {1, 2, 3}):sum_expr(nil, function(c) return c.value * 2 end)
		end)
		if se ~= nil then expectVals(se, {12}, TOL, "sum_expr all") end
		local se2 = expectOk("sum_expr dim", function()
			return mk({2, 2}, {1, 2, 3, 4}):sum_expr({2}, function(c) return c.value end)
		end)
		if se2 ~= nil then expectVals(se2, {3, 7}, TOL, "sum_expr dim") end
		local cd = expectOk("cdist", function()
			return mk({2, 2}, {0, 0, 3, 4}):cdist(mk({1, 2}, {0, 0}))
		end)
		if cd ~= nil then expectVals(cd, {0, 5}, TOL, "cdist") end
		local pd = expectOk("pdist", function()
			return mk({3, 2}, {0, 0, 3, 4, 6, 8}):pdist()
		end)
		if pd ~= nil then expectVals(pd, {5, 10, 5}, TOL, "pdist") end
		local dt = expectOk("dot", function()
			return mk({3}, {1, 2, 3}):dot(mk({3}, {4, 5, 6}))
		end)
		if dt ~= nil then expectItem(function() return dt:item() end, 32, TOL, "dot") end
		local cs = expectOk("cumsum", function()
			return mk({3}, {1, 2, 3}):cumsum(1)
		end)
		if cs ~= nil then expectVals(cs, {1, 3, 6}, TOL, "cumsum") end
	end
	-- new backward rules (analytic hand-derived grads)
	do
		local a = mk({3}, {1, 2, 3}); a:requires_grad_(true)
		local b = mk({3}, {4, 5, 6}); b:requires_grad_(true)
		local okBw, errBw = pcall(function() a:dot(b):sum():backward() end)
		if not okBw then expect(false, "dot backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {4, 5, 6}, TOL, "dot backward a")
		expectVals(b.grad, {1, 2, 3}, TOL, "dot backward b")
	end
	do
		local m = mk({2, 2}, {1, 2, 3, 4}); m:requires_grad_(true)
		local v = mk({2}, {5, 6}); v:requires_grad_(true)
		local okBw, errBw = pcall(function() m:mv(v):sum():backward() end)
		if not okBw then expect(false, "mv backward", tostring(errBw):sub(1, 120)) end
		expectVals(m.grad, {5, 6, 5, 6}, TOL, "mv backward mat")
		expectVals(v.grad, {4, 6}, TOL, "mv backward vec")
	end
	do
		local a = mk({2}, {2, 3}); a:requires_grad_(true)
		local b = mk({2}, {4, 5}); b:requires_grad_(true)
		local okBw, errBw = pcall(function() a:outer(b):sum():backward() end)
		if not okBw then expect(false, "outer backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {9, 9}, TOL, "outer backward a")
		expectVals(b.grad, {5, 5}, TOL, "outer backward b")
	end
	do
		local A = mk({1, 2, 2}, {1, 2, 3, 4}); A:requires_grad_(true)
		local B = mk({1, 2, 2}, {5, 6, 7, 8}); B:requires_grad_(true)
		local okBw, errBw = pcall(function() A:bmm(B):sum():backward() end)
		if not okBw then expect(false, "bmm backward", tostring(errBw):sub(1, 120)) end
		expectVals(A.grad, {11, 15, 11, 15}, TOL, "bmm backward A")
		expectVals(B.grad, {4, 4, 6, 6}, TOL, "bmm backward B")
	end
	do
		local s0 = mk({1, 2}, {10, 20}); s0:requires_grad_(true)
		local m1 = mk({1, 2}, {1, 2}); m1:requires_grad_(true)
		local m2 = mk({2, 2}, {1, 0, 0, 1}); m2:requires_grad_(true)
		local okBw, errBw = pcall(function() s0:addmm(m1, m2):sum():backward() end)
		if not okBw then expect(false, "addmm backward", tostring(errBw):sub(1, 120)) end
		expectVals(s0.grad, {1, 1}, TOL, "addmm backward self")
		expectVals(m1.grad, {1, 1}, TOL, "addmm backward m1")
		expectVals(m2.grad, {1, 1, 2, 2}, TOL, "addmm backward m2")
	end
	do
		local m = mk({2, 2}, {1, 2, 3, 4}); m:requires_grad_(true)
		local okBw, errBw = pcall(function() m:diag():sum():backward() end)
		if not okBw then expect(false, "diag backward", tostring(errBw):sub(1, 120)) end
		expectVals(m.grad, {1, 0, 0, 1}, TOL, "diag backward")
	end
	do
		local m = mk({2, 2}, {1, 2, 3, 4}); m:requires_grad_(true)
		local okBw, errBw = pcall(function() m:triu():sum():backward() end)
		if not okBw then expect(false, "triu backward", tostring(errBw):sub(1, 120)) end
		expectVals(m.grad, {1, 1, 0, 1}, TOL, "triu backward")
	end
	do
		local m = mk({2, 2}, {1, 2, 3, 4}); m:requires_grad_(true)
		local okBw, errBw = pcall(function() m:tril():sum():backward() end)
		if not okBw then expect(false, "tril backward", tostring(errBw):sub(1, 120)) end
		expectVals(m.grad, {1, 0, 1, 1}, TOL, "tril backward")
	end
	do
		local m = mk({2, 2}, {1, 2, 3, 4}); m:requires_grad_(true)
		local okBw, errBw = pcall(function() m:trace():backward() end)
		if not okBw then expect(false, "trace backward", tostring(errBw):sub(1, 120)) end
		expectVals(m.grad, {1, 0, 0, 1}, TOL, "trace backward")
	end
	do
		local s = mk({3}, {10, 20, 30}); s:requires_grad_(true)
		local okBw, errBw = pcall(function() s:index_select(1, mk({2}, {2, 1}, I64)):sum():backward() end)
		if not okBw then expect(false, "index_select backward", tostring(errBw):sub(1, 120)) end
		expectVals(s.grad, {1, 1, 0}, TOL, "index_select backward")
	end
	do
		local a = mk({3}, {1, 0, 0}); a:requires_grad_(true)
		local b = mk({3}, {0, 1, 0}); b:requires_grad_(true)
		local okBw, errBw = pcall(function() a:cross(b):sum():backward() end)
		if not okBw then expect(false, "cross backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {1, 0, -1}, TOL, "cross backward a")
		expectVals(b.grad, {0, 1, -1}, TOL, "cross backward b")
	end
	do
		local s = mk({3}, {1, 2, 3}); s:requires_grad_(true)
		local okBw, errBw = pcall(function() s:cumsum(1):sum():backward() end)
		if not okBw then expect(false, "cumsum backward", tostring(errBw):sub(1, 120)) end
		expectVals(s.grad, {3, 2, 1}, TOL, "cumsum backward")
	end
	-- Task 748: the gap that let var and std rot. Run() did not touch var, std or logsumexp,
	-- so Op/Var expanding a reduced mean broke every directional call while 1841 tests stayed
	-- green. Each op below now has a value check and a gradient check inside Run() itself.
	do
		local q = mkDtype({2, 2}, {0.5, -1.5, 2.0, 3.0}, Enums.DType.Float64)
		-- rows are {0.5,-1.5} and {2,3}: var 1.0 and 0.25, std 1.0 and 0.5. (The whole-surface
		-- var is 2.875; a directional var is not that, which is the mistake this test caught.)
		expectItem(function() return q:var(2):get({ 1 }) end, 1.0, TOL, "var dim")
		expectItem(function() return q:var(2):get({ 2 }) end, 0.25, TOL, "var dim row 2")
		expect(shapeStr(q:var(2, true)) == "2x1", "var keepdim shape")
		expectItem(function() return q:std(2):get({ 1 }) end, 1.0, TOL, "std dim")
		-- Explicit float dtype: Tensor.new(shape) defaults to an integer tensor, and var of an
		-- integer tensor is not the float reference these checks name.
		local fq = mkDtype({2, 2}, {1.0, 2.0, 3.0, 4.0}, Enums.DType.Float64)
		expectItem(function() return fq:var():item() end, 1.25, TOL, "var full")
		expectItem(function() return fq:std(2):get({ 1 }) end, 0.5, TOL, "std dim values")
		expect(shapeStr(fq:std(2, true)) == "2x1", "std keepdim shape")
	end
	do
		local v = mkDtype({2, 2}, {0.5, -1.5, 2.0, 3.0}, Enums.DType.Float64); v:requires_grad_(true)
		local okBw, errBw = pcall(function() v:var(2):sum():backward() end)
		if not okBw then expect(false, "var backward", tostring(errBw):sub(1, 120)) end
		expectVals(v.grad, {1, -1, -0.5, 0.5}, TOL, "var backward")
	end
	do
		local sv = mkDtype({2, 2}, {1.0, 2.0, 3.0, 4.0}, Enums.DType.Float64); sv:requires_grad_(true)
		local okBw, errBw = pcall(function() sv:std(2):sum():backward() end)
		if not okBw then expect(false, "std backward", tostring(errBw):sub(1, 120)) end
		-- std rows are 0.5 each, so d std/dx = (x - mean) / (n * std) = (x - 1.5) / 2 on row 1 and
		-- (x - 3.5) / 2 on row 2: {-0.5, 0.5, -0.5, 0.5}. Confirmed against a central difference.
		expectVals(sv.grad, {-0.5, 0.5, -0.5, 0.5}, TOL, "std backward")
	end
	do
		local lx = mkDtype({1, 4}, {1.0, 2.0, 4.0, 8.0}, Enums.DType.Float64)
		expectItem(function() return lx:logsumexp(2):get({ 1 }) end,
			math.log(math.exp(1) + math.exp(2) + math.exp(4) + math.exp(8)), TOL, "logsumexp")
		expect(shapeStr(lx:logsumexp(2, true)) == "1x1", "logsumexp keepdim shape")
		expectItem(function() return mkDtype({2, 2}, {0.0, 0.0, 0.0, 0.0}, Enums.DType.Float64):logsumexp(2):get({ 1 }) end, math.log(2), TOL, "logsumexp zeros")
	end
	do
		local lx = mkDtype({1, 2}, {1.0, 2.0}, Enums.DType.Float64); lx:requires_grad_(true)
		local okBw, errBw = pcall(function() lx:logsumexp(2):sum():backward() end)
		if not okBw then expect(false, "logsumexp backward", tostring(errBw):sub(1, 120)) end
		local pOne = 1 / (1 + math.exp(1))
		expectVals(lx.grad, {pOne, 1 - pOne}, TOL, "logsumexp backward")
	end
	do
		-- Task 749: masked_select has a real gradient now, so there is no refusal left to test.
		-- The gradient is g at the kept cells and zero elsewhere; a central difference confirms it.
		local mx = mk({3}, {5.0, 6.0, 7.0}); mx:requires_grad_(true)
		local okBw, errBw = pcall(function()
			mx:masked_select(mkDtype({3}, {1, 0, 1}, Bool)):sum():backward()
		end)
		if not okBw then expect(false, "masked_select backward", tostring(errBw):sub(1, 120)) end
		expectVals(mx.grad, {1, 0, 1}, TOL, "masked_select backward")
		local h = 1e-4
		local fdOk = true
		for i = 1, 3 do
			local up = { 5.0, 6.0, 7.0 }
			local dn = { 5.0, 6.0, 7.0 }
			up[i] += h
			dn[i] -= h
			local su = mkDtype({3}, up, Enums.DType.Float64):masked_select(mkDtype({3}, {1, 0, 1}, Bool)):sum():item()
			local sd = mkDtype({3}, dn, Enums.DType.Float64):masked_select(mkDtype({3}, {1, 0, 1}, Bool)):sum():item()
			local numeric = (su - sd) / (2 * h)
			if math.abs(numeric - mx.grad:get({ i })) > 1e-4 then fdOk = false end
		end
		expect(fdOk, "masked_select backward matches a central difference")
		local empty = mk({3}, {5.0, 6.0, 7.0}):masked_select(mkDtype({3}, {0, 0, 0}, Bool))
		expect(shapeStr(empty) == "0", "masked_select empty selection")
	end
	-- Task 748b: the four methods the census found with no verification path at all.
	expectVals(mk({3}, {1.2, 2.5, -1.2}):ceil(), {2, 3, -1}, TOL, "ceil")
	do
		local ip = mk({2}, {6.0, 8.0}); ip:div_(2); expectVals(ip, {3, 4}, TOL, "div_")
		local ip2 = mk({2}, {3.0, 4.0}); ip2:mul_(2); expectVals(ip2, {6, 8}, TOL, "mul_")
		local ip3 = mk({2}, {5.0, 7.0}); ip3:sub_(2); expectVals(ip3, {3, 5}, TOL, "sub_")
	end
	do
		-- all/any produce flags, not numbers: a gradient request must be refused, never a silent zero.
		local ax = mk({2}, {1.0, 0.0}); ax:requires_grad_(true)
		expect(not pcall(function() return ax:all() end), "all refuses a grad-requiring input")
		expect(not pcall(function() return ax:any() end), "any refuses a grad-requiring input")
	end
	do
		local A = mk({2, 2}, {1, 2, 3, 4}); A:requires_grad_(true)
		local B = mk({2, 2}, {0, 1, 1, 0}); B:requires_grad_(true)
		local okBw, errBw = pcall(function() A:kron(B):sum():backward() end)
		if not okBw then expect(false, "kron backward", tostring(errBw):sub(1, 120)) end
		expectVals(A.grad, {2, 2, 2, 2}, TOL, "kron backward A")
		expectVals(B.grad, {10, 10, 10, 10}, TOL, "kron backward B")
	end
	do
		local A = mk({1, 2}, {0, 0}); A:requires_grad_(true)
		local B = mk({1, 2}, {3, 4}); B:requires_grad_(true)
		local okBw, errBw = pcall(function() A:cdist(B):sum():backward() end)
		if not okBw then expect(false, "cdist backward", tostring(errBw):sub(1, 120)) end
		expectVals(A.grad, {-0.6, -0.8}, TOL, "cdist backward A")
		expectVals(B.grad, {0.6, 0.8}, TOL, "cdist backward B")
	end
	do
		local X = mk({2, 2}, {0, 0, 3, 4}); X:requires_grad_(true)
		local okBw, errBw = pcall(function() X:pdist():sum():backward() end)
		if not okBw then expect(false, "pdist backward", tostring(errBw):sub(1, 120)) end
		expectVals(X.grad, {-0.6, -0.8, 0.6, 0.8}, TOL, "pdist backward")
	end
	do
		local x1 = mk({1, 2}, {1, 2}); x1:requires_grad_(true)
		local x2 = mk({1, 3}, {1, 2, 3}); x2:requires_grad_(true)
		local W = mk({3, 2, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0})
		local bout = expectOk("bilinear", function()
			return Functional.bilinear(x1, x2, W)
		end)
		if bout ~= nil then
			expect(shapeStr(bout) == "1x3", "bilinear shape")
			expectVals(bout, {5, 15, 6}, TOL, "bilinear")
			local okBw, errBw = pcall(function() bout:sum():backward() end)
			if not okBw then expect(false, "bilinear backward", tostring(errBw):sub(1, 120)) end
			expectVals(x1.grad, {10, 8}, TOL, "bilinear backward x1")
			expectVals(x2.grad, {4, 5, 4}, TOL, "bilinear backward x2")
		end
	end
	do
		local ci = mk({1, 1, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 1}); ci:requires_grad_(true)
		local cw = mk({1, 1, 1, 1, 1}, {2}); cw:requires_grad_(true)
		local okBw, errBw = pcall(function()
			Router.Execute("conv3d", {ci, cw}, ectx({stride = {1, 1, 1}, padding = {0, 0, 0}, dilation = {1, 1, 1}})):sum():backward()
		end)
		if not okBw then expect(false, "conv3d backward", tostring(errBw):sub(1, 120)) end
		expectVals(cw.grad, {8}, TOL, "conv3d backward weight")
		expectVals(ci.grad, {2, 2, 2, 2, 2, 2, 2, 2}, TOL, "conv3d backward input")
	end
	do
		local p = mk({1, 1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}); p:requires_grad_(true)
		local okBw, errBw = pcall(function()
			Router.Execute("max_pool3d", {p}, ectx({kernel = {2, 2, 2}, stride = {2, 2, 2}, padding = {0, 0, 0}})):sum():backward()
		end)
		if not okBw then expect(false, "max_pool3d backward", tostring(errBw):sub(1, 120)) end
		expectVals(p.grad, {0, 0, 0, 0, 0, 0, 0, 1}, TOL, "max_pool3d backward")
	end
	-- compile: flag, equivalence, dispatch-cache accounting
	do
		local c = mk({2}, {1, 2})
		local ret = expectOk("compile", function() return c:compile() end)
		if ret ~= nil then
			expect(rawequal(ret, c), "compile returns self")
			expect((c :: CompiledGraph)._compiled == true, "compile flag")
			local a = mk({2, 2}, {1, 2, 3, 4}); a:compile()
			local b = mk({2, 2}, {5, 6, 7, 8}); b:compile()
			local e1 = mk({2, 2}, {1, 2, 3, 4})
			local e2 = mk({2, 2}, {5, 6, 7, 8})
			Router.ResetCompiled()
local s0 = Router.CompiledStats()
			local r1 = expectOk("compiled chain", function() return a:mul(b):add(a):sum() end)
			local r2 = expectOk("compiled chain repeat", function() return a:mul(b):add(a):sum() end)
			local re = expectOk("eager chain", function() return e1:mul(e2):add(e1):sum() end)
			if r1 ~= nil and r2 ~= nil and re ~= nil then
				expectItem(function() return r1:item() end, 80, 1e-4, "compiled values")
				expect(math.abs(r1:item() - re:item()) < 1e-9, "compiled vs eager equivalence")
				local s1 = Router.CompiledStats()
				expect(s1.misses - s0.misses == 3, "compiled dispatch misses")
				expect(s1.hits - s0.hits == 3, "compiled dispatch hits")
			end
		end
	end
	-- NN coverage: transpose convs, adaptive pools, pad, rope, losses, ctc,
	-- bilinear (fwd in backward block), diagonal, sampling, sequences
	do
		local t2 = expectOk("conv_transpose2d", function()
			return Functional.conv_transpose2d(mk({1, 1, 2, 2}, {1, 1, 1, 1}), mk({1, 1, 1, 1}, {3}))
		end)
		if t2 ~= nil then expectVals(t2, {3, 3, 3, 3}, 1e-4, "conv_transpose2d") end
		local t1 = expectOk("conv_transpose1d", function()
			return Functional.conv_transpose1d(mk({1, 1, 3}, {1, 2, 3}), mk({1, 1, 2}, {1, 1}))
		end)
		if t1 ~= nil then expectVals(t1, {1, 3, 5, 3}, 1e-4, "conv_transpose1d") end
		local t3 = expectOk("conv_transpose3d", function()
			return Functional.conv_transpose3d(mk({1, 1, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 1}), mk({1, 1, 1, 1, 1}, {1}))
		end)
		if t3 ~= nil then expectVals(t3, {1, 1, 1, 1, 1, 1, 1, 1}, 1e-4, "conv_transpose3d") end
		local ap = expectOk("adaptive_avg_pool2d", function()
			return Functional.adaptive_avg_pool2d(mk({1, 1, 4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}), {2, 2})
		end)
		if ap ~= nil then expectVals(ap, {3.5, 5.5, 11.5, 13.5}, TOL, "adaptive_avg_pool2d") end
		local mp = expectOk("adaptive_max_pool2d", function()
			return Functional.adaptive_max_pool2d(mk({1, 1, 4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}), {2, 2})
		end)
		if mp ~= nil then expectVals(mp, {6, 8, 14, 16}, TOL, "adaptive_max_pool2d") end
		local a1 = expectOk("adaptive_avg_pool1d", function()
			return Functional.adaptive_avg_pool1d(mk({1, 1, 4}, {1, 3, 2, 4}), 2)
		end)
		if a1 ~= nil then expectVals(a1, {2, 3}, TOL, "adaptive_avg_pool1d") end
		local m1 = expectOk("adaptive_max_pool1d", function()
			return Functional.adaptive_max_pool1d(mk({1, 1, 4}, {1, 3, 2, 4}), 2)
		end)
		if m1 ~= nil then expectVals(m1, {3, 4}, TOL, "adaptive_max_pool1d") end
		local a3 = expectOk("adaptive_avg_pool3d", function()
			return Functional.adaptive_avg_pool3d(mk({1, 1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), {1, 1, 1})
		end)
		if a3 ~= nil then expectVals(a3, {4.5}, TOL, "adaptive_avg_pool3d") end
		local m3 = expectOk("adaptive_max_pool3d", function()
			return Functional.adaptive_max_pool3d(mk({1, 1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}), {1, 1, 1})
		end)
		if m3 ~= nil then expectVals(m3, {8}, TOL, "adaptive_max_pool3d") end
		local pc = expectOk("pad constant", function()
			return Functional.pad(mk({3}, {1, 2, 3}), {1, 1}, "constant", 9)
		end)
		if pc ~= nil then expectVals(pc, {9, 1, 2, 3, 9}, TOL, "pad constant") end
		local pr = expectOk("pad replicate", function()
			return Functional.pad(mk({3}, {1, 2, 3}), {1, 0}, "replicate")
		end)
		if pr ~= nil then expectVals(pr, {1, 1, 2, 3}, TOL, "pad replicate") end
		local pf = expectOk("pad reflect", function()
			return Functional.pad(mk({4}, {1, 2, 3, 4}), {2, 0}, "reflect")
		end)
		if pf ~= nil then expectVals(pf, {3, 2, 1, 2, 3, 4}, TOL, "pad reflect") end
		local py = expectOk("pad circular", function()
			return Functional.pad(mk({3}, {1, 2, 3}), {0, 2}, "circular")
		end)
		if py ~= nil then expectVals(py, {1, 2, 3, 1, 2}, TOL, "pad circular") end
		local ro = expectOk("rope identity", function()
			return Functional.rotary_embedding(mk({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}), mk({2, 2}, {0, 0, 0, 0}), mk({2, 2}, {1, 1, 1, 1}))
		end)
		if ro ~= nil then expectVals(ro, {1, 2, 3, 4, 5, 6, 7, 8}, TOL, "rope identity") end
		local ro2 = expectOk("rope quarter", function()
			return Functional.rotary_embedding(mk({1, 2}, {1, 2}), mk({1, 1}, {1}), mk({1, 1}, {0}))
		end)
		if ro2 ~= nil then expectVals(ro2, {-2, 1}, TOL, "rope quarter") end
		local pl = expectOk("poisson log", function()
			return Functional.poisson_nll_loss(mk({2}, {0, 0}), mk({2}, {1, 2}))
		end)
		if pl ~= nil then expectItem(function() return pl:item() end, 1, TOL, "poisson log") end
		local pn = expectOk("poisson raw", function()
			return Functional.poisson_nll_loss(mk({2}, {1, 1}), mk({2}, {1, 1}), false)
		end)
		if pn ~= nil then expectItem(function() return pn:item() end, 1, 1e-4, "poisson raw") end
		local gs = expectOk("gaussian", function()
			return Functional.gaussian_nll_loss(mk({1}, {0}), mk({1}, {0}), mk({1}, {1}))
		end)
		if gs ~= nil then expectItem(function() return gs:item() end, 0, TOL, "gaussian") end
		local dg = expectOk("diagonal", function()
			return Functional.diagonal(mk({2, 2}, {1, 2, 3, 4}))
		end)
		if dg ~= nil then expectVals(dg, {1, 4}, TOL, "diagonal") end
		local dg1 = expectOk("diagonal offset", function()
			return Functional.diagonal(mk({2, 2}, {1, 2, 3, 4}), 1)
		end)
		if dg1 ~= nil then expectVals(dg1, {2}, TOL, "diagonal offset") end
		local mu = expectOk("multinomial", function()
			return Functional.multinomial(mk({2}, {1, 0}), 3, true)
		end)
		if mu ~= nil then expectVals(mu, {1, 1, 1}, TOL, "multinomial deterministic") end
		local ps = expectOk("pad_sequence", function()
			return Functional.pad_sequence({mk({2}, {1, 2}), mk({1}, {3})}, true)
		end)
		if ps ~= nil then expectVals(ps, {1, 2, 3, 0}, TOL, "pad_sequence") end
		local ps2 = expectOk("pad_sequence tf", function()
			return Functional.pad_sequence({mk({2}, {1, 2}), mk({1}, {3})}, false)
		end)
		if ps2 ~= nil then expectVals(ps2, {1, 3, 2, 0}, TOL, "pad_sequence time-first") end
		local pk = expectOk("pack", function()
			return Functional.pack_padded_sequence(mk({2, 2}, {1, 3, 2, 0}), mk({2}, {2, 1}))
		end)
		if pk ~= nil then
			expect(shapeStr(pk) == "3", "pack shape")
			expectVals(pk, {1, 3, 2}, TOL, "pack")
		end
		local oh = expectOk("one_hot", function()
			return Functional.one_hot(mk({3}, {2, 1, 3}), 3)
		end)
		if oh ~= nil then expectVals(oh, {0, 1, 0, 1, 0, 0, 0, 0, 1}, TOL, "one_hot") end
		local em = expectOk("embedding", function()
			return Functional.embedding(mk({2, 2}, {10, 20, 30, 40}), mk({2}, {2, 1}, I64))
		end)
		if em ~= nil then expectVals(em, {30, 40, 10, 20}, TOL, "embedding") end
		local pd2 = expectOk("pairwise_distance", function()
			return Functional.pairwise_distance(mk({2, 2}, {0, 0, 3, 4}), mk({2, 2}, {0, 0, 0, 0}))
		end)
		if pd2 ~= nil then expectVals(pd2, {0.001, 5}, TOL, "pairwise_distance") end
		local mha = expectOk("mha", function()
			local q = mk({2, 2}, {1, 0, 0, 1})
			return Functional.multi_head_attention(q, q, q, 2)
		end)
		if mha ~= nil then
			expect(shapeStr(mha) == "2x2", "mha shape")
			local nn = expectOk("mha finite", function() return mha:isnan():any() end)
			if nn ~= nil then expectItem(function() return nn:item() end, 0, TOL, "mha no nan") end
		end
	end
	-- ctc forward vs brute force + backward vs finite differences
	do
		local lp = mk({2, 1, 2}, {math.log(0.6), math.log(0.4), math.log(0.6), math.log(0.4)})
		lp:requires_grad_(true)
		local tg = mk({1, 1}, {2}, I64)
		local il = mk({1}, {2}, I64)
		local tl = mk({1}, {1}, I64)
		local out = expectOk("ctc", function()
			return Functional.ctc_loss(lp, tg, il, tl, 1, "none")
		end)
		if out ~= nil then
			expectVals(out, {-math.log(0.64)}, 1e-4, "ctc forward")
			local probs = {0.6, 0.4}
			local total = 0
			for a = 1, 2 do for b = 1, 2 do
				local col = {}
				for _, v in ipairs({a, b}) do
					if #col == 0 or col[#col] ~= v then table.insert(col, v) end
				end
				local noblank = {}
				for _, v in ipairs(col) do if v ~= 1 then table.insert(noblank, v) end end
				if #noblank == 1 and noblank[1] == 2 then
					total += probs[a] * probs[b]
				end
			end end
			expect(math.abs(out:get({1}) - (-math.log(total))) < 1e-4, "ctc vs brute force")
			local okBw, errBw = pcall(function() out:sum():backward() end)
			if not okBw then
				expect(false, "ctc backward", tostring(errBw):sub(1, 120))
			elseif lp.grad == nil then
				expect(false, "ctc backward", "nil grad")
			else
				local h = 1e-4
				local okAll = true
				local detail = ""
				for e = 1, 4 do
					local li = e - 1
					local idx = {math.floor(li / 2) + 1, 1, (li % 2) + 1}
					local pp = lp:clone(); pp:requires_grad_(false)
					local pm = lp:clone(); pm:requires_grad_(false)
					pp:set_(idx, pp:get(idx) + h)
					pm:set_(idx, pm:get(idx) - h)
					local fp = Functional.ctc_loss(pp, tg, il, tl, 1, "sum"):item()
					local fm = Functional.ctc_loss(pm, tg, il, tl, 1, "sum"):item()
					local fd = (fp - fm) / (2 * h)
					local got = (lp.grad :: TensorT):get(idx)
					if math.abs(fd - got) > 1e-3 then
						okAll = false
						detail = string.format("e=%d fd=%f got=%f", e, fd, got)
					end
				end
				expect(okAll, "ctc backward vs finite diff", detail)
			end
		end
	end
	-- flow tensors: finite-diff backward + custom backwardAdd dispatch
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-flow")
		local idCfg = {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		}
		local okF, flow = pcall(function() return Flow.New("verify-flow", idCfg) end)
		if not okF then
			expect(false, "flow new", tostring(flow):sub(1, 120))
		else
			local T = Tensor
			local function ft(vals: {number}): FlowNumber
				local t = T.new({#vals})
				for i, v in ipairs(vals) do t:set_({i}, v) end
				local f = FlowTensor.new(flow, t)
				;(f :: FlowNumber).requires_grad = true
				return f
			end
			local a = ft({0.5, 0.25})
			local b = ft({0.5, 0.25})
			local c = a:mul(b):add(a):sum()
			local okBw, errBw = pcall(function() c:backward() end)
			if not okBw then
				expect(false, "flow backward", tostring(errBw):sub(1, 120))
			else
				if a.grad == nil or b.grad == nil then
					expect(false, "flow grads", "nil grad")
				else
					expectVals((a.grad :: FlowNumber).tensor, {1.5, 1.25}, 5e-3, "flow grad a")
					expectVals((b.grad :: FlowNumber).tensor, {0.5, 0.25}, 5e-3, "flow grad b")
				end
			end
			Flow.Destroy("verify-flow")
		end
		Flow.Destroy("verify-flow-c")
		local cCfg = {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
			autograd = {
				backwardAdd = function(g: number, _x: number, _y: number, _r: number)
					return g * 10, g * 20
				end,
			},
		}
		local okC, flowC = pcall(function() return Flow.New("verify-flow-c", cCfg) end)
		if not okC then
			expect(false, "flow custom new", tostring(flowC):sub(1, 120))
		else
			local T = Tensor
			local function fc(vals: {number}): FlowNumber
				local t = T.new({#vals})
				for i, v in ipairs(vals) do t:set_({i}, v) end
				local f = FlowTensor.new(flowC, t)
				;(f :: FlowNumber).requires_grad = true
				return f
			end
			local a = fc({1, 1})
			local b = fc({2, 2})
			local c = a:add(b):sum()
			local okBw, errBw = pcall(function() c:backward() end)
			if not okBw then
				expect(false, "flow custom backward", tostring(errBw):sub(1, 120))
			else
				if a.grad == nil or b.grad == nil then
					expect(false, "flow custom grads", "nil grad")
				else
					expectVals((a.grad :: FlowNumber).tensor, {10, 10}, 1e-2, "flow custom a")
					expectVals((b.grad :: FlowNumber).tensor, {20, 20}, 1e-2, "flow custom b")
				end
			end
			Flow.Destroy("verify-flow-c")
		end
	end
	-- custom (non-numeric) element storage + custom ops + Flow constructors
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-boxed")
		local boxedCfg = {
			elementConstructor = function(n: number) return {v = n} end,
			elementToNumber = function(o: BoxElem) return o.v end,
			operations = {
				add = function(a: BoxElem, b: BoxElem) return {v = a.v + b.v} end,
				mul = function(a: BoxElem, b: BoxElem) return {v = a.v * b.v} end,
			},
		}
		local okB, flowB = pcall(function() return Flow.New("verify-boxed", boxedCfg) end)
		if not okB then
			expect(false, "boxed flow new", tostring(flowB):sub(1, 120))
		else
			local w = expectOk("boxed wrap", function()
				return flowB:wrap({{v = 2}, {v = 3}}, {2})
			end)
			if w ~= nil then
				expect(w:at(1).v == 2 and w:at(2).v == 3, "boxed at round-trip")
				expect(shapeStr(w) == "2", "boxed shape")
				local w2 = flowB:wrap({{v = 4}, {v = 5}}, {2})
				;(w :: FlowBox).requires_grad = true
				;(w2 :: FlowBox).requires_grad = true
				local c = expectOk("boxed add", function() return w:add(w2) end)
				if c ~= nil then
					expect((c:at(1)).v == 6 and (c:at(2)).v == 8, "boxed custom add")
					local s = c:sum()
					local okBw, errBw = pcall(function() s:backward() end)
					if not okBw then
						expect(false, "boxed backward", tostring(errBw):sub(1, 120))
					else
						local ga = (w :: FlowBox).grad
						local gb = (w2 :: FlowBox).grad
						if ga == nil or gb == nil then
							expect(false, "boxed grads", "nil grad")
						else
							expectVals(ga.tensor, {1, 1}, 5e-3, "boxed grad a")
							expectVals(gb.tensor, {1, 1}, 5e-3, "boxed grad b")
						end
					end
				end
			end
			local z = flowB:zeros({2})
			expect(shapeStr(z) == "2", "flow zeros")
			expectVals(z.tensor, {0, 0}, TOL, "flow zeros values")
			local o = flowB:ones({2})
			expectVals(o.tensor, {1, 1}, TOL, "flow ones")
			local f7 = flowB:full({2}, 7)
			expectVals(f7.tensor, {7, 7}, TOL, "flow full")
			local tw = flowB:tensor(mk({2}, {9, 9}))
			expectVals(tw.tensor, {9, 9}, TOL, "flow tensor")
			local wr = flowB:wrap({1, 2}, {2})
			expect(wr:at(1).v == 1 and wr:at(2).v == 2, "flow wrap auto-box")
			local tn = expectOk("flow new T values", function()
				return flowB:new({{v = 2}, {v = 7}})
			end)
			if tn ~= nil then
				expect(shapeStr(tn) == "2", "flow new T shape")
				expect(tn:at(1).v == 2 and tn:at(2).v == 7, "flow new T values")
				expectVals(tn.tensor, {2, 7}, TOL, "flow new T projection")
			end
			local mx = expectOk("flow new mixed", function()
				return flowB:new({{v = 1}, 2}, {2})
			end)
			if mx ~= nil then
				expect(mx:at(1).v == 1 and mx:at(2).v == 2, "flow new mixed")
			end
			local n1 = expectOk("flow new array", function() return flowB:new({1, 2, 3}) end)
			if n1 ~= nil then
				expect(shapeStr(n1) == "3", "flow new shape")
				expectVals(n1.tensor, {1, 2, 3}, TOL, "flow new array")
			end
			local n5 = expectOk("flow new grad flag", function() return flowB:new({1}, nil, true) end)
			if n5 ~= nil then expect((n5 :: FlowBox).requires_grad == true, "flow new grad flag") end
			local n1 = expectOk("flow new array", function() return flowB:new({1, 2, 3}) end)
			if n1 ~= nil then
				expect(shapeStr(n1) == "3", "flow new shape")
				expectVals(n1.tensor, {1, 2, 3}, TOL, "flow new array")
			end
			local n2 = expectOk("flow new shaped", function() return flowB:new({1, 2, 3, 4}, {2, 2}) end)
			if n2 ~= nil then
				expect(shapeStr(n2) == "2x2", "flow new shaped")
				expectVals(n2.tensor, {1, 2, 3, 4}, TOL, "flow new shaped values")
			end
			local n3 = expectOk("flow new fill", function() return flowB:new(5, {2}) end)
			if n3 ~= nil then expectVals(n3.tensor, {5, 5}, TOL, "flow new fill") end
			local n4 = expectOk("flow new wrap", function() return flowB:new(mk({2}, {8, 8})) end)
			if n4 ~= nil then expectVals(n4.tensor, {8, 8}, TOL, "flow new wrap") end
			local n5 = expectOk("flow new grad flag", function() return flowB:new({1}, nil, true) end)
			if n5 ~= nil then expect((n5 :: FlowBox).requires_grad == true, "flow new grad flag") end
			Flow.Destroy("verify-boxed")
		end
	end
	-- FlowTensor matmul (analytic check via main tensors)
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-flow-m")
		local mflow = Flow.New("verify-flow-m", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local function fm(vals: {number}, shape: {number}): FlowNumber
			local t = Tensor.new(shape)
			for li = 0, #vals - 1 do
				local r = math.floor(li / shape[2]) + 1
				local c = (li % shape[2]) + 1
				t:set_({r, c}, vals[li + 1])
			end
			local f = FlowTensor.new(mflow, t)
			;(f :: FlowNumber).requires_grad = true
			return f
		end
		local A = fm({0.5, 0.25, 0.125, 0.5}, {2, 2})
		local B = fm({0.5, 0.25, 0.125, 0.5}, {2, 2})
		local C = expectOk("flow matmul", function() return A:matmul(B) end)
		if C ~= nil then
			expectVals(C.tensor, {0.28125, 0.25, 0.125, 0.28125}, 1e-4, "flow matmul")
			local okBw, errBw = pcall(function() C:sum():backward() end)
			if not okBw then
				expect(false, "flow matmul backward", tostring(errBw):sub(1, 120))
			else
				local gA = (A :: FlowNumber).grad
				local gB = (B :: FlowNumber).grad
				if gA == nil or gB == nil then
					expect(false, "flow matmul grads", "nil grad")
				else
					expectVals(gA.tensor, {0.75, 0.625, 0.75, 0.625}, 1e-3, "flow matmul dA")
					expectVals(gB.tensor, {0.625, 0.625, 0.75, 0.75}, 1e-3, "flow matmul dB")
				end
			end
		end
		Flow.Destroy("verify-flow-m")
	end
	-- mixed main-graph -> flow -> main-graph chain rule
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-mix")
		local mflow = Flow.New("verify-mix", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local x = mk({2}, {1, 2}); x:requires_grad_(true)
		local y = x:mul(2)
		local fy = FlowTensor.new(mflow, y)
		;(fy :: FlowNumber).requires_grad = true
		local fz = fy:add(fy)
		local okBw, errBw = pcall(function() fz:sum():backward() end)
		if not okBw then
			expect(false, "mixed flow backward", tostring(errBw):sub(1, 120))
		else
			local fg = (fy :: FlowNumber).grad
			if fg == nil then
				expect(false, "mixed flow grad", "nil grad")
			else
				local okM, errM = pcall(function() y:backward((fg :: FlowNumber).tensor) end)
				if not okM then
					expect(false, "mixed main backward", tostring(errM):sub(1, 120))
				else
					expectVals(x.grad, {4, 4}, 1e-3, "mixed chain grad")
				end
			end
		end
		Flow.Destroy("verify-mix")
	end
	-- FlowTensor item() on numeric + custom scalars (scalar reads return T)
	do
		local Flow = require(script.Parent.Flow.Flow)
		Flow.Destroy("verify-item")
		local f = Flow.New("verify-item", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local sn = expectOk("flow item new", function() return f:new(42) end)
		if sn ~= nil then
			local it = expectOk("flow item number", function() return sn:item() end)
			if it ~= nil then expect(it == 42, "flow item number") end
		end
		local badArity = pcall(function() return f:new({1, 2}):item() end)
		expect(not badArity, "flow item rejects numel ~= 1")
		Flow.Destroy("verify-item")
		Flow.Destroy("verify-item-b")
		local fb = Flow.New("verify-item-b", {
			elementConstructor = function(n: number) return {v = n} end,
			elementToNumber = function(o: BoxElem) return o.v end,
		})
		local sc = expectOk("flow item custom new", function() return fb:wrap({{v = 7}}, {1}) end)
		if sc ~= nil then
			local it2 = expectOk("flow item custom", function() return sc:item() end)
			if it2 ~= nil then expect((it2 :: BoxElem).v == 7, "flow item custom") end
		end
		Flow.Destroy("verify-item")
		Flow.Destroy("verify-item-b")
	end
	-- regression: true Actor dispatch runs the same math (play mode)
	do
		local Pool = require(script.Parent.Parallel.WorkerPool)
		local beforeRun = Pool.Stats().tasksRun
		local beforeOk = Pool.Stats().tasksSucceeded
		local a = mk({8}, {1, 2, 3, 4, 5, 6, 7, 8})
		local b = mk({8}, {101, 102, 103, 104, 105, 106, 107, 108})
		a:set_config({Parallel = {Workers = 2}})
		local r = expectOk("actor add workers=2", function() return a:add(b) end)
		a:set_config({Parallel = {Workers = 0}})
		if r ~= nil then
			expectVals(r, {102, 104, 106, 108, 110, 112, 114, 116}, TOL, "actor add values")
			if Pool.IsReady() then
				expect(Pool.Stats().tasksRun == beforeRun, "small op declined workers")
				expect(Pool.Stats().tasksSucceeded == beforeOk, "small op in-thread")
			end
		end
	end
	-- regression: compiled replay matches eager (elementwise + dim reduction)
	do
		local Capture = require(script.Parent.Graph.Capture)
		local Comp = require(script.Parent.Compiler.Compiler)
		local a = mk({2, 2}, {1, 2, 3, 4})
		local b = mk({2, 2}, {5, 6, 7, 8})
		local ir = expectOk("capture mul-add", function()
			return Capture.Capture(function(x, y) return ((x:mul(y)):add(x)):sum() end, {a, b})
		end)
		if ir ~= nil then
			local ck = expectOk("compile mul-add", function() return Comp.Compile(ir) end)
			if ck ~= nil then
				local r1 = expectOk("compiled mul-add", function() return ck:execute(a, b) end)
				local re = expectOk("eager mul-add", function() return ((a:mul(b)):add(a)):sum() end)
				if r1 ~= nil and re ~= nil then
					expectItem(function() return r1:item() end, 80, 1e-4, "compiled mul-add values")
					expect(math.abs(r1:item() - re:item()) < 1e-9, "compiled vs eager equivalence")
				end
			end
		end
		local s = mk({2, 2}, {1, 2, 3, 4})
		local ir2 = expectOk("capture sum-dim", function()
			return Capture.Capture(function(x) return x:sum(2, true):add(x:sum(2, true)) end, {s})
		end)
		if ir2 ~= nil then
			local ck2 = expectOk("compile sum-dim", function() return Comp.Compile(ir2) end)
			if ck2 ~= nil then
				local r2 = expectOk("compiled sum-dim", function() return ck2:execute(s) end)
				if r2 ~= nil then
					expectVals(r2, {6, 14}, TOL, "compiled sum-dim values")
				end
			end
		end
	end
	-- nbytes (actual buffer) vs logical_bytes (numel based)
	do
		local t = mk({4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
		expect(t:logical_bytes() == 16 * t:elementSize(), "logical_bytes")
		expect(t:nbytes() >= t:logical_bytes(), "nbytes actual >= logical")
		local v = t:narrow(1, 1, 2)
		expect(v:nbytes() == t:nbytes(), "view shares buffer bytes")
		expect(v:logical_bytes() < t:logical_bytes(), "view logical smaller")
	end
	-- operationYieldCount: global + per-tensor smoke (yieldable here)
	do
		LewaTorch.SetConfig({operationYieldCount = 1})
		local r = expectOk("yield global", function()
			return mk({2}, {1, 2}):add(mk({2}, {10, 20}))
		end)
		if r ~= nil then expectVals(r, {11, 22}, TOL, "yield global values") end
		LewaTorch.SetConfig({operationYieldCount = 1000000000000})
		local yt = mk({2}, {1, 2})
		yt:set_config({operationYieldCount = 2})
		local r2 = expectOk("yield per-tensor", function()
			local q = yt:add(yt)
			return q:add(q)
		end)
		if r2 ~= nil then expectVals(r2, {4, 8}, TOL, "yield per-tensor values") end
	end
	-- in_place: map-level (cos/sin), Router-level, cross-tensor, fallback
	do
		local t = mk({3}, {0, 1, 2})
		local h = (t :: TensorT)._storageHandle
		t:in_place(function() t:cos() end)
		expectVals(t, {math.cos(0), math.cos(1), math.cos(2)}, TOL, "in_place cos")
		expect(rawequal(h, (t :: TensorT)._storageHandle), "in_place cos no realloc")
		t:in_place(function() t:sin() end)
		expectVals(t, {math.sin(math.cos(0)), math.sin(math.cos(1)), math.sin(math.cos(2))}, TOL, "in_place sin-after-cos")
		local n = mk({2}, {0, 0})
		n:in_place(function()
			n:in_place(function() n:cos() end)
		end)
		expectVals(n, {1, 1}, TOL, "in_place nested")
	end
	do
		local a = mk({2}, {1, 2})
		local b = mk({2}, {10, 20})
		local h = (a :: TensorT)._storageHandle
		a:in_place(function() a:add(b) end)
		expectVals(a, {11, 22}, TOL, "in_place add")
		expect(rawequal(h, (a :: TensorT)._storageHandle), "in_place add no realloc")
		expectVals(b, {10, 20}, TOL, "in_place leaves other alone")
	end
	do
		local t = mk({2}, {0, 0})
		local x = mk({2}, {1, 2})
		t:in_place(function() x:mul(x) end)
		expectVals(t, {1, 4}, TOL, "in_place cross-tensor")
		expectVals(x, {1, 2}, TOL, "in_place cross source intact")
	end
	do
		local t = mk({2}, {1, 2})
		t:in_place(function() t:sum() end)
		expectVals(t, {1, 2}, TOL, "in_place mismatch keeps target")
		local g = mk({2}, {1, 2})
		g:requires_grad_(true)
		local loud = pcall(function()
			g:in_place(function() g:add(g) end)
		end)
		expect(not loud, "in_place grad is loud")
		expectVals(g, {1, 2}, TOL, "in_place grad keeps target")
	end
	do
		-- allocating ops copy back: same storage, computed values
		local m = mk({2, 2}, {1, 2, 3, 4})
		local k = mk({2, 2}, {5, 6, 7, 8})
		local h = (m :: TensorT)._storageHandle
		m:in_place(function() m:matmul(k) end)
		expectVals(m, {19, 22, 43, 50}, 1e-4, "in_place matmul")
		expect(rawequal(h, (m :: TensorT)._storageHandle), "in_place matmul same storage")
		expectVals(k, {5, 6, 7, 8}, TOL, "in_place matmul other intact")
	end
	do
		local t = mk({2, 2}, {0, 0, 0, 0})
		local x = mk({2, 2}, {1, 2, 3, 4})
		local y = mk({2, 2}, {5, 6, 7, 8})
		t:in_place(function() x:matmul(y) end)
		expectVals(t, {19, 22, 43, 50}, 1e-4, "in_place cross matmul")
	end
	do
		-- shape-changing allocating op: discarded, target intact
		local t = mk({2, 3}, {1, 2, 3, 4, 5, 6})
		local x = mk({3, 2}, {1, 2, 3, 4, 5, 6})
		t:in_place(function() t:matmul(x) end)
		expectVals(t, {1, 2, 3, 4, 5, 6}, TOL, "in_place matmul mismatch keeps target")
	end
	-- LewaTorch.Graph: compile-once-per-shape, reuse, __call
	do
		local gfn = function(x, y) return ((x:mul(y)):add(x)):sum() end
		local cg = expectOk("graph new", function() return LewaTorch.Graph(gfn) end)
		if cg ~= nil then
			local a = mk({2, 2}, {1, 2, 3, 4})
			local b = mk({2, 2}, {5, 6, 7, 8})
			local r1 = expectOk("graph exec 2x2", function() return cg:execute(a, b) end)
			if r1 ~= nil then expectItem(function() return r1:item() end, 80, 1e-4, "graph 2x2 values") end
			expect((cg :: CompiledGraph):cacheSize() == 1, "graph cache 1")
			local c = mk({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})
			local d = mk({3, 3}, {9, 8, 7, 6, 5, 4, 3, 2, 1})
			local r2 = expectOk("graph exec 3x3", function() return cg:execute(c, d) end)
			if r2 ~= nil then expectItem(function() return r2:item() end, 210, 1e-3, "graph 3x3 values") end
			expect((cg :: CompiledGraph):cacheSize() == 2, "graph cache 2")
			local e = mk({2, 2}, {2, 2, 2, 2})
			local f = mk({2, 2}, {3, 3, 3, 3})
			local r3 = expectOk("graph exec reuse", function() return cg:execute(e, f) end)
			if r3 ~= nil then expectItem(function() return r3:item() end, 32, 1e-4, "graph reuse values") end
			expect((cg :: CompiledGraph):cacheSize() == 2, "graph cache reuse")
			local r4 = expectOk("graph __call", function() return (cg :: (TensorT, TensorT) -> TensorT)(a, b) end)
			if r4 ~= nil then expectItem(function() return r4:item() end, 80, 1e-4, "graph call values") end
		end
	end
	-- Fusion honesty: mul+add is one kernel, matmul chain is not
	do
		local Capture = require(script.Parent.Graph.Capture)
		local Comp = require(script.Parent.Compiler.Compiler)
		local a = mk({2, 2}, {1, 2, 3, 4})
		local b = mk({2, 2}, {5, 6, 7, 8})
		local ir = expectOk("fusion capture", function()
			return Capture.Capture(function(x, y) return ((x:mul(y)):add(x)):sum() end, {a, b})
		end)
		if ir ~= nil then
			local ck = expectOk("fusion compile", function() return Comp.Compile(ir) end)
			if ck ~= nil then
				local fused, total = 0, #ck:getPlan().steps
				for _, st in ipairs(ck:getPlan().steps) do if st.kernel ~= nil then fused += 1 end end
				expect(total == 2, "fused plan steps")
				expect(fused == 1, "fused one group")
				expect(string.find(ck:inspect(), "fused") ~= nil, "inspect mentions fusion")
				local r = expectOk("fused exec", function() return ck:execute(a, b) end)
				if r ~= nil then expectItem(function() return r:item() end, 80, 1e-4, "fused values") end
			end
		end
		local m1 = mk({2, 2}, {1, 2, 3, 4})
		local m2 = mk({2, 2}, {5, 6, 7, 8})
		local ir2 = expectOk("unfused capture", function()
			return Capture.Capture(function(x, y) return x:matmul(y):sum() end, {m1, m2})
		end)
		if ir2 ~= nil then
			local ck2 = expectOk("unfused compile", function() return Comp.Compile(ir2) end)
			if ck2 ~= nil then
				local fused2 = 0
				for _, st in ipairs(ck2:getPlan().steps) do if st.kernel ~= nil then fused2 += 1 end end
				expect(fused2 == 0, "matmul unfused")
				local r2 = expectOk("unfused exec", function() return ck2:execute(m1, m2) end)
				if r2 ~= nil then expectItem(function() return r2:item() end, 134, 1e-3, "unfused values") end
			end
		end
	end
	-- to_nested_table: structure mirrors shape
	do
		local t = mk({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})
		local nested = expectOk("nested 2d", function() return t:to_nested_table() end)
		if nested ~= nil then
			expect(#nested == 3, "nested rows")
			expect(#nested[1] == 3, "nested cols")
			expect(nested[2][3] == 6, "nested index")
			expect(nested[3][1] == 7, "nested index 2")
		end
		local v = mk({3}, {4, 5, 6})
		local nv = expectOk("nested 1d", function() return v:to_nested_table() end)
		if nv ~= nil then
			expect(#nv == 3 and nv[1] == 4 and nv[3] == 6, "nested 1d values")
		end
		local w = mk({2, 1, 2}, {1, 2, 3, 4})
		local nw = expectOk("nested 3d", function() return w:to_nested_table() end)
		if nw ~= nil then
			expect(nw[2][1][2] == 4, "nested 3d index")
		end
	end
	-- math unaries: first-class forward values
	do
		expectVals(mk({1}, {0}):sin(), {0}, TOL, "sin")
		expectVals(mk({1}, {0}):cos(), {1}, TOL, "cos")
		expectVals(mk({2}, {0, 1}):exp(), {1, math.exp(1)}, 1e-4, "exp")
		expectVals(mk({2}, {4, 9}):sqrt(), {2, 3}, TOL, "sqrt")
		expectVals(mk({2}, {-2, 3}):abs(), {2, 3}, TOL, "abs")
		expectVals(mk({1}, {3}):square(), {9}, TOL, "square")
		expectVals(mk({3}, {-5, 3, 20}):clamp(0, 10), {0, 3, 10}, TOL, "clamp")
		expectVals(mk({2}, {1, 2}):log2(), {0, 1}, TOL, "log2")
		expectVals(mk({3}, {-2, 0, 3}):sign(), {-1, 0, 1}, TOL, "sign")
		expectVals(mk({2}, {1.5, 2.5}):floor(), {1, 2}, TOL, "floor")
	end
	-- math unaries: analytic backward
	do
		local a = mk({2}, {0, 1}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:sin():sum():backward() end)
		if not okBw then expect(false, "sin backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {1, math.cos(1)}, 1e-4, "sin grad")
	end
	do
		local a = mk({2}, {0, 1}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:cos():sum():backward() end)
		if not okBw then expect(false, "cos backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {0, -math.sin(1)}, 1e-4, "cos grad")
	end
	do
		local a = mk({2}, {0, 1}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:exp():sum():backward() end)
		if not okBw then expect(false, "exp backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {1, math.exp(1)}, 1e-3, "exp grad")
	end
	do
		local a = mk({2}, {2, 3}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:square():sum():backward() end)
		if not okBw then expect(false, "square backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {4, 6}, TOL, "square grad")
	end
	do
		local a = mk({2}, {-2, 3}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:abs():sum():backward() end)
		if not okBw then expect(false, "abs backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {-1, 1}, TOL, "abs grad")
	end
	do
		local a = mk({3}, {-5, 3, 20}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:clamp(0, 10):sum():backward() end)
		if not okBw then expect(false, "clamp backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {0, 1, 0}, TOL, "clamp grad")
	end
	do
		local a = mk({2}, {1, math.exp(1)}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:log():sum():backward() end)
		if not okBw then expect(false, "log backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {1, 1 / math.exp(1)}, 1e-4, "log grad")
	end
	do
		local a = mk({2}, {4, 9}); a:requires_grad_(true)
		local okBw, errBw = pcall(function() a:sqrt():sum():backward() end)
		if not okBw then expect(false, "sqrt backward", tostring(errBw):sub(1, 120)) end
		expectVals(a.grad, {0.25, 1 / 6}, 1e-4, "sqrt grad")
	end
	-- clamp carries params to workers
	do
		local qc = mk({4}, {-5, 3, 20, 7})
		qc:set_config({Parallel = {Workers = 2}})
		expectVals(qc:clamp(0, 10), {0, 3, 10, 7}, TOL, "clamp workers=2")
		qc:set_config({Parallel = {Workers = 0}})
	end
	-- fusion spans math unaries now (mul+sin+add is one kernel)
	do
		local Capture = require(script.Parent.Graph.Capture)
		local Comp = require(script.Parent.Compiler.Compiler)
		local a = mk({2, 2}, {1, 2, 3, 4})
		local b = mk({2, 2}, {5, 6, 7, 8})
		local ir = expectOk("fusion sin capture", function()
			return Capture.Capture(function(x, y) return ((x:mul(y)):sin():add(x)):sum() end, {a, b})
		end)
		if ir ~= nil then
			local ck = expectOk("fusion sin compile", function() return Comp.Compile(ir) end)
			if ck ~= nil then
				local fused, total = 0, #ck:getPlan().steps
				for _, st in ipairs(ck:getPlan().steps) do if st.kernel ~= nil then fused += 1 end end
				expect(total == 2, "fusion sin steps")
				expect(fused == 1, "fusion sin one group")
				local r1 = expectOk("fusion sin exec", function() return ck:execute(a, b) end)
				local re = expectOk("fusion sin eager", function() return ((a:mul(b)):sin():add(a)):sum() end)
				if r1 ~= nil and re ~= nil then
					expect(math.abs(r1:item() - re:item()) < 1e-4, "fusion sin equivalence")
				end
			end
		end
	end
	-- with_no_grad / with_grad scoping
	do
		expect(LewaTorch.is_grad_enabled(), "grad default on")
		local out = LewaTorch.with_no_grad(function() return 41 + 1 end)
		expect(out == 42, "with_no_grad returns")
		expect(LewaTorch.is_grad_enabled(), "with_no_grad restores")
		local x = mk({2}, {1, 2}); x:requires_grad_(true)
		local y = LewaTorch.with_no_grad(function() return x:mul(x) end)
		expect(y.requires_grad == false, "no_grad output untracked")
		LewaTorch.with_no_grad(function()
			expect(not LewaTorch.is_grad_enabled(), "nested off")
			LewaTorch.with_grad(function()
				expect(LewaTorch.is_grad_enabled(), "nested on")
			end)
			expect(not LewaTorch.is_grad_enabled(), "nested restore")
		end)
		pcall(function() LewaTorch.with_no_grad(function() error("boom") end) end)
		expect(LewaTorch.is_grad_enabled(), "error restores")
		local z = LewaTorch.with_grad(function() return 7 end)
		expect(z == 7, "with_grad returns")
		local m1, m2 = LewaTorch.with_no_grad(function() return 5, 6 end)
		expect(m1 == 5 and m2 == 6, "with_no_grad multi-return")
	end
	-- Utils.Parallel.SuggestWorkers + Utils.Debug.Benchmark
	do
		local Suggest = require(script.Parent.Utils.Parallel.SuggestWorkers)
		expect(Suggest.Suggest(0) == 1, "suggest empty")
		expect(Suggest.Suggest(100) == 1, "suggest tiny")
		expect(Suggest.Suggest(10000) == 2, "suggest 10k")
		expect(Suggest.Suggest(100000) == 4, "suggest cap")
		expect(Suggest.Suggest(100000, {maxWorkers = 2}) == 2, "suggest max")
		expect(Suggest.Suggest(8192, {minElementsPerWorker = 4096}) == 2, "suggest minPer")
		local bad = pcall(function() Suggest.Suggest(-1) end)
		expect(not bad, "suggest rejects negative")
		local viaIndex = require(script.Parent.Utils).Parallel.SuggestWorkers
		expect(viaIndex.Suggest(10000) == 2, "suggest via Utils index")
		local Bench = require(script.Parent.Utils.Debug.Benchmark)
		local st = Bench.TimeIt(3, function() end)
		expect(st.iters == 3, "bench iters")
		expect(st.min <= st.mean and st.mean <= st.max, "bench ordering")
		expect(st.total >= 0, "bench total")
		local function burn()
			local s = 0
			for i = 1, 2000 do s += i * i end
			return s
		end
		local cmp = Bench.Compare("a", burn, "b", burn, 2)
		expect(cmp.speedup > 0, "bench speedup positive")
		expect(cmp.faster == "a" or cmp.faster == "b", "bench faster name")
		local badIters = pcall(function() Bench.TimeIt(0, function() end) end)
		expect(not badIters, "bench rejects iters=0")
	end
	-- operators run non-yieldable: actors decline (once-warned), math exact
	do
		local a = mk({2}, {1, 2})
		a:set_config({Parallel = {Workers = 2}})
		local b = mk({2}, {10, 20})
		local r = expectOk("operator fallback", function() return a + b end)
		if r ~= nil then expectVals(r, {11, 22}, TOL, "operator fallback values") end
		a:set_config({Parallel = {Workers = 0}})
	end
	-- FlowTensor parity: delegated methods, metamethods, operands
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-parity")
		local flow = Flow.New("verify-parity", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local function ft(vals: {number}, shape: {number}?): FlowNumber
			local shp = shape or {#vals}
			local t = Tensor.new(shp)
			local st: {number} = {}
			local acc = 1
			for d = #shp, 1, -1 do st[d] = acc; acc *= shp[d] end
			for li = 0, #vals - 1 do
				local idx: {number} = {}
				local r = li
				for d = 1, #shp do local c = math.floor(r / st[d]); r -= c * st[d]; idx[d] = c + 1 end
				t:set_(idx, vals[li + 1])
			end
			return FlowTensor.new(flow, t)
		end
		local rT = expectOk("ft transpose", function() return ft({1, 2, 3, 4}, {2, 2}):transpose(1, 2) end)
		if rT ~= nil then
			expectVals(rT.tensor, {1, 3, 2, 4}, TOL, "ft transpose values")
			expect(rT.shape[1] == 2 and rT.shape[2] == 2, "ft transpose shape")
		end
		local rR = expectOk("ft reshape", function() return ft({1, 2, 3, 4}, {2, 2}):reshape({4}) end)
		if rR ~= nil then expectVals(rR.tensor, {1, 2, 3, 4}, TOL, "ft reshape values") end
		local base = ft({1, 2}, {2})
		local cl = expectOk("ft clone", function() return base:clone() end)
		if cl ~= nil then
			expectVals(cl.tensor, {1, 2}, TOL, "ft clone values")
			cl:set_({1}, 9)
			expectVals(base.tensor, {1, 2}, TOL, "ft clone independent")
		end
		local f = ft({1, 2}, {2})
		expect(rawequal(f:fill_(5), f), "ft fill_ returns self")
		expectVals(f.tensor, {5, 5}, TOL, "ft fill_ values")
		f:set_({2}, 9)
		expect(f:get({2}) == 9, "ft get/set")
		local ftt = f:to_table()
		expect(#ftt == 2 and ftt[1] == 5 and ftt[2] == 9, "ft to_table")
		;(f :: { grad: Types.RuntimeValue }).grad = {}
		f:zero_grad()
		expect((f :: { grad: Types.RuntimeValue }).grad == nil, "ft zero_grad")
		expect(f:requires_grad_(true).requires_grad == true, "ft requires_grad_")
		local m1 = expectOk("ft meta add", function() return ft({1, 2}, {2}) + ft({10, 20}, {2}) end)
		if m1 ~= nil then expectVals(m1.tensor, {11, 22}, TOL, "ft meta add") end
		local m2 = expectOk("ft meta num", function() return ft({1, 2}, {2}) * 3 end)
		if m2 ~= nil then expectVals(m2.tensor, {3, 6}, TOL, "ft meta num") end
		local m3 = expectOk("ft num left", function() return 10 - ft({1, 2}, {2}) end)
		if m3 ~= nil then expectVals(m3.tensor, {9, 8}, TOL, "ft num left") end
		local m4 = expectOk("ft neg", function() return -ft({1, -2}, {2}) end)
		if m4 ~= nil then expectVals(m4.tensor, {-1, 2}, TOL, "ft neg") end
		local plain = mk({2}, {100, 200})
		local m5 = expectOk("ft plain operand", function() return ft({1, 2}, {2}):add(plain) end)
		if m5 ~= nil then expectVals(m5.tensor, {101, 202}, TOL, "ft plain operand") end
		local badD = pcall(function() return (ft({1}, {1}) :: Loose):destroy() end)
		expect(not badD, "ft destroy rejected")
		local badS = pcall(function() return (ft({1}, {1}) :: Loose):set_config({}) end)
		expect(not badS, "ft set_config rejected")
		Flow.Destroy("verify-parity")
	end
	-- FlowTensor backward through delegated ops (general finite diff)
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-gdiff")
		local flow = Flow.New("verify-gdiff", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local t = Tensor.new({3})
		for i = 1, 3 do t:set_({i}, i) end
		local f = FlowTensor.new(flow, t)
		;(f :: FlowNumber).requires_grad = true
		local okBw, errBw = pcall(function() f:square():sum():backward() end)
		if not okBw then
			expect(false, "general diff", tostring(errBw):sub(1, 120))
		elseif (f :: FlowNumber).grad == nil then
			expect(false, "general diff", "nil grad")
		else
			expectVals((f :: FlowNumber).grad.tensor, {2, 4, 6}, 1e-2, "general diff square")
		end
		Flow.Destroy("verify-gdiff")
	end
	-- Functional interop: FlowTensor in, FlowTensor out
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-interop")
		local flow = Flow.New("verify-interop", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		-- Single math source: identical references when load order allows,
		-- otherwise behaviorally identical wrappers around one body.
		local fa = (Functional :: { relu: (TensorT) -> TensorT }).relu(mk({1}, {-3}))
		local aa = (require(script.Parent.NN.Activations) :: { relu: (TensorT) -> TensorT }).relu(mk({1}, {-3}))
		expect(math.abs(fa:item() - aa:item()) < 1e-9, "interop single source")
		local function ft(vals: {number}, shape: {number}?): FlowNumber
			local shp = shape or {#vals}
			local t = Tensor.new(shp)
			local st: {number} = {}
			local acc = 1
			for d = #shp, 1, -1 do st[d] = acc; acc *= shp[d] end
			for li = 0, #vals - 1 do
				local idx: {number} = {}
				local r = li
				for d = 1, #shp do local c = math.floor(r / st[d]); r -= c * st[d]; idx[d] = c + 1 end
				t:set_(idx, vals[li + 1])
			end
			local f = FlowTensor.new(flow, t)
			;(f :: FlowNumber).requires_grad = true
			return f
		end
		local fr = expectOk("interop relu", function() return Functional.relu(ft({-1, 2}, {2})) end)
		if fr ~= nil then
			expect((fr :: FlowNumber).elements ~= nil, "interop relu returns flow")
			expectVals((fr :: FlowNumber).tensor, {0, 2}, TOL, "interop relu values")
			expect((fr :: FlowNumber).requires_grad == true, "interop grad propagates")
		end
		local fl = expectOk("interop linear", function()
			return Functional.linear(ft({1, 0, 0, 1}, {2, 2}), mk({2, 2}, {1, 0, 0, 1}))
		end)
		if fl ~= nil then expectVals((fl :: FlowNumber).tensor, {1, 0, 0, 1}, TOL, "interop linear") end
		local fs = expectOk("interop softmax", function() return Functional.softmax(ft({1, 1}, {1, 2})) end)
		if fs ~= nil then
			expectItem(function() return (fs :: FlowNumber).tensor:sum():item() end, 1, 1e-4, "interop softmax")
		end
		local plain = expectOk("interop passthrough", function() return Functional.relu(mk({2}, {-1, 2})) end)
		if plain ~= nil then
			expect((plain :: FlowNumber).elements == nil, "interop passthrough stays Tensor")
			expectVals(plain, {0, 2}, TOL, "interop passthrough values")
		end
		Flow.Destroy("verify-interop")
	end
	-- Modules: new activation/norm/dropout modules + Sequential
	do
		local Modules = require(script.Parent.Modules.init)
		local function tm(vals: {number}, shape: {number}?): TensorT
			local shp = shape or {#vals}
			local t = Tensor.new(shp)
			for li = 0, #vals - 1 do
				local idx: {number} = {}
				local r, st = li, {}
				local acc = 1
				for d = #shp, 1, -1 do st[d] = acc; acc *= shp[d] end
				for d = 1, #shp do local c = math.floor(r / st[d]); r -= c * st[d]; idx[d] = c + 1 end
				t:set_(idx, vals[li + 1])
			end
			return t
		end
		expectVals(Modules.ReLU.new():forward(tm({-1, 2})), {0, 2}, TOL, "module relu")
		expectItem(function() return Modules.Gelu.new():forward(tm({1})):item() end, 0.8412, 1e-3, "module gelu")
		expectVals(Modules.Sigmoid.new():forward(tm({0})), {0.5}, TOL, "module sigmoid")
		expectVals(Modules.Tanh.new():forward(tm({0})), {0}, TOL, "module tanh")
		expectVals(Modules.SiLU.new():forward(tm({0})), {0}, TOL, "module silu")
		expectVals(Modules.LeakyReLU.new():forward(tm({-2, 1})), {-0.02, 1}, TOL, "module leaky")
		expectVals(Modules.ELU.new():forward(tm({-100, 1})), {-1, 1}, 1e-3, "module elu")
		expectVals(Modules.Softplus.new():forward(tm({0})), {math.log(2)}, 1e-4, "module softplus")
		expectVals(Modules.Dropout.new(0):forward(tm({1, 2})), {1, 2}, TOL, "module dropout p0")
		local de = Modules.Dropout.new(0.5)
		de:eval()
		expectVals(de:forward(tm({1, 2})), {1, 2}, TOL, "module dropout eval")
		local ln = Modules.LayerNorm.new({2})
		expectVals(ln:forward(tm({1, 2, 3, 4}, {2, 2})), {-1, 1, -1, 1}, 1e-3, "module layernorm")
		local seq = Modules.Sequential.new({Modules.Linear.new(2, 2), Modules.ReLU.new()})
		local so = expectOk("sequential", function() return seq:forward(tm({1, 2, 3, 4}, {2, 2})) end)
		if so ~= nil then expect(#so.shape == 2, "sequential shape") end
	end
	-- Optimizers: SGD + Adam descend a quadratic
	do
		local Opt = require(script.Parent.NN.Optimizers)
		local p = Tensor.new({1})
		p:fill_(0)
		p:requires_grad_(true)
		local sgd = Opt.SGD({p}, {lr = 0.1})
		local l0 = p:sub(3):pow(2):item()
		for _ = 1, 50 do
			local loss = p:sub(3):pow(2)
			loss:backward()
			sgd:step()
			sgd:zero_grad()
		end
		expect(p.grad == nil, "sgd zero_grad")
		local l1 = p:sub(3):pow(2):item()
		expect(l1 < l0, "sgd descends")
		expect(math.abs(p:item() - 3) < 0.05, "sgd converges")
		local q = Tensor.new({1})
		q:fill_(0)
		q:requires_grad_(true)
		local adam = Opt.Adam({q}, {lr = 0.1})
		local a0 = q:sub(3):pow(2):item()
		for _ = 1, 200 do
			local loss = q:sub(3):pow(2)
			loss:backward()
			adam:step()
			adam:zero_grad()
		end
		local a1 = q:sub(3):pow(2):item()
		expect(a1 < a0, "adam descends")
		expect(math.abs(q:item() - 3) < 0.5, "adam converges")
	end
	-- Map-based ops replay inside compiled graphs (replay adapters)
	do
		local Capture = require(script.Parent.Graph.Capture)
		local Comp = require(script.Parent.Compiler.Compiler)
		local Act = require(script.Parent.NN.Activations)
		local a = mk({2, 2}, {-1, 2, -3, 4})
		local g = expectOk("graph relu new", function()
			return LewaTorch.Graph(function(x) return Act.relu(x:mul(x)):sum() end)
		end)
		if g ~= nil then
			local r = expectOk("graph relu exec", function() return g:execute(a) end)
			if r ~= nil then expectItem(function() return r:item() end, 30, 1e-4, "graph relu values") end
		end
		local ir, closures = Capture.Capture(function(x) return Act.relu(x:mul(x)):sum() end, {a})
		local ncl = 0
		for _ in pairs(closures) do ncl += 1 end
		expect(ncl == 1, "graph captures one closure")
		local ck = Comp.Compile(ir, nil, closures)
		local replayed = 0
		for _, st in ipairs(ck:getPlan().steps) do
			if st.kind == Types.Enums.KernelKind.Specialized then replayed += 1 end
		end
		expect(replayed == 1, "graph has one replay adapter")
		expect(string.find(ck:inspect(), "replayed") ~= nil, "inspect mentions replayed")
		-- mutators inside graphs fail loudly, never silently diverge
		local loud = pcall(function()
			Capture.Capture(function(x) x:fill_(5) return x:sum() end, {a})
		end)
		expect(not loud, "graph mutator is loud")
	end
	-- LewaTorch.NN namespace aggregate
	do
		local NN = { Functional = require(script.Parent.NN.Functional), Activations = require(script.Parent.NN.Activations), Losses = require(script.Parent.NN.Losses), Norm = require(script.Parent.NN.Norm), Optimizers = require(script.Parent.NN.Optimizers) }
		expect(NN ~= nil, "nn aggregate")
		expect(typeof(NN.Functional.conv2d) == "function", "nn functional")
		expect(typeof(NN.Activations.relu) == "function", "nn activations")
		expect(typeof(NN.Losses.mse_loss) == "function", "nn losses")
		expect(typeof(NN.Norm.layer_norm) == "function", "nn norm")
		expect(typeof(NN.Optimizers.SGD) == "function", "nn optimizers")
		expectVals(NN.Losses.mse_loss(mk({2}, {1, 2}), mk({2}, {1, 4})), {2}, TOL, "nn losses values")
	end
	-- Static FlowTensor interop: FT in, FT back, grad flows
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-static")
		local flow = Flow.New("verify-static", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local function ft(vals: {number}): FlowNumber
			local t = Tensor.new({#vals})
			for i, v in ipairs(vals) do t:set_({i}, v) end
			local f = FlowTensor.new(flow, t)
			;(f :: FlowNumber).requires_grad = true
			return f
		end
		local p, tg = ft({1, 2}), ft({1, 4})
		local loss = expectOk("static mse flow", function() return LewaTorch.mse_loss(p, tg) end)
		if loss ~= nil then
			expect((loss :: FlowNumber).elements ~= nil, "static mse returns flow")
			expectItem(function() return (loss :: FlowNumber).tensor:item() end, 2, TOL, "static mse value")
			local okBw, errBw = pcall(function() loss:backward() end)
			if not okBw then
				expect(false, "static mse backward", tostring(errBw):sub(1, 120))
			else
				expectVals((p :: FlowNumber).grad.tensor, {0, -2}, 1e-2, "static mse grad p")
				expectVals((tg :: FlowNumber).grad.tensor, {0, 2}, 1e-2, "static mse grad t")
			end
		end
		local c = expectOk("static cat flow", function()
			return LewaTorch.cat({ft({1}), ft({2})}, 1)
		end)
		if c ~= nil then expectVals((c :: FlowNumber).tensor, {1, 2}, TOL, "static cat flow") end
		Flow.Destroy("verify-static")
	end
	-- Graphs reject FlowTensor inputs loudly (no silent divergence)
	do
		local Flow = require(script.Parent.Flow.Flow)
		local FlowTensor = require(script.Parent.Flow.FlowTensor)
		Flow.Destroy("verify-graphft")
		local flow = Flow.New("verify-graphft", {
			elementConstructor = function(x: number) return x end,
			elementToNumber = function(x: number) return x end,
		})
		local function ft(vals: {number}): FlowNumber
			local t = Tensor.new({#vals})
			for i, v in ipairs(vals) do t:set_({i}, v) end
			return FlowTensor.new(flow, t)
		end
		local g = LewaTorch.Graph(function(x, y) return x:add(y) end)
		local loud = pcall(function() return g:execute(ft({1}), ft({2})) end)
		expect(not loud, "graph rejects flow inputs")
		Flow.Destroy("verify-graphft")
	end
	-- edge sweep: empties, scalars, views, non-contig, dtypes, IEEE, loud errors
	do
		local U8 = Enums.DType.UInt8
		local e = Tensor.new({0})
		expect(e.numel == 0, "empty numel")
		expectVals(mk({0}, {}):sum(), {0}, TOL, "empty sum")
		local em = mk({0}, {}):mean():item()
		expect(em ~= em, "empty mean nan")
		expectVals(mk({1}, {5}):add(mk({1}, {7})), {12}, TOL, "scalar add")
		expect(not pcall(function() mk({2, 2}, {1, 2, 3, 4}):reshape({3}) end), "reshape mismatch loud")
		expect(not pcall(function() mk({2, 2}, {1, 2, 3, 4}):permute({1, 1}) end), "permute dup loud")
		expectVals(mk({2, 3}, {1, 2, 3, 4, 5, 6}):transpose(1, 2):transpose(1, 2), {1, 2, 3, 4, 5, 6}, TOL, "transpose roundtrip")
		expectVals(mk({2, 2}, {1, 2, 3, 4}):permute({1, 2}), {1, 2, 3, 4}, TOL, "permute identity")
		local av = mk({3}, {1, 2, 3})
		local vv = av:reshape({3})
		vv:fill_(9)
		expectVals(av, {9, 9, 9}, TOL, "view write original sees")
		local aw = mk({3}, {1, 2, 3})
		local vw = aw:reshape({3})
		aw:fill_(7)
		expectVals(vw, {7, 7, 7}, TOL, "original write view sees")
		expectVals(mk({2, 2}, {1, 2, 3, 4}):t():add(mk({2, 2}, {1, 1, 1, 1})), {2, 4, 3, 5}, TOL, "noncontig add")
		expectItem(function() return mk({2, 2}, {1, 2, 3, 4}):t():mean():item() end, 2.5, TOL, "noncontig mean")
		-- Bool add saturates in boolean algebra (true+true=true, matches torch)
		expectVals(mk({2}, {1, 0}, Bool):add(mk({2}, {1, 1}, Bool)), {1, 1}, TOL, "bool add saturates")
		expect(num(mk({2}, {5, 9}, I64):get({1})) == 5, "i64 word roundtrip")
		local d0 = mk({2}, {1, -1}):div(mk({2}, {0, 0})):to_table()
		expect(d0[1] == math.huge and d0[2] == -math.huge, "div zero signed inf")
		local sn = mk({1}, {-4}):sqrt():item()
		expect(sn ~= sn, "sqrt neg nan")
		expect(mk({1}, {0}):log():item() == -math.huge, "log zero -inf")
		expect(not pcall(function() mk({3}, {1, 2, 3}):index_select(5, mk({1}, {1}, I64)) end), "index_select dim loud")
		expect(not pcall(function() mk({3}, {1, 2, 3}):index_select(1, mk({1}, {9}, I64)) end), "index_select range loud")
		expect(not pcall(function() mk({2}, {1, 2}):gather(1, mk({2, 2}, {1, 1, 1, 1}, I64)) end), "gather ndim loud")
		expect(not pcall(function() mk({2, 2}, {1, 2, 3, 4}):cat({mk({2, 3}, {1, 2, 3, 4, 5, 6})}, 1) end), "cat mismatch loud")
		expect(not pcall(function() mk({2}, {1, 2}):sum(9) end), "reduction dim loud")
		expect(not pcall(function() mk({2}, {1, 2}):cross(mk({2}, {3, 4})) end), "cross non-vec3 loud")
		local maf = mk({3}, {5, 6, 7}):masked_select(mk({3}, {0, 0, 0}, Bool))
		expect(shapeStr(maf) == "0", "masked_select all-false empty")
		expectVals(mk({4}, {1, 2, 3, 4}):narrow(1, 1, 4), {1, 2, 3, 4}, TOL, "narrow full range")
		-- UInt8 wraps mod 256 (matches torch)
		expectVals(mk({2}, {200, 100}, U8):add(mk({2}, {100, 100}, U8)), {44, 200}, TOL, "u8 wraps")
	end
	-- edge matrix 2: conv params, cross corners, 4D, where/masked_fill
	do
		local function ones(sh) local t = Tensor.new(sh) t:fill_(1) return t end
		expect(not pcall(function() return Functional.conv2d(ones({1,1,3,3}), ones({1,1,2,2}), nil, {0,1}) end), "conv stride0 loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,1,3,3}), ones({1,1,2,2}), nil, nil, {-1,0}) end), "conv negpad loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,1,3,3}), ones({1,1,2,2}), nil, nil, nil, {0,1}) end), "conv dil0 loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,2,4,4}), ones({2,1,2,2}), nil, nil, nil, nil, 2) end), "conv groups loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,1,2,2}), ones({1,1,3,3})) end), "conv bigkernel loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,2,3,3}), ones({1,3,2,2})) end), "conv cin loud")

		-- Task 671: task 669 made Index.Validate reject fractional indices. Without these, the check could be

		-- deleted and nothing would notice - a fractional index used to read a neighbour's value silently.

		expect(not pcall(function() return Tensor.new({ 8 }):get({ 1.5 }) end), "fractional index loud (read)")

		expect(not pcall(function() return Tensor.new({ 8 }):set_({ 2.25 }, 1) end), "fractional index loud (write)")

		expect(not pcall(function() return Tensor.new({ 2, 3 }):get({ 1.5, 1 }) end), "fractional index loud (2-D)")

		do

			local ok, err = pcall(function() return Tensor.new({ 8 }):get({ 1.5 }) end)

			expect((not ok) and string.find(tostring(err), "1.5", 1, true) ~= nil, "fractional index names the value")

		end


		expect(not pcall(function() return Functional.conv2d(ones({3,3}), ones({1,1,2,2})) end), "conv ndim loud")
		expect(not pcall(function() return Functional.conv2d(ones({1,1,3,3}), ones({1,1,2,2}), ones({3})) end), "conv bias loud")
		expectVals(Functional.conv2d(ones({1,1,2,2}), ones({1,1,1,1}), ones({1})), {2,2,2,2}, TOL, "conv bias ok")
		expectVals(Functional.conv2d(ones({1,1,4,4}), ones({1,1,2,2}), nil, {2,2}), {4,4,4,4}, TOL, "conv stride2")
		expectVals(Functional.conv2d(ones({1,1,4,4}), ones({1,1,2,2}), nil, 2), {4,4,4,4}, TOL, "conv scalar stride")
		expect(not pcall(function() return Functional.conv1d(ones({1,1,4}), ones({1,1,2}), nil, 0) end), "conv1d stride0 loud")
		expectVals(Functional.conv1d(ones({1,1,4}), ones({1,1,2})), {2,2,2}, TOL, "conv1d ok")
		expect(not pcall(function() return Functional.conv1d(ones({1,1,2}), ones({1,1,3})) end), "conv1d bigkernel loud")
		expect(not pcall(function() return Functional.conv_transpose2d(ones({1,2,2,2}), ones({2,1,1,1}), nil, {0,1}) end), "convT stride0 loud")
		expect(not pcall(function() return Functional.conv_transpose2d(ones({1,2,2,2}), ones({2,1,1,1}), nil, nil, nil, -1) end), "convT outpad loud")
		expectVals(mk({3}, {0,0,0}):cross(mk({3}, {1,0,0})), {0,0,0}, TOL, "cross zero")
		expectVals(mk({3}, {1,2,3}):cross(mk({3}, {2,4,6})), {0,0,0}, TOL, "cross parallel")
		expectVals(mk({2,3}, {1,0,0,0,1,0}):cross(mk({2,3}, {0,1,0,1,0,0})), {0,0,1,0,0,-1}, TOL, "cross batched")
		local za = mk({3}, {0,0,0}); za:requires_grad_(true)
		local zb = mk({3}, {1,0,0}); zb:requires_grad_(true)
		local okZ, errZ = pcall(function() za:cross(zb):sum():backward() end)
		if not okZ then expect(false, "cross zero backward", tostring(errZ):sub(1, 120)) end
		expectVals(za.grad, {0,-1,1}, TOL, "cross zero backward a")
		expectVals(ones({2,2,2,2}):add(ones({2,2,2,2})), {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2}, TOL, "4d add")
		expectVals(ones({2,3,4,5}):sum(3), {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}, TOL, "4d reduce")
		expectVals(mk({2,3,1,1}, {1,2,3,4,5,6}):permute({2,1,3,4}), {1,4,2,5,3,6}, TOL, "4d permute")
		expect(shapeStr(ones({2,3,4,5}):transpose(3,4)) == "2x3x5x4", "4d transpose shape")
		expectItem(function() return ones({2,4,4,4}):narrow(4,2,2):sum():item() end, 64, TOL, "4d narrow")
		expect(shapeStr(ones({2,1,4,1}):add(ones({2,3,1,5}))) == "2x3x4x5", "4d broadcast shape")
		expectVals(mk({3}, {5,5,5}):where(mk({3}, {1,0,1}, Bool), mk({1}, {9})), {5,9,5}, TOL, "where y broadcast")
		expectVals(mk({3}, {1,2,3}):where(mk({1}, {1}, Bool), mk({3}, {4,5,6})), {1,2,3}, TOL, "where cond broadcast")
		expectVals(mk({2,1}, {5,6}):where(mk({2,2}, {1,0,0,1}, Bool), mk({1,2}, {7,8})), {5,8,7,6}, TOL, "where 3way broadcast")
		expect(not pcall(function() return mk({3}, {1,2,3}):where(mk({2}, {1,0}, Bool), mk({3}, {4,5,6})) end), "where incompatible loud")
		expect(not pcall(function() return mk({3}, {1,2,3}):where(mk({3}, {1,0,1}), mk({3}, {4,5,6})) end), "where nonbool loud")
		-- Task 255: masks match by ELEMENT COUNT and are read positionally (flat), not broadcast.
		-- This pin is the contract; changing it means changing masked_fill's semantics deliberately.
		expectVals(mk({2,2}, {1,2,3,4}):masked_fill(mk({4}, {1,0,1,0}, Bool), 9), {9,2,9,4}, TOL, "masked_fill flat mask by numel (task 255)")
		expectVals(mk({2,2}, {1,2,3,4}):masked_select(mk({4}, {1,0,1,0}, Bool)), {1,3}, TOL, "masked_select flat mask by numel (task 255)")
		expect(not pcall(function() return mk({2,2}, {1,2,3,4}):masked_select(mk({3}, {1,0,1}, Bool)) end), "masked_select numel loud (task 255)")
		-- Task 176: the fused nll_loss must match the composed gather -> neg -> mean path
		-- exactly, including on a non-contiguous input (the case the CE fast path rejects).
		do
			local Lz = require(script.Parent.NN.Losses)
			local logits = mk({2,3}, {0.5, -1.0, 2.0, 1.5, 0.25, -0.75})
			local tgt = mk({2}, {1, 3}, Enums.DType.Int64)
			local lFused = Lz.nll_loss(logits, tgt)
			_G.__lewaTorchNLLLossSlow = true
			local lComposed = Lz.nll_loss(logits, tgt)
			_G.__lewaTorchNLLLossSlow = nil
			expect(math.abs(lFused:item() - lComposed:item()) <= TOL, "nll_loss fused matches composed")
			local tview = mk({3,2}, {0.5, 1.5, -1.0, 0.25, 2.0, -0.75}):t()
			local tgt2 = mk({2}, {2, 3}, Enums.DType.Int64)
			local lFusedT = Lz.nll_loss(tview, tgt2)
			_G.__lewaTorchNLLLossSlow = true
			local lComposedT = Lz.nll_loss(tview, tgt2)
			_G.__lewaTorchNLLLossSlow = nil
			expect(math.abs(lFusedT:item() - lComposedT:item()) <= TOL, "nll_loss fused matches composed (transposed)")
		end        expect(not pcall(function() return mk({2,2}, {1,2,3,4}):masked_fill(mk({3}, {1,0,1}, Bool), 9) end), "masked_fill numel loud")
		expect(not pcall(function() return mk({2,2}, {1,2,3,4}):masked_fill(mk({1}, {1}, Bool), 9) end), "masked_fill nobroadcast loud")
		expect(shapeStr(mk({3}, {1,2,3}):index_select(1, Tensor.new({0}, {dtype = I64}))) == "0", "index_select empty")
		expect(not pcall(function() return mk({2}, {1,2}):gather(1, mk({2}, {1, 1.5})) end), "gather non-integral loud")
		expectVals(mk({2}, {7,8}):gather(1, mk({2}, {1,2})), {7,8}, TOL, "gather integral float ok")
		expect(not pcall(function() local t = mk({2}, {0,0}) t:scatter_(1, mk({2}, {1,9}, I64), mk({2}, {5,6})) end), "scatter oob loud")
		expect(not pcall(function() return mk({3}, {1,2,3}):narrow(1,2,5) end), "narrow oob loud")
	end
	-- map/map2 autograd: finite-diff grads vs analytic (activations train)
	do
		local Act = require(script.Parent.NN.Activations)
		local function ag(fn, vals, want, tol, name)
			local x = Tensor.new({#vals})
			for i, v in ipairs(vals) do x:set_({i}, v) end
			x:requires_grad_(true)
			local okBw, errBw = pcall(function() fn(x):sum():backward() end)
			if not okBw then expect(false, name, tostring(errBw):sub(1, 120)) return end
			if x.grad == nil then expect(false, name, "nil grad") return end
			expectVals(x.grad, want, tol, name)
		end
		ag(Act.relu, {-2, -0.5, 0.5, 3}, {0, 0, 1, 1}, 1e-3, "relu backward")
		ag(Act.sigmoid, {-1, 0, 1}, {0.1966, 0.25, 0.1966}, 1e-3, "sigmoid backward")
		ag(Act.tanh, {-1, 0, 1}, {0.42, 1, 0.42}, 1e-3, "tanh backward")
		ag(Act.silu, {-1, 0.5, 2}, {0.0723, 0.74, 1.0908}, 1e-3, "silu backward")
		ag(Act.elu, {-1, 0.5}, {0.3679, 1}, 1e-3, "elu backward")
		ag(Act.softplus, {-1, 0, 1}, {0.2689, 0.5, 0.7311}, 1e-3, "softplus backward")
		ag(Act.leaky_relu, {-2, 1}, {0.01, 1}, 1e-3, "leaky backward")
		local m1 = mk({2}, {1, 2}); m1:requires_grad_(true)
		local m2 = mk({2}, {3, 4}); m2:requires_grad_(true)
		local okBw, errBw = pcall(function() m1:map2(m2, function(a, b) return a * b + a end):sum():backward() end)
		if not okBw then expect(false, "map2 backward", tostring(errBw):sub(1, 120)) end
		expectVals(m1.grad, {4, 5}, 1e-3, "map2 backward a")
		expectVals(m2.grad, {1, 2}, 1e-3, "map2 backward b")
		local mx = mk({3}, {1, 2, 3}); mx:requires_grad_(true)
		local okM, errM = pcall(function() mx:map(function(v) return v * v end):sum():backward() end)
		if not okM then expect(false, "map backward", tostring(errM):sub(1, 120)) end
		expectVals(mx.grad, {2, 4, 6}, 1e-3, "map backward square")
	end
	-- compiled graphs over modules: closed-over params are live constants
	do
		local Modules = require(script.Parent.Modules.init)
		local net = Modules.Sequential.new({ Modules.Linear.new(4, 8, true), Modules.Gelu.new(), Modules.Linear.new(8, 2, true) })
		local bin = Tensor.new({2, 4}) bin:fill_(0.5)
		local eager = expectOk("module eager", function() return Functional.softmax(net:forward(bin)) end)
		local cg = expectOk("module graph new", function()
			return LewaTorch.Graph(function(x) return Functional.softmax(net:forward(x)) end)
		end)
		if cg ~= nil and eager ~= nil then
			local r1 = expectOk("module graph exec", function() return cg(bin) end)
			if r1 ~= nil then
				local ea = eager:to_table()
				local ca = r1:to_table()
				local worst = 0
				for i = 1, #ea do worst = math.max(worst, math.abs(ea[i] - ca[i])) end
				expect(worst < 1e-5, "module graph parity")
				expectItem(function() return r1:narrow(1, 1, 1):sum():item() end, 1, 1e-4, "module graph softmax")
			end
			local before = expectOk("module graph again", function() return cg(bin) end)
			if before ~= nil then
				for _, p in ipairs(net:parameters()) do p:fill_(0.25) end
				local after = expectOk("module graph relive", function() return cg(bin) end)
				if after ~= nil then
					local ba = before:to_table()
					local aa = after:to_table()
					local moved = false
					for i = 1, #ba do if math.abs(ba[i] - aa[i]) > 1e-6 then moved = true break end end
					expect(moved, "module graph live weights")
				end
			end
		end
		local nA = Modules.Sequential.new({ Modules.Linear.new(3, 3, true) })
		local nB = Modules.Sequential.new({ Modules.Linear.new(3, 3, true) })
		local gA = LewaTorch.Graph(function(x) return nA:forward(x) end)
		local gB = LewaTorch.Graph(function(x) return nB:forward(x) end)
		local inp = Tensor.new({1, 3}) inp:fill_(0.5)
		local rA = expectOk("isolation A", function() return gA(inp) end)
		local rB = expectOk("isolation B", function() return gB(inp) end)
		if rA ~= nil and rB ~= nil then
			local aa = rA:to_table()
			local bb = rB:to_table()
			local same = true
			for i = 1, #aa do if math.abs(aa[i] - bb[i]) > 1e-6 then same = false break end end
			expect(not same, "isolation distinct weights")
		end
	end
	-- BFloat16: codec round-trip, tensor arithmetic, promotion
	do
		local BF16 = Enums.DType.BFloat16
		expect(BF16 ~= nil, "bf16 enum")
		local Codec16 = require(script.Parent.Core.DType.BFloat16)
		expect(Codec16.Encode(1) == 0x3F80, "bf16 one bits")
		expect(Codec16.Encode(0.5) == 0x3F00, "bf16 half bits")
		expect(Codec16.Encode(-2) == 0xC000, "bf16 neg bits")
		expect(Codec16.Decode(0x3F80) == 1, "bf16 one exact")
		expect(Codec16.Decode(0xC000) == -2, "bf16 neg exact")
		expect(math.abs(Codec16.Decode(Codec16.Encode(0.1)) - 0.1) < 1e-3, "bf16 tenth")
		expect(math.abs(Codec16.Decode(Codec16.Encode(3.14159)) - 3.14159) < 1e-2, "bf16 pi")
		expect(Codec16.Decode(Codec16.Encode(math.huge)) == math.huge, "bf16 inf")
		expect(Codec16.Decode(Codec16.Encode(-math.huge)) == -math.huge, "bf16 ninf")
		local nanBits = Codec16.Encode(0 / 0)
		expect(Codec16.Decode(nanBits) ~= Codec16.Decode(nanBits), "bf16 nan")
		expectVals(mk({3}, {1, 2, 4}, BF16):add(mk({3}, {10, 20, 40}, BF16)), {11, 22, 44}, 0.5, "bf16 add")
		expectVals(mk({2}, {1.5, 2}, BF16):mul(mk({2}, {2, 3}, BF16)), {3, 6}, 0.5, "bf16 mul")
		local bt = mk({2}, {1, 2}, BF16)
		expect(bt.dtype == BF16, "bf16 dtype kept")
		local Promote = require(script.Parent.Core.DType.Promote)
		expect(Promote.Promote(BF16, BF16) == BF16, "bf16 self")
		expect(Promote.Promote(BF16, Enums.DType.Float32) == Enums.DType.Float32, "bf16 f32")
		expect(Promote.Promote(Enums.DType.Float32, BF16) == Enums.DType.Float32, "f32 bf16")
		expect(Promote.Promote(BF16, Enums.DType.Float16) == BF16, "bf16 f16")
		expect(Promote.Promote(Enums.DType.Float16, BF16) == BF16, "f16 bf16")
		expect(Promote.Promote(Enums.DType.Int32, Enums.DType.Float32) == Enums.DType.Float32, "promotion intact")
		local sb = mk({3}, {1.5, -2.25, 100}, BF16)
		local okS, rt = pcall(function() return Serializer.Load(Serializer.Save(sb)) end)
		if not okS then
			expect(false, "serializer bf16", tostring(rt):sub(1, 120))
		else
			expect(rt.dtype == BF16, "serializer bf16 dtype")
			expectVals(rt, {1.5, -2.25, 100}, 0.5, "serializer bf16 values")
		end
	end
	-- view autograd: expand/permute/reshape/unsqueeze carry grads
	do
		local e = Tensor.new({3}) e:fill_(1) e:requires_grad_(true)
		local okE, errE = pcall(function() e:unsqueeze(1):expand({2, 3}):sum():backward() end)
		if not okE then expect(false, "expand chain", tostring(errE):sub(1, 120)) end
		expectVals(e.grad, {2, 2, 2}, TOL, "expand backward")
		local p = Tensor.new({2, 3}) p:fill_(1) p:requires_grad_(true)
		local okP, errP = pcall(function() p:permute({2, 1}):sum():backward() end)
		if not okP then expect(false, "permute chain", tostring(errP):sub(1, 120)) end
		expectVals(p.grad, {1, 1, 1, 1, 1, 1}, TOL, "permute backward")
		local r = Tensor.new({2, 3}) r:fill_(1) r:requires_grad_(true)
		local okR, errR = pcall(function() r:reshape({3, 2}):sum():backward() end)
		if not okR then expect(false, "reshape chain", tostring(errR):sub(1, 120)) end
		expectVals(r.grad, {1, 1, 1, 1, 1, 1}, TOL, "reshape backward")
		local Modules = require(script.Parent.Modules.init)
		local lin = Modules.Linear.new(4, 2, true)
		local lx = Tensor.new({3, 4}) lx:fill_(0.5) lx:requires_grad_(true)
		local okL, errL = pcall(function() lin:forward(lx):sum():backward() end)
		if not okL then expect(false, "linear chain", tostring(errL):sub(1, 120)) end
		local lb = lin._parameters["bias"].grad
		local lw = lin._parameters["weight"].grad
		if lb == nil then expect(false, "linear bias grad", "nil")
		else expectVals(lb, {3, 3}, TOL, "linear bias grad") end
		expect(lw ~= nil, "linear weight grad")
	end
	-- BitRange BF16 + Linear bulk init
	do
		local BitRange = require(script.Parent.Utils.Memory.BitRange)
		local BF16 = Enums.DType.BFloat16
		local r = BitRange.Get(BF16)
		expect(r.bits == 16, "bitrange bf16 bits")
		expect(r.label == "BFloat16", "bitrange bf16 label")
		expect(r.isFloat and not r.isInteger, "bitrange bf16 kind")
		expect(math.abs(r.epsilon - 0.0078125) < 1e-9, "bitrange bf16 eps")
		expect(r.max > 3e38 and r.min < -3e38, "bitrange bf16 range")
		local all = BitRange.ListAll()
		local seenBF, seenF128 = false, false
		for _, rr in pairs(all) do
			if rr.label == "BFloat16" then seenBF = true end
			if rr.label == "Float128" then seenF128 = true end
		end
		expect(seenBF, "bitrange lists bf16")
		expect(not seenF128, "bitrange drops f128")
		expect(not pcall(function() return BitRange.Get("nope") end), "bitrange loud")
		local Modules = require(script.Parent.Modules.init)
		local big = expectOk("linear big new", function() return Modules.Linear.new(500, 100, true) end)
		if big ~= nil then
			local w = big._parameters["weight"]
			expect(w.shape[1] == 100 and w.shape[2] == 500, "linear big shape")
			local scale = math.sqrt(2 / 600) * math.sqrt(3)
			local wt = w:to_table()
			local mx, ssum = 0, 0
			for i = 1, #wt do local v = math.abs(wt[i]) if v > mx then mx = v end ssum += wt[i] end
			expect(mx <= scale + 1e-6, "linear init range")
			expect(math.abs(ssum / #wt) < 0.05, "linear init mean")
			expect(w.requires_grad == true, "linear init grad flag")
		end
	end
	-- cumprod: forward values + backward vs finite differences
	do
		local cp = expectOk("cumprod", function() return mk({4}, {1, 2, 3, 4}):cumprod(1) end)
		if cp ~= nil then expectVals(cp, {1, 2, 6, 24}, TOL, "cumprod fwd") end
		local cp2 = expectOk("cumprod 2d", function() return mk({2, 3}, {1, 2, 3, 4, 5, 6}):cumprod(2) end)
		if cp2 ~= nil then expectVals(cp2, {1, 2, 6, 4, 20, 120}, TOL, "cumprod fwd 2d") end
		local cx = mk({4}, {1, 2, 3, 4}); cx:requires_grad_(true)
		local okBw, errBw = pcall(function() cx:cumprod(1):sum():backward() end)
		if not okBw then expect(false, "cumprod backward", tostring(errBw):sub(1, 120))
		elseif cx.grad == nil then expect(false, "cumprod backward", "nil grad")
		else
			local h = 1e-3
			local okAll = true
			local detail = ""
			for e = 1, 4 do
				local pp = cx:clone(); pp:requires_grad_(false)
				local pm = cx:clone(); pm:requires_grad_(false)
				pp:set_({e}, pp:get({e}) + h)
				pm:set_({e}, pm:get({e}) - h)
				local fp = pp:cumprod(1):sum():item()
				local fm = pm:cumprod(1):sum():item()
				local fd = (fp - fm) / (2 * h)
				local got = (cx.grad :: TensorT):get({e})
				if math.abs(fd - got) > 5e-3 then okAll = false detail = string.format("e=%d fd=%f got=%f", e, fd, got) end
			end
			expect(okAll, "cumprod backward vs finite diff", detail)
		end
	end
	-- parallel partitions: Workers=N matches Workers=0 (no redundant work)
	do
		local ma = mk({8, 8}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64})
		local mb = mk({8, 8}, {64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1})
		ma:set_config({Parallel = {Workers = 0}})
		local r0 = expectOk("mm seq", function() return ma:matmul(mb) end)
		ma:set_config({Parallel = {Workers = 3}})
		local r3 = expectOk("mm workers", function() return ma:matmul(mb) end)
		ma:set_config({Parallel = {Workers = 0}})
		if r0 ~= nil and r3 ~= nil then
			local a0 = r0:to_table()
			local a3 = r3:to_table()
			local worst = 0
			for i = 1, #a0 do worst = math.max(worst, math.abs(a0[i] - a3[i])) end
			expect(worst == 0, "mm partition parity")
		end
		local sa = mk({4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
		local s1 = mk({4, 4}, {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1})
		local s2 = mk({4, 4}, {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4})
		sa:set_config({Parallel = {Workers = 0}})
		local q0 = expectOk("addmm seq", function() return sa:addmm(s1, s2) end)
		sa:set_config({Parallel = {Workers = 3}})
		local q3 = expectOk("addmm workers", function() return sa:addmm(s1, s2) end)
		sa:set_config({Parallel = {Workers = 0}})
		if q0 ~= nil and q3 ~= nil then
			local b0 = q0:to_table()
			local b3 = q3:to_table()
			local worst = 0
			for i = 1, #b0 do worst = math.max(worst, math.abs(b0[i] - b3[i])) end
			expect(worst == 0, "addmm partition parity")
		end
	end
	-- DataParallel cached mm: values, invalidation, grad parity (threshold
	-- lowered to exercise the machinery on small tensors; pool boots in
	-- Play (slow once), declines to in-thread in Edit. Both give same values.
	do
		local DPP = require(script.Parent.Parallel.DataParallel)
		local oldT = DPP.MAC_THRESHOLD
		DPP.MAC_THRESHOLD = 10
		local pa = mk({4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
		local pb = mk({4, 4}, {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1})
		pa:set_config({Parallel = {Workers = 0}})
		local r0 = expectOk("dp seq", function() return pa:matmul(pb) end)
		pa:set_config({Parallel = {Workers = 4}})
		local r4 = expectOk("dp par", function() return pa:matmul(pb) end)
		if r0 ~= nil and r4 ~= nil then
			local a0 = r0:to_table()
			local a4 = r4:to_table()
			local worst = 0
			for i = 1, #a0 do worst = math.max(worst, math.abs(a0[i] - a4[i])) end
			expect(worst == 0, "dp parity")
		end
		local r4b = expectOk("dp par again", function() return pa:matmul(pb) end)
		if r4 ~= nil and r4b ~= nil then
			local a4 = r4:to_table()
			local ab = r4b:to_table()
			local worst = 0
			for i = 1, #a4 do worst = math.max(worst, math.abs(a4[i] - ab[i])) end
			expect(worst == 0, "dp repeat parity")
		end
		pb:fill_(2)
		local r4c = expectOk("dp par mutated", function() return pa:matmul(pb) end)
		if r0 ~= nil and r4c ~= nil then
			local a0 = r0:to_table()
			local ac = r4c:to_table()
			local moved = false
			for i = 1, #a0 do if math.abs(a0[i] - ac[i]) > 1e-6 then moved = true break end end
			expect(moved, "dp invalidation tracks mutation")
		end
		local ga = mk({2, 3}, {1, 2, 3, 4, 5, 6}); ga:requires_grad_(true)
		local gb = mk({3, 2}, {1, 0, 0, 1, 1, 1}); gb:requires_grad_(true)
		ga:set_config({Parallel = {Workers = 0}})
		local go0 = expectOk("dp grad seq", function() return ga:matmul(gb) end)
		if go0 ~= nil then local _ = pcall(function() go0:sum():backward() end) end
		local ha = mk({2, 3}, {1, 2, 3, 4, 5, 6}); ha:requires_grad_(true)
		local hb = mk({3, 2}, {1, 0, 0, 1, 1, 1}); hb:requires_grad_(true)
		ha:set_config({Parallel = {Workers = 4}})
		local go4 = expectOk("dp grad par", function() return ha:matmul(hb) end)
		if go4 ~= nil then local _ = pcall(function() go4:sum():backward() end) end
		if ga.grad ~= nil and ha.grad ~= nil and gb.grad ~= nil and hb.grad ~= nil then
			expectVals(ha.grad, (ga.grad :: TensorT):to_table(), 1e-6, "dp grad A parity")
			expectVals(hb.grad, (gb.grad :: TensorT):to_table(), 1e-6, "dp grad B parity")
		else
			expect(false, "dp grads exist")
		end
		local WP = require(script.Parent.Parallel.WorkerPool)
		if WP.IsReady() then
			expect(WP.Stats().tasksSucceeded > 0, "dp actors engaged")
		end
		DPP.MAC_THRESHOLD = oldT
		DPP.Flush()
	end
	-- backward options: config table, legacy forms, retain, create_graph
	do
		local function d2(name, buildFn, vals, g1want, g2want)
			local x = mk({#vals}, vals)
			x:requires_grad_(true)
			local y = expectOk(name .. " fwd", function() return buildFn(x) end)
			if y == nil then return end
			local ok1 = pcall(function() y:sum():backward({create_graph = true}) end)
			if not ok1 then expect(false, name .. " bw1") return end
			if x.grad == nil then expect(false, name .. " g1nil") return end
			expectVals(x.grad, g1want, 1e-4, name .. " g1")
			local ok2 = pcall(function() x.grad:sum():backward() end)
			if not ok2 then expect(false, name .. " bw2") return end
			local want2 = {}
			for i = 1, #g1want do want2[i] = g1want[i] + g2want[i] end
			expectVals(x.grad, want2, 1e-3, name .. " g1+g2")
		end
		d2("d2-cube", function(x) return x:pow(3) end, {2}, {12}, {12})
		d2("d2-square", function(x) return x:mul(x) end, {3}, {6}, {2})
		d2("d2-sin", function(x) return x:sin() end, {1}, {math.cos(1)}, {-math.sin(1)})
		d2("d2-exp", function(x) return x:exp() end, {0.5}, {math.exp(0.5)}, {math.exp(0.5)})
		d2("d2-log", function(x) return x:log() end, {2}, {0.5}, {-0.25})
		d2("d2-clamp", function(x) return x:clamp(0, 10) end, {3}, {1}, {0})
		local mmx = mk({2, 2}, {1, 2, 3, 4}); mmx:requires_grad_(true)
		local mmW = mk({2, 2}, {1, 0, 0, 1})
		local okM = pcall(function() mmx:matmul(mmW):sum():backward({create_graph = true}) end)
		if not okM then expect(false, "d2-mm bw1")
		elseif mmx.grad == nil then expect(false, "d2-mm g1nil")
		else
			expectVals(mmx.grad, {1, 1, 1, 1}, 1e-4, "d2-mm g1")
			mmx.grad = nil
			local okM2 = pcall(function() mmx:matmul(mmW):sum():backward() end)
			expect(okM2, "d2-mm plain still works")
		end
		local kr = mk({2, 2}, {1, 1, 1, 1}); kr:requires_grad_(true)
		local loud = pcall(function() kr:kron(mk({2, 2}, {1, 1, 1, 1})):sum():backward({create_graph = true}) end)
		expect(not loud, "create_graph gate loud")
		local rt = mk({1}, {5}); rt:requires_grad_(true)
		local okR1 = pcall(function() rt:mul(rt):sum():backward({retain_graph = true}) end)
		expect(okR1, "retain bw1")
		local gA = rt.grad ~= nil and rt.grad:item() or -1
		local okR2 = pcall(function() rt:mul(rt):sum():backward() end)
		expect(okR2, "retain bw2")
		local gB = rt.grad ~= nil and rt.grad:item() or -1
		expect(math.abs(gA - 10) < 1e-4 and math.abs(gB - 20) < 1e-4, "retain repeat values")
		-- A positional seed must match the root. This used to "succeed" with nil grads
		-- because Backward swallowed the error; it must now be loud.
		local lt = mk({2}, {1, 2}); lt:requires_grad_(true)
		local okL, errL = pcall(function() lt:mul(lt):sum():backward(lt:mul(2)) end)
		expect(not okL, "legacy positional grad rejected")
		local lt2 = mk({1}, {3}); lt2:requires_grad_(true)
		local okL2 = pcall(function() lt2:mul(lt2):sum():backward(mk({1}, {1})) end)
		expect(okL2 and lt2.grad ~= nil and math.abs(lt2.grad:item() - 6) < 1e-4, "positional grad on scalar root")
		local ct = mk({2}, {1, 2}); ct:requires_grad_(true)
		local okC = pcall(function() ct:sum():backward({cachePath = true}) end)
		expect(okC, "config cachePath")
	end
	-- IO.GGUF round-trip: dims order, dtypes, metadata, errors
	do
		local IO = require(script.Parent.IO.init)
		expect(typeof(IO.GGUF.Export) == "function", "io gguf export")
		expect(typeof(IO.GGUF.Import) == "function", "io gguf import")
		local e1 = mk({2, 3}, {1, 2, 3, 4, 5, 6})
		local e2 = mkDtype({2, 2}, {0.5, -1.5, 2.25, 3}, Enums.DType.Float16)
		local blob = expectOk("gguf export", function()
			return IO.GGUF.Export({{name = "w", tensor = e1}, {name = "b", tensor = e2}}, {metadata = {arch = "test", steps = 7, flag = true}})
		end)
		if blob ~= nil then
			expect(#blob > 0, "gguf nonempty")
			local rt = expectOk("gguf import", function() return IO.GGUF.Import(blob) end)
			if rt ~= nil then
				expect(#rt.entries == 2, "gguf entry count")
				expect(rt.entries[1].name == "w", "gguf name order")
				expect(rt.entries[2].name == "b", "gguf name order 2")
				expectVals(rt.entries[1].tensor, {1, 2, 3, 4, 5, 6}, TOL, "gguf f32 values")
				expect(shapeStr(rt.entries[1].tensor) == "2x3", "gguf shape order")
				expectVals(rt.entries[2].tensor, {0.5, -1.5, 2.25, 3}, 1e-3, "gguf f16 values")
				expect(rt.metadata.arch == "test", "gguf meta string")
				expect(rt.metadata.steps == 7, "gguf meta number")
				expect(rt.metadata.flag == true, "gguf meta bool")
			end
			local rt2 = expectOk("gguf reimport", function()
				local back = IO.GGUF.Import(blob)
				return IO.GGUF.Export(back.entries, {metadata = back.metadata})
			end)
			if rt2 ~= nil then expect(rt2 == blob, "gguf byte-stable") end
		end
		local empty = expectOk("gguf empty", function() return IO.GGUF.Export({}) end)
		if empty ~= nil then
			local back = IO.GGUF.Import(empty)
			expect(#back.entries == 0, "gguf empty round-trip")
		end
		local bf = mkDtype({2}, {1.5, -2.5}, Enums.DType.BFloat16)
		local loudBF = pcall(function() return IO.GGUF.Export({{name = "w", tensor = bf}}) end)
		expect(not loudBF, "gguf bf16 loud")
		local up = expectOk("gguf bf16 upcast", function()
			return IO.GGUF.Export({{name = "w", tensor = bf}}, {allowUpcast = true})
		end)
		if up ~= nil then
			local back = IO.GGUF.Import(up)
			expectVals(back.entries[1].tensor, {1.5, -2.5}, 1e-2, "gguf bf16 upcast values")
		end
		local badMagic = pcall(function() return IO.GGUF.Import("not a gguf file at all............") end)
		expect(not badMagic, "gguf bad magic loud")
		local short = pcall(function() return IO.GGUF.Import(string.sub(blob or "12345678", 1, 10)) end)
		expect(not short, "gguf truncated loud")
		local qbuf = buffer.create(57)
		buffer.writeu32(qbuf, 0, 0x46554747)
		buffer.writeu32(qbuf, 4, 3)
		buffer.writeu32(qbuf, 8, 1)
		buffer.writeu32(qbuf, 12, 0)
		buffer.writeu32(qbuf, 16, 0)
		buffer.writeu32(qbuf, 20, 0)
		buffer.writeu32(qbuf, 24, 1)
		buffer.writeu32(qbuf, 28, 0)
		buffer.writestring(qbuf, 32, "a")
		buffer.writeu32(qbuf, 33, 1)
		buffer.writeu32(qbuf, 37, 2)
		buffer.writeu32(qbuf, 41, 0)
		buffer.writeu32(qbuf, 45, 2)
		buffer.writeu32(qbuf, 49, 0)
		buffer.writeu32(qbuf, 53, 0)
		local qok, qerr = pcall(function() return IO.GGUF.Import(buffer.tostring(qbuf)) end)
		expect(not qok and string.find(tostring(qerr), "dtype", 1, true) ~= nil, "gguf quant dtype loud")
		local onnxLoud = pcall(function() return IO.ONNX.Export({}) end)
		expect(not onnxLoud, "onnx stub loud")
	end
	-- 174gz: GGUF wide-dtype refusal and Transport int64 round trip.
	do
		local IO = require(script.Parent.IO.init)
		local g = mk({2}, {1, -2}, Enums.DType.Int64)
		local okG, errG = pcall(function() return IO.GGUF.Export({{name = "w", tensor = g}}) end)
		expect(not okG and string.find(tostring(errG), "GGUF export: unsupported dtype", 1, true) ~= nil,
			"gguf int64 export refuses (174gz)", tostring(errG):sub(1, 80))
		local T = require(script.Parent.Parallel.Transport)
		T.SetTensorModule(Tensor)
		local ti = mk({2, 2}, {-3, 7, -11, 4}, Enums.DType.Int64)
		local b = T.DecodeTensor(T.EncodeTensor(ti))
		expect(b.dtype == Enums.DType.Int64 and b:get({1, 1}) == -3 and b:get({1, 2}) == 7
			and b:get({2, 1}) == -11 and b:get({2, 2}) == 4, "transport int64 contiguous neg round trip (174gz)")
		local bt = T.DecodeTensor(T.EncodeTensor(ti:transpose(1, 2)))
		expect(bt.dtype == Enums.DType.Int64 and bt:get({1, 1}) == -3 and bt:get({1, 2}) == -11
			and bt:get({2, 1}) == 7 and bt:get({2, 2}) == 4, "transport int64 strided neg round trip (174gz)")
		expect(not pcall(function() return T.DecodeDType("NotADtype") end), "transport unknown dtype refuses (174gz)")
	end
	-- schedulers, clipping, narrow/repeat autograd
	do
		local Opt = require(script.Parent.NN.Optimizers)
		local function freshOpt(lr)
			local p = Tensor.new({1})
			p:fill_(0)
			p:requires_grad_(true)
			return Opt.SGD({p}, {lr = lr})
		end
		local sg = freshOpt(0.1)
		expect(math.abs(sg:get_lr() - 0.1) < 1e-9, "get_lr")
		sg:set_lr(0.2)
		expect(math.abs(sg:get_lr() - 0.2) < 1e-9, "set_lr")
		local badLr = pcall(function() sg:set_lr(-1) end)
		expect(not badLr, "set_lr rejects")
		local st = Opt.StepLR(freshOpt(0.1), {step_size = 2, gamma = 0.5})
		st:step()
		expect(math.abs(st:get_lr() - 0.1) < 1e-9, "steplr hold")
		st:step()
		expect(math.abs(st:get_lr() - 0.05) < 1e-9, "steplr drop")
		st:step()
		st:step()
		expect(math.abs(st:get_lr() - 0.025) < 1e-9, "steplr drop2")
		local ex = Opt.ExponentialLR(freshOpt(0.1), {gamma = 0.5})
		ex:step()
		expect(math.abs(ex:get_lr() - 0.05) < 1e-9, "explr")
		local co = Opt.CosineAnnealingLR(freshOpt(0.1), {T_max = 4, eta_min = 0})
		co:step()
		co:step()
		expect(math.abs(co:get_lr() - 0.05) < 1e-3, "cosine half")
		co:step()
		co:step()
		expect(math.abs(co:get_lr() - 0) < 1e-3, "cosine end")
		local pl = Opt.ReduceLROnPlateau(freshOpt(0.1), {factor = 0.5, patience = 1})
		pl:step(5)
		pl:step(4)
		pl:step(4.5)
		expect(math.abs(pl:get_lr() - 0.1) < 1e-9, "plateau hold")
		pl:step(4.6)
		expect(math.abs(pl:get_lr() - 0.05) < 1e-9, "plateau drop")
		local badMode = pcall(function() Opt.ReduceLROnPlateau(freshOpt(0.1), {mode = "sideways"}) end)
		expect(not badMode, "plateau mode loud")
		local cp = mk({2}, {0, 0}); cp:requires_grad_(true)
		local cg = mk({2}, {3, 4})
		cp.grad = cg
		local tnorm = Opt.clip_grad_norm_({cp}, 2.5)
		expect(math.abs(tnorm - 5) < 1e-4, "clip norm value")
		expectVals(cp.grad, {1.5, 2}, 1e-4, "clip norm scaled")
		local vp = mk({2}, {0, 0}); vp:requires_grad_(true)
		vp.grad = mk({2}, {10, -10})
		Opt.clip_grad_value_({vp}, 3)
		expectVals(vp.grad, {3, -3}, TOL, "clip value")
		local np = mk({1}, {0}); np:requires_grad_(true)
		local loudClip = pcall(function() Opt.clip_grad_norm_({np}, 1) end)
		expect(not loudClip, "clip no-grad loud")
		local nx = mk({4}, {1, 2, 3, 4}); nx:requires_grad_(true)
		local nv = expectOk("narrow fwd", function() return nx:narrow(1, 2, 2) end)
		if nv ~= nil then
			expectVals(nv, {2, 3}, TOL, "narrow values")
			local okBw, errBw = pcall(function() nv:backward(mk({2}, {10, 20})) end)
			if not okBw then expect(false, "narrow backward", tostring(errBw):sub(1, 120))
			else expectVals(nx.grad, {0, 10, 20, 0}, TOL, "narrow grad scatter") end
		end
		local nc = mk({2}, {1, 2}); nc:requires_grad_(true)
		local loudN = pcall(function() nc:narrow(1, 1, 2):sum():backward({create_graph = true}) end)
		expect(not loudN, "narrow create_graph loud")
		local rx = mk({2}, {1, 2}); rx:requires_grad_(true)
		local rr = expectOk("repeat fwd", function() return rx:repeat_tensor({2}) end)
		if rr ~= nil then
			expectVals(rr, {1, 2, 1, 2}, TOL, "repeat values")
			local okBw, errBw = pcall(function() rr:sum():backward() end)
			if not okBw then expect(false, "repeat backward", tostring(errBw):sub(1, 120))
			else expectVals(rx.grad, {2, 2}, TOL, "repeat grad") end
			local r2 = mk({2}, {1, 2}); r2:requires_grad_(true)
			local okF, errF = pcall(function()
				local h = 1e-3
				local outs = {}
				for e = 1, 2 do
					local pp = r2:clone(); pp:requires_grad_(false)
					local pm = r2:clone(); pm:requires_grad_(false)
					pp:set_({e}, pp:get({e}) + h)
					pm:set_({e}, pm:get({e}) - h)
					outs[e] = ((pp:repeat_tensor({2}):sum():item() - pm:repeat_tensor({2}):sum():item()) / (2 * h))
				end
				local got = (r2.grad :: TensorT)
				r2.grad = nil
				r2:repeat_tensor({2}):sum():backward()
				local mine = (r2.grad :: TensorT):to_table()
				for e = 1, 2 do
					if math.abs(outs[e] - mine[e]) > 1e-2 then error("fd " .. e) end
				end
			end)
			expect(okF, "repeat grad fd")
		end
	end
	-- anomaly mode + profiler
	do
		LewaTorch.SetConfig({anomaly = true})
		local ax = mk({1}, {0}); ax:requires_grad_(true)
		local okA, errA = pcall(function() ax:log():sum():backward() end)
		expect(not okA, "anomaly fires")
		if not okA then
			expect(string.find(tostring(errA), "anomaly", 1, true) ~= nil, "anomaly names itself")
		end
		local cx = mk({2}, {1, 2}); cx:requires_grad_(true)
		local okC = pcall(function() cx:mul(cx):sum():backward() end)
		expect(okC, "anomaly clean passes")
		LewaTorch.SetConfig({anomaly = false})
		local qx = mk({1}, {0}); qx:requires_grad_(true)
		local okQ = pcall(function() qx:log():sum():backward() end)
		expect(okQ, "anomaly off silent")
		local Profiler = require(script.Parent.Utils.Debug.Profiler)
		Profiler.Reset()
		local pa = mk({100}, {})
		for i = 1, 100 do pa:set_({i}, i * 0.01) end
		local pb = mk({100}, {})
		for i = 1, 100 do pb:set_({i}, 1) end
		pa:add(pb)
		local rep0 = Profiler.Report()
		expect(rep0 == "", "profiler off records nothing")
		Profiler.Start()
		pa:add(pb)
		pb:mul(pa)
		pa:sum()
		Profiler.Stop()
		local rep = Profiler.Report()
		expect(string.find(rep, "add", 1, true) ~= nil, "profiler saw add")
		expect(string.find(rep, "mul", 1, true) ~= nil, "profiler saw mul")
		expect(string.find(rep, "sum", 1, true) ~= nil, "profiler saw sum")
		Profiler.Reset()
		expect(Profiler.Report() == "", "profiler reset")
		expect(Profiler.IsEnabled() == false, "profiler stopped")
	end
	-- models: attention blocks, GPT, ViT, CNN
	do
		local Modules = require(script.Parent.Modules.init)
		local Models = require(script.Parent.Models.init)
		expect(Modules.MultiheadAttention ~= nil, "modules export mha")
		expect(Modules.TransformerEncoderLayer ~= nil, "modules export encoder")
		expect(Modules.GPTBlock ~= nil, "modules export gptblock")
		expect(Modules.Conv2d ~= nil, "modules export conv2d")
		expect(Models.Language ~= nil and Models.Vision ~= nil, "models domains")
		expect(Models.Language.NanoGPT ~= nil, "models export language")
		expect(Models.Vision.ViT ~= nil and Models.Vision.SimpleCNN ~= nil, "models export vision")
		local function seqVals(n: number, scale: number?): {number}
			local out: {number} = {}
			for i = 1, n do out[i] = i * (scale or 0.1) end
			return out
		end
		local mha = expectOk("mha new", function() return Modules.MultiheadAttention.new(8, 2, false, true) end)
		if mha ~= nil then
			local x = mk({2, 4, 8}, seqVals(64))
			local o1 = expectOk("mha fwd", function() return mha:forward(x) end)
			if o1 ~= nil then
				expect(#o1.shape == 3 and o1.shape[1] == 2 and o1.shape[2] == 4 and o1.shape[3] == 8, "mha shape")
				local o2 = mha:forward(x)
				local same = true
				for b = 1, 2 do for t = 1, 4 do for e = 1, 8 do
					if math.abs(o1:get({b, t, e}) - o2:get({b, t, e})) > 1e-9 then same = false end
				end end end
				expect(same, "mha deterministic")
				local okBw, errBw = pcall(function() o1:sum():backward() end)
				if not okBw then expect(false, "mha backward", tostring(errBw):sub(1, 120)) end
				expect((mha :: ModelParts).q_proj._parameters["weight"].grad ~= nil, "mha q grad flows")
				expect((mha :: ModelParts).out_proj._parameters["weight"].grad ~= nil, "mha out grad flows")
			end
		end
		local enc = expectOk("enc new", function() return Modules.TransformerEncoderLayer.new(8, 2, 16, 0, "gelu") end)
		if enc ~= nil then
			enc:eval()
			expect(enc:is_training() == false, "enc eval propagates")
			enc:train()
			expect(enc:is_training() == true, "enc train propagates")
			local x = mk({2, 4, 8}, seqVals(64))
			local eo = expectOk("enc fwd", function() return enc:forward(x) end)
			if eo ~= nil then
				expect(#eo.shape == 3 and eo.shape[3] == 8, "enc shape")
				local okBw, errBw = pcall(function() eo:sum():backward() end)
				if not okBw then expect(false, "enc backward", tostring(errBw):sub(1, 120)) end
				expect((enc :: ModelParts).linear1._parameters["weight"].grad ~= nil, "enc ffn grad flows")
			end
		end
		expect(not pcall(function() Modules.TransformerEncoderLayer.new(7, 2, 16, 0, "gelu") end), "enc rejects bad split")
		expect(not pcall(function() Modules.TransformerEncoderLayer.new(8, 2, 16, 0, "swish") end), "enc rejects bad activation")
		local gblock = expectOk("gptblock new", function() return Modules.GPTBlock.new(8, 2, 16, 0) end)
		if gblock ~= nil then
			local xa = mk({1, 3, 8}, seqVals(24))
			local xb = mk({1, 3, 8}, seqVals(24))
			xb:set_({1, 3, 1}, 999)
			local oa = expectOk("gpt fwd a", function() return gblock:forward(xa) end)
			local ob = expectOk("gpt fwd b", function() return gblock:forward(xb) end)
			if oa ~= nil and ob ~= nil then
				local causalOk = true
				for e = 1, 8 do
					if math.abs(oa:get({1, 1, e}) - ob:get({1, 1, e})) > 1e-6 then causalOk = false end
				end
				expect(causalOk, "gpt causal position1 invariant")
				local futureFelt = false
				for e = 1, 8 do
					if math.abs(oa:get({1, 3, e}) - ob:get({1, 3, e})) > 1e-6 then futureFelt = true end
				end
				expect(futureFelt, "gpt position3 sees perturbation")
			end
		end
		local gpt = expectOk("nanogpt new", function() return Models.Language.NanoGPT.new(7, 4, 1, 2, 8, 0, false) end)
		if gpt ~= nil then
			local idx = mk({2, 4}, {1, 2, 3, 4, 5, 6, 7, 1})
			local tgt = mk({2, 4}, {2, 3, 4, 5, 6, 7, 1, 2}, I64)
			local out = expectOk("nanogpt fwd", function() return gpt:forward(idx, tgt) end)
			if out ~= nil then
				expect(#out.logits.shape == 3 and out.logits.shape[1] == 2 and out.logits.shape[2] == 4 and out.logits.shape[3] == 7, "nanogpt logits shape")
				expect(out.loss ~= nil, "nanogpt loss present")
				if out.loss ~= nil then
					expect(out.loss.numel == 1, "nanogpt loss scalar")
					local lok, ltab = pcall(function() return (out.loss :: TensorT):to_table() end)
					expect(lok and ltab[1] == ltab[1] and math.abs(ltab[1]) < 1e30, "nanogpt loss finite")
					local okBw, errBw = pcall(function() (out.loss :: TensorT):backward() end)
					if not okBw then expect(false, "nanogpt backward", tostring(errBw):sub(1, 120)) end
					expect((gpt :: ModelParts).wte._parameters["weight"].grad ~= nil, "nanogpt wte grad flows")
				end
				expect((gpt :: ModelParts).lm_head._parameters["weight"] == (gpt :: ModelParts).wte._parameters["weight"], "nanogpt tied weights")
			end
			local outNoT = expectOk("nanogpt fwd no targets", function() return gpt:forward(idx) end)
			if outNoT ~= nil then expect(outNoT.loss == nil, "nanogpt loss absent") end
		end
		local vit = expectOk("vit new", function() return Models.Vision.ViT.new(8, 4, 1, 3, 8, 1, 2, 16, 0) end)
		if vit ~= nil then
			local img = mk({2, 1, 8, 8}, seqVals(128, 0.01))
			local vl = expectOk("vit fwd", function() return vit:forward(img) end)
			if vl ~= nil then
				expect(#vl.shape == 2 and vl.shape[1] == 2 and vl.shape[2] == 3, "vit logits shape")
				local okBw, errBw = pcall(function() vl:sum():backward() end)
				if not okBw then expect(false, "vit backward", tostring(errBw):sub(1, 120)) end
				-- patch_embed is Conv2d (backward deferred upstream), so pin the
				-- differentiable head plus the CLS token (cat now has backward).
				expect((vit :: ModelParts).head._parameters["weight"].grad ~= nil, "vit head grad flows")
				expect((vit :: ParamOwner)._parameters["cls_token"].grad ~= nil, "vit cls grad flows")
			end
		end
		local c2 = expectOk("conv2d new", function() return Modules.Conv2d.new(1, 2, 3, 1, 1, true) end)
		if c2 ~= nil then
			local ci = mk({1, 1, 5, 5}, seqVals(25, 0.1))
			local co = expectOk("conv2d fwd", function() return c2:forward(ci) end)
			if co ~= nil then
				expect(#co.shape == 4 and co.shape[1] == 1 and co.shape[2] == 2 and co.shape[3] == 5 and co.shape[4] == 5, "conv2d shape")
			end
			local cg = expectOk("conv2d golden new", function() return Modules.Conv2d.new(1, 1, 2, 1, 0, false) end)
			if cg ~= nil then
				local w = (cg :: ParamOwner)._parameters["weight"]
				for a = 1, 2 do for b = 1, 2 do w:set_({1, 1, a, b}, 1) end end
				expectVals(cg:forward(mk({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})), {12, 16, 24, 28}, 1e-4, "conv2d golden")
			end
		end
		local cnn = expectOk("cnn new", function() return Models.Vision.SimpleCNN.new(1, 8, 3, 16) end)
		if cnn ~= nil then
			local ci2 = mk({2, 1, 8, 8}, seqVals(128, 0.01))
			local lo = expectOk("cnn fwd", function() return cnn:forward(ci2) end)
			if lo ~= nil then
				expect(#lo.shape == 2 and lo.shape[1] == 2 and lo.shape[2] == 3, "cnn logits shape")
				local okBw, errBw = pcall(function() lo:sum():backward() end)
				if not okBw then expect(false, "cnn backward", tostring(errBw):sub(1, 120)) end
				-- conv2d backward is deferred upstream (Ops.Convolution registers
				-- differentiable=false), so gradients stop at the conv stack: pin the
				-- differentiable tail here, plus exact conv forward above.
				expect((cnn :: ModelParts).fc1._parameters["weight"].grad ~= nil, "cnn fc grad flows")
			end
		end
		-- regression: broadcast rank mismatch with leading ones
		-- (ExecShape.Broadcast read negative indices -> shape holes)
		expectVals(mk({1, 3, 1}, {1, 2, 3}):add(mk({3}, {10, 20, 30})), {11, 21, 31, 12, 22, 32, 13, 23, 33}, TOL, "bcast leading-one")
		expectVals(mk({1, 8}, {1, 2, 3, 4, 5, 6, 7, 8}):mul(mk({8}, {1, 1, 1, 1, 1, 1, 1, 1})), {1, 2, 3, 4, 5, 6, 7, 8}, TOL, "bcast row-vector")
		-- regression: dropout identity must preserve the graph (clone severs it)
		do
			local dd = mk({3}, {1, 2, 3}); dd:requires_grad_(true)
			local okD = pcall(function() Functional.dropout(dd, 0, true):sum():backward() end)
			expect(okD and dd.grad ~= nil, "dropout identity preserves graph")
		end
		-- regression: cat backward slices + strided reduction forward/backward
		do
			local ca = mk({2}, {1, 2}); ca:requires_grad_(true)
			local cb = mk({3}, {10, 20, 30}); cb:requires_grad_(true)
			ca:cat({cb}, 1):sum():backward()
			expectVals(ca.grad, {1, 1}, TOL, "cat backward a")
			expectVals(cb.grad, {1, 1, 1}, TOL, "cat backward b")
			local r = mk({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}); r:requires_grad_(true)
			r:narrow(2, 2, 2):sum(2):sum():backward()
			expectVals(r.grad, {0, 1, 1, 0, 0, 1, 1, 0}, TOL, "strided reduce backward")
		end
	end
	-- pretrained registry + root export
	do
		expect(LewaTorch.Models ~= nil, "root exports Models")
		expect(LewaTorch.Models.Language.NanoGPT ~= nil, "root language complete")
		expect(LewaTorch.Models.Vision.ViT ~= nil and LewaTorch.Models.Vision.SimpleCNN ~= nil, "root vision complete")
		expect(LewaTorch.Models.Pretrained ~= nil, "root exports Pretrained")
		local P = LewaTorch.Models.Pretrained
		local names = P.List()
		local has: {[string]: boolean} = {}
		for _, n in ipairs(names) do has[n] = true end
		expect(has["nanogpt-toy"] and has["vit-toy"] and has["cnn-toy"], "packs listed")
		local g1 = expectOk("pretrained gpt load", function() return P.Load("nanogpt-toy") end)
		local g2 = expectOk("pretrained gpt load2", function() return P.Load("nanogpt-toy") end)
		if g1 ~= nil and g2 ~= nil then
			expect(g1 ~= g2, "pretrained fresh instances")
			expect(P.HashOf(g1) == P.HashOf(g2), "pretrained deterministic")
			expect(P.Verify(g1, P.Spec("nanogpt-toy").hash), "pretrained verify")
			local out = expectOk("pretrained gpt fwd", function() return (g1 :: ModelParts):forward(mk({1, 4}, {1, 2, 3, 4})) end)
			if out ~= nil then expect(#out.logits.shape == 3 and out.logits.shape[3] == 16, "pretrained gpt logits") end
		end
		local v = expectOk("pretrained vit load", function() return P.Load("vit-toy") end)
		if v ~= nil then
			local img = Tensor.new({1, 1, 8, 8})
			for i = 1, 8 do for j = 1, 8 do img:set_({1, 1, i, j}, (i + j) * 0.01) end end
			local vl = expectOk("pretrained vit fwd", function() return (v :: ModelParts):forward(img) end)
			if vl ~= nil then expect(#vl.shape == 2 and vl.shape[2] == 4, "pretrained vit logits") end
		end
		local cn = expectOk("pretrained cnn load", function() return P.Load("cnn-toy") end)
		if cn ~= nil then
			local ci = Tensor.new({1, 1, 8, 8})
			for i = 1, 8 do for j = 1, 8 do ci:set_({1, 1, i, j}, (i * j) * 0.01) end end
			local cl = expectOk("pretrained cnn fwd", function() return (cn :: ModelParts):forward(ci) end)
			if cl ~= nil then expect(#cl.shape == 2 and cl.shape[2] == 4, "pretrained cnn logits") end
		end
		expect(not pcall(function() return P.Load("no-such-pack") end), "pretrained unknown loud")
		local cspec = P.Spec("cnn-toy")
		P.Register("tampered-tmp", {kind = cspec.kind, config = cspec.config, weights = cspec.weights, hash = "fnv1a:00000000"})
		expect(not pcall(function() return P.Load("tampered-tmp") end), "pretrained tamper loud")
		P.Unregister("tampered-tmp")
		expect(P.Spec("cnn-toy").hash == cspec.hash, "pretrained spec stable")
		do
			local t = P.Load("vit-toy")
			local tok = (t :: ParamOwner)._parameters["cls_token"]
			tok:set_({1, 1, 1}, tok:get({1, 1, 1}) + 1)
			expect(not P.Verify(t, P.Spec("vit-toy").hash), "pretrained verify catches edit")
		end
		local pb = expectOk("pretrained bert load", function() return P.Load("bert-toy") end)
		if pb ~= nil then
			local bo = expectOk("pretrained bert fwd", function() return (pb :: ModelParts):forward(mk({1, 4}, {1, 2, 3, 4})) end)
			if bo ~= nil then expect(#bo.logits.shape == 3 and bo.logits.shape[3] == 16, "pretrained bert logits") end
		end
		local pl = expectOk("pretrained lstm load", function() return P.Load("lstmlm-toy") end)
		if pl ~= nil then
			local lo = expectOk("pretrained lstm fwd", function() return (pl :: ModelParts):forward(mk({1, 4}, {1, 2, 3, 4})) end)
			if lo ~= nil then expect(#lo.logits.shape == 3 and lo.logits.shape[3] == 16, "pretrained lstm logits") end
		end
		local pa = expectOk("pretrained convae load", function() return P.Load("convae-toy") end)
		if pa ~= nil then
			local cimg = Tensor.new({1, 1, 8, 8})
			for i = 1, 8 do for j = 1, 8 do cimg:set_({1, 1, i, j}, (i + j) * 0.01) end end
			local ao = expectOk("pretrained convae fwd", function() return (pa :: ModelParts):forward(cimg) end)
			if ao ~= nil then expect(#ao.recon.shape == 4 and ao.recon.shape[3] == 8, "pretrained convae recon") end
		end
		P.Clear()
		-- Trained zoo packs are live place data, not mirror files, so the count can grow.
		local after = P.List()
		local hasAfter: {[string]: boolean} = {}
		for _, n in ipairs(after) do hasAfter[n] = true end
		expect(#after >= 6 and hasAfter["nanogpt-toy"] and hasAfter["convae-toy"], "pretrained list after clear")
	end
	-- data: datasets, split, loader, synthetic, export
	do
		expect(LewaTorch.Data ~= nil, "root exports Data")
		local Data = require(script.Parent.Data.init)
		expect(Data.TensorDataset ~= nil and Data.Subset ~= nil and Data.DataLoader ~= nil and Data.Synthetic ~= nil, "data exports")
		do
			local RNG = require(script.Parent.Random.RNG)
			local a = RNG.new(42)
			local b = RNG.new(42)
			expect(a:uniform() == b:uniform() and a:normal() == b:normal(), "rng deterministic")
			local p = RNG.new(7):randperm(5)
			local seen: {[number]: boolean} = {}
			for _, v in ipairs(p) do seen[v] = true end
			local okp = #p == 5
			for i = 1, 5 do okp = okp and seen[i] == true end
			expect(okp, "randperm")
		end
		local ds = Data.TensorDataset.new(mk({3, 2}, {10, 20, 30, 40, 50, 60}), mk({3}, {1, 2, 3}, I64))
		expect(ds:len() == 3, "dataset len")
		local b31 = expectOk("dataset batch", function() return ds:batchRows({3, 1}) end)
		if b31 ~= nil then
			expectVals(b31.inputs, {50, 60, 10, 20}, TOL, "dataset batch inputs")
			expect(b31.targets ~= nil, "dataset batch targets")
		end
		expect(not pcall(function() return ds:batchRows({4}) end), "dataset row loud")
		local sub = Data.Subset.new(ds, {3, 3, 1})
		expect(sub:len() == 3, "subset len")
		local sb = expectOk("subset batch", function() return sub:batchRows({1, 3}) end)
		if sb ~= nil then expectVals(sb.inputs, {50, 60, 10, 20}, TOL, "subset remap") end
		local blobs = Data.Synthetic.Blobs(10, 2, 2, 0.5, 11)
		local ps = Data.Subset.Split(blobs, {0.7, 0.2, 0.1}, 5)
		expect(#ps == 3 and ps[1]:len() == 7 and ps[2]:len() == 2 and ps[3]:len() == 1, "split sizes")
		do
			local seen: {[number]: number} = {}
			for _, part in ipairs(ps) do
				for _, ix in ipairs((part :: { _indices: { number } })._indices) do seen[ix] = (seen[ix] or 0) + 1 end
			end
			local cover = true
			for i = 1, 10 do cover = cover and seen[i] == 1 end
			expect(cover, "split disjoint cover")
		end
		do
			local b1 = Data.Synthetic.Blobs(8, 3, 2, 0.5, 3)
			local bi = (b1 :: Synthetic)._inputs
			local bt = (b1 :: Synthetic)._targets
			expect(bi.shape[1] == 8 and bi.shape[2] == 3, "blobs inputs shape")
			expect(bt.shape[1] == 8, "blobs targets shape")
			local lo, hi = 99, -99
			for i = 1, 8 do local v = num(bt:get({i})) lo = math.min(lo, v) hi = math.max(hi, v) end
			expect(lo >= 1 and hi <= 2, "blobs labels range")
			local b2 = Data.Synthetic.Blobs(8, 3, 2, 0.5, 3)
			local ci = (b2 :: Synthetic)._inputs
			expect(math.abs(bi:get({1, 1}) - ci:get({1, 1})) < 1e-9 and math.abs(bi:get({8, 3}) - ci:get({8, 3})) < 1e-9, "blobs deterministic")
		end
		do
			local sq = Data.Synthetic.NextToken(4, 6, 5, 9)
			local xi = (sq :: Synthetic)._inputs
			local yt = (sq :: Synthetic)._targets
			expect(xi.shape[2] == 5 and yt.shape[2] == 5, "seq shape")
			local shiftOk = true
			for t = 1, 4 do
				if num(xi:get({2, t + 1})) ~= num(yt:get({2, t})) then shiftOk = false end
			end
			expect(shiftOk, "seq shift")
		end
		do
			local im = Data.Synthetic.QuadImages(6, 8, 12)
			local ii = (im :: Synthetic)._inputs
			local it = (im :: Synthetic)._targets
			expect(#ii.shape == 4 and ii.shape[1] == 6 and ii.shape[3] == 8, "images shape")
			local lo, hi = 99, -99
			for i = 1, 6 do local v = num(it:get({i})) lo = math.min(lo, v) hi = math.max(hi, v) end
			expect(lo >= 1 and hi <= 4, "images labels range")
		end
		do
			local lds = Data.TensorDataset.new(mk({10, 1}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}), nil)
			local l1 = Data.DataLoader.new(lds, 4, {shuffle = false})
			expect(l1:num_batches() == 3, "loader batches tail")
			local l2 = Data.DataLoader.new(lds, 4, {shuffle = false, drop_last = true})
			expect(l2:num_batches() == 2, "loader batches drop")
			local it = l1:batches()
			local first = it()
			expect(first ~= nil and first.inputs:get({1, 1}) == 1 and first.inputs:get({4, 1}) == 4, "loader order")
			local rows = 0
			local it2 = l1:batches()
			while true do local bb = it2() if bb == nil then break end rows += bb.inputs.shape[1] end
			expect(rows == 10, "loader cover")
			local la = Data.DataLoader.new(lds, 4, {shuffle = true, seed = 3})
			local lb = Data.DataLoader.new(lds, 4, {shuffle = true, seed = 3})
			local fa = la:batches()()
			local fb = lb:batches()()
			expect(fa ~= nil and fb ~= nil and fa.inputs:get({1, 1}) == fb.inputs:get({1, 1}), "loader shuffle deterministic")
		end
		do
			local gpt = LewaTorch.Models.Language.NanoGPT.new(16, 8, 1, 2, 8, 0, false)
			local gds = Data.Synthetic.NextToken(8, 16, 8, 21)
			local gl = Data.DataLoader.new(gds, 4, {shuffle = false})
			local gb = gl:batches()()
			expect(gb ~= nil and gb.inputs.shape[1] == 4, "gpt batch")
			if gb ~= nil then
				local gout = expectOk("gpt batch fwd", function() return gpt:forward(gb.inputs, gb.targets) end)
				if gout ~= nil and gout.loss ~= nil then
					local okBw, errBw = pcall(function() (gout.loss :: TensorT):backward() end)
					if not okBw then expect(false, "gpt batch backward", tostring(errBw):sub(1, 120)) end
					expect((gpt :: ModelParts).wte._parameters["weight"].grad ~= nil, "gpt batch grad")
				end
			end
			local cnn = LewaTorch.Models.Vision.SimpleCNN.new(1, 8, 4, 8)
			local cds = Data.Synthetic.QuadImages(8, 8, 22)
			local cl = Data.DataLoader.new(cds, 4, {shuffle = false})
			local cb = cl:batches()()
			if cb ~= nil then
				local co = expectOk("cnn batch fwd", function() return cnn:forward(cb.inputs) end)
				if co ~= nil then expect(#co.shape == 2 and co.shape[1] == 4 and co.shape[2] == 4, "cnn batch logits") end
			end
		end
	end
	-- models round 2: bert, lstm, conv autoencoder
	do
		local Modules = require(script.Parent.Modules.init)
		local Models = require(script.Parent.Models.init)
		expect(Modules.LSTM ~= nil, "modules export lstm")
		expect(Models.Language.Bert ~= nil and Models.Language.LstmLm ~= nil, "language exports")
		expect(Models.Vision.ConvAutoencoder ~= nil, "vision exports convae")
		local function seqVals(n: number, scale: number?): {number}
			local out: {number} = {}
			for i = 1, n do out[i] = i * (scale or 0.1) end
			return out
		end
		local bert = expectOk("bert new", function() return Models.Language.Bert.new(7, 4, 1, 2, 8, 0, false) end)
		if bert ~= nil then
			local idx = mk({2, 4}, {1, 2, 3, 4, 5, 6, 7, 1})
			local tgt = mk({2, 4}, {2, 3, 4, 5, 6, 7, 1, 2}, I64)
			local out = expectOk("bert fwd", function() return bert:forward(idx, tgt) end)
			if out ~= nil then
				expect(#out.logits.shape == 3 and out.logits.shape[3] == 7, "bert logits shape")
				expect(out.loss ~= nil and out.loss.numel == 1, "bert loss scalar")
				local okBw, errBw = pcall(function() (out.loss :: TensorT):backward() end)
				if not okBw then expect(false, "bert backward", tostring(errBw):sub(1, 120)) end
				expect((bert :: ModelParts).wte._parameters["weight"].grad ~= nil, "bert wte grad flows")
				expect((bert :: ModelParts).mlm_head._parameters["weight"] == (bert :: ModelParts).wte._parameters["weight"], "bert tied weights")
			end
			-- bidirectional proof: future perturbation MUST reach position 1
			local xa = mk({1, 3, 8}, seqVals(24))
			local xb = mk({1, 3, 8}, seqVals(24))
			xb:set_({1, 3, 1}, 999)
			local oa = expectOk("bert fwd a", function()
				local e = (bert :: ModelParts).block1:forward(xa)
				return e
			end)
			local ob = expectOk("bert fwd b", function() return (bert :: ModelParts).block1:forward(xb) end)
			if oa ~= nil and ob ~= nil then
				local felt = false
				for e = 1, 8 do
					if math.abs(oa:get({1, 1, e}) - ob:get({1, 1, e})) > 1e-6 then felt = true end
				end
				expect(felt, "bert position1 sees future")
			end
		end
		local lstm = expectOk("lstm new", function() return Modules.LSTM.new(4, 6, true) end)
		if lstm ~= nil then
			local x = mk({2, 3, 4}, seqVals(24, 0.05))
			local r = expectOk("lstm fwd", function() return lstm:forward(x) end)
			if r ~= nil then
				expect(#r.output.shape == 3 and r.output.shape[1] == 2 and r.output.shape[2] == 3 and r.output.shape[3] == 6, "lstm output shape")
				expect(r.h.shape[1] == 2 and r.h.shape[2] == 6 and r.c.shape[1] == 2, "lstm state shapes")
				local lastOk = true
				for b = 1, 2 do for h = 1, 6 do
					if math.abs(r.output:get({b, 3, h}) - r.h:get({b, h})) > 1e-5 then lastOk = false end
				end end
				expect(lastOk, "lstm last output equals h")
				local r2 = lstm:forward(x)
				local det = true
				for b = 1, 2 do for h = 1, 6 do
					if math.abs(r.h:get({b, h}) - r2.h:get({b, h})) > 1e-9 then det = false end
				end end
				expect(det, "lstm deterministic")
				local okBw, errBw = pcall(function() r.output:sum():backward() end)
				if not okBw then expect(false, "lstm backward", tostring(errBw):sub(1, 120)) end
				expect((lstm :: ModelParts).w_ih._parameters["weight"].grad ~= nil, "lstm w_ih grad flows")
				expect((lstm :: ModelParts).w_hh._parameters["weight"].grad ~= nil, "lstm w_hh grad flows")
			end
		end
		local llm = expectOk("lstmlm new", function() return Models.Language.LstmLm.new(7, 8, 8, 1, 0) end)
		if llm ~= nil then
			local idx = mk({2, 4}, {1, 2, 3, 4, 5, 6, 7, 1})
			local tgt = mk({2, 4}, {2, 3, 4, 5, 6, 7, 1, 2}, I64)
			local out = expectOk("lstmlm fwd", function() return llm:forward(idx, tgt) end)
			if out ~= nil then
				expect(#out.logits.shape == 3 and out.logits.shape[3] == 7, "lstmlm logits shape")
				expect(out.loss ~= nil and out.loss.numel == 1, "lstmlm loss scalar")
				local okBw, errBw = pcall(function() (out.loss :: TensorT):backward() end)
				if not okBw then expect(false, "lstmlm backward", tostring(errBw):sub(1, 120)) end
				expect((llm :: ModelParts).wte._parameters["weight"].grad ~= nil, "lstmlm wte grad flows")
				expect((llm :: ModelParts).lm_head._parameters["weight"] == (llm :: ModelParts).wte._parameters["weight"], "lstmlm tied weights")
			end
		end
		expectOk("lstmlm untied new", function() return Models.Language.LstmLm.new(7, 8, 6, 1, 0) end)
		local cae = expectOk("convae new", function() return Models.Vision.ConvAutoencoder.new(1, 8) end)
		if cae ~= nil then
			local ci = mk({2, 1, 8, 8}, seqVals(128, 0.01))
			local co = expectOk("convae fwd", function() return cae:forward(ci) end)
			if co ~= nil then
				expect(#co.recon.shape == 4 and co.recon.shape[1] == 2 and co.recon.shape[3] == 8, "convae recon shape")
				expect(co.loss.numel == 1, "convae loss scalar")
				local lok, ltab = pcall(function() return (co.loss :: TensorT):to_table() end)
				expect(lok and ltab[1] == ltab[1] and math.abs(ltab[1]) < 1e30, "convae loss finite")
				-- conv_transpose2d backward is deferred upstream like conv2d
				-- (Ops.Convolution differentiable=false): pin forward + loss only.
			end
		end
		-- regression: reshape of strided views follows logical order.
		-- (Corners coincide under both mappings, so interiors are checked.)
		expectVals(mk({2, 3}, {1, 2, 3, 4, 5, 6}):transpose(1, 2):reshape({6}), {1, 4, 2, 5, 3, 6}, TOL, "reshape transposed flat")
		expectVals(mk({2, 3}, {1, 2, 3, 4, 5, 6}):transpose(1, 2):reshape({2, 3}), {1, 4, 2, 5, 3, 6}, TOL, "reshape transposed 2d")
		expectVals(mk({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}):transpose(1, 3):reshape({8}), {1, 5, 3, 7, 2, 6, 4, 8}, TOL, "reshape transposed 3d")
		do
			local rx = mk({2, 3}, {1, 2, 3, 4, 5, 6}); rx:requires_grad_(true)
			rx:transpose(1, 2):reshape({6}):sum():backward()
			expectVals(rx.grad, {1, 1, 1, 1, 1, 1}, TOL, "reshape transposed backward")
		end
	end
	-- scalar reads return Lua numbers even for wide ints (exactness-gated).
	do
		local I64T = Enums.DType.Int64
		local U64T = Enums.DType.UInt64
		local I128T = Enums.DType.Int128
		local function mkI(dtype: DTypeT, v: number): TensorT
			local t = Tensor.new({1}, {dtype = dtype})
			t:set_({1}, v)
			return t
		end
		expect(mkI(I64T, 7):get({1}) == 7, "i64 get number")
		expect(mkI(I64T, -5):get({1}) == -5, "i64 get negative")
		expect(mkI(U64T, 123456789):get({1}) == 123456789, "u64 get number")
		expect(mkI(I128T, -42):get({1}) == -42, "i128 get negative")
		expect(mkI(Enums.DType.Int8, -5):get({1}) == -5, "i8 get number")
		expect(mkI(I64T, 9):item() == 9, "i64 item number")
		local tt = Tensor.new({2}, {dtype = I64T})
		tt:set_({1}, 3) tt:set_({2}, -4)
		local tgot = tt:to_table()
		expect(#tgot == 2 and tgot[1] == 3 and tgot[2] == -4, "i64 to_table numbers")
		local Access = require(script.Parent.Core.Storage.Access)
		local function plant(dtype: DTypeT, words: WordTable): TensorT
			local t = Tensor.new({1}, {dtype = dtype})
			Access.Write(t._storageHandle.storage, dtype, t.offset, words)
			return t
		end
		local function loud(t: TensorT): boolean
			local ok, err = pcall(function() return t:get({1}) end)
			return not ok and string.find(tostring(err), "exceeds exactly", 1, true) ~= nil
		end
		expect(plant(I64T, {lo = 0, hi = 0x200000}):get({1}) == 9007199254740992, "2^53 exact")
		expect(loud(plant(I64T, {lo = 1, hi = 0x200000})), "2^53+1 loud")
		expect(plant(I64T, {lo = 0, hi = 0xFFE00000}):get({1}) == -9007199254740992, "-2^53 exact")
		expect(loud(plant(U64T, {lo = 0xFFFFFFFF, hi = 0xFFFFFFFF})), "u64max loud")
		expect(loud(plant(I128T, {w0 = 0, w1 = 0, w2 = 1, w3 = 0})), "i128 high loud")
		-- Task 174hb: every wide dtype refuses an out-of-range scalar read, and ReadFlat folds in-range values.
		local U128T = Enums.DType.UInt128
		local function loudFlat(dtype: DTypeT, words: WordTable, label: string): boolean
			local tr = plant(dtype, words)
			local okf, errf = pcall(function() return Access.ReadFlat(tr._storageHandle.storage, dtype, tr.offset, 1) end)
			return not okf and string.find(tostring(errf), label .. " scalar read exceeds", 1, true) ~= nil
		end
		expect(loud(plant(U64T, {lo = 2, hi = 0x200000})), "u64 2^53+2 loud")
		expect(loudFlat(U64T, {lo = 2, hi = 0x200000}, "UInt64"), "ReadFlat u64 2^53+2 loud")
		expect(loud(plant(U128T, {w0 = 0, w1 = 0, w2 = 1, w3 = 0})), "u128 high loud")
		expect(loudFlat(I128T, {w0 = 0, w1 = 0, w2 = 1, w3 = 0}, "Int128"), "ReadFlat i128 high loud")
		expect(loudFlat(U128T, {w0 = 0, w1 = 0, w2 = 1, w3 = 0}, "UInt128"), "ReadFlat u128 high loud")
		local negIdx = mkIndex({3}, {-1, 2, -3})
		local rfNeg = Access.ReadFlat(negIdx._storageHandle.storage, negIdx.dtype, negIdx.offset, 3)
		expect(rfNeg[1] == -1 and rfNeg[2] == 2 and rfNeg[3] == -3, "ReadFlat keeps small negative Int64 indices (task 174hb)")
		local posIdx = mkIndex({3}, {4, -2, 7})
		local rfPos = Access.ReadFlat(posIdx._storageHandle.storage, posIdx.dtype, posIdx.offset, 3)
		local rfMatch = true
		for i = 1, 3 do
			if rfPos[i] ~= posIdx:get({i}) then rfMatch = false end
		end
		expect(rfMatch, "ReadFlat negative/positive Int64 values match Tensor:get (task 174hb)")
	end
	-- Task 174ha: integer value coverage and named refusals for fractional/negative pow and frac.
	do
		local D = Enums.DType
		local names = {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Int128", "UInt128"}
		local function smallInt(dt: DTypeT, v: number): TensorT
			local t = Tensor.new({1}, {dtype = dt})
			t:set_({1}, v)
			return t
		end
		for _, name in ipairs(names) do
			local dt = (D :: Types.RuntimeValue)[name]
			local function exact(): boolean
				local a, b = smallInt(dt, 5), smallInt(dt, 3)
				local p = Tensor.new({2}, {dtype = dt}); p:set_({1}, 5); p:set_({2}, 3)
				return a:add(b):item() == 8 and a:sub(b):item() == 2 and a:mul(b):item() == 15
					and p:sum():item() == 8 and p:max():item() == 5 and p:min():item() == 3 and p:prod():item() == 15
			end
			local okE, goodE = pcall(exact)
			expect(okE and goodE == true, "integer " .. name .. " add/sub/mul/sum/max/min/prod exact (task 174ha)", tostring(goodE))
			local okPow, errPow = pcall(function() return smallInt(dt, 2):pow(-1) end)
			expect(not okPow and string.find(tostring(errPow), "pow: integer dtype", 1, true) ~= nil
				and string.find(tostring(errPow), "non-negative integer exponent", 1, true) ~= nil,
				"integer " .. name .. " negative pow refuses (task 174ha)", tostring(errPow):sub(1, 70))
			local okFrac, errFrac = pcall(function() return smallInt(dt, 7):frac() end)
			expect(not okFrac and string.find(tostring(errFrac), "frac: dtype", 1, true) ~= nil
				and string.find(tostring(errFrac), "not floating point", 1, true) ~= nil,
				"integer " .. name .. " frac refuses (task 174ha)", tostring(errFrac):sub(1, 70))
			local okPosPow, errPosPow = pcall(function() return smallInt(dt, 2):pow(3):item() == 8 end)
			expect(okPosPow and errPosPow == true, "integer " .. name .. " positive pow stays exact (task 174ha)", tostring(errPosPow))
			local okHalf, errHalf = pcall(function() return smallInt(dt, 4):pow(0.5) end)
			expect(not okHalf and string.find(tostring(errHalf), "non-negative integer exponent", 1, true) ~= nil,
				"integer " .. name .. " fractional pow refuses (task 174ha)", tostring(errHalf):sub(1, 70))
			local refusals = {
				{"mean", function() return smallInt(dt, 4):mean() end},
				{"div", function() return smallInt(dt, 4):div(smallInt(dt, 2)) end},
				{"exp", function() return smallInt(dt, 1):exp() end},
				{"sqrt", function() return smallInt(dt, 4):sqrt() end},
				{"sin", function() return smallInt(dt, 1):sin() end},
				{"cos", function() return smallInt(dt, 1):cos() end},
				{"tan", function() return smallInt(dt, 1):tan() end},
				{"log", function() return smallInt(dt, 1):log() end},
				{"log2", function() return smallInt(dt, 1):log2() end},
				{"log10", function() return smallInt(dt, 1):log10() end},
				{"log1p", function() return smallInt(dt, 1):log1p() end},
				{"reciprocal", function() return smallInt(dt, 1):reciprocal() end},
			}
			for _, r in ipairs(refusals) do
				local okR, errR = pcall(r[2])
				expect(not okR and string.find(tostring(errR), r[1] .. ": dtype", 1, true) ~= nil
					and string.find(tostring(errR), "not floating point", 1, true) ~= nil,
					"integer " .. name .. " " .. r[1] .. " refuses (task 174ha)", tostring(errR):sub(1, 70))
			end
		end
		expect(smallInt(D.Int64, 2):pow(3):item() == 8, "integer positive pow stays exact (task 174ha)")
		local okHalf, errHalf = pcall(function() return smallInt(D.Int64, 4):pow(0.5) end)
		expect(not okHalf and string.find(tostring(errHalf), "non-negative integer exponent", 1, true) ~= nil,
			"integer fractional pow refuses (task 174ha)", tostring(errHalf):sub(1, 80))
		local floatFrac = mk({2}, {1.25, -1.25}):frac()
		expectVals(floatFrac, {0.25, -0.25}, TOL, "float frac control unchanged (task 174ha)")
		local floatNegPow = mk({1}, {2}):pow(-1)
		expectVals(floatNegPow, {0.5}, TOL, "float negative pow control unchanged (task 174ha)")
	end
	do
		-- Task 143: max(dim,keepdim) backward BROADCASTS the incoming grad to every
		-- element of the reduced slice instead of scattering it to the argmax position
		-- (a true argmax scatter would give [0,10,0, 0,0,20]). This pins the current
		-- behaviour so that changing it has to be deliberate.
		local xm = mk({ 2, 3 }, { 1, 5, 3, 4, 2, 6 })
		xm.requires_grad = true
		local wm = mk({ 2, 1 }, { 10, 20 })
		local mx = xm:max(2, true)
		local lm = mx:mul(wm):sum()
		lm:backward()
		if xm.grad == nil then
			expect(false, "max dim backward grad", "nil")
		else
			expectVals(xm.grad, { 0, 10, 0, 0, 0, 20 }, 1e-6, "max dim backward argmax scatter (task 144)")
		end
	end
	do
		do
		-- Task 227: the task-200 span fast paths must stay equivalent to the loops they
		-- replaced. The FAST PATH REQUIRES Float32 index (scatter_add/index_add) or
		-- Float32 values (bincount) and contiguous inputs -- an Int64 index silently
		-- takes the loop, which is how a first version of these pins passed without
		-- exercising the thing it was supposed to guard. So each case also asserts the
		-- _G.__lewaTorch*Fast hit counter moved (or did not, for the loop cases).
		local I64 = Enums.DType.Int64
		local z3 = function() return mk({ 2, 3 }, { 0, 0, 0, 0, 0, 0 }) end
		local sIdx = mk({ 2, 3 }, { 1, 2, 1, 3, 1, 2 })
		local sSrc = mk({ 2, 3 }, { 1, 1, 1, 1, 1, 1 })
		local sa1 = ab("scatter_add dim2", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", true, function()
			return z3():scatter_add(2, sIdx, sSrc)
		end)
		if sa1 ~= nil then expectVals(sa1, { 2, 1, 0, 1, 1, 1 }, TOL, "scatter_add dim2 exact") end
		local sa2 = ab("scatter_add dim1 partial index", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", true, function()
			return mk({ 2, 2 }, { 0, 0, 0, 0 }):scatter_add(1, mk({ 2, 1 }, { 2, 1 }), mk({ 2, 1 }, { 5, 7 }))
		end)
		if sa2 ~= nil then expectVals(sa2, { 7, 0, 5, 0 }, TOL, "scatter_add dim1 partial exact") end
		local sa2c = ab("scatter_add dim2 partial inner", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", true, function()
			return mk({ 1, 2, 2 }, { 0, 0, 0, 0 }):scatter_add(2, mk({ 1, 2, 1 }, { 2, 1 }), mk({ 1, 2, 1 }, { 5, 7 }))
		end)
		if sa2c ~= nil then expectVals(sa2c, { 7, 0, 5, 0 }, TOL, "scatter_add dim2 partial inner exact") end
		local badShapeOk = pcall(function()
			return mk({ 1, 2, 2 }, { 0, 0, 0, 0 }):scatter_add(2, mk({ 1, 2, 1 }, { 1, 1 }), mk({ 1, 2, 2 }, { 1, 1, 1, 1 }))
		end)
		expect(not badShapeOk, "scatter_add src shape mismatch raises")
		local sa2b = ab("scatter_add dim1 full index", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", true, function()
			return mk({ 2, 2 }, { 0, 0, 0, 0 }):scatter_add(1, mk({ 2, 2 }, { 2, 1, 1, 2 }), mk({ 2, 2 }, { 5, 7, 1, 1 }))
		end)
		if sa2b ~= nil then expectVals(sa2b, { 1, 7, 5, 1 }, TOL, "scatter_add dim1 full exact") end
		local sa3 = ab("scatter_add 3d inner", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", true, function()
			return mk({ 2, 2, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
				:scatter_add(2, mk({ 2, 2, 2 }, { 2, 1, 2, 1, 2, 1, 2, 1 }),
					mk({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }))
		end)
		if sa3 ~= nil then expectVals(sa3, { 0, 6, 4, 0, 0, 14, 12, 0 }, TOL, "scatter_add 3d exact") end
		local sa4 = ab("scatter_add int64 index loops", "__lewaTorchScatterAddSlow", "__lewaTorchScatterAddFast", false, function()
			return z3():scatter_add(2, mk({ 2, 3 }, { 1, 2, 1, 3, 1, 2 }, I64), sSrc)
		end)
		if sa4 ~= nil then expectVals(sa4, { 2, 1, 0, 1, 1, 1 }, TOL, "scatter_add int64 exact") end
		local ia1 = ab("index_add dim2", "__lewaTorchIndexAddSlow", "__lewaTorchIndexAddFast", true, function()
			return z3():index_add(2, mk({ 2 }, { 1, 3 }), mk({ 2, 2 }, { 1, 2, 3, 4 }))
		end)
		if ia1 ~= nil then expectVals(ia1, { 1, 0, 2, 3, 0, 4 }, TOL, "index_add dim2 exact") end
		local ia2 = ab("index_add 3d", "__lewaTorchIndexAddSlow", "__lewaTorchIndexAddFast", true, function()
			return mk({ 2, 2, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
				:index_add(2, mk({ 2 }, { 1, 2 }), mk({ 2, 2, 2 }, { 1, 2, 3, 4, 5, 6, 7, 8 }))
		end)
		if ia2 ~= nil then expectVals(ia2, { 1, 2, 3, 4, 5, 6, 7, 8 }, TOL, "index_add 3d exact") end
		local bc = ab("bincount", "__lewaTorchBincountSlow", "__lewaTorchBincountFast", true, function()
			return mk({ 5 }, { 0, 1, 1, 3, 3 }):bincount(5)
		end)
		if bc ~= nil then expectVals(bc, { 1, 2, 0, 2, 0 }, TOL, "bincount exact") end
		local ri1 = ab("repeat_interleave int", "__lewaTorchRepeatInterleaveSlow", "__lewaTorchRepeatInterleaveFast", true, function()
			return mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }):repeat_interleave(2, 2)
		end)
		if ri1 ~= nil then expectVals(ri1, { 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6 }, TOL, "repeat_interleave int exact") end
		local ri2 = ab("repeat_interleave tensor", "__lewaTorchRepeatInterleaveSlow", "__lewaTorchRepeatInterleaveFast", true, function()
			return mk({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }):repeat_interleave(mk({ 3 }, { 1, 2, 1 }, I64), 2)
		end)
		if ri2 ~= nil then expectVals(ri2, { 1, 2, 2, 3, 4, 5, 5, 6 }, TOL, "repeat_interleave tensor exact") end
		-- a strided view must take the loop and still match a hand-written reference
		local stv = mk({ 2, 3 }, { 0, 0, 0, 0, 0, 0 }):t()
		local stIdx = mk({ 3, 2 }, { 1, 2, 1, 2, 1, 2 })
		local stSrc = mk({ 3, 2 }, { 1, 1, 1, 1, 1, 1 })
		local hBefore = hits("__lewaTorchScatterAddFast")
		local okStr, strOut = pcall(function() return stv:scatter_add(2, stIdx, stSrc) end)
		local hAfter = hits("__lewaTorchScatterAddFast")
		if not okStr then
			expect(false, "scatter_add strided view", tostring(strOut))
		else
			local ref = mk({ 3, 2 }, { 0, 0, 0, 0, 0, 0 })
			for i = 1, 3 do
				for j = 1, 2 do
					local target = stIdx:get({ i, j })
					ref:set_({ i, target }, ref:get({ i, target }) + 1)
				end
			end
			expect(hAfter == hBefore, "scatter_add strided takes the loop", tostring(hBefore) .. "->" .. tostring(hAfter))
			expectVals(strOut, { 1, 1, 1, 1, 1, 1 }, TOL, "scatter_add strided exact")
			expect(strOut:sub(ref):abs():max():item() == 0, "scatter_add strided matches reference")
		end
	end
	do
		-- Task 301/302: extracted pin group, called with the shared kit.
		local beforeGroup = passed
		require(script.Parent.VerificationRegistry)(VERIFY_KIT)
		groupCounts.Registry = passed - beforeGroup
	end
	-- Task 217: `differentiable = true` in Operation.Register is a CLAIM, not
		-- evidence. Pooling (165) and prod (214) both claimed it while returning a
		-- detached tensor, so no gradients flowed and nothing failed. This sweep
		-- feeds a tiny grad-tracking input to each op and asserts the output is on
		-- the graph and that backward populates a grad. Ops known NOT to be
		-- differentiable must either raise or be registered false -- never silently
		-- detach.
		local Fn = Functional
		local function fresh(shape: {number}, vals: {number}, dtype: DTypeT?)
			local t = mk(shape, vals, dtype)
			t.requires_grad = true
			return t
		end
		local function wired(label: string, fn: () -> TensorT)
			local okCall, out = pcall(fn)
			if not okCall then
				expect(false, "differentiable sweep: " .. label, tostring(out))
				return
			end
			local ot = out :: GraphTensor?
			if ot == nil or (ot.requires_grad ~= true and ot._op == nil) then
				expect(false, "differentiable sweep: " .. label, "output is detached (no graph)")
				return
			end
			local okBack, err = pcall(function()
				ot:sum():backward()
			end)
			expect(okBack, "differentiable sweep: " .. label .. " backward", tostring(err))
		end
		wired("add", function()
			local x = fresh({ 2, 2 }, { 1, 2, 3, 4 })
			return x:add(mk({ 2, 2 }, { 1, 1, 1, 1 }))
		end)
		wired("mul", function()
			local x = fresh({ 2, 2 }, { 1, 2, 3, 4 })
			return x:mul(mk({ 2, 2 }, { 2, 2, 2, 2 }))
		end)
		wired("matmul", function()
			local x = fresh({ 2, 2 }, { 1, 2, 3, 4 })
			return x:matmul(mk({ 2, 2 }, { 1, 0, 0, 1 }))
		end)
		wired("sum", function()
			return fresh({ 2, 2 }, { 1, 2, 3, 4 }):sum()
		end)
		wired("mean", function()
			return fresh({ 2, 2 }, { 1, 2, 3, 4 }):mean()
		end)
		wired("max(dim)", function()
			return fresh({ 2, 2 }, { 1, 5, 3, 4 }):max(2, true)
		end)
		wired("prod(dim)", function()
			return fresh({ 2, 2 }, { 2, 3, 4, 5 }):prod(1)
		end)
		wired("exp", function()
			return fresh({ 2, 2 }, { 1, 0, 0, 1 }):exp()
		end)
		wired("relu", function()
			return Fn.relu(fresh({ 2, 2 }, { -1, 2, -3, 4 }))
		end)
		wired("softmax", function()
			return Fn.softmax(fresh({ 2, 2 }, { 1, 2, 3, 4 }), 2)
		end)
		wired("log_softmax", function()
			return Fn.log_softmax(fresh({ 2, 2 }, { 1, 2, 3, 4 }), 2)
		end)
		wired("conv2d", function()
			return Fn.conv2d(fresh({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), mk({ 1, 1, 1, 1 }, { 1 }), nil, 1, 0)
		end)
		wired("conv3d", function()
			return Fn.conv3d(fresh({ 1, 1, 2, 2, 2 }, { 1, 1, 1, 1, 1, 1, 1, 1 }), mk({ 1, 1, 1, 1, 1 }, { 1 }), nil, 1, 0)
		end)
		wired("max_pool2d", function()
			return Fn.max_pool2d(fresh({ 1, 1, 2, 2 }, { 1, 3, 2, 4 }), 2, 2, 0)
		end)
		wired("avg_pool2d", function()
			return Fn.avg_pool2d(fresh({ 1, 1, 2, 2 }, { 1, 3, 2, 4 }), 2, 2, 0)
		end)
		wired("conv_transpose2d", function()
			return Fn.conv_transpose2d(fresh({ 1, 1, 2, 2 }, { 1, 2, 3, 4 }), mk({ 1, 1, 2, 2 }, { 0.5, -1, 2, 0.25 }), nil, 1, 0)
		end)
		wired("conv_transpose3d", function()
			return Fn.conv_transpose3d(fresh({ 1, 1, 2, 2, 2 }, { 1, 1, 1, 1, 1, 1, 1, 1 }), mk({ 1, 1, 1, 1, 1 }, { 1 }), nil, 1, 0)
		end)
		-- Task 223: constant pad is built from differentiable cat/narrow ops;
		-- non-constant modes still refuse a grad-tracking input.
		wired("pad", function()
			return Fn.pad(fresh({ 1, 1, 2, 2 }, { 1, 1, 1, 1 }), { 1, 1, 1, 1 })
		end)
		-- registry claims must match reality
		do
			local Reg = require(script.Parent.Execution.Registry)
			local all = Reg.All()
			expect(all["conv3d"] ~= nil and all["conv3d"].differentiable == true, "registry: conv3d claims differentiable")
			expect(all["pad"] ~= nil and all["pad"].differentiable == true, "registry: pad claims differentiable (constant mode, task 223)")
			expect(all["conv_transpose2d"] ~= nil and all["conv_transpose2d"].differentiable == true, "registry: conv_transpose2d claims differentiable (task 220)")
			expect(all["conv_transpose3d"] ~= nil and all["conv_transpose3d"].differentiable == true, "registry: conv_transpose3d claims differentiable (task 220)")
		end
	end    -- task 236: ScatterInplace had no pin at all. It has no fast path of its own
	-- (it delegates to Route with autograd disabled), so this pins its contract:
	-- correct writes, returns self, refuses a grad-tracking target, rejects a
	-- mismatched src, and accepts a scalar src.
	do
		local st = Tensor.new({ 2, 4 })
		st:zero_()
		local sidx = Tensor.new({ 2, 2 })
		sidx:set_({ 1, 1 }, 1) sidx:set_({ 1, 2 }, 3)
		sidx:set_({ 2, 1 }, 1) sidx:set_({ 2, 2 }, 3)
		local ssrc = Tensor.new({ 2, 2 })
		ssrc:set_({ 1, 1 }, 7) ssrc:set_({ 1, 2 }, 5)
		ssrc:set_({ 2, 1 }, 2) ssrc:set_({ 2, 2 }, 4)
		local ret = st:scatter_(2, sidx, ssrc)
		expect(ret == st, "scatter_: returns self")
		expect(st:get({ 1, 1 }) == 7 and st:get({ 1, 2 }) == 0 and st:get({ 1, 3 }) == 5 and st:get({ 1, 4 }) == 0,
			"scatter_: dim=2 row 1 values")
		expect(st:get({ 2, 1 }) == 2 and st:get({ 2, 2 }) == 0 and st:get({ 2, 3 }) == 4 and st:get({ 2, 4 }) == 0,
			"scatter_: dim=2 row 2 values")
		local okBad = pcall(function()
			st:scatter_(2, sidx, Tensor.new({ 2, 3 }))
		end)
		expect(not okBad, "scatter_: mismatched src raises")
		local tracked = Tensor.new({ 2, 4 })
		tracked:zero_()
		tracked.requires_grad = true
		local okG = pcall(function()
			tracked:scatter_(2, sidx, ssrc)
		end)
		expect(not okG, "scatter_: refuses a requires_grad target")
		local st2 = Tensor.new({ 2, 4 })
		st2:zero_()
		st2:scatter_(2, sidx, 9)
		expect(st2:get({ 1, 1 }) == 9 and st2:get({ 2, 3 }) == 9 and st2:get({ 1, 2 }) == 0,
			"scatter_: scalar src fills the indexed positions only")
		-- 244: shape, not just numel. {1,4} has the same numel as a {2,2} index but the
		-- wrong shape; before this check it was silently accepted and read as if flat.
		local numelSame = Tensor.new({ 1, 4 })
		numelSame:fill_(1)
		local st3 = Tensor.new({ 2, 4 })
		st3:zero_()
		local okNumel = pcall(function()
			st3:scatter_(2, sidx, numelSame)
		end)
		expect(not okNumel, "scatter_: same-numel wrong-shaped src raises")
		local exact = Tensor.new({ 2, 2 })
		exact:fill_(5)
		local st4 = Tensor.new({ 2, 4 })
		st4:zero_()
		local okExact = pcall(function()
			st4:scatter_(2, sidx, exact)
		end)
		expect(okExact, "scatter_: correctly-shaped src is accepted")
		expect(st4:get({ 1, 1 }) == 5 and st4:get({ 1, 2 }) == 0, "scatter_: accepted src writes the indexed positions")
	end
	-- Diagnostics.Timing contract (task 247). This pins the HARNESS, not the ops: a
	-- future edit to the tolerance logic could otherwise make it agree with anything,
	-- and every ratio derived from it would become unfalsifiable. Any change here that
	-- makes these fail is a change that weakened the measuring device.
	do
		local Timing = require(script.Parent.Diagnostics.Timing)
		local ta = Tensor.new({ 64, 64 })
		local tb = Tensor.new({ 64, 64 })
		for i = 1, 64 do
			for j = 1, 64 do
				ta:set_({ i, j }, 0.01 * i + 0.001 * j)
				tb:set_({ i, j }, 0.02 * j - 0.001 * i)
			end
		end
		local function one()
			return ta:matmul(tb)
		end
		local function two()
			ta:matmul(tb)
			ta:matmul(tb)
			ta:matmul(tb)
			return ta:matmul(tb)
		end
		local aa = Timing.compare("pin-AA", one, one, { pairs = 3 })
		expect(#aa.rawA == 3 and #aa.rawB == 3, "Timing: rawA/rawB carry one entry per pair")
		expect(aa.pairs == 3, "Timing: pairs echoes the request")
		expect(aa.tolerance == 0.15, "Timing: the documented 15% band is the default")
		expect(aa.warmup == true, "Timing: warmup defaults on")
		expect(aa.ratioFirstOrder ~= nil and aa.ratioSecondOrder ~= nil, "Timing: both ordering ratios are reported")
		local aaOff = Timing.compare("pin-AA-off", one, one, { pairs = 3, warmup = false })
		expect(aaOff.warmup == false, "Timing: warmup can be disabled explicitly")
		-- Deterministic pins (task 252): the verdict is computed from sample arrays,
		-- never the clock, so a loaded host cannot turn a correctness run red.
		local jSlow = Timing.judge({ 1, 1, 1 }, { 4, 4, 4 }, { 1, 1 }, { 4, 4 })
		expect(jSlow.verdict == "B slower", "Timing.judge: a genuine 4x workload is called slower")
		expect(jSlow.ratio ~= nil and math.abs(jSlow.ratio - 4) < 0.01, "Timing.judge: a genuine 4x workload reports a ~4x ratio")
		local jSame = Timing.judge({ 1, 1 }, { 1, 1 }, { 1, 1 }, { 1, 1 })
		expect(jSame.verdict == "within noise" and jSame.ratio == nil, "Timing.judge: equal samples report no ratio")
		local jDisagree = Timing.judge({ 1 }, { 4 }, { 4 }, { 1 })
		expect(jDisagree.verdict == "within noise" and jDisagree.ratio == nil, "Timing.judge: orderings that disagree report no ratio")
		local jWide = Timing.judge({ 1, 1 }, { 1.2, 1.2 }, { 1, 1 }, { 1.2, 1.2 }, 0.5)
		expect(jWide.verdict == "within noise", "Timing.judge: the tolerance band is honoured")
	end
	-- Fast-path pins (tasks 272/273/275). These exist because the fast paths are
	-- invisible to an output-only check: a wrong gate simply takes the loop and the
	-- answer stays correct. Assert the hit counter as well as the value.
	do
		-- Task 301/302: extracted pin group, called with the shared kit.
		local beforeGroup = passed
		require(script.Parent.VerificationFastPaths)(VERIFY_KIT)
		groupCounts.FastPaths = passed - beforeGroup
	end
		-- 281: bincount's minlength is the FIRST positional; a second positional must raise on both paths.
		local bcv = Tensor.new({ 5 })
		local bcvals = { 0, 1, 1, 3, 3 }
		for i = 1, 5 do bcv:set_({ i }, bcvals[i]) end
		local bc8 = ab("bincount minlength", "__lewaTorchBincountSlow", "__lewaTorchBincountFast", true, function()
			return bcv:bincount(8)
		end)
		if bc8 ~= nil then
			expect(bc8.shape[1] == 8, "bincount: minlength is the first positional and sets the length")
			expect(bc8:get({ 1 }) == 1 and bc8:get({ 2 }) == 2 and bc8:get({ 4 }) == 2, "bincount: counts")
		end
		local okExtraFast = pcall(function() return bcv:bincount(8, 3) end)
		expect(not okExtraFast, "bincount: a second positional argument raises (not silently ignored)")
		rawset(_G, "__lewaTorchBincountSlow", true)
		local okExtraSlow = pcall(function() return bcv:bincount(8, 3) end)
		rawset(_G, "__lewaTorchBincountSlow", nil)
		expect(not okExtraSlow, "bincount: a second positional argument raises on the slow path too")
		-- 282: the slow ignore_index path reads a contiguous f32 target once through its
		-- storage spans (counted), and falls back to element-wise reads for other dtypes.
		local CEL = require(script.Parent.NN.Losses)
		local nBig = Tensor.new({ 6, 7 })
		for i = 1, 6 do for j = 1, 7 do nBig:set_({ i, j }, ((i * 7 + j) % 11) * 0.1 - 0.4) end end
		local nCE = nBig:narrow(2, 1, 3)
		local nTgt = Tensor.new({ 6 })
		local nI64 = Tensor.new({ 6 }, { dtype = I64 })
		for i = 1, 6 do
			local v = (i % 3) + 1
			nTgt:set_({ i }, v)
			nI64:set_({ i }, v)
		end
		rawset(_G, "__lewaTorchCEFlatRead", 0)
		local ceF = CEL.cross_entropy(nCE, nTgt, { ignore_index = 2 })
		expect((rawget(_G, "__lewaTorchCEFlatRead") or 0) > 0, "cross_entropy: f32 target uses the span read")
		-- Task 295: the reason must never go stale on a call that does not reach the span read.
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "ok",
			"cross_entropy: ignore_index fallback reports ok (task 295) got=" .. tostring(rawget(_G, "__lewaTorchCEFlatLast")))
		rawset(_G, "__lewaTorchCEFlatLast", "POISON")
		local cePlain295 = CEL.cross_entropy(nCE, nTgt)
		expect(cePlain295 ~= nil, "cross_entropy: plain call returns a loss (task 295)")
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "not-called",
			"cross_entropy: plain call reports not-called (task 295) got=" .. tostring(rawget(_G, "__lewaTorchCEFlatLast")))
		-- Task 296: `strided` fires only when the logits force the fallback AND the target is strided.
		local sVals296 = {}
		for i = 1, 24 do sVals296[i] = (i % 7) * 0.1 - 0.3 end
		local sLogits296 = mk({2, 4, 3}, sVals296):permute({1, 3, 2})
		local sTgt296 = mk({3, 2}, {1, 4, 2, 3, 1, 2}, Enums.DType.Int64):t()
		local sLoss296 = CEL.cross_entropy(sLogits296, sTgt296, { ignore_index = 99 })
		expect(sLoss296 ~= nil, "cross_entropy: strided logits+target returns a loss (task 296)")
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "strided",
			"cross_entropy: strided target reports strided (task 296) got=" .. tostring(rawget(_G, "__lewaTorchCEFlatLast")))                local ceMid = rawget(_G, "__lewaTorchCEFlatRead")
		local ceI = CEL.cross_entropy(nCE, nI64, { ignore_index = 2 })
		-- task 283: Int64 is the dtype callers actually pass and now uses the buffered span
		-- read, so the counter must move for it (this pin used to assert the opposite).
		expect(rawget(_G, "__lewaTorchCEFlatRead") == ceMid + 1, "cross_entropy: Int64 target uses the buffered read (task 283)")
		expect(ceF:sub(ceI):abs():max():item() == 0, "cross_entropy: buffered target read is bit-identical")
		-- Task 174: `reduction` used to be accepted and ignored, so "sum" returned the mean and a train loop
		-- scaled its loss wrongly without an error. These pins are the reason that cannot come back.
		local rTgt = Tensor.new({ 6 }, { dtype = I64 })
		for i = 1, 6 do rTgt:set_({ i }, (i % 3) + 1) end
		local rMean = CEL.cross_entropy(nCE, rTgt)
		local rSum = CEL.cross_entropy(nCE, rTgt, { reduction = "sum" })
		expect(math.abs(rSum:item() - rMean:item() * 6) < 1e-6, "cross_entropy: sum is mean*B (task 174)")
		local rNone = CEL.cross_entropy(nCE, rTgt, { reduction = "none" })
		expect(#rNone.shape == 1 and rNone.shape[1] == 6, "cross_entropy: none returns one loss per sample")
		expect(math.abs(rNone:sum():item() - rSum:item()) < 1e-6, "cross_entropy: none sums to sum")
		local okUnknown, errUnknown = pcall(function() return CEL.cross_entropy(nCE, rTgt, { reduction = "bogus" }) end)
		expect(not okUnknown and string.find(tostring(errUnknown), "reduction must be", 1, true) ~= nil,
			"cross_entropy: an unknown reduction raises and names the modes")
		local rIgn = CEL.cross_entropy(nCE, rTgt, { reduction = "none", ignore_index = 2 })
		local ignoredRows = 0
		for i = 1, 6 do
			if rTgt:get({ i }) == 2 then
				expect(math.abs(rIgn:get({ i })) < 1e-9, "cross_entropy: an ignored row contributes zero loss")
				ignoredRows += 1
			end
		end
		expect(ignoredRows > 0, "cross_entropy: the ignore_index case is present")
		local gSum = mk({ 2, 3 }, { 0.5, -0.2, 0.9, 0.1, 0.4, -0.7 })
		gSum.requires_grad = true
		local gTgt = mk({ 2 }, { 1, 3 }, I64)
		CEL.cross_entropy(gSum, gTgt, { reduction = "sum" }):backward()
		expect(gSum.grad ~= nil, "cross_entropy: sum reduction has a gradient")
		-- A dtype the span reader does not support still falls back to element reads:
		-- slower, never wrong, and the loss must match the supported path exactly.
		local x32 = Tensor.new({ 3, 4 })
		for pi = 1, 3 do for pj = 1, 4 do x32:set_({ pi, pj }, (pi * pj) * 0.05) end end
		local i64s = Tensor.new({ 3 }, { dtype = Enums.DType.Int64 })
		local i32s = Tensor.new({ 3 }, { dtype = Enums.DType.Int32 })
		for pi = 1, 3 do i64s:set_({ pi }, pi) i32s:set_({ pi }, pi) end
		local b32 = rawget(_G, "__lewaTorchCEFlatRead")
		local l32 = CEL.cross_entropy(x32, i32s, { ignore_index = 99 })
		expect(rawget(_G, "__lewaTorchCEFlatRead") == b32, "cross_entropy: unsupported target dtype falls back to element reads")
		local l64 = CEL.cross_entropy(x32, i64s, { ignore_index = 99 })
		expect(math.abs(l32:item() - l64:item()) < 1e-6, "cross_entropy: Int32 target matches Int64 target")
		-- task 285: the span-read counter is a first-class contract, as the scatter counters are.
		-- NOTE: contiguous f32 logits take the FUSED path, which never reaches readFlat --
		-- so these cases use a permuted (strided) logits view to force the fallback.
		local XS = Tensor.new({ 2, 3, 4 })
		for pi = 1, 2 do for pj = 1, 3 do for pk = 1, 4 do XS:set_({ pi, pj, pk }, (pi + pj + pk) * 0.01) end end end
		local XP = XS:permute({ 1, 3, 2 })
		local T24 = Tensor.new({ 2, 4 }, { dtype = Enums.DType.Int64 })
		for pi = 1, 2 do for pj = 1, 4 do T24:set_({ pi, pj }, ((pj - 1) % 3) + 1) end end
		local b285 = rawget(_G, "__lewaTorchCEFlatRead")
		local ok285, l285 = pcall(function() return CEL.cross_entropy(XP, T24, { ignore_index = 99 }) end)
		local a285 = rawget(_G, "__lewaTorchCEFlatRead")
		expect(ok285 and a285 == b285 + 1, "cross_entropy: contiguous Int64 target on the fallback path fires the span-read counter (task 285)")
		-- The same values read through a strided target view must NOT fire it.
		local T42 = Tensor.new({ 4, 2 }, { dtype = Enums.DType.Int64 })
		for pi = 1, 4 do for pj = 1, 2 do T42:set_({ pi, pj }, ((pi - 1) % 3) + 1) end end
		local b285b = rawget(_G, "__lewaTorchCEFlatRead")
		local ok285b = pcall(function() return CEL.cross_entropy(XP, T42:t(), { ignore_index = 99 }) end)
		local a285b = rawget(_G, "__lewaTorchCEFlatRead")
		expect(a285b == b285b, "cross_entropy: strided target falls back (task 285)")
		-- A contiguous 3-D target fires it once; the same target read through a transposed
		-- (non-contiguous) view must NOT fire it, because readFlat declines strided layouts.
	-- Task 290: the canonical non-f32 construction, pinned so the helper cannot rot.
	local mi290 = mkIndex({3}, {7, 3, 5})
	expect(mi290.dtype == Enums.DType.Int64, "mkIndex builds Int64", tostring(mi290.dtype))
	expectVals(mi290, {7, 3, 5}, TOL, "mkIndex values")
	local mb292 = mkDtype({3}, {1, 0, 1}, Bool)
	expect(mb292.dtype == Bool, "mkDtype builds Bool (task 292)", tostring(mb292.dtype))
	expectVals(mb292, {1, 0, 1}, TOL, "mkDtype values (task 292)")
	-- Task 287: ReadFlat unit pins, including a storage that spans two buffers.
	do
		local SA = require(script.Parent.Core.Storage.Access)
		local f287 = mk({4}, {1.5, -2, 3, 4})
		local got287 = SA.ReadFlat(f287._storageHandle.storage, f287.dtype, f287.offset, 4)
		expectVals(mk({4}, got287), {1.5, -2, 3, 4}, TOL, "ReadFlat f32 contiguous")
		local none287 = SA.ReadFlat(f287._storageHandle.storage, f287.dtype, f287.offset, 0)
		expect(#none287 == 0, "ReadFlat count=0 is empty")
		local i64287 = SA.ReadFlat(mi290._storageHandle.storage, mi290.dtype, mi290.offset, 3)
		expect(
			i64287[1] == 7 and i64287[2] == 3 and i64287[3] == 5,
			"ReadFlat Int64 folds {lo,hi} to numbers",
			table.concat({ tostring(i64287[1]), tostring(i64287[2]), tostring(i64287[3]) }, ",")
		)
		local b1, b2 = buffer.create(16), buffer.create(16)
		buffer.writef32(b1, 0, 1)
		buffer.writef32(b1, 4, 2)
		buffer.writef32(b2, 0, 3)
		buffer.writef32(b2, 4, 4)
		local fake = {
			GetSpans = function(_self, _off, _len)
				return { { buffer = b1, offset = 0, length = 8 }, { buffer = b2, offset = 0, length = 8 } }
			end,
		}
		local cross = SA.ReadFlat(fake, Enums.DType.Float32, 0, 4)
		expectVals(mk({4}, cross), {1, 2, 3, 4}, TOL, "ReadFlat crosses a chunk boundary continuously")
		local okShort = pcall(function()
			return SA.ReadFlat(fake, Enums.DType.Float32, 0, 9)
		end)
		expect(not okShort, "ReadFlat asserts when the spans run short")
	end
	-- Task 174he: scalar access uses GetSpanAt when present, keeps the GetSpans fallback and boundary error.
	do
		local SA = require(script.Parent.Core.Storage.Access)
		local buf = buffer.create(16)
		local atCalls, spanCalls = 0, 0
		local fake = {
			GetSpanAt = function(_self: Types.RuntimeValue, off: number, _len: number)
				atCalls += 1
				return buf, off
			end,
			GetSpans = function(_self: Types.RuntimeValue, off: number, len: number)
				spanCalls += 1
				return { { buffer = buf, offset = off, length = len } }
			end,
		}
		SA.Write(fake, Enums.DType.Float32, 4, 3.5)
		local got = SA.Read(fake, Enums.DType.Float32, 4)
		expect(atCalls == 2 and spanCalls == 0 and got == 3.5, "Access scalar uses GetSpanAt when available (task 174he)",
			tostring(atCalls) .. "/" .. tostring(spanCalls) .. "/" .. tostring(got))
		local fallback = {
			GetSpans = function(_self: Types.RuntimeValue, off: number, len: number)
				return { { buffer = buf, offset = off, length = len } }
			end,
		}
		SA.Write(fallback, Enums.DType.Float32, 8, -1.25)
		expect(SA.Read(fallback, Enums.DType.Float32, 8) == -1.25, "Access scalar falls back to GetSpans (task 174he)")
		local cross = {
			GetSpanAt = function(_self: Types.RuntimeValue, _off: number, _len: number) return nil, nil end,
			GetSpans = function(_self: Types.RuntimeValue, _off: number, _len: number)
				return { { buffer = buf, offset = 0, length = 2 }, { buffer = buf, offset = 2, length = 2 } }
			end,
		}
		local okCross, errCross = pcall(function() return SA.Read(cross, Enums.DType.Float32, 0) end)
		expect(not okCross and string.find(tostring(errCross), "crosses chunk boundary", 1, true) ~= nil,
			"Access scalar refuses a chunk-crossing GetSpanAt range (task 174he)", tostring(errCross):sub(1, 80))
	end
	-- Task 288: the reason for a declined span read is observable, per code.
	do
		local xr = mk({3, 4}, { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2 })
		local xrView = xr:t()
		local tgtOk = mkIndex({4}, {1, 3, 2, 1})
		local tgtI32 = mkDtype({4}, {1, 3, 2, 1}, Enums.DType.Int32)
		rawset(_G, "__lewaTorchCEFlatLast", nil)
		CEL.cross_entropy(xrView, tgtOk, { ignore_index = 99 })
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "ok", "CE flat reason ok", tostring(rawget(_G, "__lewaTorchCEFlatLast")))
		CEL.cross_entropy(xrView, tgtI32, { ignore_index = 99 })
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "dtype", "CE flat reason dtype", tostring(rawget(_G, "__lewaTorchCEFlatLast")))
		rawset(_G, "__lewaTorchCEFlatReadOff", true)
		CEL.cross_entropy(xrView, tgtOk, { ignore_index = 99 })
		rawset(_G, "__lewaTorchCEFlatReadOff", nil)
		expect(rawget(_G, "__lewaTorchCEFlatLast") == "switch", "CE flat reason switch", tostring(rawget(_G, "__lewaTorchCEFlatLast")))
	end
	-- Task 309: the measurement device must refuse to overshoot the chunk budget.
	do
		local TimingMod = require(script.Parent.Diagnostics.Timing)
		local slowProbe = function()
			local t0 = os.clock()
			while os.clock() - t0 < 0.006 do end
		end
		local r = TimingMod.compare("budget guard", slowProbe, slowProbe, { maxStepMs = 1, warmup = false })
		expect(r.verdict == "unmeasured", "Timing.compare returns unmeasured over budget (task 309)", tostring(r.verdict))
		expect(r.ratio == nil, "unmeasured carries no ratio (task 309)", tostring(r.ratio))
		expect(r.pairs == 0, "unmeasured runs no pair set (task 309)", tostring(r.pairs))
		expect(type(r.reason) == "string" and string.find(r.reason, "maxStepMs", 1, true) ~= nil, "unmeasured names maxStepMs (task 309)", tostring(r.reason))
		local okR = TimingMod.compare("budget guard ok", function() end, function() end, { pairs = 2 })
		expect(okR.pairs == 2 and okR.verdict ~= "unmeasured", "under budget a comparison still runs (task 309)", tostring(okR.verdict))
	end
	-- Task 307: the transposed clone fast path is dtype-general now, and pinned by
	-- the hit counter (an output check passes even when the path is never taken).
	do
		local Types = require(script.Parent.Types)
		local Cls = require(script.Parent.Core.Tensor.Tensor)
		local iv = { { 11, 12, 13 }, { 21, 22, 23 }, { 31, 32, 33 } }
		local it = Cls.new({ 3, 3 }, { dtype = Types.Enums.DType.Int64 })
		for a = 1, 3 do for b = 1, 3 do it:set_({ a, b }, iv[a][b]) end end
		local view = it:t()
		local hits0 = rawget(_G, "__lewaTorchCloneFastHits") or 0
		local cl = view:clone()
		local hits1 = rawget(_G, "__lewaTorchCloneFastHits") or 0
		expect(hits1 == hits0 + 1, "transposed Int64 clone takes the fast path (task 307)", tostring(hits0) .. "->" .. tostring(hits1))
		expect(cloneCounterBase == 0, "clone counter starts at zero each Run (task 313)",
			tostring(cloneCounterBase) .. " at run start, " .. tostring(hits0) .. " here")
		local bad = 0
		for a = 1, 3 do for b = 1, 3 do bad = math.max(bad, math.abs(cl:get({ a, b }) - iv[b][a])) end end
		expect(bad == 0, "transposed Int64 clone is bit-identical (task 307)", tostring(bad))
		expect(cl.dtype == Types.Enums.DType.Int64, "transposed Int64 clone keeps its dtype (task 307)")
		rawset(_G, "__lewaTorchCloneNoFast", true)
		local ref = view:clone()
		rawset(_G, "__lewaTorchCloneNoFast", nil)
		local disagree = 0
		for a = 1, 3 do for b = 1, 3 do
			if ref:get({ a, b }) ~= cl:get({ a, b }) then disagree += 1 end
		end end
		expect(disagree == 0, "fast path and generic path agree on Int64 (task 307)", tostring(disagree) .. " cells")
		local f32v = require(script.Parent.Core.Tensor.Tensor).new({ 2, 2 }, {}):fill_(1)
		local okF = pcall(function() return f32v:t():clone() end)
		expect(okF, "f32 transposed clone still works (task 307)")
	end

	-- Tasks 298+: pins kept outside this module (Source cap is 200,000 chars)
	local moduleCounts = {}
	local beforeExtra = passed
	require(script.Parent.VerificationExtra).Run(VERIFY_KIT)
	moduleCounts.VerificationExtra = passed - beforeExtra
	local beforeAPI = passed
	require(script.Parent.VerificationAPI).Run(VERIFY_KIT)
	moduleCounts.VerificationAPI = passed - beforeAPI
	local beforeMeta = passed
	require(script.Parent.VerificationMeta).Run(VERIFY_KIT)
	moduleCounts.VerificationMeta = passed - beforeMeta
	moduleCounts.VerificationRegistry = groupCounts.Registry or 0
	moduleCounts.VerificationFastPaths = groupCounts.FastPaths or 0
	expect(moduleCounts.VerificationRegistry >= 1, "VerificationRegistry contributed assertions (task 325)")
	expect(moduleCounts.VerificationFastPaths >= 1, "VerificationFastPaths contributed assertions (task 325)")
	moduleCounts.Verification = passed - moduleCounts.VerificationExtra - moduleCounts.VerificationAPI - moduleCounts.VerificationMeta - moduleCounts.VerificationRegistry - moduleCounts.VerificationFastPaths
	local problems = require(script.Parent.VerificationMeta).CheckModuleCounts(moduleCounts, passed)
	for _, msg in ipairs(problems) do expect(false, msg) end
	expect(#problems == 0, "per-module assertion counts meet the minima and sum to passed (tasks 330/331)", #problems .. " problem(s)")
	if opts and opts.bench then Verification.Bench() end
	-- Task 174hf: a deliberate failure recorded before trimMemory() must survive the trim.
	do
		local beforeProbe = #failures
		expect(false, "__task174hf_deliberate_pre_trim_failure__")
		LewaTorch.debug.trimMemory()
		local kept = #failures == beforeProbe + 1 and failures[#failures] == "__task174hf_deliberate_pre_trim_failure__"
		expect(kept, "trimMemory keeps a Verification failure recorded before it (task 174hf)", tostring(#failures))
		if kept then table.remove(failures) end
	end
	-- Task 651: this summary prints at the end (not mid-suite) so the totals and
	-- failure list include VerificationExtra2/3/4, Meta and Registry (final numbers).
	print(string.format("[suite%s] Verification: %d passed, %d failed", rawget(_G, "__suiteTag") or ":run", passed, #failures))
	for _, f in ipairs(failures) do print("FAIL " .. f) end
	local sw = rawget(_G, "__lewaTorchRegistrySweep") or {}
	return {
		passed = passed, failed = #failures, failures = failures, modules = moduleCounts,
		claims = sw.claims or 0, covered = sw.covered or 0,
		uncovered = sw.uncovered or {}, detached = sw.detached or {}, backfail = sw.backfail or {},
	}
end
function Verification.Run(): {passed: number, failed: number, failures: {string}, claims: number, covered: number, uncovered: {string}, detached: {string}, backfail: {string}}
	if runActive then error("Verification.Run is already active") end
	runActive = true
	local ok, result = pcall(runSuite)
	runActive = false
	if not ok then error(result, 0) end
	return result :: {passed: number, failed: number, failures: {string}, claims: number, covered: number, uncovered: {string}, detached: {string}, backfail: {string}}
end
-- Task 612: opt-in timing with no assertions; prints five numbers to compare with
-- LEWATORCH.md without slowing the default Run().
function Verification.Bench(): {[string]: number}
	local Store = require(script.Parent.Kernels.Store)
	local Functional = require(script.Parent.NN.Functional)
	-- Task 742: best is returned for comparability, but median of five is the number
	-- to trust (single samples on a busy machine are not a baseline).
	local function timeIt(label: string, iterations: number, f: () -> ()): number
		f()
		local best = math.huge
		local samples = {}
		for _ = 1, 5 do
			local t0 = os.clock()
			for _ = 1, iterations do f() end
			local el = (os.clock() - t0) * 1000 / iterations
			table.insert(samples, el)
			if el < best then best = el end
		end
		table.sort(samples)
		local med = samples[#samples // 2 + 1]
		print(string.format("[bench] %-24s best %9.3f ms  median %9.3f ms", label, best, med))
		return best
	end
	local results: {[string]: number} = {}
	local dest = LewaTorch.zeros({ 30000 })
	local flat = table.create(30000, 1)
	results.storeFlat = timeIt('storeFlat 30k', 5, function() Store.storeFlat(dest, 0, 30000, flat) end)
	local ca, cb = LewaTorch.randn({ 4096, 3 }), LewaTorch.randn({ 4096, 3 })
	results.cross = timeIt('cross 4096x3', 3, function() Functional.cross(ca, cb) end)
	local da, db = LewaTorch.randn({ 64, 32 }), LewaTorch.randn({ 64, 32 })
	results.cdist = timeIt('cdist 64x64x32', 2, function() Functional.cdist(da, db, 2) end)
	local poolIn = LewaTorch.randn({ 1, 8, 64, 64 })
	results.pool2d = timeIt('max_pool2d 1x8x64x64', 2, function() Functional.max_pool2d(poolIn, 2) end)
	local ka, kb = LewaTorch.randn({ 256, 256 }), LewaTorch.randn({ 2, 1 })
	results.kron = timeIt('kron 131k', 1, function() Functional.kron(ka, kb) end)
	return results
end
Verification.mkIndex = mkIndex
Verification.mkDtype = mkDtype
Verification.checkKit = checkKit
return Verification