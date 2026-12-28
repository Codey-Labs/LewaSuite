--!nonstrict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Timing  (task 242; a measuring device, not a benchmark)
--
-- Single-pair timings in this project have lied repeatedly: four identical
-- matmul calls measured 1.41 / 0.84 / 1.72 / 1.33 ms in one chunk, and the
-- same RMSNorm comparison read 0.67x and 1.01x depending on which side ran
-- first. A ratio from one A call and one B call is noise.
--
-- compare(label, fnA, fnB) alternates orderings (A,B then B,A, ...), takes the
-- MEDIAN of each side, and reports a ratio ONLY when both ordering blocks
-- agree in direction and within tolerance. Otherwise: "within noise".
--
-- DECISION LOGIC IS PURE: judge() computes the verdict from sample arrays alone
-- and never touches the clock, so it can be pinned deterministically in the
-- correctness suite (task 252). Wall-clock assertions in that suite flaked on a
-- loaded host -- a measurement device must not be able to turn a correctness
-- run red for reasons unrelated to the library.
--////////////////////////////////////////////////////////////////////

local Timing = {}

export type TimingVerdict = "B slower" | "B faster" | "within noise" | "unmeasured"
export type TimingJudgement = {
	verdict: "B slower" | "B faster" | "within noise",
	ratio: number?,
	medianA: number,
	medianB: number,
	ratioFirstOrder: number,
	ratioSecondOrder: number,
	agree: boolean,
	tolerance: number,
}
export type TimingOptions = {
	pairs: number?,
	tolerance: number?,
	warmup: boolean?,
	maxStepMs: number?,
}
export type TimingResult = {
	label: string,
	verdict: TimingVerdict,
	ratio: number?,
	reason: string?,
	medianA: number,
	medianB: number,
	spreadA: number,
	spreadB: number,
	ratioFirstOrder: number,
	ratioSecondOrder: number,
	agree: boolean?,
	tolerance: number,
	pairs: number,
	warmup: boolean,
	maxStepMs: number,
	probed: number?,
	refusedAfterFirst: boolean?,
	rawA: { number },
	rawB: { number },
}

local DEFAULT_PAIRS = 5
local DEFAULT_TOL = 0.15

-- Budget guard (task 309). A step costing more than this would make the full
-- pair set overshoot the overnight chunk budget (~3-4 s), and an aborted chunk
-- keeps running and wedges Studio. Over one budget the measurement returns
-- verdict = "unmeasured" immediately -- never a ratio from a truncated sample.
local DEFAULT_MAX_STEP_MS = 150

-- `warmup` (default ON) discards ONE call per side before pairing starts. The cold
-- first call is what invented the phantom 0.1772 s RMSNorm "regression", and it
-- lands on whichever side runs first. Pass { warmup = false } only to reproduce
-- the old, biased behaviour.

local function median(list)
	local s = table.clone(list)
	table.sort(s)
	local n = #s
	if n == 0 then
		return 0
	end
	if n % 2 == 1 then
		return s[(n + 1) // 2]
	end
	return (s[n // 2] + s[n // 2 + 1]) / 2
end

local function spreadOf(list, med)
	if #list == 0 or med == 0 then
		return 0
	end
	local mn, mx = list[1], list[1]
	for _, v in ipairs(list) do
		if v < mn then
			mn = v
		end
		if v > mx then
			mx = v
		end
	end
	return (mx - mn) / med
end

local function timed(fn)
	local t0 = os.clock()
	fn()
	return os.clock() - t0
end

-- Pure verdict logic: a decision computed ONLY from sample arrays.
-- Returns { verdict, ratio?, medianA, medianB, ratioFirstOrder,
--           ratioSecondOrder, agree, tolerance }.
function Timing.judge(aFirst: {number}, bFirst: {number}, aSecond: {number}, bSecond: {number}, tol: number?): TimingJudgement
	tol = tol or DEFAULT_TOL
	local allA, allB = {}, {}
	for _, v in ipairs(aFirst) do
		table.insert(allA, v)
	end
	for _, v in ipairs(aSecond) do
		table.insert(allA, v)
	end
	for _, v in ipairs(bFirst) do
		table.insert(allB, v)
	end
	for _, v in ipairs(bSecond) do
		table.insert(allB, v)
	end
	local mA, mB = median(allA), median(allB)
	local mAF, mBF = median(aFirst), median(bFirst)
	local mAS, mBS = median(aSecond), median(bSecond)
	local r1 = if mAF > 0 then mBF / mAF else 0
	local r2 = if mAS > 0 then mBS / mAS else 0
	local lo = math.min(r1, r2)
	local hi = math.max(r1, r2)
	local agree = lo > 0 and (hi - lo) / lo <= tol * 2
	local bSlower = r1 > 1 + tol and r2 > 1 + tol
	local bFaster = r1 < 1 - tol and r2 < 1 - tol
	local verdict, ratio
	if agree and bSlower then
		verdict = "B slower"
		ratio = if mA > 0 then mB / mA else nil
	elseif agree and bFaster then
		verdict = "B faster"
		ratio = if mA > 0 then mB / mA else nil
	else
		verdict = "within noise"
		ratio = nil
	end
	return {
		verdict = verdict,
		ratio = ratio,
		medianA = mA,
		medianB = mB,
		ratioFirstOrder = r1,
		ratioSecondOrder = r2,
		agree = agree,
		tolerance = tol,
	}
end

-- Returns { label, verdict, ratio?, medianA, medianB, spreadA, spreadB,
--           ratioFirstOrder, ratioSecondOrder, pairs, warmup, tolerance,
--           rawA, rawB }
-- verdict is "B slower", "B faster" or "within noise"; ratio is nil for noise.
function Timing.compare(label: string, fnA: () -> (), fnB: () -> (), opts: TimingOptions?): TimingResult
	opts = opts or {}
	local nPairs = opts.pairs or DEFAULT_PAIRS
	local tol = opts.tolerance or DEFAULT_TOL
	local aFirst, aSecond, bFirst, bSecond = {}, {}, {}, {}
	local warmup = opts.warmup
	if warmup == nil then
		warmup = true
	end
	-- Budget guard (task 309): probe one call per side and refuse to run the
	-- full pair set if a single step is already too expensive.
	local maxStepMs = opts.maxStepMs
	if maxStepMs == nil then
		maxStepMs = DEFAULT_MAX_STEP_MS
	end
	if maxStepMs > 0 then
		local probeA = timed(fnA)
		-- Task 311: if A alone already busts the budget, never pay for B.
		local overA = probeA * 1000 > maxStepMs
		local probeB = overA and 0 or timed(fnB)
		local worst = math.max(probeA, probeB) * 1000
		if overA or worst > maxStepMs then
			return {
				label = label,
				verdict = "unmeasured",
				ratio = nil,
				reason = string.format("step %.1fms exceeds maxStepMs %.1fms", worst, maxStepMs),
				medianA = probeA,
				medianB = probeB,
				spreadA = 0,
				spreadB = 0,
				ratioFirstOrder = 0,
				ratioSecondOrder = 0,
				pairs = 0,
				warmup = warmup,
				tolerance = tol,
				maxStepMs = maxStepMs,
				probed = overA and 1 or 2,
				refusedAfterFirst = overA,
				rawA = {},
				rawB = {},
			}
		end
	end
	-- Task 311: warm up only AFTER the budget allows it, so a heavy op pays one
	-- cold probe instead of two full steps before the refusal.
	if warmup then
		timed(fnA)
		timed(fnB)
	end
	for i = 1, nPairs do
		if i % 2 == 1 then
			table.insert(aFirst, timed(fnA))
			table.insert(bFirst, timed(fnB))
		else
			table.insert(bSecond, timed(fnB))
			table.insert(aSecond, timed(fnA))
		end
	end
	local j = Timing.judge(aFirst, bFirst, aSecond, bSecond, tol)
	local allA, allB = {}, {}
	for _, v in ipairs(aFirst) do
		table.insert(allA, v)
	end
	for _, v in ipairs(aSecond) do
		table.insert(allA, v)
	end
	for _, v in ipairs(bFirst) do
		table.insert(allB, v)
	end
	for _, v in ipairs(bSecond) do
		table.insert(allB, v)
	end
	return {
		label = label,
		verdict = j.verdict,
		ratio = j.ratio,
		medianA = j.medianA,
		medianB = j.medianB,
		spreadA = spreadOf(allA, j.medianA),
		spreadB = spreadOf(allB, j.medianB),
		ratioFirstOrder = j.ratioFirstOrder,
		ratioSecondOrder = j.ratioSecondOrder,
		pairs = nPairs,
		warmup = warmup,
		tolerance = tol,
		maxStepMs = maxStepMs,
		rawA = allA,
		rawB = allB,
	}
end

function Timing.format(r: TimingResult): string
	local base = string.format(
		"%s: A=%.3fms B=%.3fms spread=%.0f%%/%.0f%% order=%.2f/%.2f -> %s",
		r.label,
		r.medianA * 1000,
		r.medianB * 1000,
		r.spreadA * 100,
		r.spreadB * 100,
		r.ratioFirstOrder,
		r.ratioSecondOrder,
		r.verdict
	)
	if r.ratio ~= nil then
		base = base .. string.format(" ratio=%.2fx", r.ratio)
	end
	return base
end

return Timing
