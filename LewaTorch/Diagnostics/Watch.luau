--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Diagnostics.Watch  streaming per-name accumulator and epoch summary (task 204/204a)
--
-- `watch(name, tensor, opts?)` folds one compact snapshot into the current
-- training-step accumulator for that name: count, mean, min, max, sparsity and
-- a small histogram (Metrics.histogram, 8 bins by default). It never keeps the
-- input tensor or its elements. `step()` closes the current step and folds each
-- name's accumulator into the epoch aggregate, so multiple watches of the same
-- name in one step form one record and memory stays O(names * bins) for any
-- number of steps. `summary(label?)` closes the open step, prints one compact
-- line per watched name, then clears the epoch so the next epoch starts empty.
-- `records(name?)` returns snapshots of the open step only; no per-step array
-- is retained.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local Store = require(script.Parent.Parent.Kernels.Store)
local Metrics = require(script.Parent.Metrics)

local Watch = {}

export type WatchRecord = {
	name: string,
	step: number,
	count: number,
	mean: number,
	min: number,
	max: number,
	sparsity: number,
	hist: { number },
}
export type WatchOptions = { bins: number? }
export type WatchRecords = { [string]: { WatchRecord } } | { WatchRecord }
export type WatchStats = {
	names: number,
	steps: number,
	current: number,
	histCells: number,
}

type StepAcc = {
	name: string,
	step: number,
	count: number,
	sumMean: number,
	min: number,
	max: number,
	zerosW: number,
	bins: number,
	hist: { number },
}
type EpochAgg = {
	name: string,
	steps: number,
	count: number,
	sumMean: number,
	min: number,
	max: number,
	zerosW: number,
	hist: { number },
}

local state: {
	current: { [string]: StepAcc },
	agg: { [string]: EpochAgg },
	order: { string },
	step: number,
} = { current = {}, agg = {}, order = {}, step = 1 }
local printFn: ((string) -> ())? = nil

function Watch.setPrinter(fn: ((string) -> ())?): ()
	assert(fn == nil or type(fn) == "function", "watch: printer must be a function or nil")
	printFn = fn
end

local function histFlat(h: Tensor, bins: number): { number }
	local f = h:flatten()
	local out = table.create(bins)
	for i = 1, bins do out[i] = f:get({ i }) end
	return out
end

local function snapshot(acc: StepAcc): WatchRecord
	local count = acc.count
	local hist = table.create(#acc.hist)
	for i = 1, #acc.hist do hist[i] = acc.hist[i] end
	return {
		name = acc.name,
		step = acc.step,
		count = count,
		mean = if count > 0 then acc.sumMean / count else 0,
		min = if count > 0 then acc.min else 0,
		max = if count > 0 then acc.max else 0,
		sparsity = if count > 0 then acc.zerosW / count else 0,
		hist = hist,
	}
end

function Watch.reset(): ()
	state.current = {}
	state.agg = {}
	state.order = {}
	state.step = 1
end

-- Explicit training-step boundary: close the open step and fold each name's
-- accumulator into the epoch aggregate. Multiple watches in one step form one
-- record; a name watched again after step() closes belongs to the next step.
function Watch.step(): ()
	for _, name in ipairs(state.order) do
		local acc = state.current[name]
		if acc ~= nil then
			local agg = state.agg[name]
			agg.steps += 1
			agg.count += acc.count
			agg.sumMean += acc.sumMean
			if acc.count > 0 then
				if acc.min < agg.min then agg.min = acc.min end
				if acc.max > agg.max then agg.max = acc.max end
			end
			agg.zerosW += acc.zerosW
			agg.hist = acc.hist
			state.current[name] = nil
		end
	end
	state.step += 1
end

function Watch.watch(name: string, tensor: Tensor, opts: WatchOptions?): WatchRecord
	assert(type(name) == "string" and #name > 0, "watch: name must be a non-empty string")
	assert(type(tensor) == "table" and type(tensor.numel) == "number" and tensor.shape ~= nil,
		"watch: tensor must be a Tensor")
	local bins = 8
	if opts ~= nil then
		assert(type(opts) == "table", "watch: opts must be a table")
		if opts.bins ~= nil then
			assert(type(opts.bins) == "number" and opts.bins >= 1 and opts.bins % 1 == 0,
				"watch: bins must be a positive integer")
			bins = opts.bins
		end
	end
	local acc = state.current[name]
	if acc == nil then
		if state.agg[name] == nil then
			state.agg[name] = {
				name = name, steps = 0, count = 0, sumMean = 0,
				min = math.huge, max = -math.huge, zerosW = 0, hist = {},
			}
			state.order[#state.order + 1] = name
		end
		acc = {
			name = name, step = state.step, count = 0, sumMean = 0,
			min = math.huge, max = -math.huge, zerosW = 0, bins = bins,
			hist = table.create(bins, 0),
		}
		state.current[name] = acc
	elseif acc.bins ~= bins then
		error(string.format("watch: bins for '%s' changed within one step (%d -> %d)", name, acc.bins, bins), 2)
	end
	local n = tensor.numel
	local mean, lo, hi, sparsity = 0, 0, 0, 0
	if n > 0 then
		local flat = table.create(n)
		Store.readFlatInto(tensor, flat)
		local sum, zeros = 0, 0
		local mn, mx = math.huge, -math.huge
		for i = 1, n do
			local v = flat[i]
			sum += v
			if v < mn then mn = v end
			if v > mx then mx = v end
			if v == 0 then zeros += 1 end
		end
		mean = sum / n
		lo, hi = mn, mx
		sparsity = zeros / n
	end
	local h = Metrics.histogram(tensor, bins)
	local hist = histFlat(h, bins)
	acc.count += n
	acc.sumMean += mean * n
	acc.zerosW += sparsity * n
	if n > 0 then
		if lo < acc.min then acc.min = lo end
		if hi > acc.max then acc.max = hi end
	end
	for i = 1, bins do acc.hist[i] += hist[i] end
	return snapshot(acc)
end

function Watch.records(name: string?): WatchRecords
	if name == nil then
		local copy: { [string]: { WatchRecord } } = {}
		for _, k in ipairs(state.order) do
			local acc = state.current[k]
			if acc ~= nil then copy[k] = { snapshot(acc) } end
		end
		return copy
	end
	local acc = state.current[name]
	if acc == nil then return {} end
	return { snapshot(acc) }
end

function Watch.stats(): WatchStats
	local cells = 0
	local open = 0
	for _, name in ipairs(state.order) do
		local agg = state.agg[name]
		if agg ~= nil then cells += #agg.hist end
		local acc = state.current[name]
		if acc ~= nil then
			cells += #acc.hist
			open += 1
		end
	end
	return { names = #state.order, steps = state.step - 1, current = open, histCells = cells }
end

function Watch.summary(label: string?): string
	Watch.step()
	local epoch = label or "epoch"
	local lines: { string } = {}
	for _, name in ipairs(state.order) do
		local agg = state.agg[name]
		if agg ~= nil and agg.steps > 0 then
			local total = agg.count
			local mean = if total > 0 then agg.sumMean / total else 0
			local lo = if total > 0 then agg.min else 0
			local hi = if total > 0 then agg.max else 0
			local sp = if total > 0 then agg.zerosW / total else 0
			local parts = table.create(#agg.hist)
			for i, v in ipairs(agg.hist) do parts[i] = tostring(v) end
			lines[#lines + 1] = string.format(
				"[watch %s] %s steps=%d n=%d mean=%.6g min=%.6g max=%.6g sparsity=%.4g lastHist=[%s]",
				epoch, name, agg.steps, total, mean, lo, hi, sp, table.concat(parts, ","))
		end
	end
	if #lines == 0 then lines[1] = string.format("[watch %s] no records", epoch) end
	local report = table.concat(lines, "\n")
	local sink = printFn or print
	sink(report)
	Watch.reset()
	return report
end

return Watch
