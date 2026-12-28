--!strict
-- LewaTorch v6 root re-export with NN augmentation
-- Implements pattern: local engine = require(script.Parent); engine.NN = require(path); return engine & {NN: ...}
--
-- Task 751: this file is the ROOT `LewaTorch` module. The mirror did not hold it, so `LewaTorch.debug` could not
-- be reproduced or corrected from the mirror, and a rebuild from mirror/ would have lost it. It is a
-- landing target now and `place_hash.py` covers it.
--
-- Note the two different modules: this root wrapper (`LewaTorch`) and the engine it re-exports
-- (`LewaTorch.init`, mirrored as `init.luau`). `place_hash.py` used to hash this wrapper for `init.luau`,
-- which could never match.

local lewaTorchEngine = require(script.init)
local lewaTorchNN = require(script.NN.init)
local lewaTorchFlow = require(script.Flow.Flow)
local lewaTorchModules = require(script.Modules.init)
local lewaTorchTypes = require(script.Types)
local lewaTorchUtils = require(script.Utils)
local lewaTorchIO = require(script.IO.init)
local lewaTorchWatch = require(script.Diagnostics.Watch)
local lewaTorchDiagnostics = {
	Metrics = require(script.Diagnostics.Metrics),
	Timing = require(script.Diagnostics.Timing),
	Watch = lewaTorchWatch,
	watch = lewaTorchWatch.watch,
	records = lewaTorchWatch.records,
	summary = lewaTorchWatch.summary,
	reset = lewaTorchWatch.reset,
}

export type Tensor = lewaTorchTypes.Tensor
export type FlowInstance<T> = lewaTorchTypes.FlowInstance<T>
export type FlowTensor<T> = lewaTorchTypes.FlowTensor<T>

-- Attach submodules via rawset
rawset(lewaTorchEngine, "NN", lewaTorchNN)
rawset(lewaTorchEngine, "Flow", lewaTorchFlow)
rawset(lewaTorchEngine, "Modules", lewaTorchModules)
rawset(lewaTorchEngine, "Module", lewaTorchModules.Module)
rawset(lewaTorchEngine, "Enums", lewaTorchTypes.Enums)
rawset(lewaTorchEngine, "Utils", lewaTorchUtils)
rawset(lewaTorchEngine, "IO", lewaTorchIO)
rawset(lewaTorchEngine, "Diagnostics", lewaTorchDiagnostics)

local lewaTorchDebug = {}

local function clearModule(path: {string}, method: string): number
	local node: Instance? = script
	for _, name in ipairs(path) do
		if node == nil then return 0 end
		node = node:FindFirstChild(name)
		if node == nil then return 0 end
	end
	local ok, mod = pcall(require, node)
	if ok and type(mod[method]) == "function" then return mod[method]() end
	return 0
end

function lewaTorchDebug.trimMemory()
	local beforeKB: number = gcinfo()
	local droppedKernels: number = clearModule({"Execution", "Router"}, "ClearDispatchCache")
	local droppedTensors: number = 0
	local droppedCapture: number = 0
	local ids = rawget(_G, "__LewaTorchTensorIds") :: { [string]: boolean }?
	if type(ids) == "table" then
		for _ in pairs(ids) do
			droppedTensors += 1
		end
		rawset(_G, "__LewaTorchTensorIds", nil)
	end
	if rawget(_G, "__LewaTorchCaptureBuilder") ~= nil then
		droppedCapture = 1
		rawset(_G, "__LewaTorchCaptureBuilder", nil)
	end
	-- Task 113: clear the other module-level accumulators that can grow across runs.
	local droppedProfiles: number = clearModule({"Utils", "Debug", "Profiler"}, "Clear")
	local droppedCompiled: number = clearModule({"Compiler", "Cache"}, "Clear")
	local droppedWorkers: number = clearModule({"Parallel", "WorkerPool"}, "Clear")
		+ clearModule({"Parallel", "Scheduler"}, "ClearQueues")
	local droppedChecks: number = clearModule({"Verification"}, "ClearAccumulators")
	-- Task 124: cached backward plans are reference-holding (a plan pins every node's `_children`), so they are part of
	-- what "trim" has to mean. Counted, so a caller can see whether the trim actually dropped anything.
	local droppedPlans: number = 0
	local autogradFolder = script:FindFirstChild("Autograd")
	local pathCacheModule = autogradFolder and autogradFolder:FindFirstChild("PathCache")
	if pathCacheModule then
		local okCache, pathCache = pcall(require, pathCacheModule)
		if okCache and type(pathCache.ClearAll) == "function" then
			droppedPlans = pathCache.ClearAll()
		end
	end
	return {
		beforeKB = beforeKB,
		afterKB = gcinfo(),
		droppedKernels = droppedKernels,
		droppedTensors = droppedTensors,
		droppedPlans = droppedPlans,
		droppedCapture = droppedCapture,
		droppedProfiles = droppedProfiles,
		droppedCompiled = droppedCompiled,
		droppedWorkers = droppedWorkers,
		droppedChecks = droppedChecks,
	}
end

-- Task 133: one call clears every counter the statistical paths keep in _G, so a benchmark run cannot inherit counts
-- from the previous row. Clearing to nil rather than zero is deliberate: each site re-creates its table with zeroed fields
-- on next use, so "absent" and "zero" mean the same thing and there is one representation.
--
-- Task 751: the list was three keys short of the counters the code actually writes: a broadcast A/B block could
-- inherit `__lewaTorchBcastStats` and a stale `__lewaTorchBcastDisable` flag could survive a reset, `__lewaTorchMaskedSelectFast`
-- and `__lewaTorchCloneFastHits` were never cleared, and the three `__lewaTorchCEFlat*` keys were only cleared by
-- `Verification.Run`. Every key the library writes to `_G` for statistics is in this list now.
lewaTorchDebug.STAT_KEYS = {
	"__lewaTorchGemmCopies",
	"__lewaTorchGemmStats",
	"__lewaTorchAccumStats",
	"__lewaTorchBcastStats",
	"__lewaTorchBcastDisable",
	"__lewaTorchMaskedSelectFast",
	"__lewaTorchCloneFastHits",
	"__lewaTorchCEFlatReasons",
	"__lewaTorchCEFlatLast",
	"__lewaTorchCEFlatRead",
}

function lewaTorchDebug.resetStats()
	local cleared: { [string]: boolean } = {}
	for _, name in ipairs(lewaTorchDebug.STAT_KEYS) do
		if rawget(_G, name) ~= nil then
			rawset(_G, name, nil)
			cleared[name] = true
		end
	end
	return cleared
end

function lewaTorchDebug.memoryReport()
	local live: { count: number, bytes: number }? = nil
	local liveTab = rawget(_G, "__LewaTorchLiveTensors") :: { [string]: number }?
	if type(liveTab) == "table" then
		local n, b = 0, 0
		for _, size in pairs(liveTab) do
			n += 1
			b += size
		end
		live = { count = n, bytes = b }
	end
	return {
		gcinfoKB = gcinfo(),
		gemmStats = rawget(_G, "__lewaTorchGemmStats"),
		liveTensors = live,
	}
end

rawset(lewaTorchEngine, "debug", lewaTorchDebug)

return lewaTorchEngine :: typeof(lewaTorchEngine) & {
	NN: typeof(lewaTorchNN),
	Flow: typeof(lewaTorchFlow),
	Modules: typeof(lewaTorchModules),
	Module: typeof(lewaTorchModules.Module),
	Enums: typeof(lewaTorchTypes.Enums),
	Utils: typeof(lewaTorchUtils),
	IO: typeof(lewaTorchIO),
	Diagnostics: typeof(lewaTorchDiagnostics),
	debug: typeof(lewaTorchDebug),
}
