--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Utils.Debug.Benchmark  time-it and compare helpers (rule 47)
--
-- TimeIt runs fn iters times (after warmup) and reports total/mean/
-- min/max seconds without retaining per-iteration tables. Compare runs
-- two functions and reports the speedup of B over A (meanA / meanB;
-- Furlong infinity when B's mean is below clock resolution). Both print
-- one summary line and return the numbers for assertions.
-- This is pure information -- does NOT modify tensors or data.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local Benchmark = {}
function Benchmark.TimeIt(iters: number, fn: () -> (), warmup: number?): Types.BenchmarkStats
    assert(iters >= 1, "Benchmark.TimeIt needs iters >= 1")
    local w = warmup or math.min(iters, 3)
    for _ = 1, w do fn() end
    local total, mn, mx = 0, math.huge, 0
    for _ = 1, iters do
        local t0 = os.clock()
        fn()
        local dt = os.clock() - t0
        total += dt
        if dt < mn then mn = dt end
        if dt > mx then mx = dt end
    end
    if mn == math.huge then mn = 0 end
    return {iters = iters, warmup = w, total = total, mean = total / iters, min = mn, max = mx}
end
function Benchmark.Compare(aName: string, fnA: () -> (), bName: string, fnB: () -> (), iters: number?): Types.BenchmarkComparison
    local n = iters or 10
    local a = Benchmark.TimeIt(n, fnA)
    local b = Benchmark.TimeIt(n, fnB)
    local speedup = if b.mean > 0 and a.mean > 0 then a.mean / b.mean elseif a.mean == b.mean then 1 else math.huge
    local faster = if speedup >= 1 then bName else aName
    print(string.format("[Benchmark] %s mean=%.6fs (min %.6f) | %s mean=%.6fs (min %.6f) | speedup(%s)=%.2fx",
        aName, a.mean, a.min, bName, b.mean, b.min, bName, speedup))
    return {a = a, b = b, speedup = speedup, faster = faster}
end
return Benchmark