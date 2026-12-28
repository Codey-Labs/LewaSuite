--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Utils.Debug.Profiler  per-op wall-time + element counts.
-- Enable around any code region; Report aggregates by op name.
-- Overhead when disabled: one boolean check per dispatched op.
--////////////////////////////////////////////////////////////////////
local Profiler = {}

local enabled = false
local rows: {[string]: {calls: number, total: number, elems: number}} = {}

function Profiler.IsEnabled(): boolean
    return enabled
end

function Profiler.Start()
    enabled = true
end

function Profiler.Stop()
    enabled = false
end

function Profiler.Clear(): number
    local n = 0
    for _ in pairs(rows) do n += 1 end
    rows = {}
    return n
end

function Profiler.Reset()
    Profiler.Clear()
end

function Profiler.Record(opName: string, seconds: number, elements: number)
    if not enabled then return end
    local r = rows[opName]
    if r == nil then
        r = {calls = 0, total = 0, elems = 0}
        rows[opName] = r
    end
    r.calls += 1
    r.total += seconds
    r.elems += elements
end

function Profiler.Report(topN: number?): string
    local list: {{name: string, calls: number, total: number, elems: number}} = {}
    for name, r in pairs(rows) do
        table.insert(list, {name = name, calls = r.calls, total = r.total, elems = r.elems})
    end
    table.sort(list, function(a, b) return a.total > b.total end)
    local n = topN or #list
    local lines: {string} = {}
    for i = 1, math.min(n, #list) do
        local e = list[i]
        local meanMs = if e.calls > 0 then e.total / e.calls * 1000 else 0
        table.insert(lines, string.format("%s calls=%d total=%.4fs mean=%.4fms elems=%d", e.name, e.calls, e.total, meanMs, e.elems))
    end
    return table.concat(lines, "\n")
end

return Profiler
