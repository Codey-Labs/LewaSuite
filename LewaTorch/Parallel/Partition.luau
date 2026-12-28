--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Partition
--////////////////////////////////////////////////////////////////////
local Partition = {}

function Partition.ByWorkers(total: number, workers: number): {{number}}
    if workers <= 0 then return {{1, total+1}} end -- but we use 0-based
    if total == 0 then return {} end
    workers = math.min(workers, total)
    local base = math.floor(total / workers)
    local rem = total % workers
    local ranges = {}
    local start = 0
    for i=1,workers do
        local size = base + (if i <= rem then 1 else 0)
        local finish = start + size
        table.insert(ranges, {start, finish})
        start = finish
    end
    return ranges
end

-- Alternative strategy: chunk size fixed
function Partition.ByChunkSize(total: number, chunk: number): {{number}}
    local ranges = {}
    local s=0
    while s < total do
        local e = math.min(total, s+chunk)
        table.insert(ranges, {s,e})
        s=e
    end
    return ranges
end

return Partition
