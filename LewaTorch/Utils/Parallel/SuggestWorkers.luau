--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Utils.Parallel.SuggestWorkers  explicit worker-count heuristic
--
-- Suggests how many Actor workers usefully parallelize `numel` elements.
-- This is advice the caller explicitly requests (never automatic:
-- rule 24): 1 means "stay sequential" (avoids pool/task overhead).
-- Rule of thumb: each worker should own at least minElementsPerWorker
-- elements to amortize message + encode cost, capped at maxWorkers.
-- Pure function: no tensors, no side effects.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Types)
local SuggestWorkers = {}
function SuggestWorkers.Suggest(numel: number, opts: Types.SuggestWorkersOptions?): number
    assert(numel >= 0, "SuggestWorkers: numel must be >= 0")
    local maxW = 4
    local minPer = 4096
    if opts ~= nil then
        if opts.maxWorkers ~= nil then maxW = opts.maxWorkers end
        if opts.minElementsPerWorker ~= nil then minPer = opts.minElementsPerWorker end
    end
    assert(maxW >= 1, "SuggestWorkers: maxWorkers must be >= 1")
    assert(minPer >= 1, "SuggestWorkers: minElementsPerWorker must be >= 1")
    local w = math.min(maxW, math.floor(numel / minPer))
    if w < 1 then return 1 end
    return w
end
return SuggestWorkers