--!strict
-- Task 485: the cache-stamp sweep as a reusable measurement instead of ad-hoc chunks.
-- Returns per-budget cost and how many of a fixed set of single-element edits the stamp caught.
local Types = require(script.Parent.Types)

type SweepModel = {
    state_dict: (self: SweepModel) -> { [string]: Types.Tensor },
    fingerprint: (self: SweepModel, budget: number) -> Types.RuntimeValue,
}
type SweepRow = { budget: number, ms: number, caught: number, of: number }

local M = {}

function M.sweep(model: SweepModel, budgets: {number}, editCount: number?, seed: number?): {SweepRow}
    local n = editCount or 100
    local rand = Random.new(seed or 262)
    -- Task 495: draw from a deterministic order. `pairs` order decides which tensor an edit lands on,
    -- so an unsorted list made caught counts wobble between sessions (23 vs 23, but 61 vs 64).
    local names = {}
    local byName = model:state_dict()
    for name, t in pairs(byName) do names[#names + 1] = name end
    table.sort(names)
    local tensors = {}
    for _, name in ipairs(names) do tensors[#tensors + 1] = byName[name] end
    local edits = {}
    for i = 1, n do
        local t = tensors[rand:NextInteger(1, #tensors)]
        edits[i] = { tensor = t, index = rand:NextInteger(1, t.numel) }
    end
    local rows = {}
    for _, budget in ipairs(budgets) do
        local started = os.clock()
        for _ = 1, 20 do model:fingerprint(budget) end
        local ms = (os.clock() - started) / 20 * 1000
        local base = model:fingerprint(budget)
        local caught = 0
        for _, e in ipairs(edits) do
            local flat = e.tensor:reshape({ e.tensor.numel })
            local old = flat:get({ e.index })
            flat:set_({ e.index }, old + 0.01)
            if model:fingerprint(budget) ~= base then caught += 1 end
            flat:set_({ e.index }, old)
        end
        rows[#rows + 1] = { budget = budget, ms = ms, caught = caught, of = n }
    end
    return rows
end

return M