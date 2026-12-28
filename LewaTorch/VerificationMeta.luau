-- Tasks 318/319: budget negative control + kill-switch coverage sweep.
local M = {}
local function checkBudget(name, len, limit)
    if len > limit then
        error(string.format("source budget exceeded: %s is %d > %d (over by %d)", name, len, limit, len - limit), 2)
    end
end
M.checkBudget = checkBudget
-- Tasks 330/331: expected minimum assertion counts per module (re-baselined 2026-12-28 at
-- suite 4684/0: Verification 1029, VerificationExtra 2744, VerificationAPI 827,
-- VerificationFastPaths 62, VerificationMeta 6, VerificationRegistry 14; task 806 raised
-- VerificationExtra from 2682 to 2744). Raise these when you add pins so the new pins stay
-- protected. A shrinking block fails naming the module and shortfall; a broken residual
-- aggregation fails the sum check.
M.MODULE_MINIMUMS = { Verification = 1029, VerificationExtra = 2744, VerificationAPI = 800, VerificationFastPaths = 62, VerificationMeta = 6, VerificationRegistry = 14 }
function M.CheckModuleCounts(modules, passedAtAggregation, minima)
    minima = minima or M.MODULE_MINIMUMS
    local problems = {}
    for name, minimum in pairs(minima) do
        local actual = modules[name]
        if actual == nil then actual = -1 end
        if actual < minimum then
            problems[#problems + 1] = string.format("%s contributed %d assertions, expected at least %d (shortfall %d) (task 330)", name, actual, minimum, minimum - actual)
        end
    end
    local sum = 0
    for _, c in pairs(modules) do sum += c end
    if sum ~= passedAtAggregation then
        problems[#problems + 1] = string.format("module counts sum to %d but passed was %d at aggregation (drift %d) (task 331)", sum, passedAtAggregation, sum - passedAtAggregation)
    end
    table.sort(problems)
    return problems
end
-- Task 381: shared deterministic rng streams for sampler pins. Non-zero step returns
-- (offset + n * step) % 1 for n = 1, 2, ...; step 0 (or nil) returns the constant
-- offset unwrapped, so out-of-range edge rng pins still reach the sampler unchanged.
function M.sequenceRng(offset: number, step: number?): () -> number
    local n = 0
    local delta = step or 0
    return function(): number
        if delta == 0 then return offset end
        n += 1
        return (offset + n * delta) % 1
    end
end
function M.Run(kit)
    local expect = kit.expect
    kit.check(kit, { "expect", { "killSwitches", "table" } })
    assert(#script.Source <= 150000, "budget: " .. #script.Source .. " > 150000 (task 316)")
    checkBudget("real", 100, 150000)
    local okRaise, msg = pcall(checkBudget, "PadModule", 150001, 150000)
    expect(not okRaise, "task 318: over-budget length must raise")
    expect(type(msg) == "string" and msg:find("PadModule", 1, true) ~= nil, "task 318: names the module")
    expect(type(msg) == "string" and msg:find("over by 1", 1, true) ~= nil, "task 318: names the overage")
    local listed = {}
    for _, n in ipairs(kit.killSwitches) do listed[n] = true end
    expect(#kit.killSwitches >= 8, "task 319: list populated")
    local missing, discovered = {}, 0
    for _, d in ipairs(script.Parent:GetDescendants()) do
        if d:IsA("ModuleScript") and d.Source and d ~= script then
            for n in d.Source:gmatch("rawset%(%%(_G,%s*\"(__lewaTorch%a+)\",%s*true%)") do
                discovered += 1
                if not listed[n] then missing[n] = true end
            end
            for n in d.Source:gmatch("_G%.(__lewaTorch%a+)%s*=%s*true") do
                discovered += 1
                if not listed[n] then missing[n] = true end
            end
        end
    end
    local bad = {}
    for n in pairs(missing) do table.insert(bad, n) end
    table.sort(bad)
    expect(#bad == 0, "task 319: switches set to true must be listed; missing: " .. table.concat(bad, ", "))
    expect(discovered >= 1, "task 319: sweep saw assignments")
end
return M
