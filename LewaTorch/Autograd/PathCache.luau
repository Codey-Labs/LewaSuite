local Types = require(script.Parent.Parent.Types)

type Plan = {
	order: {Types.Tensor},
	childRefs: {{Types.Tensor}?},
}

type PlanCacheTensor = Types.Tensor & { _pathPlan: Plan? }

local PathCache = {}

local hits = 0
local misses = 0
local stale = 0
local stored = 0
local validatedNodes = 0

-- Task 124: a weak-keyed registry of roots holding a plan, so `entries` can be counted and every plan can be dropped
-- without walking the heap. Weak keys mean a collected root removes its own entry - the registry can never be the reason a
-- graph stays alive.
local plans = setmetatable({}, { __mode = 'k' })

local function planOf(root: Types.Tensor): Plan?
	return (root :: PlanCacheTensor)._pathPlan
end

-- Cached order for this root, or nil when there is none or it went stale.
function PathCache.GetOrder(root: Types.Tensor): {Types.Tensor}?
	local plan = planOf(root)
	if plan == nil then
		misses += 1
		return nil
	end
	local order = plan.order
	local childRefs = plan.childRefs
	for i = 1, #order do
		validatedNodes += 1
		if order[i]._children ~= childRefs[i] then
			-- Task 124: a stale plan is dropped, not merely ignored. Keeping it meant the old order array - and with it
			-- every tensor in the rewritten graph - stayed reachable from this root for as long as the root lived.
			stale += 1
			misses += 1
			;(root :: PlanCacheTensor)._pathPlan = nil
			plans[root] = nil
			return nil
		end
	end
	hits += 1
	return order
end

function PathCache.StoreOrder(root: Types.Tensor, order: {Types.Tensor})
	local r = root :: PlanCacheTensor
	local existing = r._pathPlan
	-- Task 124: only an identical plan is skipped. `order` is the very array returned on a hit, so a hit costs one
	-- comparison; a rebuilt order (a new table) replaces the stale plan instead of being discarded forever.
	if existing ~= nil and existing.order == order then
		return
	end
	local childRefs: {{Types.Tensor}?} = table.create(#order)
	for i = 1, #order do
		childRefs[i] = order[i]._children
	end
	r._pathPlan = { order = order, childRefs = childRefs }
	plans[root] = true
	stored += 1
end

function PathCache.Stats(): {hits: number, misses: number, stale: number, stored: number, validatedNodes: number, entries: number}
	local entries = 0
	for _ in pairs(plans) do
		entries += 1
	end
	return {
		hits = hits,
		misses = misses,
		stale = stale,
		stored = stored,
		validatedNodes = validatedNodes,
		entries = entries,
	}
end

function PathCache.ResetStats()
	hits, misses, stale, stored, validatedNodes = 0, 0, 0, 0, 0
end

function PathCache.Clear(root: Types.Tensor)
	(root :: PlanCacheTensor)._pathPlan = nil
	plans[root] = nil
end

-- Task 124: drop every cached plan, returning how many were dropped. Used by LewaTorch.debug.trimMemory().
function PathCache.ClearAll(): number
	local dropped = 0
	for root in pairs(plans) do
		dropped += 1
		;(root :: PlanCacheTensor)._pathPlan = nil
		plans[root] = nil
	end
	return dropped
end

return PathCache
