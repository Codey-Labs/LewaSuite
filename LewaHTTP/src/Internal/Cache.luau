--!strict
--!optimize 2
-- GET cache entries, pending calls, waiters, eviction, and cache generation.

local Types = require(script.Parent.Parent.Types)

export type Entry = {
	Status: number,
	StatusText: string,
	Headers: Types.ResponseHeaders,
	Body: string,
	StoredAt: number,
	TTL: number,
	ETag: string?,
}

export type Waiter = {
	Thread: thread,
}

export type Pending = {
	Waiters: { Waiter },
	Generation: number,
	Finished: boolean,
	Result: Types.Response?,
}

export type Store = {
	entries: { [string]: Entry },
	pending: { [string]: Pending },
	order: { string },
	generation: number,
}

export type Lookup = {
	Entry: Entry?,
	Fresh: boolean,
	CanRevalidate: boolean,
}

local MAX_ENTRIES = 256

local function New(): Store
	return {
		entries = {},
		pending = {},
		order = {},
		generation = 0,
	}
end

local function Find(store: Store, key: string, now: number): Lookup
	local entry = store.entries[key]
	if entry == nil then
		return { Entry = nil, Fresh = false, CanRevalidate = false }
	end
	if now - entry.StoredAt < entry.TTL then
		return { Entry = entry, Fresh = true, CanRevalidate = false }
	end
	return { Entry = entry, Fresh = false, CanRevalidate = entry.ETag ~= nil }
end

local function removeFromOrder(store: Store, key: string): ()
	local order = store.order
	for i = #order, 1, -1 do
		if order[i] == key then
			table.remove(order, i)
		end
	end
end

local function Delete(store: Store, key: string): ()
	store.entries[key] = nil
	removeFromOrder(store, key)
end

local function Store(store: Store, key: string, entry: Entry): ()
	if store.entries[key] == nil then
		while #store.order >= MAX_ENTRIES do
			local oldest = table.remove(store.order, 1)
			if oldest ~= nil then
				store.entries[oldest] = nil
			end
		end
	else
		removeFromOrder(store, key)
	end
	store.entries[key] = entry
	store.order[#store.order + 1] = key
end

local function Clear(store: Store): ()
	store.entries = {}
	store.order = {}
	store.generation += 1
end

local function FindPending(store: Store, key: string): Pending?
	return store.pending[key]
end

local function BeginPending(store: Store, key: string): (Pending, boolean)
	local existing = store.pending[key]
	if existing ~= nil then
		return existing, false
	end
	local pending: Pending = {
		Waiters = {},
		Generation = store.generation,
		Finished = false,
		Result = nil,
	}
	store.pending[key] = pending
	return pending, true
end

local function WaitForPending(pending: Pending): Types.Response
	if pending.Finished and pending.Result ~= nil then
		return pending.Result
	end
	pending.Waiters[#pending.Waiters + 1] = { Thread = coroutine.running() }
	return coroutine.yield() :: Types.Response
end

local function FinishPending(store: Store, key: string, pending: Pending, result: Types.Response, entry: Entry?): ()
	if store.pending[key] ~= pending then
		return
	end
	pending.Finished = true
	pending.Result = result
	if entry ~= nil and pending.Generation == store.generation then
		Store(store, key, entry)
	end
	local waiters = pending.Waiters
	pending.Waiters = {}
	for i = 1, #waiters do
		local waiter = waiters[i]
		if coroutine.status(waiter.Thread) == "suspended" then
			coroutine.resume(waiter.Thread, result)
		end
	end
	if store.pending[key] == pending then
		store.pending[key] = nil
	end
end

return table.freeze({
	MAX_ENTRIES = MAX_ENTRIES,
	New = New,
	Find = Find,
	Store = Store,
	Delete = Delete,
	Clear = Clear,
	FindPending = FindPending,
	BeginPending = BeginPending,
	WaitForPending = WaitForPending,
	FinishPending = FinishPending,
})
