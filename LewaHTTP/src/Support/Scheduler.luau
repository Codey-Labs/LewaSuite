--!strict
--!optimize 2
-- Limited-concurrency map. Waits on a waiter thread list, not polling.

local function Map<T, R>(items: { T }, limit: number, worker: (T) -> R): { R }
	local count = #items
	local results = table.create(count) :: { R }
	if count == 0 then
		return results
	end
	local nextIndex = 1
	local completed = 0
	local failed = false
	local failureText = ""
	local mainThread = coroutine.running()

	local function resumeMain(): ()
		if coroutine.status(mainThread) == "suspended" then
			task.spawn(mainThread)
		end
	end

	local function runWorker(): ()
		while true do
			if failed then
				return
			end
			local index = nextIndex
			if index > count then
				return
			end
			nextIndex = index + 1
			local ok, value = pcall(worker, items[index])
			if not ok then
				failed = true
				failureText = tostring(value)
				resumeMain()
				return
			end
			results[index] = value :: R
			completed += 1
			if completed == count then
				resumeMain()
				return
			end
		end
	end

	local workerCount = if limit < count then limit else count
	for _ = 1, workerCount do
		task.spawn(runWorker)
	end
	if not failed and completed < count then
		coroutine.yield()
	end
	if failed then
		error(failureText, 0)
	end
	return results
end

return table.freeze({
	Map = Map,
})
