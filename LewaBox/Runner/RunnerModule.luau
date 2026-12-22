--!strict
--!optimize 2

return function()
	-- Localize globals
	local coroutine_create = coroutine.create
	local coroutine_resume = coroutine.resume
	local coroutine_yield  = coroutine.yield
	local coroutine_status = coroutine.status
	local coroutine_wrap   = coroutine.wrap
	local coroutine_running= coroutine.running
	local table_pack       = table.pack
	local table_unpack     = table.unpack
	local xpcall_fn        = xpcall
	local debug_traceback  = debug.traceback
	local getfenv_fn       = getfenv
	local setfenv_fn       = setfenv
	local error_fn         = error

	return coroutine_wrap(function()
		while true do
			local callingThread = coroutine_running()
			local runnerThread: thread

			local runner = coroutine_wrap(function()
				runnerThread = coroutine_running()

				local callback: (...any) -> ...any
				local args:     { any }
				callback, args = coroutine_yield()

				local sandboxEnv = getfenv_fn(callback)
				setfenv_fn(0, sandboxEnv)
				setfenv_fn(1, sandboxEnv)

				local subThread = coroutine_create(function()
					local function errHandler(err: any): string
						local ok, msg = pcall(debug_traceback, tostring(err), 3)
						return ok and (msg :: string) or debug_traceback("Error occurred, no output from Lua.", 2)
					end

					local results = table_pack(xpcall_fn(callback, errHandler, table_unpack(args, 1, args.n)))
					coroutine_yield(results)
				end)

				local resumed, results = coroutine_resume(subThread, table_unpack(args, 1, args.n))

				if not resumed then
					results = { success = false, n = 1 }
				else
					results = results :: { any }
				end

				return results
			end)
			runner() -- prime the coroutine

			coroutine_yield(function(callback: (...any) -> ...any, args: { any })
				local results = runner(callback, args)
				return results
			end, runnerThread)
		end
	end)
end